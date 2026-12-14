#+vet explicit-allocators

package ndarray

import "base:intrinsics"
import "core:fmt"
import "core:math"
import "core:slice"
ArrayND :: struct($T: typeid, $N: int) {
	data:    []T, // length == product(shape)
	shape:   [N]int, // dimension sizes
	strides: [N]int, // element strides, row-major
}

//init(i32, {3, 4, 5}) -> ArrayND(i32, 3)
init :: proc($T: typeid, shape: [$N]int, allocator := context.allocator) -> ArrayND(T, N) {
	assert(N > 0)

	total := 1
	for s in shape {
		assert(s >= 0)
		total *= s
	}

	strides: [N]int
	stride := 1
	for i in 0 ..< N {
		strides[N - 1 - i] = stride
		stride *= shape[N - 1 - i]
	}

	return {data = make([]T, total, allocator), shape = shape, strides = strides}
}

destroy :: proc(a: ^ArrayND($T, $N), allocator := context.allocator) {
	delete(a.data, allocator)
	a^ = {}
}


at :: proc(a: ArrayND($T, $N), indices: [N]int, loc := #caller_location) -> T {
	when !ODIN_NO_BOUNDS_CHECK {
		bounds_check(a, indices, "at", loc)
	}
	idx := 0
	for i in 0 ..< N do idx += indices[i] * a.strides[i]
	return a.data[idx]
}

slice_outer :: proc(
	a: ArrayND($T, $N),
	indices: [$K]int,
	loc := #caller_location,
) -> (
	result: ArrayND(T, N - K),
) where K <
	N {
	// Offset of the block in the flat buffer.
	offset := 0
	for i in 0 ..< K {
		ii := indices[i]
		if ii < 0 || ii >= a.shape[i] {
			panic(
				fmt.tprintf(
					"ndarray.slice_outer: axis %d has size %d but got index %d (indices: %v, shape: %v)",
					i,
					a.shape[i],
					ii,
					indices,
					a.shape,
				),
				loc,
			)
		}
		offset += ii * a.strides[i]
	}

	// Trailing shape / strides.
	new_shape: [N - K]int
	new_strides: [N - K]int
	for i in 0 ..< N - K {
		new_shape[i] = a.shape[K + i]
		new_strides[i] = a.strides[K + i]
	}

	total := 1
	for s in new_shape do total *= s

	// Defensive: outer-dense means the block fits exactly.
	if offset + total > len(a.data) {
		panic(
			fmt.tprintf(
				"ndarray.slice_outer: view [%d,%d) exceeds data length %d (a may not be outer-dense)",
				offset,
				offset + total,
				len(a.data),
			),
			loc,
		)
	}

	return ArrayND(T, N - K) {
		data = a.data[offset:offset + total],
		shape = new_shape,
		strides = new_strides,
	}
}

set :: proc(a: ^ArrayND($T, $N), indices: [N]int, value: T, loc := #caller_location) {
	when !ODIN_NO_BOUNDS_CHECK {
		bounds_check(a^, indices, "set", loc)
	}
	idx := 0
	for i in 0 ..< N do idx += indices[i] * a.strides[i]
	a.data[idx] = value
}

bounds_check :: proc(a: ArrayND($T, $N), indices: [N]int, who: string, loc := #caller_location) {
	for i in 0 ..< N {
		ii := indices[i]
		if ii < 0 || ii >= a.shape[i] {
			panic(
				fmt.tprintf(
					"ndarray.%s: index out of bounds: axis %d has size %d but got index %d (indices: %v, shape: %v)",
					who,
					i,
					a.shape[i],
					ii,
					indices,
					a.shape,
				),
				loc,
			)
		}
	}
}

dot :: proc(a: ArrayND($T, 1), b: ArrayND(T, 1), loc := #caller_location) -> T {
	if a.shape[0] != b.shape[0] {
		panic(
			fmt.tprintf(
				"ndarray.dot: shape mismatch: a.shape = %v, b.shape = %v",
				a.shape,
				b.shape,
			),
			loc,
		)
	}
	total: T = 0
	for j in 0 ..< a.shape[0] {
		total += a.data[j * a.strides[0]] * b.data[j * b.strides[0]]
	}
	return total
}

matvec_into :: proc(
	w: ArrayND($T, 2),
	x: ArrayND(T, 1),
	out: ArrayND(T, 1),
	loc := #caller_location,
) {
	if w.shape[1] != x.shape[0] {
		panic(
			fmt.tprintf(
				"ndarray.matvec: inner dimensions must match: w.shape = %v, x.shape = %v",
				w.shape,
				x.shape,
			),
			loc,
		)
	}
	if out.shape[0] != w.shape[0] {
		panic(
			fmt.tprintf("ndarray.matvec: out.shape = %v, expected {%d}", out.shape, w.shape[0]),
			loc,
		)
	}

	// Shapes are validated; skip per-element bounds checks and walk strides directly.
	for i in 0 ..< w.shape[0] {
		w_row := i * w.strides[0]
		total: T = 0
		for j in 0 ..< w.shape[1] {
			total += w.data[w_row + j * w.strides[1]] * x.data[j * x.strides[0]]
		}
		out.data[i * out.strides[0]] = total
	}
}

matvec :: proc(
	w: ArrayND($T, 2),
	x: ArrayND(T, 1),
	allocator := context.allocator,
) -> ArrayND(T, 1) {
	out := init(T, {w.shape[0]}, allocator)
	matvec_into(w, x, out)
	return out
}

// out = W^T @ y. out: [n_in], W: [n_out, n_in], y: [n_out].
// Structured as: out = Σ_i W[i, :] * y[i] — a sequence of row-scale-adds.
// SIMD-friendly: inner loop is a contiguous axpy over W's row.
matvec_t_into :: proc(
	w: ArrayND($T, 2),
	y: ArrayND(T, 1),
	out: ArrayND(T, 1),
	loc := #caller_location,
) {
	if w.shape[0] != y.shape[0] || w.shape[1] != out.shape[0] {
		panic(
			fmt.tprintf(
				"ndarray.matvec_t: shape mismatch: w=%v y=%v out=%v",
				w.shape,
				y.shape,
				out.shape,
			),
			loc,
		)
	}
	for j in 0 ..< out.shape[0] do out.data[j * out.strides[0]] = T(0)
	for i in 0 ..< w.shape[0] {
		yi := y.data[i * y.strides[0]]
		w_row := i * w.strides[0]
		for j in 0 ..< w.shape[1] {
			out.data[j * out.strides[0]] += w.data[w_row + j * w.strides[1]] * yi
		}
	}
}

// g += a ⊗ b. g: [a.shape[0], b.shape[0]].
// SIMD-friendly: inner loop is a contiguous axpy over b (and over g's row).
outer_accumulate_into :: proc(
	g: ^ArrayND($T, 2),
	a: ArrayND(T, 1),
	b: ArrayND(T, 1),
	loc := #caller_location,
) {
	if g.shape[0] != a.shape[0] || g.shape[1] != b.shape[0] {
		panic(
			fmt.tprintf(
				"ndarray.outer_accumulate: shape mismatch: g=%v a=%v b=%v",
				g.shape,
				a.shape,
				b.shape,
			),
			loc,
		)
	}
	for i in 0 ..< a.shape[0] {
		ai := a.data[i * a.strides[0]]
		g_row := i * g.strides[0]
		for j in 0 ..< b.shape[0] {
			g.data[g_row + j * g.strides[1]] += ai * b.data[j * b.strides[0]]
		}
	}
}

maximum :: proc(a: ArrayND($T, $N), loc := #caller_location) -> T {
	when !ODIN_NO_BOUNDS_CHECK {
		assert(len(a.data) > 0, "ndarray.max: empty array", loc)
	}
	m := a.data[0]
	for i in 1 ..< len(a.data) {
		if a.data[i] > m do m = a.data[i]
	}
	return m
}

softmax_into :: proc(
	logits: ArrayND($T, 1),
	out: ArrayND(T, 1),
	loc := #caller_location,
) where intrinsics.type_is_float(T) {
	n := logits.shape[0]
	if out.shape[0] != n {
		panic(
			fmt.tprintf(
				"ndarray.softmax: shape mismatch: logits.shape = %v, out.shape = %v",
				logits.shape,
				out.shape,
			),
			loc,
		)
	}
	if n == 0 do panic("ndarray.softmax: empty logits", loc)

	ls := logits.strides[0]
	os := out.strides[0]

	m := logits.data[0]
	for i in 1 ..< n {
		v := logits.data[i * ls]
		if v > m do m = v
	}

	total: T = 0
	for i in 0 ..< n {
		e := math.exp(logits.data[i * ls] - m)
		out.data[i * os] = e
		total += e
	}
	for i in 0 ..< n {
		out.data[i * os] /= total
	}
}


softmax_in_place :: proc(logits: ArrayND($T, 1)) {
	softmax_into(logits, logits)

}

softmax :: proc(
	logits: ArrayND($T, 1),
	allocator := context.allocator,
) -> ArrayND(T, 1) where intrinsics.type_is_float(T) {
	out := init(T, logits.shape, allocator)
	softmax_into(logits, out)
	return out
}
