package autograd

import nd "../ndarray"
import "base:intrinsics"
import "base:runtime"
import "core:fmt"
import "core:log"
import "core:math"


Tensor :: struct($T: typeid, $N: int) {
	data: nd.ArrayND(T, N),
	grad: nd.ArrayND(T, N),
}

tensor_init :: proc($T: typeid, shape: [$N]int, allocator := context.allocator) -> Tensor(T, N) {
	return Tensor(T, N){data = nd.init(T, shape, allocator), grad = nd.init(T, shape, allocator)}
}

// Wrap an existing ArrayND: data is borrowed (no copy), grad is fresh.
tensor_from_data :: proc(
	data: nd.ArrayND($T, $N),
	allocator := context.allocator,
) -> Tensor(T, N) {
	return Tensor(T, N){data = data, grad = nd.init(T, data.shape, allocator)}
}

tensor_slice_outer :: proc(
	t: Tensor($T, $N),
	indices: [$K]int,
	loc := #caller_location,
) -> Tensor(T, N - K) where K <
	N {
	return Tensor(T, N - K) {
		data = nd.slice_outer(t.data, indices, loc),
		grad = nd.slice_outer(t.grad, indices, loc),
	}
}

tensor_destroy :: proc(t: ^Tensor($T, $N), allocator := context.allocator) {
	nd.destroy(&t.data, allocator)
	nd.destroy(&t.grad, allocator)
	t^ = {}
}

tensor_zero_grad :: proc(t: ^Tensor($T, $N)) {
	for i in 0 ..< len(t.grad.data) {
		t.grad.data[i] = 0
	}
}


Op :: struct($T: typeid) {
	backward:  proc(op: ^Op(T)),
	out_data:  []T,
	out_grad:  []T,
	a_data:    []T, // always present
	a_grad:    []T,
	b_data:    []T, // only for binary ops
	b_grad:    []T,
	aux_data:  [][]T,
	aux_grad:  [][]T,

	// meaning depends on op
	m, k, l:   int,
	scalar:    T,
	target_id: int,
}

Tape :: struct($T: typeid) {
	ops: [dynamic]Op(T),
}

tape_init :: proc(tape: ^Tape($T), allocator := context.allocator) {
	tape.ops = make([dynamic]Op(T), 0, 64, allocator)
}

tape_clear :: proc(tape: ^Tape($T)) {
	clear(&tape.ops)
}

tape_destroy :: proc(tape: ^Tape($T), allocator := context.allocator) {
	runtime.delete_dynamic_array(tape.ops)
	tape^ = {}
}

tape_backward :: proc(tape: ^Tape($T), root: ^Tensor(T, 1), seed: T = 1, loc := #caller_location) {
	assert(len(root.grad.data) == 1, "tape_backward: root must be scalar", loc)
	root.grad.data[0] = seed
	for i := len(tape.ops) - 1; i >= 0; i -= 1 {
		tape.ops[i].backward(&tape.ops[i])
	}
}

tensor_slice_1d :: proc(t: Tensor($T, 1), lo, hi: int, loc := #caller_location) -> Tensor(T, 1) {
	log.assertf(
		t.data.strides[0] == 1,
		"tensor_slice_1d: only stride-1 supported (got %d)",
		t.data.strides[0],
		loc,
	)
	when !ODIN_NO_BOUNDS_CHECK {
		log.assertf(
			0 <= lo && lo <= hi && hi <= t.data.shape[0],
			"tensor_slice_1d: bad range [%d,%d) for size %d",
			lo,
			hi,
			t.data.shape[0],
			loc,
		)
	}

	return Tensor(T, 1) {
		data = nd.ArrayND(T, 1){data = t.data.data[lo:hi], shape = {hi - lo}, strides = {1}},
		grad = nd.ArrayND(T, 1){data = t.grad.data[lo:hi], shape = {hi - lo}, strides = {1}},
	}
}

tape_concat :: proc(
	parts: []Tensor($T, 1),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, 1) where intrinsics.type_is_float(T) {
	total := 0
	for p in parts do total += p.data.shape[0]

	out := tensor_init(T, {total}, allocator)

	offset := 0
	for p in parts {
		log.assertf(
			p.data.strides[0] == 1,
			"tape_concat: only stride-1 parts supported (got %d)",
			p.data.strides[0],
		)
		for i in 0 ..< p.data.shape[0] {
			out.data.data[offset + i] = p.data.data[i]
		}
		offset += p.data.shape[0]
	}

	aux_data := make([][]T, len(parts), allocator)
	aux_grad := make([][]T, len(parts), allocator)
	for i in 0 ..< len(parts) {
		aux_data[i] = parts[i].data.data
		aux_grad[i] = parts[i].grad.data
	}

	append(
		&tape.ops,
		Op(T) {
			backward = concat_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			aux_data = aux_data,
			aux_grad = aux_grad,
		},
	)
	return out
}

concat_backward :: proc(op: ^Op($T)) {
	offset := 0
	for i in 0 ..< len(op.aux_grad) {
		// For stride-1 tensors, len(aux_grad[i]) == parts[i].data.shape[0].
		n := len(op.aux_grad[i])
		for j in 0 ..< n {
			op.aux_grad[i][j] += op.out_grad[offset + j]
		}
		offset += n
	}
}

// ============================================================================
// Element-wise ops (Value-class primitives)
// ============================================================================

tape_add :: proc(
	a, b: Tensor($T, $N),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = a.data.data[i] + b.data.data[i]
	}
	append(
		&tape.ops,
		Op(T) {
			backward = add_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
			b_data = b.data.data,
			b_grad = b.grad.data,
		},
	)
	return out
}

add_backward :: proc(op: ^Op($T)) {
	for i in 0 ..< len(op.out_grad) {
		g := op.out_grad[i]
		op.a_grad[i] += g
		op.b_grad[i] += g
	}
}

tape_add_scalar :: proc(
	a: Tensor($T, $N),
	s: T,
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = a.data.data[i] + s
	}
	append(
		&tape.ops,
		Op(T) {
			backward = add_scalar_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
		},
	)
	return out
}

add_scalar_backward :: proc(op: ^Op($T)) {
	for i in 0 ..< len(op.out_grad) {
		op.a_grad[i] += op.out_grad[i]
	}
}

tape_mul :: proc(
	a, b: Tensor($T, $N),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = a.data.data[i] * b.data.data[i]
	}
	append(
		&tape.ops,
		Op(T) {
			backward = mul_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
			b_data = b.data.data,
			b_grad = b.grad.data,
		},
	)
	return out
}

mul_backward :: proc(op: ^Op($T)) {
	for i in 0 ..< len(op.out_grad) {
		g := op.out_grad[i]
		op.a_grad[i] += g * op.b_data[i]
		op.b_grad[i] += g * op.a_data[i]
	}
}

tape_mul_scalar :: proc(
	a: Tensor($T, $N),
	s: T,
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = a.data.data[i] * s
	}
	append(
		&tape.ops,
		Op(T) {
			backward = mul_scalar_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
			scalar = s,
		},
	)
	return out
}

mul_scalar_backward :: proc(op: ^Op($T)) {
	for i in 0 ..< len(op.out_grad) {
		op.a_grad[i] += op.out_grad[i] * op.scalar
	}
}

tape_pow :: proc(
	a: Tensor($T, $N),
	p: T,
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = math.pow(a.data.data[i], p)
	}
	append(
		&tape.ops,
		Op(T) {
			backward = pow_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
			scalar = p,
		},
	)
	return out
}

pow_backward :: proc(op: ^Op($T)) {
	for i in 0 ..< len(op.out_grad) {
		op.a_grad[i] += op.out_grad[i] * op.scalar * math.pow(op.a_data[i], op.scalar - 1)
	}
}

tape_log :: proc(
	a: Tensor($T, $N),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = math.ln(a.data.data[i])
	}
	append(
		&tape.ops,
		Op(T) {
			backward = log_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
		},
	)
	return out
}

log_backward :: proc(op: ^Op($T)) {
	for i in 0 ..< len(op.out_grad) {
		op.a_grad[i] += op.out_grad[i] / op.a_data[i]
	}
}

tape_exp :: proc(
	a: Tensor($T, $N),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = math.exp(a.data.data[i])
	}
	append(
		&tape.ops,
		Op(T) {
			backward = exp_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
		},
	)
	return out
}

exp_backward :: proc(op: ^Op($T)) {
	// d(e^a)/da = e^a = out
	for i in 0 ..< len(op.out_grad) {
		op.a_grad[i] += op.out_grad[i] * op.out_data[i]
	}
}

tape_relu :: proc(
	a: Tensor($T, $N),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = math.max(a.data.data[i], T(0))
	}
	append(
		&tape.ops,
		Op(T) {
			backward = relu_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
		},
	)
	return out
}

relu_backward :: proc(op: ^Op($T)) {
	for i in 0 ..< len(op.out_grad) {
		if op.a_data[i] > 0 {
			op.a_grad[i] += op.out_grad[i]
		}
	}
}

tape_neg :: proc(
	a: Tensor($T, $N),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = -a.data.data[i]
	}
	append(
		&tape.ops,
		Op(T) {
			backward = neg_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
		},
	)
	return out
}

neg_backward :: proc(op: ^Op($T)) {
	for i in 0 ..< len(op.out_grad) {
		op.a_grad[i] -= op.out_grad[i]
	}
}

tape_sub :: proc(
	a, b: Tensor($T, $N),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = a.data.data[i] - b.data.data[i]
	}
	append(
		&tape.ops,
		Op(T) {
			backward = sub_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
			b_data = b.data.data,
			b_grad = b.grad.data,
		},
	)
	return out
}

sub_backward :: proc(op: ^Op($T)) {
	for i in 0 ..< len(op.out_grad) {
		g := op.out_grad[i]
		op.a_grad[i] += g
		op.b_grad[i] -= g
	}
}

tape_sub_scalar :: proc(
	a: Tensor($T, $N),
	s: T,
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = a.data.data[i] - s
	}
	append(
		&tape.ops,
		Op(T) {
			backward = add_scalar_backward, // constant shift → same gradient
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data   = a.data.data,
			a_grad   = a.grad.data,
		},
	)
	return out
}

tape_div :: proc(
	a, b: Tensor($T, $N),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = a.data.data[i] / b.data.data[i]
	}
	append(
		&tape.ops,
		Op(T) {
			backward = div_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
			b_data = b.data.data,
			b_grad = b.grad.data,
		},
	)
	return out
}

div_backward :: proc(op: ^Op($T)) {
	for i in 0 ..< len(op.out_grad) {
		g := op.out_grad[i]
		op.a_grad[i] += g / op.b_data[i]
		op.b_grad[i] -= g * op.a_data[i] / (op.b_data[i] * op.b_data[i])
	}
}

tape_div_scalar :: proc(
	a: Tensor($T, $N),
	s: T,
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, N) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	for i in 0 ..< len(out.data.data) {
		out.data.data[i] = a.data.data[i] / s
	}
	append(
		&tape.ops,
		Op(T) {
			backward = div_scalar_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
			scalar = s,
		},
	)
	return out
}

div_scalar_backward :: proc(op: ^Op($T)) {
	for i in 0 ..< len(op.out_grad) {
		op.a_grad[i] += op.out_grad[i] / op.scalar
	}
}

// ============================================================================
// Tensor-level ops
// ============================================================================

tape_matmul :: proc(
	a, b: Tensor($T, 2),
	tape: ^Tape(T),
	allocator := context.allocator,
	loc := #caller_location,
) -> Tensor(T, 2) where intrinsics.type_is_float(T) {
	m := a.data.shape[0]
	k := a.data.shape[1]
	l := b.data.shape[1]
	if b.data.shape[0] != k {
		panic(
			fmt.tprintf(
				"tape_matmul: shape mismatch: a=[%d,%d] b=[%d,%d]",
				m,
				k,
				b.data.shape[0],
				l,
			),
			loc,
		)
	}
	out := tensor_init(T, {m, l}, allocator)
	for i in 0 ..< m {
		for j in 0 ..< l {
			s: T = 0
			for p in 0 ..< k {
				s += a.data.data[i * k + p] * b.data.data[p * l + j]
			}
			out.data.data[i * l + j] = s
		}
	}
	append(
		&tape.ops,
		Op(T) {
			backward = matmul_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
			b_data = b.data.data,
			b_grad = b.grad.data,
			m = m,
			k = k,
			l = l,
		},
	)
	return out
}

matmul_backward :: proc(op: ^Op($T)) {
	m, k, l := op.m, op.k, op.l
	// a.grad[i,j] += sum_p out.grad[i,p] * b[j,p]  (out.grad @ bᵀ)
	for i in 0 ..< m {
		for j in 0 ..< k {
			s: T = 0
			for p in 0 ..< l {
				s += op.out_grad[i * l + p] * op.b_data[j * l + p]
			}
			op.a_grad[i * k + j] += s
		}
	}
	// b.grad[i,j] += sum_p a[p,i] * out.grad[p,j]  (aᵀ @ out.grad)
	for i in 0 ..< k {
		for j in 0 ..< l {
			s: T = 0
			for p in 0 ..< m {
				s += op.a_data[p * k + i] * op.out_grad[p * l + j]
			}
			op.b_grad[i * l + j] += s
		}
	}
}

tape_matvec :: proc(
	a: Tensor($T, 2),
	x: Tensor(T, 1),
	tape: ^Tape(T),
	allocator := context.allocator,
	loc := #caller_location,
) -> Tensor(T, 1) where intrinsics.type_is_float(T) {
	m := a.data.shape[0]
	k := a.data.shape[1]
	if x.data.shape[0] != k {
		panic(
			fmt.tprintf("tape_matvec: shape mismatch: a=[%d,%d] x=[%d]", m, k, x.data.shape[0]),
			loc,
		)
	}

	when ODIN_ARCH == .arm64 {
		LANES :: 4 // NEON
	} else {
		LANES :: 8 // AVX2
	}

	out := tensor_init(T, {m}, allocator)

	a_s0 := a.data.strides[0]
	a_s1 := a.data.strides[1]
	x_s0 := x.data.strides[0]
	n_full := k / LANES

	if a_s1 == 1 && x_s0 == 1 {
		for i in 0 ..< m {
			a_row := i * a_s0
			acc: #simd[LANES]T = T(0)
			for c in 0 ..< n_full {
				j := c * LANES
				a_ptr: ^#simd[LANES]T = (^#simd[LANES]T)(&a.data.data[a_row + j])
				x_ptr: ^#simd[LANES]T = (^#simd[LANES]T)(&x.data.data[j])
				acc += intrinsics.unaligned_load(a_ptr) * intrinsics.unaligned_load(x_ptr)
			}
			total := intrinsics.simd_reduce_add_ordered(acc)
			for j in n_full * LANES ..< k {
				total += a.data.data[a_row + j] * x.data.data[j]
			}
			out.data.data[i] = total
		}
	} else {
		for i in 0 ..< m {
			s: T = 0
			for j in 0 ..< k {
				s += a.data.data[i * a_s0 + j * a_s1] * x.data.data[j * x_s0]
			}
			out.data.data[i] = s
		}
	}

	append(
		&tape.ops,
		Op(T) {
			backward = matvec_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
			b_data = x.data.data,
			b_grad = x.grad.data,
			m = m,
			k = k,
		},
	)
	return out
}

matvec_backward :: proc(op: ^Op($T)) {
	m, k := op.m, op.k

	assert(len(op.a_data) == m * k, "matvec_backward: a_data size mismatch")
	assert(len(op.a_grad) == m * k, "matvec_backward: a_grad size mismatch")
	assert(len(op.b_data) == k, "matvec_backward: b_data size mismatch")
	assert(len(op.b_grad) == k, "matvec_backward: b_grad size mismatch")
	assert(len(op.out_grad) == m, "matvec_backward: out_grad size mismatch")

	when ODIN_ARCH == .arm64 {
		LANES :: 4 // NEON: 4 × f32 per register
	} else {
		LANES :: 8 // AVX2: 8 × f32 per register
	}

	n_full := k / LANES

	for i in 0 ..< m {
		g := op.out_grad[i]
		g_vec: #simd[LANES]T = g
		a_row := i * k

		for c in 0 ..< n_full {
			j := c * LANES
			x_ptr: ^#simd[LANES]T = (^#simd[LANES]T)(&op.b_data[j])
			ag_ptr: ^#simd[LANES]T = (^#simd[LANES]T)(&op.a_grad[a_row + j])
			x_vec := intrinsics.unaligned_load(x_ptr)
			ag_vec := intrinsics.unaligned_load(ag_ptr)
			intrinsics.unaligned_store(ag_ptr, ag_vec + x_vec * g_vec)
		}
		for j in n_full * LANES ..< k {
			op.a_grad[a_row + j] += g * op.b_data[j]
		}
	}

	for c in 0 ..< n_full {
		j := c * LANES
		acc: #simd[LANES]T = T(0)

		for i in 0 ..< m {
			g := op.out_grad[i]
			g_vec: #simd[LANES]T = g
			a_ptr: ^#simd[LANES]T = (^#simd[LANES]T)(&op.a_data[i * k + j])
			a_vec := intrinsics.unaligned_load(a_ptr)
			acc += a_vec * g_vec
		}

		bg_ptr: ^#simd[LANES]T = (^#simd[LANES]T)(&op.b_grad[j])
		bg_vec := intrinsics.unaligned_load(bg_ptr)
		intrinsics.unaligned_store(bg_ptr, bg_vec + acc)
	}
	for j in n_full * LANES ..< k {
		s: T = 0
		for i in 0 ..< m {
			s += op.a_data[i * k + j] * op.out_grad[i]
		}
		op.b_grad[j] += s
	}
}


tape_softmax :: proc(
	a: Tensor($T, 1),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, 1) where intrinsics.type_is_float(T) {
	out := tensor_init(T, a.data.shape, allocator)
	nd.softmax_into(a.data, out.data)
	append(
		&tape.ops,
		Op(T) {
			backward = softmax_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
		},
	)
	return out
}

softmax_backward :: proc(op: ^Op($T)) {
	n := len(op.out_data)
	dot: T = 0
	for i in 0 ..< n {
		dot += op.out_grad[i] * op.out_data[i]
	}
	for i in 0 ..< n {
		op.a_grad[i] += op.out_data[i] * (op.out_grad[i] - dot)
	}
}

tape_cross_entropy :: proc(
	probs: Tensor($T, 1),
	target_id: int,
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, 1) where intrinsics.type_is_float(T) {
	out := tensor_init(T, {1}, allocator)
	out.data.data[0] = -math.ln(probs.data.data[target_id])
	append(
		&tape.ops,
		Op(T) {
			backward = cross_entropy_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = probs.data.data,
			a_grad = probs.grad.data,
			target_id = target_id,
		},
	)
	return out
}

cross_entropy_backward :: proc(op: ^Op($T)) {
	// dL/dprobs[target] += -out.grad[0] / probs[target]  (only target nonzero)
	t := op.target_id
	op.a_grad[t] += -op.out_grad[0] / op.a_data[t]
}

tape_sum :: proc(
	a: Tensor($T, 1),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, 1) where intrinsics.type_is_float(T) {
	out := tensor_init(T, {1}, allocator)
	s: T = 0
	for i in 0 ..< len(a.data.data) {
		s += a.data.data[i]
	}
	out.data.data[0] = s
	append(
		&tape.ops,
		Op(T) {
			backward = sum_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
		},
	)
	return out
}

sum_backward :: proc(op: ^Op($T)) {
	g := op.out_grad[0]
	for i in 0 ..< len(op.a_grad) {
		op.a_grad[i] += g
	}
}

// rmsnorm:  y = s * x,  s = (mean(x^2) + eps)^(-1/2)
//   dx = s*dy - (s^3/n)*(dy·x)*x
tape_rmsnorm :: proc(
	a: Tensor($T, 1),
	eps: T,
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, 1) where intrinsics.type_is_float(T) {
	n := a.data.shape[0]
	out := tensor_init(T, a.data.shape, allocator)
	ms: T = 0
	for i in 0 ..< n {
		v := a.data.data[i * a.data.strides[0]]
		ms += v * v
	}
	ms /= T(n)
	s := T(1) / math.sqrt(ms + eps)
	for i in 0 ..< n {
		out.data.data[i] = a.data.data[i * a.data.strides[0]] * s
	}
	append(
		&tape.ops,
		Op(T) {
			backward = rmsnorm_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = a.data.data,
			a_grad = a.grad.data,
			m = n,
			scalar = s,
		},
	)
	return out
}

rmsnorm_backward :: proc(op: ^Op($T)) {
	n, s := op.m, op.scalar
	dot: T = 0
	for i in 0 ..< n do dot += op.out_grad[i] * op.a_data[i]
	coeff := s * s * s / T(n) * dot
	for i in 0 ..< n {
		op.a_grad[i] += s * op.out_grad[i] - coeff * op.a_data[i]
	}
}

tape_attn_scores :: proc(
	q: Tensor($T, 1),
	keys: []Tensor(T, 1),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, 1) where intrinsics.type_is_float(T) {
	n_t := len(keys)
	d := q.data.shape[0]
	out := tensor_init(T, {n_t}, allocator)
	for t in 0 ..< n_t {
		s: T = 0
		for j in 0 ..< d {
			s +=
				q.data.data[j * q.data.strides[0]] * keys[t].data.data[j * keys[t].data.strides[0]]
		}
		out.data.data[t] = s
	}
	aux_data := make([][]T, n_t, allocator)
	aux_grad := make([][]T, n_t, allocator)
	for t in 0 ..< n_t {
		aux_data[t] = keys[t].data.data
		aux_grad[t] = keys[t].grad.data
	}
	append(
		&tape.ops,
		Op(T) {
			backward = attn_scores_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = q.data.data,
			a_grad = q.grad.data,
			aux_data = aux_data,
			aux_grad = aux_grad,
			m = n_t,
			k = d,
		},
	)
	return out
}

attn_scores_backward :: proc(op: ^Op($T)) {
	n_t, d := op.m, op.k
	for t in 0 ..< n_t {
		g := op.out_grad[t]
		for j in 0 ..< d {
			op.a_grad[j] += g * op.aux_data[t][j]
		}
	}
	for t in 0 ..< n_t {
		g := op.out_grad[t]
		for j in 0 ..< d {
			op.aux_grad[t][j] += g * op.a_data[j]
		}
	}
}

tape_attn_combine :: proc(
	weights: Tensor($T, 1),
	values: []Tensor(T, 1),
	tape: ^Tape(T),
	allocator := context.allocator,
) -> Tensor(T, 1) where intrinsics.type_is_float(T) {
	n_t := len(values)
	d := values[0].data.shape[0]
	out := tensor_init(T, {d}, allocator)
	for t in 0 ..< n_t {
		w := weights.data.data[t * weights.data.strides[0]]
		for j in 0 ..< d {
			out.data.data[j] += w * values[t].data.data[j * values[t].data.strides[0]]
		}
	}
	aux_data := make([][]T, n_t, allocator)
	aux_grad := make([][]T, n_t, allocator)
	for t in 0 ..< n_t {
		aux_data[t] = values[t].data.data
		aux_grad[t] = values[t].grad.data
	}
	append(
		&tape.ops,
		Op(T) {
			backward = attn_combine_backward,
			out_data = out.data.data,
			out_grad = out.grad.data,
			a_data = weights.data.data,
			a_grad = weights.grad.data,
			aux_data = aux_data,
			aux_grad = aux_grad,
			m = n_t,
			k = d,
		},
	)
	return out
}

attn_combine_backward :: proc(op: ^Op($T)) {
	n_t, d := op.m, op.k
	// weights.grad[t] += out.grad · values[t]
	for t in 0 ..< n_t {
		g: T = 0
		for j in 0 ..< d do g += op.out_grad[j] * op.aux_data[t][j]
		op.a_grad[t] += g
	}
	// values[t].grad[j] += out.grad[j] * weights[t]
	for t in 0 ..< n_t {
		w := op.a_data[t]
		for j in 0 ..< d do op.aux_grad[t][j] += op.out_grad[j] * w
	}
}

// SGD helper
sgd_step :: proc(t: ^Tensor($T, $N), lr: T) where intrinsics.type_is_float(T) {
	for i in 0 ..< len(t.data.data) {
		t.data.data[i] -= lr * t.grad.data[i]
	}
}

// (single tensor) Adam / AdamW helpers
Adam_Buffers :: struct($T: typeid, $N: int) {
	m: nd.ArrayND(T, N),
	v: nd.ArrayND(T, N),
}

adam_init :: proc(
	$T: typeid,
	shape: [$N]int,
	allocator := context.allocator,
) -> Adam_Buffers(T, N) {
	return Adam_Buffers(T, N){m = nd.init(T, shape, allocator), v = nd.init(T, shape, allocator)}
}

adam_destroy :: proc(b: ^Adam_Buffers($T, $N), allocator := context.allocator) {
	nd.destroy(&b.m, allocator)
	nd.destroy(&b.v, allocator)
	b^ = {}
}

adam_step :: proc(
	t: ^Tensor($T, $N),
	b: ^Adam_Buffers(T, N),
	lr, beta1, beta2, eps, wd: T,
	step: int,
) where intrinsics.type_is_float(T) {
	bc1 := T(1) - math.pow(beta1, T(step))
	bc2 := T(1) - math.pow(beta2, T(step))

	for i in 0 ..< len(t.data.data) {
		g := t.grad.data[i]

		b.m.data[i] = beta1 * b.m.data[i] + (T(1) - beta1) * g
		b.v.data[i] = beta2 * b.v.data[i] + (T(1) - beta2) * g * g

		m_hat := b.m.data[i] / bc1
		v_hat := b.v.data[i] / bc2

		t.data.data[i] *= (T(1) - lr * wd)

		t.data.data[i] -= lr * m_hat / (math.sqrt(v_hat) + eps)
	}
}
