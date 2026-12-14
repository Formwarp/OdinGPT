package ndarray

import "core:fmt"
ArrayND :: struct($T: typeid, $N: int) {
	data:    []T, // length == product(shape)
	shape:   [N]int, // dimension sizes
	strides: [N]int, // element strides, row-major
}

//init(i32, {3, 4, 5}) -> ArrayND(i32, 3)
init :: proc($T: typeid, shape: [$N]int) -> ArrayND(T, N) {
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

	return {data = make([]T, total), shape = shape, strides = strides}
}

destroy :: proc(a: ^ArrayND($T, $N)) {
	delete(a.data)
	a^ = {}
}


at :: proc(a: ArrayND($T, $N), indices: [N]int, loc := #caller_location) -> T {
	bounds_check(a, indices, "at", loc)
	idx := 0
	for i in 0 ..< N do idx += indices[i] * a.strides[i]
	return a.data[idx]
}

set :: proc(a: ^ArrayND($T, $N), indices: [N]int, value: T, loc := #caller_location) {
	bounds_check(a^, indices, "set", loc)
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
