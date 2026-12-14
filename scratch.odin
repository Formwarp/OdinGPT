package main
import nd "ndarray"

Scratch :: struct($T: typeid) {
	x:       nd.ArrayND(T, 1), // hidden_size  (4*N_EMBED)
	logits:  nd.ArrayND(T, 1), // vocab_size
	dlogits: nd.ArrayND(T, 1), // vocab_size
	dh:      nd.ArrayND(T, 1), // hidden_size
	dx:      nd.ArrayND(T, 1), // embed_size
}

make_scratch :: proc(
	$T: typeid,
	vocab_size, hidden_size, embed_size: int,
	allocator := context.allocator,
) -> Scratch(T) {
	return Scratch(T) {
		x = nd.init(T, {hidden_size}, allocator),
		logits = nd.init(T, {vocab_size}, allocator),
		dlogits = nd.init(T, {vocab_size}, allocator),
		dh = nd.init(T, {hidden_size}, allocator),
		dx = nd.init(T, {embed_size}, allocator),
	}
}

destroy_scratch :: proc(s: ^Scratch($T), allocator := context.allocator) {
	nd.destroy(&s.x, allocator)
	nd.destroy(&s.logits, allocator)
	nd.destroy(&s.dlogits, allocator)
	nd.destroy(&s.dh, allocator)
	nd.destroy(&s.dx, allocator)
	s^ = {}
}
