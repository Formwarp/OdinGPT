#+vet explicit-allocators

package main

import ag "autograd"
import autograd "autograd"
import "base:intrinsics"
import "base:runtime"
import "core:debug/trace"
import "core:fmt"
import "core:log"
import "core:math"
import "core:math/rand"
import "core:mem"
import vmem "core:mem/virtual"
import "core:os"
import "core:slice"
import "core:strings"
import nd "ndarray"

DATA_FILE :: "names.txt"
TRAINING_STEPS :: 10000
MAX_SENTENCE_LENGTH :: 16
N_EMBED :: 16
LEARNING_RATE :: 0.1
TEMPERATURE :: 0.5

State_Dict :: struct($T: typeid) {
	wte:     ag.Tensor(T, 2),
	mlp_fc1: ag.Tensor(T, 2),
	mlp_fc2: ag.Tensor(T, 2),
}


main :: proc() {
	defer free_all(context.temp_allocator)
	arena: vmem.Arena
	arena_err := vmem.arena_init_growing(&arena)
	ensure(arena_err == nil)
	arena_alloc := vmem.arena_allocator(&arena)
	defer vmem.arena_free_all(&arena)

	// context.logger = log.create_console_logger(opt = )
	context.logger = log.create_console_logger(opt = {.Level}, allocator = context.allocator)
	context.assertion_failure_proc = clean_assertion_failure_proc

	docs, uchars, ok := parse_data_file(DATA_FILE, "\n", arena_alloc)
	log.assertf(ok, "Error parsing file: %v\n", DATA_FILE)


	BOS := len(uchars)
	vocab_size := len(uchars) + 1

	state_dict := State_Dict(f32) {
		wte     = gen_tensor(vocab_size, N_EMBED, f32, arena_alloc),
		mlp_fc1 = gen_tensor(4 * N_EMBED, N_EMBED, f32, arena_alloc),
		mlp_fc2 = gen_tensor(vocab_size, 4 * N_EMBED, f32, arena_alloc),
	}

	train(docs, uchars, BOS, &state_dict, TRAINING_STEPS, arena_alloc)

	log.infof("\n\n#### Start of Inference ####\n\n")
	for sample_idx in 0 ..< 20 {
		sample := generate(
			uchars,
			BOS,
			&state_dict,
			MAX_SENTENCE_LENGTH,
			f32(0.8),
			context.allocator,
		)
		defer delete(sample, context.allocator)
		fmt.printf("%v\n", sample)
	}

}

generate :: proc(
	uchars: []u8,
	BOS: int,
	state_dict: ^State_Dict($T),
	max_len: int,
	temperature: T,
	allocator := context.allocator,
) -> string where intrinsics.type_is_float(T) {
	vocab_size := state_dict.mlp_fc2.data.shape[0]
	assert(max_len <= MAX_SENTENCE_LENGTH, "generate: max_len exceeds MAX_SENTENCE_LENGTH")

	logits := nd.init(T, {vocab_size}, context.temp_allocator)
	token_id := BOS
	sample: [MAX_SENTENCE_LENGTH]u8

	for i in 0 ..< max_len {
		mlp_into(token_id, state_dict, logits, context.temp_allocator)

		// Temperature scaling (only skip if exactly 1).
		if temperature != T(1) {
			for j in 0 ..< vocab_size {
				logits.data[j] /= temperature
			}
		}

		nd.softmax_in_place(logits)
		token_id = weighted_choice(logits.data)

		if token_id == BOS {
			return strings.clone(string(sample[:i]), allocator)
		}
		sample[i] = uchars[token_id]
	}
	return strings.clone(string(sample[:max_len]), allocator)
}

train :: proc(
	docs: []string,
	uchars: []u8,
	BOS: int,
	state_dict: ^State_Dict($T),
	n_steps: int,
	allocator := context.allocator,
) where intrinsics.type_is_float(T) {
	tape: autograd.Tape(T)
	autograd.tape_init(&tape, allocator)
	defer autograd.tape_destroy(&tape, allocator)

	for step in 0 ..< n_steps {
		free_all(context.temp_allocator)

		autograd.tensor_zero_grad(&state_dict.wte)
		autograd.tensor_zero_grad(&state_dict.mlp_fc1)
		autograd.tensor_zero_grad(&state_dict.mlp_fc2)

		tokens := tokenize(docs[step % len(docs)], uchars, BOS, context.temp_allocator)
		n := len(tokens) - 1
		inv_n := T(1) / T(n)

		loss_total: T = 0
		for pos in 0 ..< n {
			token_id := tokens[pos]
			target_id := tokens[pos + 1]

			x := autograd.tensor_slice_outer(state_dict.wte, {token_id}) // grad → wte.grad[token_id]
			h_pre := autograd.tape_matvec(state_dict.mlp_fc1, x, &tape, context.temp_allocator)
			h := autograd.tape_relu(h_pre, &tape, context.temp_allocator)
			logits := autograd.tape_matvec(state_dict.mlp_fc2, h, &tape, context.temp_allocator)
			probs := autograd.tape_softmax(logits, &tape, context.temp_allocator)
			loss_t := autograd.tape_cross_entropy(probs, target_id, &tape, context.temp_allocator)

			autograd.tape_backward(&tape, &loss_t, inv_n)
			autograd.tape_clear(&tape)

			loss_total += loss_t.data.data[0]
		}

		loss_avg := loss_total * inv_n

		lr_t := T(LEARNING_RATE) * (1 - T(step) / T(n_steps))
		autograd.sgd_step(&state_dict.wte, lr_t)
		autograd.sgd_step(&state_dict.mlp_fc1, lr_t)
		autograd.sgd_step(&state_dict.mlp_fc2, lr_t)

		if step % 100 == 0 {
			log.infof("step: %v / %v | loss %.4f", step, n_steps, loss_avg)
		}
	}
}


tokenize :: proc(doc: string, uchars: []u8, BOS: int, allocator := context.allocator) -> []int {
	tokens := make([]int, len(doc) + 2, allocator)
	tokens[0] = BOS
	for i in 0 ..< len(doc) {
		idx, found := slice.linear_search(uchars, doc[i])
		assert(found, "character not in vocab")
		tokens[i + 1] = idx
	}
	tokens[len(doc) + 1] = BOS
	return tokens
}

linear :: proc(
	x: nd.ArrayND($T, 1),
	w: nd.ArrayND(T, 2),
	allocator := context.allocator,
	loc := #caller_location,
) -> nd.ArrayND(T, 1) where intrinsics.type_is_float(T) {
	return nd.matvec(w, x, allocator)
}

linear_into :: proc(
	x: nd.ArrayND($T, 1),
	w: nd.ArrayND(T, 2),
	out: nd.ArrayND(T, 1),
	loc := #caller_location,
) where intrinsics.type_is_float(T) {
	nd.matvec_into(w, x, out, loc)
}


mlp_into :: proc(
	token_id: int,
	state_dict: ^State_Dict($T),
	out: nd.ArrayND(T, 1),
	allocator := context.allocator,
) where intrinsics.type_is_float(T) {
	token_arr := nd.slice_outer(state_dict.wte.data, {token_id})
	x := linear(token_arr, state_dict.mlp_fc1.data, allocator)
	defer nd.destroy(&x, allocator)

	for i in 0 ..< x.shape[0] {
		v := nd.at(x, {i})
		nd.set(&x, {i}, math.max(v, T(0)))
	}

	linear_into(x, state_dict.mlp_fc2.data, out)
}

forward :: proc(
	state_dict: State_Dict($T),
	tokens: []int,
	n: int,
	allocator := context.allocator,
	loc := #caller_location,
) -> T where intrinsics.type_is_float(T) {
	assert(n > 0, "forward: n must be positive", loc)
	assert(len(tokens) >= n + 1, "forward: need at least n+1 tokens", loc)

	logit_len := state_dict.mlp_fc2.shape[0]

	logits := nd.init(T, {logit_len}, allocator)
	defer nd.destroy(&logits, allocator) // ← one buffer, not two

	losses := make([]T, n, allocator)
	defer delete(losses, allocator)

	for pos in 0 ..< n {
		token_id := tokens[pos]
		target_id := tokens[pos + 1]

		mlp_into(token_id, state_dict, logits, allocator)
		nd.softmax_in_place(logits) // logits → probs, no extra allocation
		losses[pos] = -math.ln(logits.data[target_id])
	}

	total: T = 0
	for l in losses do total += l
	return total / T(n)
}


// Same computation as forward(), but writes into pre-allocated scratch.
// Zero allocations per call.
forward_scratch :: proc(
	state_dict: State_Dict($T),
	tokens: []int,
	n: int,
	scratch: ^Scratch(T),
	loc := #caller_location,
) -> T where intrinsics.type_is_float(T) {
	assert(n > 0 && len(tokens) >= n + 1, "forward_scratch: bad tokens", loc)

	total: T = 0
	for pos in 0 ..< n {
		token_id := tokens[pos]
		target_id := tokens[pos + 1]

		// h_pre = fc1 @ wte[token_id], then relu in place → h
		token_arr := nd.slice_outer(state_dict.wte, {token_id}, loc)
		linear_into(token_arr, state_dict.mlp_fc1, scratch.x, loc)
		for i in 0 ..< scratch.x.shape[0] {
			v := scratch.x.data[i * scratch.x.strides[0]]
			scratch.x.data[i * scratch.x.strides[0]] = math.max(v, T(0))
		}

		// logits = fc2 @ h, softmax in place → probs
		linear_into(scratch.x, state_dict.mlp_fc2, scratch.logits, loc)
		nd.softmax_in_place(scratch.logits)

		total += -math.ln(scratch.logits.data[target_id])
	}
	return total / T(n)
}

// @(private)
numerical_gradient_perturb :: proc(
	mat: ^nd.ArrayND($T, 2),
	state_dict: ^State_Dict(T),
	tokens: []int,
	n: int,
	eps: T,
	loss: T,
	scratch: ^Scratch(T),
	grad_out: []T,
	idx: ^int,
	loc := #caller_location,
) where intrinsics.type_is_float(T) {
	for row in 0 ..< mat.shape[0] {
		for col in 0 ..< mat.shape[1] {
			flat := row * mat.strides[0] + col * mat.strides[1]
			old := mat.data[flat]
			mat.data[flat] = old + eps
			loss_plus := forward_scratch(state_dict^, tokens, n, scratch, loc)
			mat.data[flat] = old
			grad_out[idx^] = (loss_plus - loss) / eps
			idx^ += 1
		}
	}
}

numerical_gradient_into :: proc(
	state_dict: ^State_Dict($T),
	tokens: []int,
	n: int,
	eps: T,
	scratch: ^Scratch(T),
	grad_out: []T,
	loc := #caller_location,
) -> T where intrinsics.type_is_float(T) {
	loss := forward_scratch(state_dict^, tokens, n, scratch, loc)
	idx := 0
	numerical_gradient_perturb(
		&state_dict.wte,
		state_dict,
		tokens,
		n,
		eps,
		loss,
		scratch,
		grad_out,
		&idx,
		loc,
	)
	numerical_gradient_perturb(
		&state_dict.mlp_fc1,
		state_dict,
		tokens,
		n,
		eps,
		loss,
		scratch,
		grad_out,
		&idx,
		loc,
	)
	numerical_gradient_perturb(
		&state_dict.mlp_fc2,
		state_dict,
		tokens,
		n,
		eps,
		loss,
		scratch,
		grad_out,
		&idx,
		loc,
	)
	return loss
}

num_params :: proc(state_dict: State_Dict($T)) -> int {
	return len(state_dict.wte.data) + len(state_dict.mlp_fc1.data) + len(state_dict.mlp_fc2.data)
}

analytic_gradient_into :: proc(
	state_dict: ^State_Dict($T),
	tokens: []int,
	n: int,
	scratch: ^Scratch(T),
	grad_out: []T,
	loc := #caller_location,
) -> T where intrinsics.type_is_float(T) {
	wte_size := state_dict.wte.shape[0] * state_dict.wte.shape[1]
	fc1_size := state_dict.mlp_fc1.shape[0] * state_dict.mlp_fc1.shape[1]
	fc2_size := state_dict.mlp_fc2.shape[0] * state_dict.mlp_fc2.shape[1]
	if len(grad_out) != wte_size + fc1_size + fc2_size {
		panic(
			fmt.tprintf(
				"analytic_gradient: grad_out length %d != %d",
				len(grad_out),
				wte_size + fc1_size + fc2_size,
			),
			loc,
		)
	}
	for k in 0 ..< len(grad_out) do grad_out[k] = 0

	// Strided views into the flat grad buffer — writes propagate directly.
	grad_wte := nd.ArrayND(T, 2) {
		data    = grad_out[:wte_size],
		shape   = state_dict.wte.shape,
		strides = state_dict.wte.strides,
	}
	grad_mlp_fc1 := nd.ArrayND(T, 2) {
		data    = grad_out[wte_size:wte_size + fc1_size],
		shape   = state_dict.mlp_fc1.shape,
		strides = state_dict.mlp_fc1.strides,
	}
	grad_mlp_fc2 := nd.ArrayND(T, 2) {
		data    = grad_out[wte_size + fc1_size:],
		shape   = state_dict.mlp_fc2.shape,
		strides = state_dict.mlp_fc2.strides,
	}

	inv_n := T(1) / T(n)
	total_loss: T = 0

	for pos in 0 ..< n {
		token_id := tokens[pos]
		target_id := tokens[pos + 1]

		// ---- Forward (scratch.x → h, scratch.logits → probs) ----
		x := nd.slice_outer(state_dict.wte, {token_id}, loc)
		linear_into(x, state_dict.mlp_fc1, scratch.x, loc)
		for i in 0 ..< scratch.x.shape[0] {
			v := scratch.x.data[i * scratch.x.strides[0]]
			scratch.x.data[i * scratch.x.strides[0]] = math.max(v, T(0))
		}
		linear_into(scratch.x, state_dict.mlp_fc2, scratch.logits, loc)
		nd.softmax_in_place(scratch.logits)

		total_loss += -math.ln(scratch.logits.data[target_id])

		// ---- Backward ----
		// dlogits = (probs - one_hot(target)) / n
		for j in 0 ..< scratch.dlogits.shape[0] {
			scratch.dlogits.data[j * scratch.dlogits.strides[0]] =
				scratch.logits.data[j * scratch.logits.strides[0]] * inv_n
		}
		scratch.dlogits.data[target_id] -= inv_n

		// dh_pre = fc2ᵀ @ dlogits
		nd.matvec_t_into(state_dict.mlp_fc2, scratch.dlogits, scratch.dh, loc)

		// grad_mlp_fc2 += dlogits ⊗ h
		nd.outer_accumulate_into(&grad_mlp_fc2, scratch.dlogits, scratch.x, loc)

		// dh_pre *= relu_mask(h) — h <= 0 means h_pre <= 0 means gradient is 0
		for j in 0 ..< scratch.dh.shape[0] {
			if scratch.x.data[j * scratch.x.strides[0]] <= 0 {
				scratch.dh.data[j * scratch.dh.strides[0]] = 0
			}
		}

		// dx = fc1ᵀ @ dh_pre
		nd.matvec_t_into(state_dict.mlp_fc1, scratch.dh, scratch.dx, loc)

		// grad_mlp_fc1 += dh_pre ⊗ x
		nd.outer_accumulate_into(&grad_mlp_fc1, scratch.dh, x, loc)

		// grad_wte[token_id] += dx
		grad_wte_row := nd.slice_outer(grad_wte, {token_id}, loc)
		for j in 0 ..< scratch.dx.shape[0] {
			grad_wte_row.data[j * grad_wte_row.strides[0]] +=
				scratch.dx.data[j * scratch.dx.strides[0]]
		}
	}

	return total_loss * inv_n
}

sgd_update_mat :: proc(
	mat: nd.ArrayND($T, 2),
	grad: []T,
	offset: ^int,
	lr: T,
) where intrinsics.type_is_float(T) {
	for row in 0 ..< mat.shape[0] {
		row_start := row * mat.strides[0]
		for col in 0 ..< mat.shape[1] {
			flat := row_start + col * mat.strides[1]
			mat.data[flat] -= lr * grad[offset^]
			offset^ += 1
		}
	}
}


bigram_len :: proc(states: nd.ArrayND($T, $N)) -> int where N == 2 {
	return states.shape[1]
}

bigram_into :: proc(
	states: nd.ArrayND($T, $N),
	token_id: int,
	out: []f32,
	loc := #caller_location,
) where N ==
	2 {
	vocab := bigram_len(states)
	assert(len(out) == vocab, "bigram_into: out must have length bigram_len(states)", loc)

	sum: T = 0
	for i in 0 ..< vocab {
		sum += nd.at(states, {token_id, i})
	}
	total := f32(sum) + f32(vocab)

	for i in 0 ..< vocab {
		out[i] = (f32(nd.at(states, {token_id, i})) + 1) / total
	}
}

gen_matrix :: proc(
	n_out, n_in: int,
	$T: typeid,
	allocator := context.allocator,
) -> nd.ArrayND(T, 2) where intrinsics.type_is_float(T) {

	mtx := nd.init(T, {n_out, n_in}, allocator)
	for i in 0 ..< mtx.shape[0] {
		for j in 0 ..< mtx.shape[1] {
			nd.set(&mtx, {i, j}, rand_gauss(T(0), T(0.08)))
		}

	}
	return mtx
}

gen_tensor :: proc(
	n_out, n_in: int,
	$T: typeid,
	allocator := context.allocator,
) -> autograd.Tensor(T, 2) where intrinsics.type_is_float(T) {
	t := autograd.tensor_init(T, {n_out, n_in}, allocator)
	for i in 0 ..< n_out {
		for j in 0 ..< n_in {
			t.data.data[i * n_in + j] = rand_gauss(T(0), T(0.08))
		}
	}
	return t
}

parse_data_file :: proc(
	filepath: string,
	sep: string,
	allocator: mem.Allocator,
) -> (
	docs: []string,
	uchars: []u8,
	ok: bool,
) {
	data, err := os.read_entire_file(filepath, allocator)
	if err != nil {
		return nil, nil, false
	}

	raw := strings.split(string(data), sep, context.allocator)
	defer delete(raw, context.allocator)

	docs_buf := make([]string, len(raw), allocator)
	n := 0
	for line in raw {
		trimmed := strings.trim_space(line)
		if len(trimmed) > 0 {
			docs_buf[n] = trimmed
			n += 1
		}
	}
	docs = docs_buf[:n]

	rand.reset(42)
	rand.shuffle(docs)

	seen: [256]bool
	for doc in docs {
		for b in doc {
			seen[b] = true
		}
	}

	count := 0
	for v in seen {
		if v do count += 1
	}
	uchars = make([]u8, count, allocator)
	i := 0
	for v, b in seen {
		if v {
			uchars[i] = u8(b)
			i += 1
		}
	}

	return docs, uchars, true
}


weighted_choice :: proc(weights: []$T) -> int where intrinsics.type_is_float(T) {
	assert(len(weights) > 0, "weighted_choice: empty weights")
	total: T = 0
	for w in weights do total += w
	assert(total > 0, "weighted_choice: all weights are zero")

	target := T(rand.float64()) * total
	acc: T = 0
	for w, i in weights {
		acc += w
		if target < acc do return i
	}
	return len(weights) - 1
}

rand_gauss_f16 :: proc(mean, stddev: f16) -> f16 {
	assert(stddev >= 0)
	return f16(f32(mean) + f32(rand.norm_float64()) * f32(stddev))
}

rand_gauss_f32 :: proc(mean, stddev: f32) -> f32 {
	assert(stddev >= 0)
	return mean + f32(rand.norm_float64()) * stddev
}

rand_gauss_f64 :: proc(mean, stddev: f64) -> f64 {
	assert(stddev >= 0)
	return mean + rand.norm_float64() * stddev
}

rand_gauss :: proc {
	rand_gauss_f16,
	rand_gauss_f32,
	rand_gauss_f64,
}

clean_assertion_failure_proc :: proc(
	prefix: string,
	message: string,
	loc: runtime.Source_Code_Location,
) -> ! {
	capture := trace.capture()
	locations, err := trace.resolve(capture, context.allocator, context.temp_allocator)
	if err == nil {
		defer trace.locations_destroy(locations, context.allocator)

		filtered: [dynamic]runtime.Source_Code_Location
		defer delete(filtered)

		for location in locations {
			// Drop runtime/compiler internals.
			if strings.contains(location.file_path, "/runtime/") do continue
			if strings.has_suffix(location.file_path, "core_builtin.odin") do continue

			// Shorten "ndarray::at:proc(a:...)->... " to just "ndarray::at".
			shortened := location
			if colon := strings.index(shortened.procedure, ":proc"); colon >= 0 {
				shortened.procedure = shortened.procedure[:colon]
			}
			append(&filtered, shortened)
		}

		fmt.eprintln("[back trace]")
		trace.print(filtered[:])
	}

	// The prefix is something like "runtime assertion"; print it with the location.
	fmt.eprintfln("%s(%d:%d) %s: %s", loc.file_path, loc.line, loc.column, prefix, message)
	runtime.trap()
}
