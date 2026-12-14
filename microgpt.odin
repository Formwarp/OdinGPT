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
import "core:prof/spall"
import "core:slice"
import "core:strings"
import "core:sync"
import si "core:sys/info"
import nd "ndarray"

PROF :: #config(PROF, false)

DATA_FILE :: "abcnews-date-text.csv"
BATCH_SIZE :: 8
TRAINING_STEPS :: 1_000_000
MAX_SENTENCE_LENGTH :: 70
N_EMBED :: 32
N_HEAD :: 8
N_LAYER :: 3
HEAD_DIM :: N_EMBED / N_HEAD
BLOCK_SIZE :: 70
LEARNING_RATE :: 1e-3
TEMPERATURE :: 0.85k
RMSNORM_EPS :: 1e-5
BETA1 :: 0.9
BETA2 :: 0.999
ADAM_EPS :: 1e-8
WEIGHT_DECAY :: 0.0001


Layer :: struct($T: typeid) {
	attn_wq: autograd.Tensor(T, 2),
	attn_wk: autograd.Tensor(T, 2),
	attn_wv: autograd.Tensor(T, 2),
	attn_wo: autograd.Tensor(T, 2),
	mlp_fc1: autograd.Tensor(T, 2),
	mlp_fc2: autograd.Tensor(T, 2),
}

State_Dict :: struct($T: typeid) {
	wte:     autograd.Tensor(T, 2),
	wpe:     autograd.Tensor(T, 2),
	lm_head: autograd.Tensor(T, 2),
	layers:  [N_LAYER]Layer(T),
}

KV_Cache :: struct($T: typeid) {
	keys:   [dynamic]autograd.Tensor(T, 1),
	values: [dynamic]autograd.Tensor(T, 1),
}

Adam_Layer :: struct($T: typeid) {
	attn_wq: autograd.Adam_Buffers(T, 2),
	attn_wk: autograd.Adam_Buffers(T, 2),
	attn_wv: autograd.Adam_Buffers(T, 2),
	attn_wo: autograd.Adam_Buffers(T, 2),
	mlp_fc1: autograd.Adam_Buffers(T, 2),
	mlp_fc2: autograd.Adam_Buffers(T, 2),
}

Adam_State :: struct($T: typeid) {
	wte:     autograd.Adam_Buffers(T, 2),
	wpe:     autograd.Adam_Buffers(T, 2),
	lm_head: autograd.Adam_Buffers(T, 2),
	layers:  [N_LAYER]Adam_Layer(T),
}

// spall_ctx: spall.Context
// @(thread_local)
// spall_buffer: spall.Buffer

main :: proc() {
	defer free_all(context.temp_allocator)
	arena: vmem.Arena
	arena_err := vmem.arena_init_growing(&arena)
	ensure(arena_err == nil)
	arena_alloc := vmem.arena_allocator(&arena)
	defer vmem.arena_free_all(&arena)

	rand.reset(1)
	// spall_ctx = spall.context_create("trace_test.spall")
	// defer spall.context_destroy(&spall_ctx)
	//
	// buffer_backing := make([]u8, spall.BUFFER_DEFAULT_SIZE, context.allocator)
	//
	// defer delete(buffer_backing, context.allocator)
	//
	// spall_buffer = spall.buffer_create(buffer_backing, u32(sync.current_thread_id()))
	// defer spall.buffer_destroy(&spall_ctx, &spall_buffer)
	//
	// spall.SCOPED_EVENT(&spall_ctx, &spall_buffer, #procedure)

	context.logger = log.create_console_logger(opt = {.Level}, allocator = context.allocator)
	context.assertion_failure_proc = clean_assertion_failure_proc

	fmt.printfln("Odin:      %v", ODIN_VERSION)
	if version, version_ok := si.os_version(context.allocator); version_ok {
		defer si.destroy_os_version(version, context.allocator)
		fmt.printfln("OS (full): %v", version.full)
		fmt.printfln("OS (rel):  %v", version.release)
		fmt.printfln("OS:        %v", version.os)
		fmt.printfln("Kernel:    %v", version.kernel)
	}
	fmt.printfln("CPU:       %v", si.cpu_name())
	fmt.printfln("           %v", si.cpu_features())
	if physical, logical, cores_ok := si.cpu_core_count(); cores_ok {
		fmt.printfln("CPU cores: %vc/%vt", physical, logical)
	}

	if total_ram, free_ram, total_swap, free_swap, ram_ok := si.ram_stats(); ram_ok {
		fmt.printfln("RAM:       %#.1M/%#.1M", free_ram, total_ram)
		fmt.printfln("SWAP:      %#.1M/%#.1M", free_swap, total_swap)
	}

	it: si.GPU_Iterator
	for gpu, i in si.iterate_gpus(&it) {
		fmt.printfln("%d:", i)
		fmt.printfln("\tVendor: %v", gpu.vendor)
		fmt.printfln("\tModel:  %v", gpu.model)
		fmt.printfln("\tVRAM:   %#.1M", gpu.vram)
		fmt.printfln("\tDriver: %v", gpu.driver)
	}

	docs, uchars, ok := parse_data_file(DATA_FILE, "\n", arena_alloc)
	log.assertf(ok, "Error parsing file: %v\n", DATA_FILE)

	BOS := len(uchars)
	vocab_size := len(uchars) + 1

	state_dict := State_Dict(f32) {
		wte     = gen_tensor(vocab_size, N_EMBED, f32, arena_alloc),
		wpe     = gen_tensor(BLOCK_SIZE, N_EMBED, f32, arena_alloc),
		lm_head = gen_tensor(vocab_size, N_EMBED, f32, arena_alloc),
	}
	for li in 0 ..< N_LAYER {
		state_dict.layers[li] = Layer(f32) {
			attn_wq = gen_tensor(N_EMBED, N_EMBED, f32, arena_alloc),
			attn_wk = gen_tensor(N_EMBED, N_EMBED, f32, arena_alloc),
			attn_wv = gen_tensor(N_EMBED, N_EMBED, f32, arena_alloc),
			attn_wo = gen_tensor(N_EMBED, N_EMBED, f32, arena_alloc),
			mlp_fc1 = gen_tensor(4 * N_EMBED, N_EMBED, f32, arena_alloc),
			mlp_fc2 = gen_tensor(N_EMBED, 4 * N_EMBED, f32, arena_alloc),
		}
	}

	train(docs, uchars, BOS, &state_dict, TRAINING_STEPS, arena_alloc)

	log.infof("\n\n#### Start of Inference ####\n\n")
	for _ in 0 ..< 20 {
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

// @(instrumentation_enter)
// spall_enter :: proc "contextless" (
// 	proc_address, call_site_return_address: rawptr,
// 	loc: runtime.Source_Code_Location,
// ) {
// 	spall._buffer_begin(&spall_ctx, &spall_buffer, "", "", loc)
// }
//
// @(instrumentation_exit)
// spall_exit :: proc "contextless" (
// 	proc_address, call_site_return_address: rawptr,
// 	loc: runtime.Source_Code_Location,
// ) {
// 	spall._buffer_end(&spall_ctx, &spall_buffer)
// }

kv_cache_init :: proc(c: ^KV_Cache($T), allocator := context.allocator) {
	c.keys = make([dynamic]autograd.Tensor(T, 1), 0, BLOCK_SIZE, allocator)
	c.values = make([dynamic]autograd.Tensor(T, 1), 0, BLOCK_SIZE, allocator)
}

gpt_forward :: proc(
	token_id, pos_id: int,
	caches: ^[N_LAYER]KV_Cache($T),
	sd: ^State_Dict(T),
	tape: ^autograd.Tape(T),
	allocator := context.allocator,
) -> autograd.Tensor(T, 1) where intrinsics.type_is_float(T) {
	tok := autograd.tensor_slice_outer(sd.wte, {token_id})
	pos := autograd.tensor_slice_outer(sd.wpe, {pos_id})
	x := autograd.tape_add(tok, pos, tape, allocator)
	x = autograd.tape_rmsnorm(x, T(RMSNORM_EPS), tape, allocator)

	inv_sqrt_head_dim := T(1) / math.sqrt(T(HEAD_DIM))

	for li in 0 ..< N_LAYER {
		layer := &sd.layers[li]
		cache := &caches[li]

		// multi-head att.
		x_res := x
		x = autograd.tape_rmsnorm(x, T(RMSNORM_EPS), tape, allocator)

		q := autograd.tape_matvec(layer.attn_wq, x, tape, allocator)
		k := autograd.tape_matvec(layer.attn_wk, x, tape, allocator)
		v := autograd.tape_matvec(layer.attn_wv, x, tape, allocator)
		append(&cache.keys, k)
		append(&cache.values, v)

		head_outs: [N_HEAD]autograd.Tensor(T, 1)
		n_ctx := len(cache.keys)

		for h in 0 ..< N_HEAD {
			hs := h * HEAD_DIM

			q_h := autograd.tensor_slice_1d(q, hs, hs + HEAD_DIM)
			q_h_scaled := autograd.tape_mul_scalar(q_h, inv_sqrt_head_dim, tape, allocator)

			k_h_buf: [BLOCK_SIZE]autograd.Tensor(T, 1)
			v_h_buf: [BLOCK_SIZE]autograd.Tensor(T, 1)
			for t in 0 ..< n_ctx {
				k_h_buf[t] = autograd.tensor_slice_1d(cache.keys[t], hs, hs + HEAD_DIM)
				v_h_buf[t] = autograd.tensor_slice_1d(cache.values[t], hs, hs + HEAD_DIM)
			}
			k_h_list := k_h_buf[:n_ctx]
			v_h_list := v_h_buf[:n_ctx]

			attn_logits := autograd.tape_attn_scores(q_h_scaled, k_h_list, tape, allocator)
			attn_weights := autograd.tape_softmax(attn_logits, tape, allocator)
			head_outs[h] = autograd.tape_attn_combine(attn_weights, v_h_list, tape, allocator)
		}

		x_attn := autograd.tape_concat(head_outs[:], tape, allocator)
		x_attn = autograd.tape_matvec(layer.attn_wo, x_attn, tape, allocator)
		x = autograd.tape_add(x_attn, x_res, tape, allocator)

		// mlp
		x_res = x
		x = autograd.tape_rmsnorm(x, T(RMSNORM_EPS), tape, allocator)
		x = autograd.tape_matvec(layer.mlp_fc1, x, tape, allocator)
		x = autograd.tape_relu(x, tape, allocator)
		x = autograd.tape_matvec(layer.mlp_fc2, x, tape, allocator)
		x = autograd.tape_add(x, x_res, tape, allocator)
	}

	return autograd.tape_matvec(sd.lm_head, x, tape, allocator)
}


make_adam_state :: proc(sd: ^State_Dict($T), allocator := context.allocator) -> Adam_State(T) {
	adam: Adam_State(T)
	adam.wte = autograd.adam_init(T, sd.wte.data.shape, allocator)
	adam.wpe = autograd.adam_init(T, sd.wpe.data.shape, allocator)
	adam.lm_head = autograd.adam_init(T, sd.lm_head.data.shape, allocator)
	for li in 0 ..< N_LAYER {
		adam.layers[li] = Adam_Layer(T) {
			attn_wq = autograd.adam_init(T, sd.layers[li].attn_wq.data.shape, allocator),
			attn_wk = autograd.adam_init(T, sd.layers[li].attn_wk.data.shape, allocator),
			attn_wv = autograd.adam_init(T, sd.layers[li].attn_wv.data.shape, allocator),
			attn_wo = autograd.adam_init(T, sd.layers[li].attn_wo.data.shape, allocator),
			mlp_fc1 = autograd.adam_init(T, sd.layers[li].mlp_fc1.data.shape, allocator),
			mlp_fc2 = autograd.adam_init(T, sd.layers[li].mlp_fc2.data.shape, allocator),
		}
	}
	return adam
}

destroy_adam_state :: proc(a: ^Adam_State($T), allocator := context.allocator) {
	autograd.adam_destroy(&a.wte, allocator)
	autograd.adam_destroy(&a.wpe, allocator)
	autograd.adam_destroy(&a.lm_head, allocator)
	for li in 0 ..< N_LAYER {
		autograd.adam_destroy(&a.layers[li].attn_wq, allocator)
		autograd.adam_destroy(&a.layers[li].attn_wk, allocator)
		autograd.adam_destroy(&a.layers[li].attn_wv, allocator)
		autograd.adam_destroy(&a.layers[li].attn_wo, allocator)
		autograd.adam_destroy(&a.layers[li].mlp_fc1, allocator)
		autograd.adam_destroy(&a.layers[li].mlp_fc2, allocator)
	}
	a^ = {}
}

adam_step_all :: proc(
	sd: ^State_Dict($T),
	adam: ^Adam_State(T),
	lr, beta1, beta2, eps, wd: T,
	step: int,
) where intrinsics.type_is_float(T) {
	autograd.adam_step(&sd.wte, &adam.wte, lr, beta1, beta2, eps, wd, step)
	autograd.adam_step(&sd.wpe, &adam.wpe, lr, beta1, beta2, eps, wd, step)
	autograd.adam_step(&sd.lm_head, &adam.lm_head, lr, beta1, beta2, eps, wd, step)
	for li in 0 ..< N_LAYER {
		autograd.adam_step(
			&sd.layers[li].attn_wq,
			&adam.layers[li].attn_wq,
			lr,
			beta1,
			beta2,
			eps,
			wd,
			step,
		)
		autograd.adam_step(
			&sd.layers[li].attn_wk,
			&adam.layers[li].attn_wk,
			lr,
			beta1,
			beta2,
			eps,
			wd,
			step,
		)
		autograd.adam_step(
			&sd.layers[li].attn_wv,
			&adam.layers[li].attn_wv,
			lr,
			beta1,
			beta2,
			eps,
			wd,
			step,
		)
		autograd.adam_step(
			&sd.layers[li].attn_wo,
			&adam.layers[li].attn_wo,
			lr,
			beta1,
			beta2,
			eps,
			wd,
			step,
		)
		autograd.adam_step(
			&sd.layers[li].mlp_fc1,
			&adam.layers[li].mlp_fc1,
			lr,
			beta1,
			beta2,
			eps,
			wd,
			step,
		)
		autograd.adam_step(
			&sd.layers[li].mlp_fc2,
			&adam.layers[li].mlp_fc2,
			lr,
			beta1,
			beta2,
			eps,
			wd,
			step,
		)
	}
}

zero_all_grads :: proc(sd: ^State_Dict($T)) {
	autograd.tensor_zero_grad(&sd.wte)
	autograd.tensor_zero_grad(&sd.wpe)
	autograd.tensor_zero_grad(&sd.lm_head)
	for li in 0 ..< N_LAYER {
		autograd.tensor_zero_grad(&sd.layers[li].attn_wq)
		autograd.tensor_zero_grad(&sd.layers[li].attn_wk)
		autograd.tensor_zero_grad(&sd.layers[li].attn_wv)
		autograd.tensor_zero_grad(&sd.layers[li].attn_wo)
		autograd.tensor_zero_grad(&sd.layers[li].mlp_fc1)
		autograd.tensor_zero_grad(&sd.layers[li].mlp_fc2)
	}
}

sgd_step_all :: proc(sd: ^State_Dict($T), lr: T) {
	autograd.sgd_step(&sd.wte, lr)
	autograd.sgd_step(&sd.wpe, lr)
	autograd.sgd_step(&sd.lm_head, lr)
	for li in 0 ..< N_LAYER {
		autograd.sgd_step(&sd.layers[li].attn_wq, lr)
		autograd.sgd_step(&sd.layers[li].attn_wk, lr)
		autograd.sgd_step(&sd.layers[li].attn_wv, lr)
		autograd.sgd_step(&sd.layers[li].attn_wo, lr)
		autograd.sgd_step(&sd.layers[li].mlp_fc1, lr)
		autograd.sgd_step(&sd.layers[li].mlp_fc2, lr)
	}
}

train :: proc(
	docs: []string,
	uchars: []u8,
	BOS: int,
	sd: ^State_Dict($T),
	n_steps: int,
	allocator := context.allocator,
) where intrinsics.type_is_float(T) {
	tape: autograd.Tape(T)
	autograd.tape_init(&tape, allocator)
	defer autograd.tape_destroy(&tape, allocator)

	adam := make_adam_state(sd, allocator)
	defer destroy_adam_state(&adam, allocator)

	for step in 0 ..< n_steps {
		free_all(context.temp_allocator)
		autograd.tape_clear(&tape)
		zero_all_grads(sd)

		tokens := tokenize(docs[step % len(docs)], uchars, BOS, context.temp_allocator)
		n := min(BLOCK_SIZE, len(tokens) - 1)
		inv_n := T(1) / T(n)

		caches: [N_LAYER]KV_Cache(T)
		for li in 0 ..< N_LAYER {
			kv_cache_init(&caches[li], context.temp_allocator)
		}

		loss_total := autograd.tensor_init(T, {1}, context.temp_allocator)
		loss_total.data.data[0] = 0

		for pos in 0 ..< n {
			token_id := tokens[pos]
			target_id := tokens[pos + 1]

			logits := gpt_forward(token_id, pos, &caches, sd, &tape, context.temp_allocator)
			probs := autograd.tape_softmax(logits, &tape, context.temp_allocator)
			loss_t := autograd.tape_cross_entropy(probs, target_id, &tape, context.temp_allocator)
			loss_total = autograd.tape_add(loss_total, loss_t, &tape, context.temp_allocator)
		}

		autograd.tape_backward(&tape, &loss_total, inv_n)
		loss_avg := loss_total.data.data[0] * inv_n

		lr_t := T(LEARNING_RATE) * (1 - T(step) / T(n_steps))
		adam_step_all(sd, &adam, lr_t, T(BETA1), T(BETA2), T(ADAM_EPS), T(WEIGHT_DECAY), step + 1)

		if step % 100 == 0 {
			log.infof("step: %v / %v | loss %.4f", step, n_steps, loss_avg)
		}
	}
}

generate :: proc(
	uchars: []u8,
	BOS: int,
	sd: ^State_Dict($T),
	max_len: int,
	temperature: T,
	allocator := context.allocator,
) -> string where intrinsics.type_is_float(T) {
	vocab_size := sd.wte.data.shape[0]
	assert(max_len <= MAX_SENTENCE_LENGTH, "generate: max_len exceeds MAX_SENTENCE_LENGTH")

	free_all(context.temp_allocator)

	tape: autograd.Tape(T)
	autograd.tape_init(&tape, context.temp_allocator)

	caches: [N_LAYER]KV_Cache(T)
	for li in 0 ..< N_LAYER {
		kv_cache_init(&caches[li], context.temp_allocator)
	}

	token_id := BOS
	sample: [MAX_SENTENCE_LENGTH]u8

	for pos in 0 ..< max_len {
		logits := gpt_forward(token_id, pos, &caches, sd, &tape, context.temp_allocator)

		if temperature != T(1) {
			for j in 0 ..< vocab_size {
				logits.data.data[j] /= temperature
			}
		}
		nd.softmax_in_place(logits.data)
		token_id = weighted_choice(logits.data.data)

		if token_id == BOS {
			return strings.clone(string(sample[:pos]), allocator)
		}
		sample[pos] = uchars[token_id]
	}
	return strings.clone(string(sample[:max_len]), allocator)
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
	if err != nil do return nil, nil, false

	raw := strings.split(string(data), sep, allocator)
	defer delete(raw, allocator)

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
		for b in doc do seen[b] = true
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
			if strings.contains(location.file_path, "/runtime/") do continue
			if strings.has_suffix(location.file_path, "core_builtin.odin") do continue

			shortened := location
			if colon := strings.index(shortened.procedure, ":proc"); colon >= 0 {
				shortened.procedure = shortened.procedure[:colon]
			}
			append(&filtered, shortened)
		}
		fmt.eprintln("[back trace]")
		trace.print(filtered[:])
	}
	fmt.eprintfln("%s(%d:%d) %s: %s", loc.file_path, loc.line, loc.column, prefix, message)
	runtime.trap()
}
