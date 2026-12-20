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
import "core:thread"
import "core:time"
import nd "ndarray"

PROF :: #config(PROF, false)

WORD_TOKENS :: true
SUPRESS_UNK_TOK :: true
VOCAB_CAP :: 4096 * 2
DATA_FILE :: "abcnews-date-text.csv"
BATCH_SIZE :: 10
TRAINING_STEPS :: 50_000 when WORD_TOKENS else 50_000
N_EMBED :: 64 when WORD_TOKENS else 64
N_HEAD :: 8
N_LAYER :: 3 when WORD_TOKENS else 3
HEAD_DIM :: N_EMBED / N_HEAD
BLOCK_SIZE :: 10 when WORD_TOKENS else 64
MAX_SENTENCE_LENGTH :: BLOCK_SIZE
LEARNING_RATE :: 2e-3 when WORD_TOKENS else 3e-3
TEMPERATURE :: 0.7
RMSNORM_EPS :: 1e-5
BETA1 :: 0.9
BETA2 :: 0.999
ADAM_EPS :: 1e-8
WEIGHT_DECAY :: 0.001
NUM_GENERATED_SAMPLES :: 500

Vocab :: struct {
	tokens:     []string,
	byte_to_id: [256]int, //used in char mode
	word_to_id: map[string]int, //used in word mode
	unk_id:     int,
}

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

Layer_Grads :: struct($T: typeid) {
	attn_wq, attn_wk, attn_wv, attn_wo: []T,
	mlp_fc1, mlp_fc2:                   []T,
}

Grad_Buffers :: struct($T: typeid) {
	wte:     []T,
	wpe:     []T,
	lm_head: []T,
	layers:  [N_LAYER]Layer_Grads(T),
}


Worker :: struct {
	id:       int,
	// borrowed (read-only for the worker)
	vocab:    ^Vocab,
	BOS:      int,
	// per-worker state
	sd_local: State_Dict(f32),
	grads:    Grad_Buffers(f32),
	tape:     autograd.Tape(f32),
	caches:   [N_LAYER]KV_Cache(f32),
	arena:    vmem.Arena, // per-worker temp arena
	// inputs/outputs
	doc:      string,
	loss_out: f32,
	// sync
	start:    i32, // main: 0→1 to dispatch
	done:     i32, // worker: 0→1 when finished
	shutdown: i32, // main: 1 to terminate worker
	thread:   ^thread.Thread,
}

worker_main :: proc(data: rawptr) {
	w := cast(^Worker)data
	context.temp_allocator = vmem.arena_allocator(&w.arena)

	for {
		// wait
		for sync.atomic_load_explicit(&w.start, .Acquire) == 0 {
			if sync.atomic_load_explicit(&w.shutdown, .Acquire) == 1 {
				return
			}
			intrinsics.cpu_relax()
		}

		// process doc
		free_all(context.temp_allocator)
		grad_buffers_zero(&w.grads)
		w.loss_out = process_doc(
			&w.sd_local,
			w.doc,
			w.vocab,
			w.BOS,
			&w.tape,
			&w.caches,
			context.temp_allocator,
		)

		// wait
		sync.atomic_store_explicit(&w.done, i32(1), .Seq_Cst)
		for sync.atomic_load_explicit(&w.start, .Acquire) == 1 {
			if sync.atomic_load_explicit(&w.shutdown, .Acquire) == 1 {return}
			intrinsics.cpu_relax()
		}
		sync.atomic_store_explicit(&w.done, i32(0), .Seq_Cst)
	}
}


main :: proc() {
	defer free_all(context.temp_allocator)
	arena: vmem.Arena
	arena_err := vmem.arena_init_growing(&arena)
	ensure(arena_err == nil)
	arena_alloc := vmem.arena_allocator(&arena)
	defer vmem.arena_free_all(&arena)

	// rand.reset(1)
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

	docs, vocab, ok := parse_data_file(DATA_FILE, "\n", arena_alloc)
	log.assertf(ok, "Error parsing file: %v\n", DATA_FILE)

	BOS := len(vocab.tokens)
	vocab_size := len(vocab.tokens) + 1

	when WORD_TOKENS {
		log.infof(
			"vocab: %d tokens (cap %d), unk_id=%d",
			len(vocab.tokens),
			VOCAB_CAP,
			vocab.unk_id,
		)
		if len(vocab.tokens) > 0 {
			log.infof("first 10: %v", vocab.tokens[:min(10, len(vocab.tokens))])
		}
	}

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


	log.infof("Parameter Count: %d", param_count(&state_dict))

	train_parallel(docs, &vocab, BOS, &state_dict, TRAINING_STEPS, arena_alloc)

	log.infof("\n\n#### Start of Inference ####\n\n")
	for _ in 0 ..< NUM_GENERATED_SAMPLES {
		sample := generate(
			&vocab,
			BOS,
			&state_dict,
			MAX_SENTENCE_LENGTH,
			f32(0.7),
			context.allocator,
		)
		fmt.printf("%v\n", sample)
		delete(sample, context.allocator)
	}
}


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


grad_buffers_init :: proc(sd: ^State_Dict($T), allocator := context.allocator) -> Grad_Buffers(T) {
	gb: Grad_Buffers(T)
	gb.wte = make([]T, len(sd.wte.data.data), allocator)
	gb.wpe = make([]T, len(sd.wpe.data.data), allocator)
	gb.lm_head = make([]T, len(sd.lm_head.data.data), allocator)
	for li in 0 ..< N_LAYER {
		s := &sd.layers[li]
		gb.layers[li] = Layer_Grads(T) {
			attn_wq = make([]T, len(s.attn_wq.data.data), allocator),
			attn_wk = make([]T, len(s.attn_wk.data.data), allocator),
			attn_wv = make([]T, len(s.attn_wv.data.data), allocator),
			attn_wo = make([]T, len(s.attn_wo.data.data), allocator),
			mlp_fc1 = make([]T, len(s.mlp_fc1.data.data), allocator),
			mlp_fc2 = make([]T, len(s.mlp_fc2.data.data), allocator),
		}
	}
	return gb
}

grad_buffers_destroy :: proc(gb: ^Grad_Buffers($T), allocator := context.allocator) {
	delete(gb.wte, allocator)
	delete(gb.wpe, allocator)
	delete(gb.lm_head, allocator)
	for li in 0 ..< N_LAYER {
		delete(gb.layers[li].attn_wq, allocator)
		delete(gb.layers[li].attn_wk, allocator)
		delete(gb.layers[li].attn_wv, allocator)
		delete(gb.layers[li].attn_wo, allocator)
		delete(gb.layers[li].mlp_fc1, allocator)
		delete(gb.layers[li].mlp_fc2, allocator)
	}
	gb^ = {}
}

grad_buffers_zero :: proc(gb: ^Grad_Buffers($T)) {
	slice.zero(gb.wte)
	slice.zero(gb.wpe)
	slice.zero(gb.lm_head)
	for li in 0 ..< N_LAYER {
		slice.zero(gb.layers[li].attn_wq)
		slice.zero(gb.layers[li].attn_wk)
		slice.zero(gb.layers[li].attn_wv)
		slice.zero(gb.layers[li].attn_wo)
		slice.zero(gb.layers[li].mlp_fc1)
		slice.zero(gb.layers[li].mlp_fc2)
	}
}

grad_buffers_add :: proc(dst: ^Grad_Buffers($T), src: ^Grad_Buffers(T)) {
	for i in 0 ..< len(dst.wte) do dst.wte[i] += src.wte[i]
	for i in 0 ..< len(dst.wpe) do dst.wpe[i] += src.wpe[i]
	for i in 0 ..< len(dst.lm_head) do dst.lm_head[i] += src.lm_head[i]
	for li in 0 ..< N_LAYER {
		for i in 0 ..< len(dst.layers[li].attn_wq) do dst.layers[li].attn_wq[i] += src.layers[li].attn_wq[i]
		for i in 0 ..< len(dst.layers[li].attn_wk) do dst.layers[li].attn_wk[i] += src.layers[li].attn_wk[i]
		for i in 0 ..< len(dst.layers[li].attn_wv) do dst.layers[li].attn_wv[i] += src.layers[li].attn_wv[i]
		for i in 0 ..< len(dst.layers[li].attn_wo) do dst.layers[li].attn_wo[i] += src.layers[li].attn_wo[i]
		for i in 0 ..< len(dst.layers[li].mlp_fc1) do dst.layers[li].mlp_fc1[i] += src.layers[li].mlp_fc1[i]
		for i in 0 ..< len(dst.layers[li].mlp_fc2) do dst.layers[li].mlp_fc2[i] += src.layers[li].mlp_fc2[i]
	}
}

grad_buffers_copy_into_sd :: proc(gb: ^Grad_Buffers(f32), sd: ^State_Dict(f32), scale: f32) {
	for i in 0 ..< len(gb.wte) do sd.wte.grad.data[i] = gb.wte[i] * scale
	for i in 0 ..< len(gb.wpe) do sd.wpe.grad.data[i] = gb.wpe[i] * scale
	for i in 0 ..< len(gb.lm_head) do sd.lm_head.grad.data[i] = gb.lm_head[i] * scale
	for li in 0 ..< N_LAYER {
		for i in 0 ..< len(gb.layers[li].attn_wq) do sd.layers[li].attn_wq.grad.data[i] = gb.layers[li].attn_wq[i] * scale
		for i in 0 ..< len(gb.layers[li].attn_wk) do sd.layers[li].attn_wk.grad.data[i] = gb.layers[li].attn_wk[i] * scale
		for i in 0 ..< len(gb.layers[li].attn_wv) do sd.layers[li].attn_wv.grad.data[i] = gb.layers[li].attn_wv[i] * scale
		for i in 0 ..< len(gb.layers[li].attn_wo) do sd.layers[li].attn_wo.grad.data[i] = gb.layers[li].attn_wo[i] * scale
		for i in 0 ..< len(gb.layers[li].mlp_fc1) do sd.layers[li].mlp_fc1.grad.data[i] = gb.layers[li].mlp_fc1[i] * scale
		for i in 0 ..< len(gb.layers[li].mlp_fc2) do sd.layers[li].mlp_fc2.grad.data[i] = gb.layers[li].mlp_fc2[i] * scale
	}
}

make_shadow_sd :: proc(shared: ^State_Dict($T), gb: ^Grad_Buffers(T)) -> State_Dict(T) {
	sd: State_Dict(T)
	sd.wte = autograd.Tensor(T, 2) {
		shared.wte.data,
		{gb.wte, shared.wte.grad.shape, shared.wte.grad.strides},
	}
	sd.wpe = autograd.Tensor(T, 2) {
		shared.wpe.data,
		{gb.wpe, shared.wpe.grad.shape, shared.wpe.grad.strides},
	}
	sd.lm_head = autograd.Tensor(T, 2) {
		shared.lm_head.data,
		{gb.lm_head, shared.lm_head.grad.shape, shared.lm_head.grad.strides},
	}
	for li in 0 ..< N_LAYER {
		s := &shared.layers[li]
		g := &gb.layers[li]
		sd.layers[li] = Layer(T) {
			attn_wq = autograd.Tensor(T, 2) {
				s.attn_wq.data,
				{g.attn_wq, s.attn_wq.grad.shape, s.attn_wq.grad.strides},
			},
			attn_wk = autograd.Tensor(T, 2) {
				s.attn_wk.data,
				{g.attn_wk, s.attn_wk.grad.shape, s.attn_wk.grad.strides},
			},
			attn_wv = autograd.Tensor(T, 2) {
				s.attn_wv.data,
				{g.attn_wv, s.attn_wv.grad.shape, s.attn_wv.grad.strides},
			},
			attn_wo = autograd.Tensor(T, 2) {
				s.attn_wo.data,
				{g.attn_wo, s.attn_wo.grad.shape, s.attn_wo.grad.strides},
			},
			mlp_fc1 = autograd.Tensor(T, 2) {
				s.mlp_fc1.data,
				{g.mlp_fc1, s.mlp_fc1.grad.shape, s.mlp_fc1.grad.strides},
			},
			mlp_fc2 = autograd.Tensor(T, 2) {
				s.mlp_fc2.data,
				{g.mlp_fc2, s.mlp_fc2.grad.shape, s.mlp_fc2.grad.strides},
			},
		}
	}
	return sd
}

train :: proc(
	docs: []string,
	vocab: ^Vocab,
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

		tokens := tokenize(docs[step % len(docs)], vocab, BOS, context.temp_allocator)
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

train_parallel :: proc(
	docs: []string,
	vocab: ^Vocab,
	BOS: int,
	sd: ^State_Dict(f32),
	n_steps: int,
	allocator := context.allocator,
) {
	n_workers := min(BATCH_SIZE, len(docs))
	assert(n_workers >= 1, "train_parallel: no documents")

	workers := make([]Worker, n_workers, allocator)

	defer delete(workers, allocator)

	for wi in 0 ..< n_workers {
		w := &workers[wi]
		w.id = wi
		w.vocab = vocab
		w.BOS = BOS

		arena_err := vmem.arena_init_growing(&w.arena)
		ensure(arena_err == nil)

		w.grads = grad_buffers_init(sd, allocator)
		w.sd_local = make_shadow_sd(sd, &w.grads)
		autograd.tape_init(&w.tape, allocator)

		// for li in 0 ..< N_LAYER do kv_cache_init(&w.caches[li], allocator)

		w.thread = thread.create_and_start_with_data(w, worker_main)
	}

	defer {
		for wi in 0 ..< n_workers {
			sync.atomic_store_explicit(&workers[wi].shutdown, i32(1), .Seq_Cst)
		}
		for wi in 0 ..< n_workers {
			thread.join(workers[wi].thread)
			thread.destroy(workers[wi].thread)
			grad_buffers_destroy(&workers[wi].grads, allocator)
			vmem.arena_free_all(&workers[wi].arena)
		}
	}

	adam := make_adam_state(sd, allocator)
	defer destroy_adam_state(&adam, allocator)

	reduced := grad_buffers_init(sd, allocator)
	defer grad_buffers_destroy(&reduced, allocator)

	inv_batch := f32(1) / f32(n_workers)

	for step in 0 ..< n_steps {
		for wi in 0 ..< n_workers {
			workers[wi].doc = docs[(step * n_workers + wi) % len(docs)]
			sync.atomic_store_explicit(&workers[wi].start, i32(1), .Seq_Cst)
		}

		for wi in 0 ..< n_workers {
			for sync.atomic_load_explicit(&workers[wi].done, .Acquire) == 0 {
				intrinsics.cpu_relax()
			}
		}

		grad_buffers_zero(&reduced)
		loss_total: f32 = 0
		for wi in 0 ..< n_workers {
			grad_buffers_add(&reduced, &workers[wi].grads)
			loss_total += workers[wi].loss_out
		}
		loss_avg := loss_total * inv_batch

		grad_buffers_copy_into_sd(&reduced, sd, inv_batch)

		for wi in 0 ..< n_workers {
			sync.atomic_store_explicit(&workers[wi].start, i32(0), .Seq_Cst)
		}

		lr_t := f32(LEARNING_RATE) * (1 - f32(step) / f32(n_steps))
		adam_step_all(
			sd,
			&adam,
			lr_t,
			f32(BETA1),
			f32(BETA2),
			f32(ADAM_EPS),
			f32(WEIGHT_DECAY),
			step + 1,
		)

		// wait for workers to be ready (they reset done -> 0)
		for wi in 0 ..< n_workers {
			for sync.atomic_load_explicit(&workers[wi].done, .Acquire) == 1 {
				intrinsics.cpu_relax()
			}
		}

		if step % 100 == 0 {
			log.infof("step: %v / %v | loss %.4f", step, n_steps, loss_avg)
		}
	}
}

process_doc :: proc(
	sd: ^State_Dict($T),
	doc: string,
	vocab: ^Vocab,
	BOS: int,
	tape: ^autograd.Tape(T),
	caches: ^[N_LAYER]KV_Cache(T),
	allocator := context.allocator,
) -> T where intrinsics.type_is_float(T) {
	autograd.tape_clear(tape)
	for li in 0 ..< N_LAYER {
		kv_cache_init(&caches[li], allocator)
	}

	tokens := tokenize(doc, vocab, BOS, allocator)
	n := min(BLOCK_SIZE, len(tokens) - 1)
	if n == 0 do return 0
	inv_n := T(1) / T(n)

	loss_total := autograd.tensor_init(T, {1}, allocator)
	loss_total.data.data[0] = 0

	for pos in 0 ..< n {
		logits := gpt_forward(tokens[pos], pos, caches, sd, tape, allocator)
		probs := autograd.tape_softmax(logits, tape, allocator)
		loss_t := autograd.tape_cross_entropy(probs, tokens[pos + 1], tape, allocator)
		loss_total = autograd.tape_add(loss_total, loss_t, tape, allocator)
	}

	autograd.tape_backward(tape, &loss_total, inv_n)
	return loss_total.data.data[0] * inv_n
}

generate :: proc(
	vocab: ^Vocab,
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

	sb: strings.Builder
	when WORD_TOKENS {
		strings.builder_init(&sb, context.temp_allocator)
	}
	sample_buf: [MAX_SENTENCE_LENGTH]u8
	n_written := 0

	for pos in 0 ..< max_len {
		logits := gpt_forward(token_id, pos, &caches, sd, &tape, context.temp_allocator)

		if temperature != T(1) {
			for j in 0 ..< vocab_size {
				logits.data.data[j] /= temperature
			}
		}

		when SUPRESS_UNK_TOK {
			// TODO: make this type-agnostic
			logits.data.data[vocab.unk_id] = -math.INF_F32
		}
		nd.softmax_in_place(logits.data)
		token_id = weighted_choice(logits.data.data)

		if token_id == BOS do break

		when WORD_TOKENS {
			if pos > 0 do strings.write_byte(&sb, ' ')
			strings.write_string(&sb, vocab.tokens[token_id])
		} else {
			sample_buf[n_written] = vocab.tokens[token_id][0]
			n_written += 1
		}
	}

	when WORD_TOKENS {
		return strings.clone(strings.to_string(sb), allocator)
	} else {
		return strings.clone(string(sample_buf[:n_written]), allocator)
	}
}

tokenize :: proc(doc: string, vocab: ^Vocab, BOS: int, allocator := context.allocator) -> []int {
	when WORD_TOKENS {
		//count words
		n_words := 0
		in_word := false
		for i in 0 ..< len(doc) {
			if doc[i] == ' ' {
				in_word = false
			} else if !in_word {
				in_word = true
				n_words += 1
			}
		}

		tokens := make([]int, n_words + 2, allocator)
		tokens[0] = BOS

		pos := 1
		start := 0
		for i in 0 ..< len(doc) {
			if doc[i] == ' ' {
				if i > start {
					id, ok := vocab.word_to_id[doc[start:i]]
					if !ok do id = vocab.unk_id
					tokens[pos] = id
					pos += 1
				}
				start = i + 1
			}
		}
		if start < len(doc) {
			id, ok := vocab.word_to_id[doc[start:]]
			if !ok do id = vocab.unk_id
			tokens[pos] = id
			pos += 1
		}

		tokens[n_words + 1] = BOS
		return tokens
	} else {
		// Char mode: O(1) table lookup replaces the old linear_search.
		tokens := make([]int, len(doc) + 2, allocator)
		tokens[0] = BOS
		for i in 0 ..< len(doc) {
			idx := vocab.byte_to_id[doc[i]]
			assert(idx >= 0, "character not in vocab")
			tokens[i + 1] = idx
		}
		tokens[len(doc) + 1] = BOS
		return tokens
	}
}

build_char_vocab :: proc(docs: []string, allocator := context.allocator) -> Vocab {
	v: Vocab
	v.unk_id = -1
	for b in 0 ..< 256 do v.byte_to_id[b] = -1

	seen: [256]bool
	for doc in docs {
		for b in doc do seen[b] = true
	}
	count := 0
	for s in seen {
		if s do count += 1
	}

	// backing buffer ensures each tok slice has stable pointer
	backing := make([]u8, count, allocator)

	v.tokens = make([]string, count, allocator)
	i := 0
	for s, b in seen {
		if s {
			backing[i] = u8(b)
			v.tokens[i] = string(backing[i:i + 1])
			v.byte_to_id[b] = i
			i += 1
		}
	}
	return v
}

build_word_vocab :: proc(docs: []string, max_vocab: int, allocator := context.allocator) -> Vocab {
	v: Vocab

	//count word freq
	counts := make(map[string]int, 1024, allocator)
	defer delete(counts)

	for doc in docs {
		start := 0
		for i in 0 ..< len(doc) {
			if doc[i] == ' ' {
				if i > start {
					w := doc[start:i]
					counts[w] = counts[w] + 1
				}
				start = i + 1
			}
		}
		if start < len(doc) {
			w := doc[start:]
			counts[w] = counts[w] + 1
		}
	}

	// make word, count pairs static
	Word_Count :: struct {
		word:  string,
		count: int,
	}

	pairs := make([dynamic]Word_Count, 0, len(counts), allocator)
	defer delete(pairs)

	for w, c in counts {
		append(&pairs, Word_Count{w, c})
	}

	slice.sort_by(pairs[:], proc(a, b: Word_Count) -> bool {
		if a.count != b.count do return a.count > b.count
		return a.word < b.word
	})

	// take top n words
	n := len(pairs)
	if max_vocab > 0 && n + 1 > max_vocab {
		n = max_vocab - 1
	}
	if n < 0 do n = 0

	v.tokens = make([]string, n + 1, allocator)
	v.word_to_id = make(map[string]int, n + 1, allocator)

	for i in 0 ..< n {
		v.tokens[i] = pairs[i].word
		v.word_to_id[pairs[i].word] = i
	}

	v.tokens[n] = "<UNK>"
	v.word_to_id["<UNK>"] = n
	v.unk_id = n

	return v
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
	vocab: Vocab,
	ok: bool,
) {
	data, err := os.read_entire_file(filepath, allocator)
	if err != nil do return nil, {}, false

	raw := strings.split(string(data), sep, allocator)
	defer delete(raw, allocator)

	docs_buf := make([]string, len(raw), allocator)
	n := 0
	for line in raw {
		trimmed := strings.to_lower(strings.trim_space(line), allocator)
		if len(trimmed) > 0 {
			docs_buf[n] = trimmed
			n += 1
		}
	}
	if n == 0 do return nil, {}, false
	docs = docs_buf[:n]

	rand.reset(42)
	rand.shuffle(docs)

	when WORD_TOKENS {
		vocab = build_word_vocab(docs, VOCAB_CAP, allocator)
		assert(VOCAB_CAP == 0 || len(vocab.tokens) <= VOCAB_CAP)
		assert(vocab.unk_id == len(vocab.tokens) - 1)
		assert(vocab.tokens[vocab.unk_id] == "<UNK>")
	} else {
		vocab = build_char_vocab(docs, allocator)
	}
	return docs, vocab, true
}

param_count :: proc(sd: ^State_Dict($T)) -> int {
	n := len(sd.wte.data.data) + len(sd.wpe.data.data) + len(sd.lm_head.data.data)
	for li in 0 ..< N_LAYER {
		n += len(sd.layers[li].attn_wq.data.data) + len(sd.layers[li].attn_wk.data.data)
		n += len(sd.layers[li].attn_wv.data.data) + len(sd.layers[li].attn_wo.data.data)
		n += len(sd.layers[li].mlp_fc1.data.data) + len(sd.layers[li].mlp_fc2.data.data)
	}
	return n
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
