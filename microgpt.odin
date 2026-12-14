#+vet explicit-allocators

package main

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
	state_dict := nd.init(i32, {vocab_size, vocab_size})
	defer nd.destroy(&state_dict)


	log.infof("num docs: %v, num tokens: %v, tokens: %T", len(docs), len(uchars), uchars)


	train(docs, uchars, BOS, &state_dict, TRAINING_STEPS)

	log.infof("SANITY CHECKS:\ndocs[:10]: %v\nuchars: %c\n", docs[:10], uchars)

	log.infof("\n\n#### Start of Inference ####\n\n")
	for sample_idx in 0 ..< 20 {
		sample := generate(uchars, BOS, state_dict, MAX_SENTENCE_LENGTH, context.allocator)
		defer delete(sample, context.allocator)
		fmt.printf("%v\n", sample)
	}


}

generate :: proc(
	uchars: []u8,
	BOS: int,
	state_dict: nd.ArrayND($T, $N),
	max_len: int,
	allocator := context.allocator,
) -> string {


	token_id := BOS
	sample: [MAX_SENTENCE_LENGTH]u8

	probs := make([]f32, bigram_len(state_dict), context.temp_allocator)
	for i in 0 ..< MAX_SENTENCE_LENGTH {
		bigram_into(state_dict, token_id, probs)
		token_id = weighted_choice(probs)

		if token_id == BOS {
			return strings.clone(string(sample[:i]), allocator)
		}

		sample[i] = uchars[token_id]

	}
	return strings.clone(transmute(string)sample, allocator)
}

train :: proc(
	docs: []string,
	uchars: []u8,
	BOS: int,
	state_dict: ^nd.ArrayND($T, $N),
	n_steps: int,
) {

	for step in 0 ..< n_steps {
		free_all(context.temp_allocator)

		tokens := tokenize(docs[step % len(docs)], uchars, BOS, context.temp_allocator)

		n := len(tokens) - 1

		//Forward pass: compute losses
		losses := make([]f32, n, context.temp_allocator)
		probs := make([]f32, bigram_len(state_dict^), context.temp_allocator)
		for pos in 0 ..< n {
			token_id, target_id := tokens[pos], tokens[pos + 1]
			bigram_into(state_dict^, token_id, probs)
			loss_t := -math.ln(probs[target_id])
			losses[pos] = loss_t
		}
		loss: f32 = (1 / f32(n)) * math.sum(losses)


		//Update model
		for pos in 0 ..< n {
			token_id, target_id := tokens[pos], tokens[pos + 1]
			nd.set(
				state_dict,
				{token_id, target_id},
				nd.at(state_dict^, {token_id, target_id}) + 1,
			)
		}

		log.infof("step: %v / %v | loss %.4f", step, TRAINING_STEPS, loss)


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


weighted_choice :: proc(weights: []f32) -> int {
	assert(len(weights) > 0, "weighted_choice: empty weights")

	total: f32 = 0
	for w in weights do total += w
	assert(total > 0, "weighted_choice: all weights are zero")

	target := rand.float32() * total // uniform in [0, total)
	acc: f32 = 0
	for w, i in weights {
		acc += w
		if target < acc {
			return i
		}
	}
	return len(weights) - 1 // only reachable through floating-point rounding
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
