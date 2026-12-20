# OdinGPT 
### An implementation of Karpathy's MicroGPT from scratch in odinlang (with much better performance to boot!)

## Introduction

After taking Math84, I wanted to get a better grasp on how LLM's work by getting my hands dirty and making my own. I (roughly) followed Andrej Karpathy's [MicroGPT](https://karpathy.github.io/2026/02/12/microgpt/) project, rewriting it in Odinlang using much faster primitives than were available in vanilla Python. Then I further expanded / optimized it, leveraging my optimizations to build much larger models with more sophisticated tokenisation than were possible in the original project. Each version of the model described below can be found as a commit in the history.

## Building

All you need to build the project is the [Odin](https://odin-lang.org/) compiler (I used version: dev-2026-12). Project can be run using the `odin run .`, however, for the later version, I would recommend running it with `odin run . -o:aggressive -no-bounds-check -disable-assert -microarch:native` for much faster performance. For versions that include SIMD, optimizations, you will need a CPU that supports AVX/NEON (most CPUs should do this). I have only tested on MacOS ARM, I cannot guarantee it will work on other platforms.

Finally, while the defaults for all hyperparams should work just fine, I would highly recommend setting BATCH_SIZE in microgpt.odin to equal the number of *performance* cores on your CPU for the versions of the script that include multi-threading. Due to how thread synchronization works, not doing this will result in significant performance losses.

# Summary of each script version

## v1: a simple counting base bigram model

This is the base and most simple case of the language model. It's a bigram model; each character just takes their prior neighbor into account. This one is particularly simple, it counts how many times a given character is preceded by every other character in the dataset then takes those counts to be the probability distributions. 

Unsurprisingly, this model is unable to generate anything resembling English. Below is a sample of the model output after 1M training iterations:
```
ja
ahahawaw
ma
yadynerakadryla
ken
kara
grayn
m
kya
tey

al
ga
ylyand
eseiy
ocoonn
rienerah
vi
jaaseisosiem
aickielyor
```

As expected, we see that vowels are heavily overrepresented in the output along with the most common consonants. Suffice to say this model does not have a future as a scrabble player.

On the more technical side, the model is stored in a simple 2D matrix that has the dimensions of the vocabulary size (the 26 letters of the alphabet). Of course, this matrix could also be represented by a Markov chain where each letter is a "state" with edges representing the probabilities of every other letter coming next in the sequence (though in this case those probabilities are not normalized to 0-1 as they are simply represented by integer counting in the code.)

This version also establishes the basic tokenisation -> forward pass -> update -> inference loop that will be used throughout the coming examples along with the character-level tokenizer that remained the same until much later in the project.

## v2: Bigram Model w/ single-layer MLP

In this version we introduce the first real machine learning technique by adding a Multi-Layer-Perceptron to the bigram model. Now, instead of simply counting each occurrence of the letters, we add a "hidden layer", of nodes that are each connected to all input tokens (character) that we then evaluate against the input and differentiate (more on that later). In effect, we add a layer of indirection to the model (or Markov chain) in the hopes of creating a function that better captures the more complex relationships between the parameters. We then use Stochastic Gradient Descent (SGD) to optimize the parameters (node edge values) to fit the data as best as possible. On a technical level, this graph is of course represented by a series of 2D matrices with dimensions of the vocab size and N_EMBED, the number of nodes we wish to have in each hidden layer (this is a "hyperparameter" that we will continue to tune).

Of particular interest is the methods we use to differentiate this hidden layer. In the code, we implement both a numerical and an analytical implementations of single-layer differentiation. Neither will stick around for long, but it is nice that, at least for this simple mlp, it is possible to obtain an analytical solutions to the differentiation (backwards pass).

As you can see in the output sample below, even this simple bigram model with only 16 nodes in a single layer is able to produce far better results than counting alone. We see that the outputs look significantly closer to real names, despite each node (letter) only having the prior character as context.

```
ma
tarisya
ja
jo
rili
ann
aiarian
rilivi
eyari
lan
rara
tama
ja
lann
shareon
kan
n
a
```

This model also serves as very easy demonstration of how we translate operations over graphs into operations over matrices. We see this in the linear() function which represents the linear combination of all the probabilities of a given node as simple matrix-vector multiplication. Later on we'll see while profiling the program that this single function alone takes a large chunk of the runtime. This model also introduces the softmax() and relu() functions, both of which are fundamental to almost all ML. Softmax() in particular will be used not just in the MLPs but also in the attention head(s) of the transformer.

## v3: Introduction of auto-differentiation

In this version, the numerical and analytic differentiation functions were replaced by the far more robust autograd procedure. This change was my first real departure from Karpathy's scripts. In his original implementation of MicroGPT, he created a class, that would represent each parameter in the model, allowing for each value to be automatically differentiated by applying the chain rule to itself. While this does work as a demonstration of autograd, it is unbelievably slow as each parameter in the model is its own object in memory. In my implementation, I wanted to represent the idea of autograd in a far more efficient way. To do so, I created a new Tensor object (simply a struct of two contiguous matrices representing the data, and it's gradient upon which matrix operations could be performed. This matrix operations are recorded as `Ops` on a `Tape` (array of Ops). Later on the `Tape` could be replayed over the matrices in reverse, effectively implementing the chain rule over the entire matrix instead of each value individually. This not only allowed for *much* faster execution when compared to Karpathy's implementing but also allowed me to keep my graphs represented by matrices, operations over which could be heavily optimized later on. Bellow is a basic example of an operation and backwards version:

```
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
```

## v4: Attention! Introduction of single head attention blocks.

This version of the model saw the introduction of the transformer architecture via a single head attention block. The bigram model was replaced with a full positional embedding block. Now, instead of only knowing the previous token in the sequence, each token is aware of the entire context, and trained on the significance of those position via a Key / Value block. Put differently, we've expanded the graph (and therefore the dimensions of the matrix) to contain the odds of not just the token prior to the current one but *all* the previous tokens as well. Since this a generative GPT model (as opposed to the language translation model proposed in the Attention is All You Need paper), the Key / Value block is considered to be a decode-only block (or self-attention). That is to say that the same tokens are used as both the keys and values and future tokens are ignored during training by forcing their values to -inf before taking the softmax() of each row.

The positional embedding in this model leads to much more realistic name generation when compared to the prior bigram models:

```
beustas
haydan
demine
arliah
tiana
marie
lineen
helveigh
gunnie
kyron
nely
alee
eriyan
leelari
avare
```

While the names are not quite realistic, we do observe far more complicated multi-letter grammatical constructs that look much closer to English as the model now contains a much richer context of the words its generates.

## v5 and v6: Multi-head attention and the AdamW optimiser.

In versions 5 and 6 I implemented multi-head attention blocks and the Adam + L2  / AdamW optimizers respectively. With multi-head attention, we create perform the aforementioned key / value self-attention operation several times for each block then sum the results together. In effect, this "broadens" the information encoded in the token vectors as each head captures different semantic meanings (in the loosest sense) of the tokens. In practice, this gives much better results in the outputs of the model. I then also implemented the Adam optimizer (as in the Karpathy example) followed by the Adam W optimizer, which becomes useful for tackling higher-parameters models. These optimizers are able to optimize the function (parameter values) far faster than simple SGD, allowing loss to converge much faster than it otherwise would. Together, these optimisation allowed for the generation of more realistic names than the single head model:

```
praylan
tovani
jiliah
faada
yanni
daquann
ronnah
jatri
marie
jeliana
delynn
kalmie
moham
ahaei
korbyn
yalie
nahan
abariz
dayandri
hori
```

However, it's worth noting that these names don't seem *that* much better than those generated by the prior model, despite 1M training loops causing the loss to plateau (converge). It is at this point that optimising hyperparameters becomes essential to improving model output. In other words, the attention block functions do are not sufficiently sophisticated to capture all the nuance in the data; they have run out of "capacity". Luckily, fixing this is trivial, if computationally costly. By raising `N_EMBED` from 16 to 64 (note `N_EMBED` is the *dimensions* of the embedding matrix, making this a 16-fold increase in model parameters), adding a 2 extra attention heads, adding an extra hidden layer to the MLPs between each transformer block and reducing the training loops to 100k, I was able to get much better results.

```
eshy
lahikaa
ronni
jalin
carlyn
desson
shaarra
laner
maki
jayiuri
lora
amna
masha
tayvin
kanslee
mikley
brette
wayi
kerien
jorleen
```

The presence of real names such as "brette" suggest that the model was even overfitting the dataset a bit, despite having 10x *less* training loops than before.

## Developing the model beyond Karpathy's implementation

After gaining feature parity with MicroGPT, I wanted to see if I could train higher parameter models. The obvious next step would be to rewrite the project to run on the GPU. However, I did not have the time to do that and wanted to keep the existing code, so instead I did the next best thing and parallelized the program on the CPU as much as possible.

After profiling the program, it was clear that the majority of execution time was spent performing forwards and backwards matrix-vector multiplications. To me, this was a great sign as it demonstrated that my program was spending its time doing the meat of the work instead of (for example) chasing pointers around. To get the multiplications going faster, I rewrote the procedure to use single instruction, multiple data (SIMD) on the CPU. This alone cut training time by 30%. Next, I rewrote training to be multicore. Each `doc` was now processed on its own worker thread, essentially multiplying the number of training runs by however many cores I could throw at it. Together, these optimizations improved performance of the program enormously. I could now train a 160k parameter model in ~8mins. 

I also wanted to train on a larger dataset. For this, I chose the [A Million News Headlines](doi.org/10.7910/DVN/SYBGZL) dataset, a 50MB collection of Australian Broadcast Channel headlines. I was hoping this would provide entertaining results and was not disappointed. After doubling `N_EMBED`, quadrupling context length and increasing the number of attention heads to 8, I was able to train an 160k parameter model on the headlines, giving me the following output:

```
war funding in the highway subside in the park
child dies in take bushfire
closer pm
praiser drug be train campers hopes case
palestinian swedibally down bart of broome rave with liverpool
abbott gang to tackle solution
bushfire flag girl officer charges
former closed apple unlikely students for top fall
work call for may 15 service tat make charge
rockhampton damages barke
noths stand face court over missing warman
nt game record players trip victim
a brendance rush news
nsw star plan student hotel expected heroin greens man
scott country in queensland soldier to cancer
the city riving dam september 22
closer crash to reform win capture
media public stream to luck on time factory
toxic health couple airport six threatens
no defends birth bombers recommendation
rudd obama eases with dies trade new china
rural support to pern will plan
fresh warning brazil consultation in cap cause
coal into expert rates win safinital
senate stolen on police date of killed
```

The model demonstrated a clear understanding of English grammar but lacked the ability to weave meaning into the phrases themselves. I believe this had to do with the structure of headlines themselves, which are purposefully terse, lacking connector words and context.

In an effort to see if I make the model better understand the connections between words, I replaced the character-level tokenisation with word-level tokenisation. This brought my vocabulary size from 26 to ~100k, slowing training down to a crawl. To remedy this, I limited the vocabulary to only the 8192 most common words in the dataset and suppressed any "missing" tokens in model output. This created a 1.1M parameter model (trained in ~11mins) with the following output:

```
teen charged over kingston stabbing
paris attacks now in presidential election
turkish rape killed in iraqi suicide
search for missing student
police divers find missing man
qld looks to combat water supply
police review call for marine park closure
gold coast man charged with alleged assault
woman avoids jail over fatal stabbing
the scenes of the dead at the year
interview will genia
the drum wednesday october 24
councils seek more funding to keep water
man allegedly stealing from police officers
the drum wednesday 15 august
greens respond to icac call in anti corruption
murder accused accused faces court
pm to face significant possible on nuclear
dockers leading saints over injury
ryan aims to sell off murray
interview kevin pietersen
new electoral commissioner suggests
experts try to move to save stolen generation
egyptian president resigns as pm
new mining team up for final day
```

By allowing the model to focus on how entire words relate to each other, it was able to maintain context across each phrase much more effectively.

## But how much faster is it really?

As previously stated I focused on the performance of my implementation while writing it, allowing me to train much larger model in a fraction of the time. After completing my implementation I was curious to see how it compared to the python code. To do this I benchmarked the original MicroGPT.py, my implementation prior to SIMD and multicore optimization and my implementation after those optimizations using [Hyperfine](https://github.com/sharkdp/hyperfine) and the same number of parameters and training runs. Here are the results:

### Benchmark 1: 500 training loops 4192 params

microgpt.py
```
                mean     ±       σ          min     …     max
  Wall Time   30.801 s   ±   0.492 s     30.466 s   …  32.164 s
  Memory       143.1 MiB ±     5.1 MiB    132.9 MiB …   150.8 MiB
```

Odin No SIMD and Multithreading
```
                mean     ±       σ          min     …     max
  Wall Time     29.8 ms  ±     0.6 ms      28.8 ms  …    32.2 ms
  Memory        10.4 MiB ±     0.9 MiB      6.6 MiB …    11.1 MiB
```

Odin w/ SIMD and Multithreading
```
                mean     ±       σ          min     …     max
  Wall Time     18.1 ms  ±     1.3 ms      16.4 ms  …    31.3 ms
  Memory        13.1 MiB ±     1.1 MiB      9.2 MiB …    14.0 MiB
```

So my implementation was able to achieve an 1000-2000x speedup over the python native implementation, with only ~15% the memory footprint... not bad! 

## Future improvements

In the future I would make the following improvements / changes:
- Implement byte-pair-encoding based tokenisation to improve model capacity without the vocabulary explosion inherent to word-length approach
- Use more sophisticated matrix libraries, namely BLAS implementation such as OpenBLAS and Apple's native Accelerate framework
- Rewrite the entire implementation to run on the GPU. Doing so, would make an enormous difference in performance, allowing me to train bigger models. One of the main advantages of the transformer architecture is its ability to be parallelized on the GPU.
