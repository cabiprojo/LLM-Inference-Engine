# LLM Inference Engine

An LLM inference engine built from scratch in C++, running a GPT-2 model. At runtime it depends only on the C++ standard library and a binary weight file exported ahead of time.

PyTorch is used only once, offline, in `python/dump_reference.py`. That script loads the trained GPT-2 weights, writes them to a custom binary format, and saves reference activations for every layer so the C++ output can be checked against them. PyTorch is never used during inference.

## Overview

The project was built in five stages. Each stage was checked against the real model before moving on:

1. **Correct forward pass.** Embeddings, layer norm, multi-head causal self-attention, MLP, the 12 transformer blocks, and the final projection to logits. Checked against PyTorch's output at every checkpoint.
2. **Cache-aware tiling.** Reordered the matrix multiplication loops so data is reused while it is still in the CPU cache, instead of being fetched from RAM again and again.
3. **SIMD vectorization.** Wrote AVX2 code for the one function that needed it, after checking what the compiler already vectorized on its own.
4. **KV-cache and generation loop.** Added greedy decoding so the model can generate text. Then cached each token's attention keys and values (K/V), so new tokens don't recompute the whole sequence.
5. **Multithreading.** Split the matrix multiplications across CPU threads, on top of the tiling and SIMD work. Output rows are independent, so no locks are needed.

## Results

| What | Naive | Optimized | Speedup |
|---|---|---|---|
| `matmul`, isolated (M=64, K=768, N=3072) | 921-1327 ms | 87 ms tiled, 25 ms tiled+SIMD, 4-5 ms tiled+SIMD+threaded | ~15x, ~37-53x, ~200-300x |
| `linear`, one block (real weight shapes) | 308-448 ms | 161-195 ms tiled, 47-155 ms threaded | ~1.9-2.3x, then more with threading |
| Full 12-block forward pass, real engine | 3201-5601 ms | 1850-2459 ms tiled, 587 ms threaded | ~2.28x tiled, ~5.5x threaded |
| Generation, 20 new tokens | 20663-18868 ms | 1899 ms KV-cache only, 1286 ms KV-cache+tiled decode | ~9.9x, then ~14.7x |

The forward pass and generation rows are the most representative. They were timed on the real binary, and every path was checked for correct output before its speed was trusted. The `matmul` and `linear` rows come from isolated benchmarks.

**Comparison with PyTorch.** The same 20-token generation in PyTorch on CPU (`python/benchmark_pytorch.py`, single-threaded, same prompt) takes about 751 ms. This engine takes 1286 ms with KV-cache and tiling, so PyTorch is about 1.7x faster. Before the decode-path tiling fix it was about 3x faster.

This gap is expected. PyTorch's CPU backend uses Intel's oneDNN/MKL-DNN, which are well-tuned production math libraries. It also avoids the repeated buffer allocations this engine does on every call. The goal here was to learn and apply the techniques from scratch (cache locality, vectorization, multithreading, KV-cache) and to measure each one against the version before it, not to match production libraries.

## Architecture

```
token ids → embed (token + position embeddings)
          → 12x [ layer_norm → attention → +residual → layer_norm → mlp → +residual ]
          → layer_norm
          → logits (projection, weight-tied to the embedding matrix)
```

Every tensor is a flat `std::vector<float>` indexed by hand in row-major order (`data[row * cols + col]`). There is no tensor class. Weight matrices are stored as `(out_features, in_features)`, the same as PyTorch's `nn.Linear`, so every linear layer computes `y = x @ W^T + b`.

## Implementation details

### Stage 1: getting it correct

`dump_reference.py` implements the GPT-2 forward pass by hand in PyTorch instead of calling `model.forward()`. This makes it both a checkpoint generator and a readable spec for the C++ side. It saves activations after every sub-step of every block (76 checkpoints), so a failure can be traced to the exact function that caused it, not just somewhere in 12 blocks of math.

After the full 12-block loop was wired up, blocks 2 through 11 failed a fixed tolerance check while blocks 0 and 1 passed. Checking each block's error showed it leveling off, not growing out of control. Activation values reach the thousands by block 2, so the "failures" were relative errors around `2e-6`. That is normal float32 rounding drift, because the order of summation differs from PyTorch's. It was not a bug. Switching from a fixed absolute tolerance to a relative one fixed the check.

### Stage 2: cache-aware tiling

The naive `matmul` inner loop reads `B[k*N+j]` with a stride of `N`. The MLP's `768x3072` weight matrix is 9.4 MB, far bigger than any cache level, so almost every read goes out to RAM. Splitting the loops into `TILE x TILE` blocks means each small block is fully used while it sits in cache before moving on. The tiled version was first checked to give identical results to the naive one on random data.

`linear()` got the same treatment. Both of its inputs are already read in order, so tiling only helps because the working set is too big for the cache. The gain is smaller but real: about 1.9-2.3x on the per-block linear layer.

`TILE=16` beat `TILE=32` and `TILE=64` across 7 repeated runs, even though an L1 cache size estimate predicted 32 would win. A likely reason is cache conflict misses, which a size estimate doesn't capture. This could not be confirmed: WSL2 doesn't expose hardware performance counters, and `perf` and `valgrind` couldn't be installed without sudo. So the result (16 is faster) is solid, but the explanation is an unverified guess.

### Stage 3: SIMD

GCC's vectorization report showed that the compiler already vectorizes `linear()`'s inner loop to full 8-wide AVX2. `matmul`'s inner loop, still limited by the strided `B` reads even after tiling, only got 4-wide SSE.

Instead of forcing the strided loop to vectorize, `matmul_simd` vectorizes a different loop. For a fixed `i` and `k`, reading across `j` in `B[k*N+j]` is contiguous, so it computes 8 output columns at once using `_mm256_loadu_ps`, `_mm256_set1_ps`, and `_mm256_fmadd_ps`. It was checked against `matmul` (differences stayed within normal float32 rounding) and benchmarked against the tiled-only version. It is about 8x faster on top of tiling, and roughly 139x faster than the original naive `matmul`.

`linear()` was left to the compiler. It already gets the full 8-wide speedup there, so hand-written intrinsics would add complexity and reduce portability for no gain.

### Stage 4: generation loop and KV-cache

Until this point the engine could only score a fixed sentence. `generate()` adds a plain greedy decoding loop: run the forward pass, take the logits at the last position, pick the most likely next token, append it, and repeat. It was checked against HuggingFace's `model.generate()` with greedy decoding from the same prompt, and matched token for token across 10 generated steps. This is a stronger test than a single step, because every forward pass has to be correct for the 10 steps to match.

The problem with that loop is that every new token reruns the forward pass over the whole sequence. The KV-cache fixes this. Each layer keeps a buffer of every previous token's K and V vectors. The prompt is processed once (prefill) to fill the cache. After that, each new token computes only its own Q, K, and V, adds its K/V to the cache, and attends to everything stored so far. No causal mask is needed in that step, because every cached position is already earlier than the new token.

`generate_cached()` was checked to produce identical output to the non-cached version, since caching should change the speed and never the answer. It did. On 20 new tokens from the same prompt, naive took 20663 ms and cached took 2246 ms, about 9.2x faster. The gap grows with generation length, because the cache removes work that scales with sequence length.

A small demo ties it together. `python/chat.py` tokenizes a text prompt with the GPT-2 tokenizer, calls the C++ `generate` binary, and decodes the result back to text. The prompt "Once upon a time" produced "Once upon a time, the world was a place of great beauty and great danger".

Two problems came up while making the demo fast. First, `generate.cpp` called `generate_cached()` with default arguments, so the tiling from stage 2 was never turned on in the demo. It had only been tested in isolated benchmarks. `attention_decode()` also had no tiling support. Fixing both, and tiling the decode path (which runs once per generated token and dominates generation time), gave another ~1.48x on top of the KV-cache alone. That is about 14.7x versus naive, up from 9.2x.

Second, and unrelated to the C++ code, the demo took up to two minutes to start, even after removing an unneeded network call. `import transformers` alone took 43 seconds. The Python venv was on the Windows-mounted drive that this project sits on, and WSL2 is slow at opening the thousands of small files a large package import needs. The same import from a venv on the native Linux filesystem took about 1 second. Since `chat.py` only uses the tokenizer and never the model, it doesn't need torch. So `python/setup_chat_venv.sh` creates a small torch-free venv on the native filesystem for the demo. Startup dropped from ~90-120 seconds to about 9.5 seconds.

Using the demo also exposed two decoding issues:

- **Repetition.** Greedy decoding has no randomness, so once it starts a phrase like "I'm not sure if it's because I'm a little bit of a nerd," the most likely continuation is often a near-repeat, and it loops. `pick_next_token()` now tracks n-grams already generated and refuses to pick a token that would repeat one, falling back to the next-best option. This is still deterministic. It adds no randomness and only blocks exact repeats.
- **Same answer every run.** Chatbots like ChatGPT give different answers to the same prompt, but the model's computation is deterministic in every LLM. What varies is the decoding strategy on top. Greedy decoding always takes the single best token, which is reproducible and is what allowed the exact match against HuggingFace. Sampling instead draws a random token, weighted by the model's probabilities. `sample_next_token()` restricts candidates to the top 40 most likely tokens and samples from them at a given temperature. `generate()` and `generate_cached()` still default to temperature 0 (pure greedy, unchanged, still matching HuggingFace exactly). `chat.py` defaults to temperature 0.8, so the demo gives a different but still coherent answer each run.

### Stage 5: multithreading

Everything up to this point ran on one CPU core. `matmul`'s output rows are independent: computing row 5 never reads or writes anything that row 12 uses. So different rows can go to different threads with no risk of two threads writing to the same memory, and no locks are needed.

`matmul_threaded` splits the output rows into chunks and starts a `std::thread` for each chunk. Each thread calls the existing `matmul_simd` on its own slice, and all threads are joined before returning. `linear_threaded` does the same for `linear_tiled`, since `linear` does most of the work in the real model.

Both were checked against the naive version first, as in every other stage. `use_threaded` was then passed through `attention()` and `transformer_block()` the same way `use_tiled` already was. On the real engine, a full 12-block forward pass takes 3201 ms naive, 1850 ms tiled, and 587 ms threaded. That is about 3.15x on top of tiling, and 5.5x versus the original naive version.

One early run of the per-shape linear benchmark showed `mlp.c_fc` getting much slower with threading (50 ms tiled versus 125 ms threaded) while every other shape improved. Rerunning it several times did not reproduce the slowdown, so it was a one-off scheduling hiccup on this machine. This matches the `TILE=16` investigation: one odd number isn't a finding until it repeats.

## Build and run

Requires g++ with C++17 and AVX2/FMA support (built with `-march=native`).

```bash
# generate weights + reference activations (one time, requires python/venv with torch+transformers)
cd python && python3 dump_reference.py

# build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

# correctness (checks every function against real PyTorch output, plus generation vs HuggingFace)
./build/gpt2
./build/generate_demo

# performance (isolated matmul/linear benchmarks, naive vs tiled vs SIMD)
./build/bench_matmul

# the demo: type a prompt, get generated text back.
# This uses a separate, small venv (setup_chat_venv.sh) instead of python/venv,
# because chat.py only needs the tokenizer, not torch. Running it from a venv on
# the native Linux filesystem instead of the Windows-mounted drive this project
# lives on cuts startup from ~90s to ~9s (WSL is slow at opening the thousands
# of small files a large package import needs)
cd python && bash setup_chat_venv.sh
~/chat_demo_venv/bin/python chat.py "Once upon a time" --num-new 20
# --temperature 0 for the deterministic version instead (matches PyTorch exactly)

# compare against plain PyTorch on CPU
cd python && python3 benchmark_pytorch.py
```

## Not implemented yet

INT8 quantization is a natural next step. This project focused on cache-aware tiling, SIMD, multithreading, and a working generation loop with KV-cache, rather than on covering every feature.
