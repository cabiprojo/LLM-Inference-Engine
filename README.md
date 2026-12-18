# LLM Inference Engine

An LLM inference engine built from scratch in C++, running a GPT-2 model. At runtime it depends only on the C++ standard library and a binary weight file exported ahead of time.

PyTorch is used only once, offline, in `python/dump_reference.py`. That script loads the trained GPT-2 weights, writes them to a custom binary format, and saves reference activations for every layer so the C++ output can be checked against them. PyTorch is never used during inference.

## Overview

The project was built in five stages. Each stage was checked against the real model before moving on:

1. **Correct forward pass.** Embeddings, layer norm, multi-head causal self-attention, MLP, the 12 transformer blocks, and the final projection to logits. Checked against PyTorch's output at every checkpoint.
2. **Cache-aware tiling.** Reordered the matrix multiplication loops so data is reused while it is still in the CPU cache, instead of being fetched from RAM again and again.
3. **SIMD vectorization.** Wrote AVX2 code where it helped, after checking what the compiler already vectorized on its own: first a `matmul_simd` kernel, then the same idea inside `linear_tiled`, which is the path the model runs.
4. **KV-cache and generation loop.** Added greedy decoding so the model can generate text. Then cached each token's attention keys and values (K/V), so new tokens don't recompute the whole sequence.
5. **Multithreading.** Split the matrix multiplications across CPU threads, on top of the tiling and SIMD work. Output rows are independent, so no locks are needed.

## Results

| What | Naive | Optimized | Speedup |
|---|---|---|---|
| `matmul`, isolated (M=64, K=768, N=3072) | 921-1327 ms | 87 ms tiled, 25 ms tiled+SIMD, 4-5 ms tiled+SIMD+threaded | ~15x, ~37-53x, ~200-300x |
| `linear`, one block (real weight shapes) | 308-448 ms | 161-195 ms tiled, 47-155 ms threaded | ~1.9-2.3x, then more with threading |
| Full 12-block forward pass, real engine | 3880-5300 ms (median ~4455) | ~1284 ms tiled+SIMD, ~358 ms threaded (median of 5 runs; range 318-444) | ~3.5x tiled+SIMD, ~12x threaded (8.8-14.3x per run) |
| Generation, 20 new tokens | 20663-18868 ms | 1899 ms KV-cache only, 1286 ms KV-cache+tiled decode | ~9.9x, then ~14.7x |

The forward pass and generation rows are the most representative. The forward-pass row was re-measured after AVX2 was added to `linear_tiled` (5 runs, same session, so the naive and optimized times are comparable). Before that change it was 1850-2459 ms tiled and 587 ms threaded (~5.5x). Timings on this machine vary by about 15% from run to run under WSL2. They were timed on the real binary, and every path was checked for correct output before its speed was trusted. The `matmul` and `linear` rows come from isolated benchmarks.

**Comparison with PyTorch.** The same 20-token generation in PyTorch on CPU (`python/benchmark_pytorch.py`, single-threaded, same prompt) takes about 751 ms. This engine takes 1286 ms with KV-cache and tiling, so PyTorch is about 1.7x faster. Before the decode-path tiling fix it was about 3x faster.

The remaining gap comes from PyTorch's CPU backend (oneDNN/MKL-DNN), which uses heavily tuned kernels, and from buffer allocations this engine repeats on every call. Each technique here (cache locality, vectorization, multithreading, KV-cache) was implemented from scratch and measured against the version before it.

## Architecture

```
prompt text                                          (python/chat.py)
  → tokenizer → token ids

  C++ engine, one forward pass:
  token ids → embed (token + position embeddings)
            → 12x transformer block
            → layer_norm
            → logits (one score per vocabulary token, weight-tied to the embedding matrix)

  → pick next token (greedy, or top-k sampling with temperature)
  → append it to the sequence and repeat until enough tokens are generated

token ids → decode → generated text                  (python/chat.py)
```

Each transformer block:

```
x → layer_norm → attention → + x (residual)
  → layer_norm → mlp       → + x (residual)

attention: linear (Q, K, V) → per head: Q·K scores → causal softmax → blend V
           → join the 12 heads → linear
mlp:       linear (768→3072) → gelu → linear (3072→768)
```

Key design choices:

- **Custom binary weight format.** The C++ side can read it with the standard library alone, with no parsing library or framework. The layout is documented in `save_tensors` in `dump_reference.py`.
- **Flat `std::vector<float>` tensors, no tensor class.** Indexing is done by hand in row-major order (`data[row * cols + col]`). This keeps the memory layout visible, which the tiling and SIMD work depends on. Weight matrices are stored as `(out_features, in_features)`, the same as PyTorch's `nn.Linear`, so every linear layer computes `y = x @ W^T + b`.

## Implementation details

### Stage 1: correctness

`dump_reference.py` implements the GPT-2 forward pass by hand in PyTorch and saves the activations after every sub-step of every block (76 checkpoints). Each C++ function is checked against its checkpoint, so a failure points to the exact function that caused it.

Blocks 2-11 first failed a fixed tolerance check because activations grow into the thousands. The errors were only about `2e-6` in relative terms, which is normal float32 rounding, so the check now uses a relative tolerance.

### Stage 2: cache-aware tiling

The naive `matmul` reads the weight matrix with a large stride. The MLP's `768x3072` matrix is 9.4 MB, much bigger than the CPU cache, so most reads go to RAM. Splitting the loops into small `TILE x TILE` blocks keeps each block in cache while it is used. Output matched the naive version exactly.

`linear()` got the same change, with a smaller gain (about 1.9-2.3x). `TILE=16` was fastest across repeated runs, although a cache-size estimate had predicted 32. WSL2 doesn't expose hardware performance counters, so the cause wasn't measured.

### Stage 3: SIMD

GCC's vectorization report showed the compiler already vectorizes `linear()`'s inner loop to full 8-wide AVX2, so I first left it alone. That report was for the untiled `linear()`, though. The model runs `linear_tiled` / `linear_threaded`, and when I hand-vectorized the `k` loop there (8-wide `_mm256_fmadd_ps` plus a horizontal sum, with a scalar loop for leftovers) the tiled forward pass got about 2x faster (2267 -> 1145 ms) and the threaded one about 1.4x (652 -> 472 ms in the same-session before/after run). The gain is smaller with threads because the weights streamed from RAM start to limit speed. Decode gained nothing (1286 -> 1333 ms, within noise): it processes one row at a time and is limited by memory bandwidth. I did not investigate why the compiler's version of the tiled loop was slower. `matmul`'s inner loop is still limited by the strided `B` reads even after tiling, and the compiler only gave it 4-wide SSE.

Instead of forcing that strided loop to vectorize, `matmul_simd` vectorizes a different loop: for a fixed `i` and `k`, `B[k*N+j]` is contiguous across `j`, so it computes 8 output columns at once with AVX2 intrinsics. Results stayed within normal float32 rounding of `matmul`. It is about 8x faster than tiling alone, and about 139x faster than the original naive `matmul`.

### Stage 4: generation and KV-cache

`generate()` is a greedy decoding loop: run the model, pick the most likely next token, append it, repeat. Its output matched HuggingFace's `model.generate()` token for token.

Rerunning the whole sequence for every new token is wasteful. The KV-cache stores each layer's K and V vectors for past tokens, so a new token only computes its own. The cached step needs no causal mask, because every stored position is already earlier than the new token. `generate_cached()` produces identical output to the uncached version and is about 9.2x faster on 20 new tokens (20663 ms vs 2246 ms). Tiling the decode path as well brought it to about 14.7x.

`python/chat.py` is a small demo that tokenizes a prompt, runs the C++ `generate` binary, and decodes the result. Two decoding issues showed up while using it:

- **Repetition loops.** Greedy decoding often falls into loops. `pick_next_token()` now blocks any token that would repeat an n-gram already generated. This is still deterministic.
- **Same output every run.** `sample_next_token()` adds top-k (40) temperature sampling, so chat output varies between runs like a real chatbot. 40 and 0.8 are common defaults. `generate()` still defaults to temperature 0, so it stays deterministic and still matches HuggingFace exactly. `chat.py` defaults to 0.8.

### Stage 5: multithreading

Output rows of a matrix multiply don't depend on each other, so `matmul_threaded` and `linear_threaded` split the rows across `std::thread`s, with no locks. `std::thread` keeps the project standard-library-only, with no OpenMP or threading library. With SIMD in `linear_tiled`, a full forward pass takes a median of ~4455 ms naive, ~1284 ms tiled and ~358 ms threaded (5 runs), about 12x faster than naive overall.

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

# demo: prompt in, generated text out
# uses a small venv on the native Linux filesystem (tokenizer only, no torch), which cuts startup from ~90s to ~9s on WSL
cd python && bash setup_chat_venv.sh
~/chat_demo_venv/bin/python chat.py "Once upon a time" --num-new 20
# --temperature 0 for the deterministic version instead (matches PyTorch exactly)

# compare against plain PyTorch on CPU
cd python && python3 benchmark_pytorch.py
```
