#pragma once
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "io/tensor_io.h"

// ---------------------------------------------------------------------------
// ops/norm.cpp: layer norm, embeddings, gelu, softmax, argmax
// ---------------------------------------------------------------------------

// normalizes each token's vector to mean 0, variance 1, then applies a learned scale and shift
// x, out: (seq_len, n_embd); gamma, beta: (n_embd); eps keeps the division stable
void layer_norm(const float* x, const float* gamma, const float* beta,
                 float* out, int seq_len, int n_embd, float eps);

// token ids -> vectors: out[i] = wte[token_ids[i]] + wpe[i]
// wte: (vocab_size, n_embd), wpe: (n_ctx, n_embd), out: (seq_len, n_embd)
void embed(const int* token_ids, const float* wte, const float* wpe,
           float* out, int seq_len, int n_embd);

// same as embed(), for one token at a given position (used in decode)
void embed_one(int token_id, int position, const float* wte, const float* wpe,
                float* out, int n_embd);

// zeroes out large negatives and keeps positives, which makes the mlp non-linear (used in the mlp)
// a linear mlp could only learn simple, proportional relationships
// non linear means conditional. this creates on/off behavior to let layer act different on input
void gelu(const float* x, float* out, int n);

// turns raw attention scores into probabilities
// scores[i][j] = how much token i attends to token j, converted to probabilities in place
// a token can't see later tokens, so scores[i][j] for j > i becomes 0
void causal_softmax(float* scores, int seq_len);

// index of the largest value in logits[0..vocab_size)
int argmax(const float* logits, int vocab_size);

// ---------------------------------------------------------------------------
// ops/matmul.cpp: plain matrix multiply and its optimized variants
// ---------------------------------------------------------------------------

// matrix multiply: C = A x B (A, B are inputs, C is the output)
// A has M rows and K columns, B has K rows and N columns, so C has M rows and N columns
// the model calls this only to multiply attention weights by V
// the optimized versions below (tiled, simd, threaded) are only run in benchmark_matmul.cpp
void matmul(const float* A, const float* B, float* C, int M, int K, int N);

// same result as matmul(), in TILE x TILE blocks so each block stays in cache while it is reused
void matmul_tiled(const float* A, const float* B, float* C, int M, int K, int N, int TILE);

// same result as matmul_tiled(), computing 8 output columns at once with AVX2
// vectorizes over j because B[k*N+j] is contiguous in j but strided in k
void matmul_simd(const float* A, const float* B, float* C, int M, int K, int N, int TILE);

// same result as matmul_simd(), with output rows split across num_threads
// (no locks needed, each thread writes its own rows of C)
void matmul_threaded(const float* A, const float* B, float* C, int M, int K, int N,
                      int TILE, int num_threads);

// ---------------------------------------------------------------------------
// ops/linear.cpp: out = x @ W^T + b, most of the model's runtime
// ---------------------------------------------------------------------------

// fully connected layer: out = x @ W^T + b, applied to each of the seq_len token vectors
// used for every weight multiply in the model (Q/K/V, attention output, both mlp layers, logits)
// x: input from the previous step, one row per token, (seq_len, in_features)
// W, b: learned weights and bias, loaded from the weight file by name (e.g. "h.0.attn.c_attn.weight")
//   W is (out_features, in_features), b is (out_features)
// out: result buffer from the caller, (seq_len, out_features)
// seq_len: number of tokens (1 in decode)
// in_features, out_features: fixed by the model, e.g. 768 -> 3072 for the mlp's first layer
void linear(const float* x, const float* W, const float* b,
            float* out, int seq_len, int in_features, int out_features);

// same result and parameters as linear(), in TILE x TILE blocks so each block of W stays in cache
// while it is reused (W is too big to fit in cache, e.g. 9.4 MB for the mlp's first layer)
// TILE: block size, the model uses 16
void linear_tiled(const float* x, const float* W, const float* b,
                   float* out, int seq_len, int in_features, int out_features, int TILE);

// same result and parameters as linear_tiled(), with the seq_len rows split across num_threads
// (no locks needed, each thread writes its own rows of out)
// num_threads: how many threads to split the rows across
// only helps prefill and the full forward pass, since decode is a single row
void linear_threaded(const float* x, const float* W, const float* b,
                      float* out, int seq_len, int in_features, int out_features,
                      int TILE, int num_threads);

// ---------------------------------------------------------------------------
// ops/attention.cpp: multi-head causal self-attention and the KV-cache
// ---------------------------------------------------------------------------

// per-layer K/V history for KV-cache generation, one row (n_embd floats) per processed token
struct LayerKVCache {
    std::vector<float> K;  // (cached_len, n_embd)
    std::vector<float> V;  // (cached_len, n_embd)
    int cached_len = 0;
};

// attention for one block over seq_len tokens (forward pass and prefill)
// x: (seq_len, n_embd), the layer-normed input
// c_attn_w/b: combined QKV projection, c_proj_w/b: output projection
// use_tiled / use_threaded: pick the linear() variant (threaded takes priority)
// cache: if non-null, this call's K/V are appended to it (prefill)
void attention(const float* x, const float* c_attn_w, const float* c_attn_b,
               const float* c_proj_w, const float* c_proj_b,
               float* out, int seq_len, int n_embd, int n_head, bool use_tiled = false,
               LayerKVCache* cache = nullptr, bool use_threaded = false);

// attention for one new token (decode): appends its K/V to the cache,
// then attends against the whole cache. x_new, out: (1, n_embd)
void attention_decode(const float* x_new, const float* c_attn_w, const float* c_attn_b,
                       const float* c_proj_w, const float* c_proj_b,
                       float* out, int n_embd, int n_head, LayerKVCache& cache, bool use_tiled = false);

// ---------------------------------------------------------------------------
// ops/transformer.cpp: one full transformer block
// ---------------------------------------------------------------------------

// ln_1 -> attention -> residual add -> ln_2 -> mlp -> residual add, updating x in place
// prefix selects this block's weights, e.g. "h.0."
void transformer_block(float* x, const std::unordered_map<std::string, Tensor>& weights,
                        const std::string& prefix, int seq_len, int n_embd, int n_head, float eps,
                        bool use_tiled = false, LayerKVCache* cache = nullptr, bool use_threaded = false);

// same block for one new token (decode), using and extending the cache
void transformer_block_decode(float* x_new, const std::unordered_map<std::string, Tensor>& weights,
                               const std::string& prefix, int n_embd, int n_head, float eps,
                               LayerKVCache& cache, bool use_tiled = false);

// ---------------------------------------------------------------------------
// ops/generate.cpp: next-token selection and the generation loops
// ---------------------------------------------------------------------------

// like argmax(), but never picks a token that would repeat an n-gram already in ids
// (greedy decoding otherwise loops). still deterministic. ngram_size <= 0 is plain argmax()
int pick_next_token(const float* logits, int vocab_size,
                     const std::vector<int>& ids, int ngram_size);

// samples a next token instead of taking the top one, so output varies between runs
// only the top_k most likely tokens are considered, weighted by softmax(logits / temperature)
// uses the same n-gram repeat block as pick_next_token()
// rng is passed in so the caller seeds it once per generation, not per token
int sample_next_token(const float* logits, int vocab_size, const std::vector<int>& ids,
                       int ngram_size, float temperature, int top_k, std::mt19937& rng);

// greedy generation with no KV-cache: reruns the full forward pass every step
// (correct but slow, used as the reference matching HuggingFace and the benchmark baseline)
// n_embd, n_head, n_layer, eps: model config (768, 12, 12, 1e-5 for GPT-2 small)
// returns prompt_ids followed by num_new_tokens generated ids
// no_repeat_ngram_size: 0 = off (pure greedy), > 0 blocks repeated n-grams
// temperature: 0 = pure greedy (deterministic), > 0 samples from the top_k tokens
std::vector<int> generate(const std::vector<int>& prompt_ids,
                           const std::unordered_map<std::string, Tensor>& weights,
                           int n_embd, int n_head, int n_layer, float eps,
                           int num_new_tokens, bool use_tiled = false, bool use_threaded = false,
                           int no_repeat_ngram_size = 0, float temperature = 0.0f, int top_k = 40);

// same output as generate(), but KV-cached: the prompt is processed once (prefill),
// then each new token only computes its own Q/K/V. speed-only change, used by the demo.
// use_threaded only speeds up prefill, since decode is a single row
std::vector<int> generate_cached(const std::vector<int>& prompt_ids,
                                  const std::unordered_map<std::string, Tensor>& weights,
                                  int n_embd, int n_head, int n_layer, float eps,
                                  int num_new_tokens, bool use_tiled = false, bool use_threaded = false,
                                  int no_repeat_ngram_size = 0, float temperature = 0.0f, int top_k = 40);
