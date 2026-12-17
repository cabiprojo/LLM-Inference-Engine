#include "ops.h"
#include "internal.h"

#include <cmath>
#include <vector>

void attention(const float* x, const float* c_attn_w, const float* c_attn_b,
               const float* c_proj_w, const float* c_proj_b,
               float* out, int seq_len, int n_embd, int n_head, bool use_tiled,
               LayerKVCache* cache, bool use_threaded) {
    // each head works on its own head_dim-sized slice of every vector (768 / 12 = 64)
    int head_dim = n_embd / n_head;
    // shrinks the scores so softmax doesn't collapse onto a single token
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Q, K, V for every token from one linear call, each row is [Q | K | V] (3 * n_embd wide)
    std::vector<float> qkv(seq_len * 3 * n_embd);
    call_linear(use_tiled, use_threaded, x, c_attn_w, c_attn_b, qkv.data(), seq_len, n_embd, 3 * n_embd);

    // prefill: save every token's K and V so decode doesn't recompute them
    if (cache != nullptr) {
        cache->K.reserve(cache->K.size() + seq_len * n_embd);
        cache->V.reserve(cache->V.size() + seq_len * n_embd);
        // the cache keeps all heads together (n_embd per token), split into heads when used
        // in each row, K starts n_embd in and V starts 2 * n_embd in
        for (int i = 0; i < seq_len; ++i) {
            const float* k_row = qkv.data() + i * 3 * n_embd + n_embd;
            const float* v_row = qkv.data() + i * 3 * n_embd + 2 * n_embd;
            cache->K.insert(cache->K.end(), k_row, k_row + n_embd);
            cache->V.insert(cache->V.end(), v_row, v_row + n_embd);
        }
        cache->cached_len += seq_len;
    }

    std::vector<float> concat(seq_len * n_embd);
    std::vector<float> Qh(seq_len * head_dim);
    std::vector<float> Kh(seq_len * head_dim);
    std::vector<float> Vh(seq_len * head_dim);
    std::vector<float> scores(seq_len * seq_len);
    std::vector<float> head_out(seq_len * head_dim);

    // every head runs the same steps, they differ only in the learned weights behind their slice
    for (int h = 0; h < n_head; ++h) {
        // copy this head's slice of Q, K, V out of the qkv buffer
        for (int i = 0; i < seq_len; ++i) {
            for (int d = 0; d < head_dim; ++d) {
                Qh[i * head_dim + d] = qkv[i * 3 * n_embd + h * head_dim + d];
                Kh[i * head_dim + d] = qkv[i * 3 * n_embd + n_embd + h * head_dim + d];
                Vh[i * head_dim + d] = qkv[i * 3 * n_embd + 2 * n_embd + h * head_dim + d];
            }
        }

        // score each token pair: dot product of Q and K, scaled down
        // scores[i][j] is how relevant token j is to token i
        for (int i = 0; i < seq_len; ++i) {
            for (int j = 0; j < seq_len; ++j) {
                float sum = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    sum += Qh[i * head_dim + d] * Kh[j * head_dim + d];
                }
                scores[i * seq_len + j] = sum * scale;
            }
        }

        // turn each row into percentages, and hide later tokens
        causal_softmax(scores.data(), seq_len);

        // blend the V vectors using those percentages, so each token's output is a weighted average of V
        matmul(scores.data(), Vh.data(), head_out.data(), seq_len, seq_len, head_dim);

        // place this head's output in its slot of concat
        for (int i = 0; i < seq_len; ++i) {
            for (int d = 0; d < head_dim; ++d) {
                concat[i * n_embd + h * head_dim + d] = head_out[i * head_dim + d];
            }
        }
    }

    // mix the heads' outputs together into one vector per token
    call_linear(use_tiled, use_threaded, concat.data(), c_proj_w, c_proj_b, out, seq_len, n_embd, n_embd);
}

void attention_decode(const float* x_new, const float* c_attn_w, const float* c_attn_b,
                       const float* c_proj_w, const float* c_proj_b,
                       float* out, int n_embd, int n_head, LayerKVCache& cache, bool use_tiled) {
    int head_dim = n_embd / n_head;
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Q, K, V for the new token only, earlier tokens' K and V are already in the cache
    std::vector<float> qkv_new(3 * n_embd);
    call_linear(use_tiled, false, x_new, c_attn_w, c_attn_b, qkv_new.data(), 1, n_embd, 3 * n_embd);
    const float* q_new = qkv_new.data();

    // add the new token's K and V to the cache (it attends to itself too)
    const float* k_new = qkv_new.data() + n_embd;
    const float* v_new = qkv_new.data() + 2 * n_embd;
    cache.K.insert(cache.K.end(), k_new, k_new + n_embd);
    cache.V.insert(cache.V.end(), v_new, v_new + n_embd);
    cache.cached_len += 1;

    int total_len = cache.cached_len;  // includes the new token, just appended
    std::vector<float> concat(n_embd);
    std::vector<float> scores(total_len);

    for (int h = 0; h < n_head; ++h) {
        // score the new token against every cached K
        // no mask needed, every cached token is earlier than the new one
        for (int j = 0; j < total_len; ++j) {
            float sum = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                sum += q_new[h * head_dim + d] * cache.K[j * n_embd + h * head_dim + d];
            }
            scores[j] = sum * scale;
        }

        // softmax over the scores (subtracting the max avoids overflow in exp)
        float max_val = scores[0];
        for (int j = 1; j < total_len; ++j) {
            if (scores[j] > max_val) max_val = scores[j];
        }
        float sum_exp = 0.0f;
        for (int j = 0; j < total_len; ++j) {
            scores[j] = std::exp(scores[j] - max_val);
            sum_exp += scores[j];
        }
        for (int j = 0; j < total_len; ++j) {
            scores[j] /= sum_exp;
        }

        // blend every cached V using the scores
        for (int d = 0; d < head_dim; ++d) {
            float sum = 0.0f;
            for (int j = 0; j < total_len; ++j) {
                sum += scores[j] * cache.V[j * n_embd + h * head_dim + d];
            }
            concat[h * head_dim + d] = sum;
        }
    }

    call_linear(use_tiled, false, concat.data(), c_proj_w, c_proj_b, out, 1, n_embd, n_embd);
}
