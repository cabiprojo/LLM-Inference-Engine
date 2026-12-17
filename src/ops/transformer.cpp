#include "ops.h"
#include "internal.h"

#include <string>
#include <unordered_map>
#include <vector>

void transformer_block(float* x, const std::unordered_map<std::string, Tensor>& weights,
                        const std::string& prefix, int seq_len, int n_embd, int n_head, float eps,
                        bool use_tiled, LayerKVCache* cache, bool use_threaded) {
    // normalize before attention
    std::vector<float> ln1_out(seq_len * n_embd);
    layer_norm(x, weights.at(prefix + "ln_1.weight").data.data(),
               weights.at(prefix + "ln_1.bias").data.data(),
               ln1_out.data(), seq_len, n_embd, eps);

    // attention: each token gathers context from the earlier tokens
    std::vector<float> attn_out(seq_len * n_embd);
    attention(ln1_out.data(),
              weights.at(prefix + "attn.c_attn.weight").data.data(),
              weights.at(prefix + "attn.c_attn.bias").data.data(),
              weights.at(prefix + "attn.c_proj.weight").data.data(),
              weights.at(prefix + "attn.c_proj.bias").data.data(),
              attn_out.data(), seq_len, n_embd, n_head, use_tiled, cache, use_threaded);

    // residual: add the attention result onto x, so the original information is kept
    for (int i = 0; i < seq_len * n_embd; ++i) {
        x[i] += attn_out[i];
    }

    // normalize before the mlp
    std::vector<float> ln2_out(seq_len * n_embd);
    layer_norm(x, weights.at(prefix + "ln_2.weight").data.data(),
               weights.at(prefix + "ln_2.bias").data.data(),
               ln2_out.data(), seq_len, n_embd, eps);

    // mlp: expand to a wider hidden size (3072, read from the weight's shape), apply gelu, then shrink back
    int mlp_hidden = weights.at(prefix + "mlp.c_fc.weight").shape[0];
    std::vector<float> fc_out(seq_len * mlp_hidden);
    call_linear(use_tiled, use_threaded, ln2_out.data(), weights.at(prefix + "mlp.c_fc.weight").data.data(),
                weights.at(prefix + "mlp.c_fc.bias").data.data(),
                fc_out.data(), seq_len, n_embd, mlp_hidden);
    gelu(fc_out.data(), fc_out.data(), seq_len * mlp_hidden);

    std::vector<float> mlp_out(seq_len * n_embd);
    call_linear(use_tiled, use_threaded, fc_out.data(), weights.at(prefix + "mlp.c_proj.weight").data.data(),
                weights.at(prefix + "mlp.c_proj.bias").data.data(),
                mlp_out.data(), seq_len, mlp_hidden, n_embd);

    // residual: add the mlp result onto x, which becomes this block's output
    for (int i = 0; i < seq_len * n_embd; ++i) {
        x[i] += mlp_out[i];
    }
}

// same steps as transformer_block, for one new token using the KV-cache
void transformer_block_decode(float* x_new, const std::unordered_map<std::string, Tensor>& weights,
                               const std::string& prefix, int n_embd, int n_head, float eps,
                               LayerKVCache& cache, bool use_tiled) {
    std::vector<float> ln1_out(n_embd);
    layer_norm(x_new, weights.at(prefix + "ln_1.weight").data.data(),
               weights.at(prefix + "ln_1.bias").data.data(),
               ln1_out.data(), 1, n_embd, eps);

    // attends to the cached K and V of earlier tokens, and adds its own to the cache
    std::vector<float> attn_out(n_embd);
    attention_decode(ln1_out.data(),
                      weights.at(prefix + "attn.c_attn.weight").data.data(),
                      weights.at(prefix + "attn.c_attn.bias").data.data(),
                      weights.at(prefix + "attn.c_proj.weight").data.data(),
                      weights.at(prefix + "attn.c_proj.bias").data.data(),
                      attn_out.data(), n_embd, n_head, cache, use_tiled);

    // residual
    for (int i = 0; i < n_embd; ++i) {
        x_new[i] += attn_out[i];
    }

    std::vector<float> ln2_out(n_embd);
    layer_norm(x_new, weights.at(prefix + "ln_2.weight").data.data(),
               weights.at(prefix + "ln_2.bias").data.data(),
               ln2_out.data(), 1, n_embd, eps);

    // no use_threaded here: decode is always one row, so there is nothing to split across threads
    int mlp_hidden = weights.at(prefix + "mlp.c_fc.weight").shape[0];
    std::vector<float> fc_out(mlp_hidden);
    call_linear(use_tiled, false, ln2_out.data(), weights.at(prefix + "mlp.c_fc.weight").data.data(),
                weights.at(prefix + "mlp.c_fc.bias").data.data(),
                fc_out.data(), 1, n_embd, mlp_hidden);
    gelu(fc_out.data(), fc_out.data(), mlp_hidden);

    std::vector<float> mlp_out(n_embd);
    call_linear(use_tiled, false, fc_out.data(), weights.at(prefix + "mlp.c_proj.weight").data.data(),
                weights.at(prefix + "mlp.c_proj.bias").data.data(),
                mlp_out.data(), 1, mlp_hidden, n_embd);

    // residual
    for (int i = 0; i < n_embd; ++i) {
        x_new[i] += mlp_out[i];
    }
}
