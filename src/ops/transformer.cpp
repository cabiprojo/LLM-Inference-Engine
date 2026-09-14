#include "ops.h"
#include "internal.h"

#include <string>
#include <unordered_map>
#include <vector>

void transformer_block(float* x, const std::unordered_map<std::string, Tensor>& weights,
                        const std::string& prefix, int seq_len, int n_embd, int n_head, float eps,
                        bool use_tiled, LayerKVCache* cache, bool use_threaded) {
    std::vector<float> ln1_out(seq_len * n_embd);
    layer_norm(x, weights.at(prefix + "ln_1.weight").data.data(),
               weights.at(prefix + "ln_1.bias").data.data(),
               ln1_out.data(), seq_len, n_embd, eps);

    std::vector<float> attn_out(seq_len * n_embd);
    attention(ln1_out.data(),
              weights.at(prefix + "attn.c_attn.weight").data.data(),
              weights.at(prefix + "attn.c_attn.bias").data.data(),
              weights.at(prefix + "attn.c_proj.weight").data.data(),
              weights.at(prefix + "attn.c_proj.bias").data.data(),
              attn_out.data(), seq_len, n_embd, n_head, use_tiled, cache, use_threaded);

    for (int i = 0; i < seq_len * n_embd; ++i) {
        x[i] += attn_out[i];
    }

    std::vector<float> ln2_out(seq_len * n_embd);
    layer_norm(x, weights.at(prefix + "ln_2.weight").data.data(),
               weights.at(prefix + "ln_2.bias").data.data(),
               ln2_out.data(), seq_len, n_embd, eps);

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

    for (int i = 0; i < seq_len * n_embd; ++i) {
        x[i] += mlp_out[i];
    }
}

void transformer_block_decode(float* x_new, const std::unordered_map<std::string, Tensor>& weights,
                               const std::string& prefix, int n_embd, int n_head, float eps,
                               LayerKVCache& cache, bool use_tiled) {
    std::vector<float> ln1_out(n_embd);
    layer_norm(x_new, weights.at(prefix + "ln_1.weight").data.data(),
               weights.at(prefix + "ln_1.bias").data.data(),
               ln1_out.data(), 1, n_embd, eps);

    std::vector<float> attn_out(n_embd);
    attention_decode(ln1_out.data(),
                      weights.at(prefix + "attn.c_attn.weight").data.data(),
                      weights.at(prefix + "attn.c_attn.bias").data.data(),
                      weights.at(prefix + "attn.c_proj.weight").data.data(),
                      weights.at(prefix + "attn.c_proj.bias").data.data(),
                      attn_out.data(), n_embd, n_head, cache, use_tiled);

    for (int i = 0; i < n_embd; ++i) {
        x_new[i] += attn_out[i];
    }

    std::vector<float> ln2_out(n_embd);
    layer_norm(x_new, weights.at(prefix + "ln_2.weight").data.data(),
               weights.at(prefix + "ln_2.bias").data.data(),
               ln2_out.data(), 1, n_embd, eps);

    // note: no use_threaded here -- this is always a single row (seq_len=1)
    // during decode, so there's nothing to split across threads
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

    for (int i = 0; i < n_embd; ++i) {
        x_new[i] += mlp_out[i];
    }
}
