#include "ops.h"

#include <algorithm>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

// tokens that would repeat an n-gram already in ids
// (they followed the last ngram_size-1 tokens earlier on)
// used by pick_next_token() and sample_next_token()
std::unordered_set<int> banned_ngram_tokens(const std::vector<int>& ids, int ngram_size) {
    std::unordered_set<int> banned;
    int prefix_len = ngram_size - 1;
    if (ngram_size <= 0 || static_cast<int>(ids.size()) < prefix_len) return banned;

    const int* prefix = ids.data() + ids.size() - prefix_len;
    for (int i = 0; i + ngram_size <= static_cast<int>(ids.size()); ++i) {
        bool matches = true;
        for (int k = 0; k < prefix_len; ++k) {
            if (ids[i + k] != prefix[k]) { matches = false; break; }
        }
        if (matches) banned.insert(ids[i + prefix_len]);
    }
    return banned;
}

}  // namespace

int pick_next_token(const float* logits, int vocab_size,
                     const std::vector<int>& ids, int ngram_size) {
    std::unordered_set<int> banned = banned_ngram_tokens(ids, ngram_size);
    if (banned.empty()) return argmax(logits, vocab_size);

    int best = -1;
    for (int i = 0; i < vocab_size; ++i) {
        if (banned.count(i)) continue;
        if (best == -1 || logits[i] > logits[best]) best = i;
    }
    return best;
}

int sample_next_token(const float* logits, int vocab_size, const std::vector<int>& ids,
                       int ngram_size, float temperature, int top_k, std::mt19937& rng) {
    std::unordered_set<int> banned = banned_ngram_tokens(ids, ngram_size);

    // collect the top_k highest-scoring tokens, skipping banned ones
    // top_k is small, so repeatedly picking the best remaining is fast enough
    std::vector<int> candidates;
    std::vector<bool> taken(vocab_size, false);
    for (int k = 0; k < top_k; ++k) {
        int best = -1;
        for (int i = 0; i < vocab_size; ++i) {
            if (taken[i] || banned.count(i)) continue;
            if (best == -1 || logits[i] > logits[best]) best = i;
        }
        if (best == -1) break;  // fewer than top_k valid candidates left
        candidates.push_back(best);
        taken[best] = true;
    }

    // softmax over just those candidates (higher temperature = flatter, more random)
    float max_logit = logits[candidates[0]];
    for (int c : candidates) max_logit = std::max(max_logit, logits[c]);

    std::vector<float> probs(candidates.size());
    float sum = 0.0f;
    for (size_t i = 0; i < candidates.size(); ++i) {
        probs[i] = std::exp((logits[candidates[i]] - max_logit) / temperature);
        sum += probs[i];
    }

    // pick one candidate at random, weighted by its probability
    std::uniform_real_distribution<float> dist(0.0f, sum);
    float r = dist(rng);
    float cumulative = 0.0f;
    for (size_t i = 0; i < candidates.size(); ++i) {
        cumulative += probs[i];
        if (r <= cumulative) return candidates[i];
    }
    return candidates.back();  // fallback for floating-point edge cases
}

std::vector<int> generate(const std::vector<int>& prompt_ids,
                           const std::unordered_map<std::string, Tensor>& weights,
                           int n_embd, int n_head, int n_layer, float eps,
                           int num_new_tokens, bool use_tiled, bool use_threaded,
                           int no_repeat_ngram_size, float temperature, int top_k) {
    std::vector<int> ids = prompt_ids;
    const int vocab_size = weights.at("wte").shape[0];
    std::vector<float> zero_bias(vocab_size, 0.0f);  // the logits projection has no bias
    std::random_device rd;
    std::mt19937 rng(rd());  // new seed each call, so sampling differs every run

    // each step reruns the full forward pass over every token so far (no cache)
    for (int step = 0; step < num_new_tokens; ++step) {
        int seq_len = static_cast<int>(ids.size());

        std::vector<float> x(seq_len * n_embd);
        embed(ids.data(), weights.at("wte").data.data(), weights.at("wpe").data.data(),
              x.data(), seq_len, n_embd);

        for (int layer = 0; layer < n_layer; ++layer) {
            std::string prefix = "h." + std::to_string(layer) + ".";
            transformer_block(x.data(), weights, prefix, seq_len, n_embd, n_head, eps,
                               use_tiled, nullptr, use_threaded);
        }

        std::vector<float> final_ln_out(seq_len * n_embd);
        layer_norm(x.data(), weights.at("ln_f.weight").data.data(),
                   weights.at("ln_f.bias").data.data(),
                   final_ln_out.data(), seq_len, n_embd, eps);

        // only the last token's logits are needed, so project just that row
        // the token embedding matrix (wte) is reused as the output weights
        const float* last_row = final_ln_out.data() + (seq_len - 1) * n_embd;
        std::vector<float> logits(vocab_size);
        linear(last_row, weights.at("wte").data.data(), zero_bias.data(),
               logits.data(), 1, n_embd, vocab_size);

        int next_id = temperature > 0.0f
            ? sample_next_token(logits.data(), vocab_size, ids, no_repeat_ngram_size, temperature, top_k, rng)
            : pick_next_token(logits.data(), vocab_size, ids, no_repeat_ngram_size);
        ids.push_back(next_id);
    }

    return ids;
}

std::vector<int> generate_cached(const std::vector<int>& prompt_ids,
                                  const std::unordered_map<std::string, Tensor>& weights,
                                  int n_embd, int n_head, int n_layer, float eps,
                                  int num_new_tokens, bool use_tiled, bool use_threaded,
                                  int no_repeat_ngram_size, float temperature, int top_k) {
    std::vector<int> ids = prompt_ids;
    if (num_new_tokens <= 0) return ids;

    const int vocab_size = weights.at("wte").shape[0];
    std::vector<float> zero_bias(vocab_size, 0.0f);  // the logits projection has no bias
    const int prompt_len = static_cast<int>(prompt_ids.size());
    std::vector<LayerKVCache> cache(n_layer);  // one KV-cache per layer
    std::random_device rd;
    std::mt19937 rng(rd());  // new seed each call, so sampling differs every run

    // prefill: run the whole prompt once, filling every layer's cache,
    // then pick the first new token from the last position
    // use_threaded only matters here, since decode is a single row
    std::vector<float> x(prompt_len * n_embd);
    embed(ids.data(), weights.at("wte").data.data(), weights.at("wpe").data.data(),
          x.data(), prompt_len, n_embd);

    for (int layer = 0; layer < n_layer; ++layer) {
        std::string prefix = "h." + std::to_string(layer) + ".";
        transformer_block(x.data(), weights, prefix, prompt_len, n_embd, n_head, eps,
                           use_tiled, &cache[layer], use_threaded);
    }

    std::vector<float> final_ln_out(prompt_len * n_embd);
    layer_norm(x.data(), weights.at("ln_f.weight").data.data(),
               weights.at("ln_f.bias").data.data(),
               final_ln_out.data(), prompt_len, n_embd, eps);

    const float* last_row = final_ln_out.data() + (prompt_len - 1) * n_embd;
    std::vector<float> logits(vocab_size);
    linear(last_row, weights.at("wte").data.data(), zero_bias.data(),
           logits.data(), 1, n_embd, vocab_size);
    ids.push_back(temperature > 0.0f
        ? sample_next_token(logits.data(), vocab_size, ids, no_repeat_ngram_size, temperature, top_k, rng)
        : pick_next_token(logits.data(), vocab_size, ids, no_repeat_ngram_size));

    // decode: one token at a time, reusing the cache instead of recomputing the sequence
    for (int step = 1; step < num_new_tokens; ++step) {
        int position = static_cast<int>(ids.size()) - 1;  // position of the token just generated
        int token_id = ids.back();

        std::vector<float> x_new(n_embd);
        embed_one(token_id, position, weights.at("wte").data.data(), weights.at("wpe").data.data(),
                  x_new.data(), n_embd);

        for (int layer = 0; layer < n_layer; ++layer) {
            std::string prefix = "h." + std::to_string(layer) + ".";
            transformer_block_decode(x_new.data(), weights, prefix, n_embd, n_head, eps,
                                      cache[layer], use_tiled);
        }

        std::vector<float> final_ln_new(n_embd);
        layer_norm(x_new.data(), weights.at("ln_f.weight").data.data(),
                   weights.at("ln_f.bias").data.data(),
                   final_ln_new.data(), 1, n_embd, eps);

        std::vector<float> logits_new(vocab_size);
        linear(final_ln_new.data(), weights.at("wte").data.data(), zero_bias.data(),
               logits_new.data(), 1, n_embd, vocab_size);
        ids.push_back(temperature > 0.0f
            ? sample_next_token(logits_new.data(), vocab_size, ids, no_repeat_ngram_size, temperature, top_k, rng)
            : pick_next_token(logits_new.data(), vocab_size, ids, no_repeat_ngram_size));
    }

    return ids;
}
