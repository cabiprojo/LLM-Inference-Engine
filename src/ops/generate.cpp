#include "ops.h"

#include <algorithm>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

// tokens that have already followed the most recent (ngram_size-1) tokens
// before -- picking any of them again would recreate an n-gram already seen.
// shared by pick_next_token() and sample_next_token()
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

    // find the top_k highest-probability candidates (excluding banned ones)
    // by repeatedly picking the best remaining -- top_k is small (tens), so
    // this simple O(top_k * vocab_size) approach is plenty fast here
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

    // softmax over just those candidates, scaled by temperature
    float max_logit = logits[candidates[0]];
    for (int c : candidates) max_logit = std::max(max_logit, logits[c]);

    std::vector<float> probs(candidates.size());
    float sum = 0.0f;
    for (size_t i = 0; i < candidates.size(); ++i) {
        probs[i] = std::exp((logits[candidates[i]] - max_logit) / temperature);
        sum += probs[i];
    }

    // sample one candidate, weighted by its probability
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
    std::vector<float> zero_bias(vocab_size, 0.0f);
    std::random_device rd;
    std::mt19937 rng(rd());  // seeded fresh each call -- different every run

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

        // only the last position's logits are needed to pick the next token,
        // so linear() is called on just that one row instead of the whole sequence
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
    std::vector<float> zero_bias(vocab_size, 0.0f);
    const int prompt_len = static_cast<int>(prompt_ids.size());
    std::vector<LayerKVCache> cache(n_layer);
    std::random_device rd;
    std::mt19937 rng(rd());  // seeded fresh each call -- different every run

    // prefill: process the whole prompt in one pass, populating every layer's
    // cache, then pick the first new token from the prompt's last position.
    // use_threaded only matters here -- decode below is always a single row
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

    // decode: one new token at a time, reusing the cache instead of recomputing
    // the whole sequence -- this is the loop that's actually fast
    for (int step = 1; step < num_new_tokens; ++step) {
        int position = static_cast<int>(ids.size()) - 1;  // this new token's absolute position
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
