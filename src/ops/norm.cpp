#include "ops.h"

#include <cmath>

void layer_norm(const float* x, const float* gamma, const float* beta,
                 float* out, int seq_len, int n_embd, float eps) {
    for (int i = 0; i < seq_len; ++i) {
        float mean = 0.0f;
        float variance = 0.0f;

        // compute mean
        for (int j = 0; j < n_embd; ++j) {
            mean += x[i * n_embd + j];
        }
        mean /= n_embd;

        // compute variance
        for (int j = 0; j < n_embd; ++j) {
            float diff = x[i * n_embd + j] - mean;
            variance += diff * diff;
        }
        variance /= n_embd;

        // normalize and apply scale and shift
        for (int j = 0; j < n_embd; ++j) {
            out[i * n_embd + j] = gamma[j] * ((x[i * n_embd + j] - mean) / std::sqrt(variance + eps)) + beta[j];
        }
    }
}

void embed(const int* token_ids, const float* wte, const float* wpe,
           float* out, int seq_len, int n_embd) {
    for (int i = 0; i < seq_len; ++i) {
        int token_id = token_ids[i];
        for (int j = 0; j < n_embd; ++j) {
            out[i * n_embd + j] = wte[token_id * n_embd + j] + wpe[i * n_embd + j];
        }
    }
}

void embed_one(int token_id, int position, const float* wte, const float* wpe,
               float* out, int n_embd) {
    for (int j = 0; j < n_embd; ++j) {
        out[j] = wte[token_id * n_embd + j] + wpe[position * n_embd + j];
    }
}

void gelu(const float* x, float* out, int n) {
    constexpr float k = 0.7978845608f;  // sqrt(2/pi)
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        out[i] = 0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v)));
    }
}

void causal_softmax(float* scores, int seq_len) {
    for (int i = 0; i < seq_len; ++i) {
        float* row = scores + i * seq_len;

        // numerically stable softmax, subtract the row's max before exp()
        // so it never overflows
        // restricted to the visible columns 0..i
        float max_val = row[0];
        for (int j = 1; j <= i; ++j) {
            if (row[j] > max_val) max_val = row[j];
        }

        float sum = 0.0f;
        for (int j = 0; j <= i; ++j) {
            row[j] = std::exp(row[j] - max_val);
            sum += row[j];
        }
        for (int j = 0; j <= i; ++j) {
            row[j] /= sum;
        }
        for (int j = i + 1; j < seq_len; ++j) {
            row[j] = 0.0f;  // masked out
        }
    }
}

int argmax(const float* logits, int vocab_size) {
    int best = 0;
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}
