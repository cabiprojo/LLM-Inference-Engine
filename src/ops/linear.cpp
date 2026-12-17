#include "ops.h"
#include "internal.h"

#include <algorithm>
#include <thread>
#include <vector>

void linear(const float* x, const float* W, const float* b,
            float* out, int seq_len, int in_features, int out_features) {
    for (int i = 0; i < seq_len; ++i) {
        for (int j = 0; j < out_features; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < in_features; ++k) {
                sum += x[i * in_features + k] * W[j * in_features + k];
            }
            out[i * out_features + j] = sum + b[j];
        }
    }
}

void linear_tiled(const float* x, const float* W, const float* b,
                   float* out, int seq_len, int in_features, int out_features, int TILE) {
    // start each output at its bias, then accumulate x @ W^T contributions across k0 chunks
    for (int i = 0; i < seq_len; ++i) {
        for (int j = 0; j < out_features; ++j) {
            out[i * out_features + j] = b[j];
        }
    }

    for (int i0 = 0; i0 < seq_len; i0 += TILE) {
        for (int j0 = 0; j0 < out_features; j0 += TILE) {
            for (int k0 = 0; k0 < in_features; k0 += TILE) {
                int i_max = std::min(i0 + TILE, seq_len);
                int j_max = std::min(j0 + TILE, out_features);
                int k_max = std::min(k0 + TILE, in_features);

                for (int i = i0; i < i_max; ++i) {
                    for (int j = j0; j < j_max; ++j) {
                        float sum = out[i * out_features + j];
                        for (int k = k0; k < k_max; ++k) {
                            sum += x[i * in_features + k] * W[j * in_features + k];
                        }
                        out[i * out_features + j] = sum;
                    }
                }
            }
        }
    }
}

void linear_threaded(const float* x, const float* W, const float* b,
                      float* out, int seq_len, int in_features, int out_features,
                      int TILE, int num_threads) {
    std::vector<std::thread> threads;
    int rows_per_thread = (seq_len + num_threads - 1) / num_threads;

    for (int t = 0; t < num_threads; ++t) {
        int row_start = t * rows_per_thread;
        int row_end = std::min(row_start + rows_per_thread, seq_len);
        if (row_start >= row_end) break;

        // each thread computes rows [row_start, row_end) of out -- a disjoint
        // slice, W and b are shared read-only across all threads
        threads.emplace_back([=]() {
            linear_tiled(x + row_start * in_features, W, b, out + row_start * out_features,
                         row_end - row_start, in_features, out_features, TILE);
        });
    }

    for (auto& t : threads) t.join();
}

void call_linear(bool use_tiled, bool use_threaded, const float* x, const float* W, const float* b,
                  float* out, int seq_len, int in_features, int out_features) {
    if (use_threaded) {
        linear_threaded(x, W, b, out, seq_len, in_features, out_features, 16, 4);
    } else if (use_tiled) {
        linear_tiled(x, W, b, out, seq_len, in_features, out_features, 16);
    } else {
        linear(x, W, b, out, seq_len, in_features, out_features);
    }
}
