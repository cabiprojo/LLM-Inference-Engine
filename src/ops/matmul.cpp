#include "ops.h"

#include <algorithm>
#include <immintrin.h>
#include <thread>
#include <vector>

void matmul(const float* A, const float* B, float* C, int M, int K, int N) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// same computation as matmul(), reordered into TILE x TILE blocks so a chunk
// of A, B, and C stay resident in cache while they're being reused, instead
// of re-fetching from RAM for every single output element
void matmul_tiled(const float* A, const float* B, float* C, int M, int K, int N, int TILE) {
    for (int idx = 0; idx < M * N; ++idx) C[idx] = 0.0f;

    for (int i0 = 0; i0 < M; i0 += TILE) {
        for (int j0 = 0; j0 < N; j0 += TILE) {
            for (int k0 = 0; k0 < K; k0 += TILE) {
                int i_max = std::min(i0 + TILE, M);
                int j_max = std::min(j0 + TILE, N);
                int k_max = std::min(k0 + TILE, K);

                for (int i = i0; i < i_max; ++i) {
                    for (int j = j0; j < j_max; ++j) {
                        float sum = C[i * N + j];
                        for (int k = k0; k < k_max; ++k) {
                            sum += A[i * K + k] * B[k * N + j];
                        }
                        C[i * N + j] = sum;
                    }
                }
            }
        }
    }
}

// same result as matmul_tiled, but the inner loop is vectorized across j
// (8 output columns at once) instead of k, since B[k*N+j] is contiguous in j
// but strided in k -- SIMD wants the contiguous direction
void matmul_simd(const float* A, const float* B, float* C, int M, int K, int N, int TILE) {
    for (int idx = 0; idx < M * N; ++idx) C[idx] = 0.0f;

    for (int i0 = 0; i0 < M; i0 += TILE) {
        for (int j0 = 0; j0 < N; j0 += TILE) {
            for (int k0 = 0; k0 < K; k0 += TILE) {
                int i_max = std::min(i0 + TILE, M);
                int j_max = std::min(j0 + TILE, N);
                int k_max = std::min(k0 + TILE, K);

                for (int i = i0; i < i_max; ++i) {
                    int j = j0;

                    // 8 columns at a time with AVX2
                    for (; j + 8 <= j_max; j += 8) {
                        __m256 acc = _mm256_loadu_ps(&C[i * N + j]);

                        for (int k = k0; k < k_max; ++k) {
                            __m256 a_bcast = _mm256_set1_ps(A[i * K + k]);
                            __m256 b_vec = _mm256_loadu_ps(&B[k * N + j]);
                            acc = _mm256_fmadd_ps(a_bcast, b_vec, acc);
                        }

                        _mm256_storeu_ps(&C[i * N + j], acc);
                    }

                    // scalar fallback for leftover columns, when (j_max - j0) isn't a multiple of 8
                    for (; j < j_max; ++j) {
                        float sum = C[i * N + j];
                        for (int k = k0; k < k_max; ++k) {
                            sum += A[i * K + k] * B[k * N + j];
                        }
                        C[i * N + j] = sum;
                    }
                }
            }
        }
    }
}

void matmul_threaded(const float* A, const float* B, float* C, int M, int K, int N,
                      int TILE, int num_threads) {
    std::vector<std::thread> threads;
    int rows_per_thread = (M + num_threads - 1) / num_threads;  // ceiling division

    for (int t = 0; t < num_threads; ++t) {
        int row_start = t * rows_per_thread;
        int row_end = std::min(row_start + rows_per_thread, M);
        if (row_start >= row_end) break;  // more threads than rows

        // each thread computes rows [row_start, row_end) of C -- a disjoint
        // slice, so no two threads ever touch the same memory
        threads.emplace_back([=]() {
            matmul_simd(A + row_start * K, B, C + row_start * N,
                        row_end - row_start, K, N, TILE);
        });
    }

    for (auto& t : threads) t.join();
}
