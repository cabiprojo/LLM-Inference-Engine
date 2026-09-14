#pragma once

// Helpers shared between the split ops/*.cpp translation units. Not part of
// the public ops.h API used by main.cpp/generate.cpp/etc.

// dispatches to linear(), linear_tiled(), or linear_threaded() depending on
// use_tiled/use_threaded -- lets attention()/transformer_block() share one
// code path for all three variants. use_threaded implies tiled internally
// (linear_threaded calls linear_tiled per thread), so it takes priority.
void call_linear(bool use_tiled, bool use_threaded, const float* x, const float* W, const float* b,
                  float* out, int seq_len, int in_features, int out_features);
