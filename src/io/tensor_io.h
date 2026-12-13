#pragma once
// Binary tensor I/O matching the format written by python/dump_reference.py:
//   int32   num_tensors
//   repeat num_tensors times:
//     int32   name_len
//     char    name[name_len]      (not null-terminated)
//     int32   ndim
//     int32   shape[ndim]
//     float32 data[product(shape)]
#include <string>
#include <unordered_map>
#include <vector>

struct Tensor {
    std::vector<int> shape;
    std::vector<float> data;
};

// reads a .bin file into a map of tensor name -> tensor (e.g. "h.0.attn.c_attn.weight")
// used: at startup, to load the GPT-2 weights (gpt2_weights.bin) the model runs on, and the
// PyTorch reference activations (reference_activations.bin) that outputs are checked against
std::unordered_map<std::string, Tensor> load_tensors(const std::string& path);

// writes a map of tensors to a .bin file in the same format load_tensors() reads
// used: not called by the engine. dump_reference.py has its own Python version that
// produces the real files; this is the C++ counterpart that keeps the format round-trippable
void save_tensors(const std::string& path, const std::unordered_map<std::string, Tensor>& tensors);
