#include "tensor_io.h"

#include <cstdint>
#include <fstream>
#include <stdexcept>

// reads a .bin file into a map of tensor name -> Tensor
// the file is a count, then for each tensor: name, shape, raw floats (see tensor_io.h)
std::unordered_map<std::string, Tensor> load_tensors(const std::string& path) {
    // open in binary mode so bytes are read as-is, with no text conversion
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Could not open tensor file: " + path);

    // first 4 bytes of the file: how many tensors are in it
    // (reinterpret_cast lets read() fill the int's raw bytes directly)
    int32_t num_tensors = 0;
    in.read(reinterpret_cast<char*>(&num_tensors), sizeof(num_tensors));

    std::unordered_map<std::string, Tensor> tensors;
    tensors.reserve(static_cast<size_t>(num_tensors));  // allocate once up front

    // each loop reads one tensor, in the same order the file was written
    for (int32_t t = 0; t < num_tensors; ++t) {
        // name: its length first, then that many characters (e.g. "h.0.attn.c_attn.weight")
        int32_t name_len = 0;
        in.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));
        std::string name(static_cast<size_t>(name_len), '\0');
        in.read(name.data(), name_len);

        // number of dimensions (1 for a bias, 2 for a weight matrix)
        int32_t ndim = 0;
        in.read(reinterpret_cast<char*>(&ndim), sizeof(ndim));

        // the size of each dimension, e.g. [768, 2304]
        Tensor tensor;
        tensor.shape.resize(static_cast<size_t>(ndim));
        in.read(reinterpret_cast<char*>(tensor.shape.data()), ndim * sizeof(int32_t));

        // total number of floats = product of all dimensions
        size_t numel = 1;
        for (int dim : tensor.shape) numel *= static_cast<size_t>(dim);

        // the actual numbers, read straight into the tensor's flat float array
        tensor.data.resize(numel);
        in.read(reinterpret_cast<char*>(tensor.data.data()), numel * sizeof(float));

        // if any read above ran out of file, the stream is in a failed state
        if (!in) throw std::runtime_error("Unexpected EOF while reading tensor: " + name);

        // move (not copy) into the map, since the weights are large
        tensors.emplace(std::move(name), std::move(tensor));
    }

    return tensors;
}

// writes tensors to a .bin file in the same format load_tensors() reads
// (the engine doesn't call this, dump_reference.py writes the real files)
void save_tensors(const std::string& path, const std::unordered_map<std::string, Tensor>& tensors) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Could not open file for writing: " + path);

    // file starts with the tensor count
    int32_t num_tensors = static_cast<int32_t>(tensors.size());
    out.write(reinterpret_cast<const char*>(&num_tensors), sizeof(num_tensors));

    // for each tensor, write fields in the exact order load_tensors() reads them
    for (const auto& [name, tensor] : tensors) {
        // name length, then the name characters
        int32_t name_len = static_cast<int32_t>(name.size());
        out.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
        out.write(name.data(), name_len);

        // number of dimensions, then each dimension's size
        int32_t ndim = static_cast<int32_t>(tensor.shape.size());
        out.write(reinterpret_cast<const char*>(&ndim), sizeof(ndim));
        out.write(reinterpret_cast<const char*>(tensor.shape.data()), ndim * sizeof(int32_t));

        // the raw float data, last
        out.write(reinterpret_cast<const char*>(tensor.data.data()),
                   static_cast<std::streamsize>(tensor.data.size() * sizeof(float)));
    }
}
