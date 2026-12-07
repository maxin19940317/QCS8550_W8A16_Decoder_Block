// Independent host reference for the W8A16 decoder block.
// Build with -O3 -ffp-contract=off. Inputs and outputs use little-endian encoding.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace fs = std::filesystem;
constexpr size_t HeadDim = 64, Heads = 14, KvHeads = 2;
constexpr size_t Hidden = Heads * HeadDim, KvWidth = KvHeads * HeadDim, Ffn = 4864;
constexpr size_t MaxRows = 4096, MaxBatch = 512, RopeRows = 4608;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

template<class T>
std::vector<T> read(std::ifstream &file, size_t elements) {
    std::vector<T> values(elements);
    if (!file.read(reinterpret_cast<char *>(values.data()), elements * sizeof(T)))
        throw std::runtime_error("short input");
    return values;
}

std::vector<float> read_floats(const fs::path &path, size_t stride,
                               size_t rows = 0, size_t max_rows = MaxRows) {
    const auto bytes = fs::file_size(path);
    const auto row_bytes = stride * sizeof(float);
    if (bytes == 0 || bytes % row_bytes || bytes / row_bytes > max_rows ||
        (rows && bytes / row_bytes != rows))
        throw std::runtime_error("bad shape: " + path.string());
    std::ifstream file(path, std::ios::binary);
    auto values = read<float>(file, bytes / sizeof(float));
    if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("non-finite input: " + path.string());
    return values;
}

struct Linear {
    size_t width;
    std::vector<int8_t> weight;
    std::vector<float> scale;

    Linear(const fs::path &path, size_t width, size_t outputs) : width(width) {
        if (fs::file_size(path) != outputs * (width + sizeof(float)))
            throw std::runtime_error("bad weight shape: " + path.string());
        std::ifstream file(path, std::ios::binary);
        weight = read<int8_t>(file, outputs * width);
        scale = read<float>(file, outputs);
        for (size_t n = 0; n < outputs; ++n) {
            const auto first = weight.begin() + n * width;
            const auto last = first + width;
            if (!std::isfinite(scale[n]) || scale[n] < 0 ||
                std::find(first, last, int8_t{-128}) != last ||
                (scale[n] == 0 && std::any_of(first, last, [](int8_t w) { return w != 0; })))
                throw std::runtime_error("invalid W8_PC_V2 weight: " + path.string());
        }
    }

    void project(const int16_t *activation, float row_scale, float *out) const {
        for (size_t n = 0; n < scale.size(); ++n) {
            const int8_t *row = weight.data() + n * width;
            int64_t sum = 0;
            for (size_t k = 0; k < width; ++k)
                sum += static_cast<int32_t>(row[k]) * activation[k];
            const float factor = scale[n] * row_scale;
            out[n] = static_cast<float>(sum) * factor;
            if (!std::isfinite(out[n]))
                throw std::runtime_error("non-finite projection");
        }
    }
};

float quantize(const float *x, size_t count, int16_t *codes) {
    float maximum = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(x[i]))
            throw std::runtime_error("non-finite activation");
        maximum = std::max(maximum, std::abs(x[i]));
    }
    const float scale = maximum / 32767.0f;
    const float inverse = scale == 0 ? 0 : 1.0f / scale;
    if (scale == 0 || !std::isfinite(inverse)) {
        std::fill_n(codes, count, int16_t{0});
        return 0;
    }
    for (size_t i = 0; i < count; ++i)
        codes[i] = static_cast<int16_t>(std::round(std::clamp(x[i] * inverse, -32767.0f, 32767.0f)));
    return scale;
}

void rms(const float *input, const float *weight, float *output) {
    double sum = 0;
    for (size_t i = 0; i < Hidden; ++i)
        sum += static_cast<double>(input[i]) * input[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum / Hidden) + 1e-6f);
    for (size_t i = 0; i < Hidden; ++i)
        output[i] = input[i] * inv * weight[i];
}

void rotate(float *data, size_t heads, const float *table) {
    constexpr size_t Half = HeadDim / 2;
    for (size_t h = 0; h < heads; ++h) {
        float *head = data + h * HeadDim;
        for (size_t i = 0; i < Half; ++i) {
            const float x = head[i], y = head[i + Half];
            const float cosine = table[i], sine = table[i + Half];
            head[i] = x * cosine - y * sine;
            head[i + Half] = y * cosine + x * sine;
        }
    }
}

struct Reference {
    Linear q, k, v, o, gate, up, down;
    std::vector<float> nq, nk, nv, norm1, norm2;

    Reference(const fs::path &weights, const fs::path &constants)
        : q(weights / "q.w8pc", Hidden, Hidden),
          k(weights / "k.w8pc", Hidden, KvWidth),
          v(weights / "v.w8pc", Hidden, KvWidth),
          o(weights / "o.w8pc", Hidden, Hidden),
          gate(weights / "gate.w8pc", Hidden, Ffn),
          up(weights / "up.w8pc", Hidden, Ffn),
          down(weights / "down.w8pc", Ffn, Hidden),
          nq(read_floats(constants / "model_layers_12_self_attn_q_proj_bias.f32", Hidden, 1)),
          nk(read_floats(constants / "model_layers_12_self_attn_k_proj_bias.f32", KvWidth, 1)),
          nv(read_floats(constants / "model_layers_12_self_attn_v_proj_bias.f32", KvWidth, 1)),
          norm1(read_floats(constants / "model_layers_12_input_layernorm_weight.f32", Hidden, 1)),
          norm2(read_floats(constants / "model_layers_12_post_attention_layernorm_weight.f32", Hidden, 1)) {}

    void run_row(const float *input, const float *rope, size_t position,
                 float *keys, float *values, float *output) const {
        std::array<float, Hidden> norm, query, attention, first_residual;
        std::array<float, Ffn> g, u;
        std::array<int16_t, Ffn> aq;
        float *key = keys + position * KvWidth;
        float *value = values + position * KvWidth;
        rms(input, norm1.data(), norm.data());
        const float qkv_scale = quantize(norm.data(), Hidden, aq.data());
        q.project(aq.data(), qkv_scale, query.data());
        k.project(aq.data(), qkv_scale, key);
        v.project(aq.data(), qkv_scale, value);
        for (size_t i = 0; i < Hidden; ++i) query[i] += nq[i];
        for (size_t i = 0; i < KvWidth; ++i) {
            key[i] += nk[i];
            value[i] += nv[i];
        }
        rotate(query.data(), Heads, rope);
        rotate(key, KvHeads, rope);
        if (!std::all_of(key, key + KvWidth, [](float x) { return std::isfinite(x); }) ||
            !std::all_of(value, value + KvWidth, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("non-finite KV");

        std::array<float, MaxRows> scores;
        for (size_t h = 0; h < Heads; ++h) {
            const size_t kv_offset = (h / (Heads / KvHeads)) * HeadDim;
            const float *qh = query.data() + h * HeadDim;
            float maximum = -1e30f;
            for (size_t j = 0; j <= position; ++j) {
                const float *kh = keys + j * KvWidth + kv_offset;
                float dot = 0;
                for (size_t d = 0; d < HeadDim; ++d) dot += qh[d] * kh[d];
                scores[j] = dot * 0.125f;
                maximum = std::max(maximum, scores[j]);
            }
            float sum = 0;
            for (size_t j = 0; j <= position; ++j) {
                scores[j] = std::exp(scores[j] - maximum);
                sum += scores[j];
            }
            if (!std::isfinite(sum) || sum <= 0) throw std::runtime_error("invalid attention sum");
            float *result = attention.data() + h * HeadDim;
            std::fill_n(result, HeadDim, 0.0f);
            for (size_t j = 0; j <= position; ++j) {
                const float *vh = values + j * KvWidth + kv_offset;
                for (size_t d = 0; d < HeadDim; ++d) result[d] += scores[j] * vh[d];
            }
            for (size_t d = 0; d < HeadDim; ++d) result[d] /= sum;
        }
        const float attention_scale = quantize(attention.data(), Hidden, aq.data());
        o.project(aq.data(), attention_scale, first_residual.data());
        for (size_t i = 0; i < Hidden; ++i) first_residual[i] += input[i];
        rms(first_residual.data(), norm2.data(), norm.data());
        const float ffn_scale = quantize(norm.data(), Hidden, aq.data());
        gate.project(aq.data(), ffn_scale, g.data());
        up.project(aq.data(), ffn_scale, u.data());
        for (size_t i = 0; i < Ffn; ++i) g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
        const float down_scale = quantize(g.data(), Ffn, aq.data());
        down.project(aq.data(), down_scale, output);
        for (size_t i = 0; i < Hidden; ++i) {
            output[i] += first_residual[i];
            if (!std::isfinite(output[i])) throw std::runtime_error("non-finite output");
        }
    }
};

void save(const fs::path &file, const std::vector<float> &values) {
    std::ofstream out(file, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    out.close();
}
}  // namespace

int main(int argc, char **argv) {
    if (argc != 7) {
        std::cerr << "usage: w8a16_block_ref WEIGHTS CONSTANTS ROPE.f32 HIDDEN.f32 BATCH OUTDIR\n";
        return 2;
    }
    try {
        const uint16_t order = 1;
        if (*reinterpret_cast<const unsigned char *>(&order) != 1)
            throw std::runtime_error("reference requires a little-endian host");
        size_t batch = 0;
        const std::string_view arg = argv[5];
        const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), batch);
        if (parsed.ec != std::errc{} || parsed.ptr != arg.end() || batch == 0 || batch > MaxBatch)
            throw std::runtime_error("batch size must be 1..512");
        const Reference model(argv[1], argv[2]);
        const auto hidden = read_floats(argv[4], Hidden);
        const size_t rows = hidden.size() / Hidden;
        const auto rope = read_floats(argv[3], HeadDim, RopeRows, RopeRows);
        const fs::path dir(argv[6]);
        if (fs::exists(dir)) throw std::runtime_error("output already exists");
        std::vector<float> keys(rows * KvWidth), values(rows * KvWidth), output(rows * Hidden);
        size_t length = 0, calls = 0;
        while (length < rows) {
            const size_t end = std::min(length + batch, rows);
            for (size_t row = length; row < end; ++row)
                model.run_row(hidden.data() + row * Hidden, rope.data() + row * HeadDim,
                              row, keys.data(), values.data(), output.data() + row * Hidden);
            length = end;
            ++calls;
        }
        if (!fs::create_directory(dir)) throw std::runtime_error("output directory already exists");
        try {
            save(dir / "y.f32", output);
            save(dir / "k.f32", keys);
            save(dir / "v.f32", values);
        } catch (...) {
            std::error_code ignored;
            for (const char *name : {"v.f32", "k.f32", "y.f32"}) fs::remove(dir / name, ignored);
            fs::remove(dir, ignored);
            throw;
        }
        std::cout << "reference rows=" << length << " calls=" << calls << '\n';
    } catch (const std::exception &e) {
        std::cerr << "reference error: " << e.what() << '\n';
        return 1;
    }
}
