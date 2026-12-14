// Static-activation-scale sensitivity study for the W8A16 decoder block (CPU only, not a reference).
// It reuses the arithmetic of decoder_block_ref.cpp but can replace the four per-token INT16 activation
// scales by one calibrated scale per quantization point, and measures the change of hidden, K and V.
// Build with -O2 -ffp-contract=off. Inputs are the split files of tools/dynamic/run_reference.py.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <cstdio>
#include <vector>
#include <cerrno>
#include <csignal>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
constexpr size_t HeadDim = 64, Heads = 14, KvHeads = 2;
constexpr size_t Hidden = Heads * HeadDim, KvWidth = KvHeads * HeadDim, Ffn = 4864;
constexpr size_t MaxRows = 4096, MaxBatch = 512, RopeRows = 4608;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

const std::array<const char *, 7> WeightFiles = {
    "q.w8pc", "k.w8pc", "v.w8pc", "o.w8pc", "gate.w8pc", "up.w8pc", "down.w8pc"};
const std::array<const char *, 5> ConstantFiles = {
    "model_layers_12_input_layernorm_weight.f32",
    "model_layers_12_post_attention_layernorm_weight.f32",
    "model_layers_12_self_attn_q_proj_bias.f32",
    "model_layers_12_self_attn_k_proj_bias.f32",
    "model_layers_12_self_attn_v_proj_bias.f32"};

fs::path manifest_path() {
#ifdef STATIC_SCALE_MANIFEST_PATH
    return STATIC_SCALE_MANIFEST_PATH;
#else
    return fs::path(__FILE__).parent_path().parent_path().parent_path() / "artifacts" / "manifest.sha256";
#endif
}

bool manifest_name_allowed(const std::string &name) {
    const auto slash = name.find('/');
    if (slash == std::string::npos) return !name.empty();
    if (slash == 0 || slash + 1 == name.size() || name.find('/', slash + 1) != std::string::npos) return false;
    const std::string prefix = name.substr(0, slash);
    return prefix == "evidence" || prefix == "source" || prefix == "qnn-evidence" || prefix == "fixed";
}

std::map<std::string, std::string> parse_manifest(const fs::path &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read manifest: " + path.string());
    std::map<std::string, std::string> entries;
    std::string line;
    while (std::getline(file, line)) {
        if (line.size() < 67 || line[64] != ' ' || line[65] != ' ')
            throw std::runtime_error("invalid manifest: " + path.string());
        for (size_t i = 0; i < 64; ++i)
            if (!((line[i] >= '0' && line[i] <= '9') || (line[i] >= 'a' && line[i] <= 'f')))
                throw std::runtime_error("invalid manifest: " + path.string());
        const std::string name = line.substr(66);
        if (!manifest_name_allowed(name) || name.find_first_of(" \t\r\n") != std::string::npos ||
            !entries.emplace(name, line.substr(0, 64)).second)
            throw std::runtime_error("invalid manifest: " + path.string());
    }
    if (entries.empty()) throw std::runtime_error("empty manifest: " + path.string());
    return entries;
}

void write_all(int fd, const char *data, size_t size) {
    while (size) {
        const ssize_t written = ::write(fd, data, size);
        if (written < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("sha256sum input failed");
        }
        data += written;
        size -= static_cast<size_t>(written);
    }
}

std::string sha256_files(const std::vector<fs::path> &paths) {
    int input_pipe[2], output_pipe[2];
    if (::pipe(input_pipe) || ::pipe(output_pipe)) throw std::runtime_error("cannot create sha256sum pipe");
    const pid_t child = ::fork();
    if (child < 0) throw std::runtime_error("cannot start sha256sum");
    if (child == 0) {
        ::dup2(input_pipe[0], STDIN_FILENO);
        ::dup2(output_pipe[1], STDOUT_FILENO);
        ::close(input_pipe[0]);
        ::close(input_pipe[1]);
        ::close(output_pipe[0]);
        ::close(output_pipe[1]);
        ::execlp("sha256sum", "sha256sum", static_cast<char *>(nullptr));
        _exit(127);
    }
    ::close(input_pipe[0]);
    ::close(output_pipe[1]);
    try {
        std::array<char, 65536> buffer;
        for (const auto &path : paths) {
            std::ifstream file(path, std::ios::binary);
            if (!file) throw std::runtime_error("cannot hash input: " + path.string());
            while (file) {
                file.read(buffer.data(), buffer.size());
                write_all(input_pipe[1], buffer.data(), static_cast<size_t>(file.gcount()));
            }
            if (!file.eof()) throw std::runtime_error("cannot hash input: " + path.string());
        }
        ::close(input_pipe[1]);
        input_pipe[1] = -1;
        std::string output;
        for (;;) {
            const ssize_t count = ::read(output_pipe[0], buffer.data(), buffer.size());
            if (count > 0) output.append(buffer.data(), static_cast<size_t>(count));
            else if (count == 0) break;
            else if (errno != EINTR) throw std::runtime_error("cannot read sha256sum output");
        }
        ::close(output_pipe[0]);
        output_pipe[0] = -1;
        int status = 0;
        if (::waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0 ||
            output.size() < 66 || output[64] != ' ' || output[65] != ' ')
            throw std::runtime_error("sha256sum failed");
        return output.substr(0, 64);
    } catch (...) {
        if (input_pipe[1] >= 0) ::close(input_pipe[1]);
        if (output_pipe[0] >= 0) ::close(output_pipe[0]);
        int status = 0;
        ::waitpid(child, &status, 0);
        throw;
    }
}

void verify_entry(const std::map<std::string, std::string> &manifest, const std::string &name,
                  const std::vector<fs::path> &paths) {
    const auto expected = manifest.find(name);
    if (expected == manifest.end()) throw std::runtime_error("not registered in manifest: " + name);
    if (sha256_files(paths) != expected->second) throw std::runtime_error("input differs from manifest: " + name);
}

void verify_inputs(const fs::path &manifest_path, const fs::path &weights, const fs::path &constants,
                   const fs::path &rope, const fs::path &calibration, const fs::path &heldout) {
    const auto manifest = parse_manifest(manifest_path);
    std::vector<fs::path> files;
    for (const char *name : WeightFiles) files.push_back(weights / name);
    verify_entry(manifest, "weights.bin", files);
    files.clear();
    for (const char *name : ConstantFiles) files.push_back(constants / name);
    files.push_back(rope);
    verify_entry(manifest, "constants.bin", files);
    verify_entry(manifest, "hidden_short.f32", {calibration});
    verify_entry(manifest, "hidden_long.f32", {heldout});
}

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


constexpr int Points = 4;  // norm1 -> qkv, attention -> o, norm2 -> gate/up, swiglu -> down
const char *const point_name[Points] = {"qkv_in", "o_in", "ffn_in", "down_in"};

// Quantizes with a fixed scale (> 0) when `fixed` is set; otherwise with the per-row maximum.
float quantize_with(const float *x, size_t count, int16_t *codes, float fixed, float *row_amax) {
    float maximum = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(x[i])) throw std::runtime_error("non-finite activation");
        maximum = std::max(maximum, std::abs(x[i]));
    }
    *row_amax = maximum;
    const float scale = fixed > 0 ? fixed : maximum / 32767.0f;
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
    for (size_t i = 0; i < Hidden; ++i) sum += static_cast<double>(input[i]) * input[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum / Hidden) + 1e-6f);
    for (size_t i = 0; i < Hidden; ++i) output[i] = input[i] * inv * weight[i];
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

struct Model {
    Linear q, k, v, o, gate, up, down;
    std::vector<float> nq, nk, nv, norm1, norm2;
    Model(const fs::path &weights, const fs::path &constants)
        : q(weights / "q.w8pc", Hidden, Hidden), k(weights / "k.w8pc", Hidden, KvWidth),
          v(weights / "v.w8pc", Hidden, KvWidth), o(weights / "o.w8pc", Hidden, Hidden),
          gate(weights / "gate.w8pc", Hidden, Ffn), up(weights / "up.w8pc", Hidden, Ffn),
          down(weights / "down.w8pc", Ffn, Hidden),
          nq(read_floats(constants / "model_layers_12_self_attn_q_proj_bias.f32", Hidden, 1)),
          nk(read_floats(constants / "model_layers_12_self_attn_k_proj_bias.f32", KvWidth, 1)),
          nv(read_floats(constants / "model_layers_12_self_attn_v_proj_bias.f32", KvWidth, 1)),
          norm1(read_floats(constants / "model_layers_12_input_layernorm_weight.f32", Hidden, 1)),
          norm2(read_floats(constants / "model_layers_12_post_attention_layernorm_weight.f32", Hidden, 1)) {}

    void run_row(const float *input, const float *rope, size_t position, float *keys, float *values,
                 float *output, const float *fixed, float *amax) const {
        std::array<float, Hidden> norm, query, attention, first_residual;
        std::array<float, Ffn> g, u;
        std::array<int16_t, Ffn> aq;
        float *key = keys + position * KvWidth, *value = values + position * KvWidth;
        rms(input, norm1.data(), norm.data());
        float s = quantize_with(norm.data(), Hidden, aq.data(), fixed[0], &amax[0]);
        q.project(aq.data(), s, query.data());
        k.project(aq.data(), s, key);
        v.project(aq.data(), s, value);
        for (size_t i = 0; i < Hidden; ++i) query[i] += nq[i];
        for (size_t i = 0; i < KvWidth; ++i) { key[i] += nk[i]; value[i] += nv[i]; }
        rotate(query.data(), Heads, rope);
        rotate(key, KvHeads, rope);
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
            for (size_t j = 0; j <= position; ++j) { scores[j] = std::exp(scores[j] - maximum); sum += scores[j]; }
            float *result = attention.data() + h * HeadDim;
            std::fill_n(result, HeadDim, 0.0f);
            for (size_t j = 0; j <= position; ++j) {
                const float *vh = values + j * KvWidth + kv_offset;
                for (size_t d = 0; d < HeadDim; ++d) result[d] += scores[j] * vh[d];
            }
            for (size_t d = 0; d < HeadDim; ++d) result[d] /= sum;
        }
        s = quantize_with(attention.data(), Hidden, aq.data(), fixed[1], &amax[1]);
        o.project(aq.data(), s, first_residual.data());
        for (size_t i = 0; i < Hidden; ++i) first_residual[i] += input[i];
        rms(first_residual.data(), norm2.data(), norm.data());
        s = quantize_with(norm.data(), Hidden, aq.data(), fixed[2], &amax[2]);
        gate.project(aq.data(), s, g.data());
        up.project(aq.data(), s, u.data());
        for (size_t i = 0; i < Ffn; ++i) g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
        s = quantize_with(g.data(), Ffn, aq.data(), fixed[3], &amax[3]);
        down.project(aq.data(), s, output);
        for (size_t i = 0; i < Hidden; ++i) output[i] += first_residual[i];
    }
};

struct Result {
    std::vector<float> y, k, v;
    std::vector<std::array<float, Points>> amax;  // per row
};

Result run(const Model &m, const std::vector<float> &hidden, const std::vector<float> &rope,
           const std::array<float, Points> &fixed) {
    const size_t rows = hidden.size() / Hidden;
    Result r{std::vector<float>(rows * Hidden), std::vector<float>(rows * KvWidth),
             std::vector<float>(rows * KvWidth), std::vector<std::array<float, Points>>(rows)};
    for (size_t row = 0; row < rows; ++row)
        m.run_row(hidden.data() + row * Hidden, rope.data() + row * HeadDim, row, r.k.data(), r.v.data(),
                  r.y.data() + row * Hidden, fixed.data(), r.amax[row].data());
    return r;
}

struct Gate { double worst_l2 = 0, median_l2 = 0, max_abs = 0; size_t over = 0, rows = 0; };

Gate compare(const std::vector<float> &want, const std::vector<float> &got, size_t width, size_t first, size_t step) {
    Gate g;
    std::vector<double> all;
    for (size_t row = first; row * width < want.size(); row += step) {
        double num = 0, den = 0;
        for (size_t i = 0; i < width; ++i) {
            const double a = want[row * width + i], b = got[row * width + i];
            num += (b - a) * (b - a);
            den += a * a;
            g.max_abs = std::max(g.max_abs, std::abs(b - a));
        }
        const double l2 = den > 0 ? std::sqrt(num / den) : 0;
        g.worst_l2 = std::max(g.worst_l2, l2);
        g.over += l2 > 2e-4;
        ++g.rows;
        all.push_back(l2);
    }
    if (!all.empty()) {
        std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end());
        g.median_l2 = all[all.size() / 2];
    }
    return g;
}

void report(const char *label, const Result &dyn, const Result &stat, size_t first, size_t step) {
    const Gate y = compare(dyn.y, stat.y, Hidden, first, step), k = compare(dyn.k, stat.k, KvWidth, first, step),
               v = compare(dyn.v, stat.v, KvWidth, first, step);
    std::printf("%-34s rows=%zu  y: worst_rel_l2=%.3e median_rel_l2=%.3e max_abs=%.3e rows_over_2e-4=%zu | "
                "k: worst %.3e max_abs %.3e | v: worst %.3e max_abs %.3e\n",
                label, y.rows, y.worst_l2, y.median_l2, y.max_abs, y.over, k.worst_l2, k.max_abs, v.worst_l2,
                v.max_abs);
}

std::array<float, Points> calibrated(const Result &r, size_t first, size_t step, float margin) {
    std::array<float, Points> scale{};
    for (size_t row = first; row < r.amax.size(); row += step)
        for (int p = 0; p < Points; ++p) scale[p] = std::max(scale[p], r.amax[row][p]);
    for (auto &s : scale) s = s * margin / 32767.0f;
    return scale;
}
}  // namespace

int main(int argc, char **argv) {
    const bool verify_only = argc > 1 && std::string_view(argv[1]) == "--verify-inputs-only";
    const int first_input = verify_only ? 2 : 1;
    if (argc != first_input + 5) {
        std::cerr << "usage: static_scale_study [--verify-inputs-only] "
                     "WEIGHTS CONSTANTS ROPE.f32 CALIBRATION_HIDDEN.f32 HELDOUT_HIDDEN.f32\n";
        return 2;
    }
    try {
        std::signal(SIGPIPE, SIG_IGN);
        verify_inputs(manifest_path(), argv[first_input], argv[first_input + 1], argv[first_input + 2],
                      argv[first_input + 3], argv[first_input + 4]);
        if (verify_only) {
            std::cout << "input manifest: PASS\n";
            return 0;
        }
        const Model model(argv[first_input], argv[first_input + 1]);
        const auto rope = read_floats(argv[first_input + 2], HeadDim, RopeRows, RopeRows);
        const auto calibration = read_floats(argv[first_input + 3], Hidden);
        const auto heldout = read_floats(argv[first_input + 4], Hidden);
        const std::array<float, Points> dynamic_scales{};
        const Result base = run(model, calibration, rope, dynamic_scales);
        const Result other = run(model, heldout, rope, dynamic_scales);
        std::printf("calibration rows=%zu held-out rows=%zu\n", base.amax.size(), other.amax.size());
        for (int p = 0; p < Points; ++p) {
            std::vector<float> a;
            for (const auto &row : base.amax) a.push_back(row[p]);
            std::sort(a.begin(), a.end());
            std::printf("point %-8s row-amax min=%.4g p50=%.4g p99=%.4g max=%.4g  max/p50=%.2f max/min=%.1f\n",
                        point_name[p], a.front(), a[a.size() / 2], a[a.size() * 99 / 100], a.back(),
                        a.back() / a[a.size() / 2], a.back() / a.front());
        }
        for (float margin : {1.0f, 1.25f, 2.0f}) {
            char label[96];
            const auto all = calibrated(base, 0, 1, margin);
            const Result in_sample = run(model, calibration, rope, all);
            std::snprintf(label, sizeof label, "in-sample, margin %.2f", margin);
            report(label, base, in_sample, 0, 1);
            const auto even = calibrated(base, 0, 2, margin);
            const Result alt = run(model, calibration, rope, even);
            std::snprintf(label, sizeof label, "even->odd rows, margin %.2f", margin);
            report(label, base, alt, 1, 2);
            const Result transfer = run(model, heldout, rope, all);
            std::snprintf(label, sizeof label, "short->long input, margin %.2f", margin);
            report(label, other, transfer, 0, 1);
        }
        // Each point alone: which static scale costs the most?
        for (int p = 0; p < Points; ++p) {
            auto scale = calibrated(base, 0, 1, 1.0f);
            for (int q = 0; q < Points; ++q) if (q != p) scale[q] = 0;
            const Result one = run(model, calibration, rope, scale);
            char label[96];
            std::snprintf(label, sizeof label, "only %s static, in-sample", point_name[p]);
            report(label, base, one, 0, 1);
        }
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
