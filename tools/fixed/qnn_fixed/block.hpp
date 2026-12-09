// Interpreter of the frozen decode-step node table, with encoded KV and all-or-nothing commit.
// Node internals are evaluated in FP64 and quantized only at node outputs (assumption node_output_fp64).
#pragma once
#include "linear.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <system_error>
#include <thread>

namespace qnn_fixed {

struct Node {
    std::string output, op;
    std::vector<std::string> inputs;
};

struct Spec {
    size_t hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, ffn = 0;
    double epsilon = 0;
    std::map<std::string, Encoding> encodings;  // U16 activations.
    std::map<std::string, Encoding> kv8;        // "k" and "v": converted U8 consumed by attention.
    std::map<std::string, Weight> weights;
    std::map<std::string, std::vector<double>> constants;
    std::vector<Node> nodes;

    const Encoding &encoding(const std::string &name) const {
        const auto found = encodings.find(name);
        if (found == encodings.end()) throw std::runtime_error("missing encoding: " + name);
        return found->second;
    }
};

template <class T>
std::vector<T> read_file(const std::filesystem::path &path) {
    const auto bytes = std::filesystem::file_size(path);
    if (bytes % sizeof(T)) throw std::runtime_error("bad file size: " + path.string());
    std::vector<T> values(bytes / sizeof(T));
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(values.data()), bytes))
        throw std::runtime_error("cannot read " + path.string());
    return values;
}

inline Weight read_weight(const std::filesystem::path &path, size_t rows, size_t width) {
    const auto data = read_file<int8_t>(path);
    if (data.size() != rows * (width + 4)) throw std::runtime_error("bad weight shape: " + path.string());
    Weight w{rows, width, {data.begin(), data.begin() + rows * width}, std::vector<float>(rows)};
    std::copy(data.begin() + rows * width, data.end(), reinterpret_cast<int8_t *>(w.scale.data()));
    for (size_t n = 0; n < rows; ++n) {
        const auto first = w.codes.begin() + n * width;
        if (!std::isfinite(w.scale[n]) || w.scale[n] < 0 ||
            std::find(first, first + width, int8_t{-128}) != first + width ||
            (w.scale[n] == 0 && std::any_of(first, first + width, [](int8_t c) { return c != 0; })))
            throw std::runtime_error("invalid weight: " + path.string());
    }
    return w;
}

inline Spec read_spec(const std::filesystem::path &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read spec");
    const auto base = path.parent_path();
    Spec spec;
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream in(line);
        std::string kind, name;
        if (!(in >> kind)) continue;
        if (kind == "dim") {
            in >> spec.hidden >> spec.heads >> spec.kv_heads >> spec.head_dim >> spec.ffn;
        } else if (kind == "epsilon") {
            in >> spec.epsilon;
        } else if (kind == "enc" || kind == "kv8") {
            Encoding e{0, 0, 0, kind == "enc" ? 65535 : 255};
            in >> name >> e.scale >> e.offset;
            if (!in) throw std::runtime_error("bad spec line: " + line);
            validate(e);
            (kind == "enc" ? spec.encodings : spec.kv8)[name] = e;
        } else if (kind == "weight") {
            std::string source;
            size_t rows = 0, width = 0;
            in >> name >> source >> rows >> width;
            if (!in) throw std::runtime_error("bad spec line: " + line);
            spec.weights[name] = read_weight(base / source, rows, width);
        } else if (kind == "const") {
            std::string source;
            in >> name >> source;
            if (!in) throw std::runtime_error("bad spec line: " + line);
            spec.constants[name] = read_file<double>(base / source);
        } else if (kind == "node") {
            Node node;
            in >> node.output >> node.op;
            while (in >> name) node.inputs.push_back(name);
            spec.nodes.push_back(node);
            continue;
        } else {
            throw std::runtime_error("unknown spec line: " + line);
        }
        if (in.fail()) throw std::runtime_error("bad spec line: " + line);
    }
    if (!spec.heads || !spec.kv_heads || spec.heads % spec.kv_heads || spec.hidden != spec.heads * spec.head_dim ||
        spec.head_dim % 2 || !(spec.epsilon > 0) || spec.nodes.empty())
        throw std::runtime_error("incomplete spec");
    return spec;
}

struct Stat {
    size_t position;
    std::string tensor;
    int32_t minimum, maximum;
    Counts counts;
};

struct Session {
    const Spec &spec;
    Policy policy;
    std::vector<uint16_t> keys, values;  // Committed rows of kv_heads * head_dim codes (k_out, v_out).
    std::vector<Stat> trace;
    std::map<std::string, std::vector<uint16_t>> dumps;  // Requested tensors, one block per committed step.
    std::vector<uint16_t> output_codes;
    std::vector<float> output;
    std::string fail_at;
    // Node forcing: a produced tensor listed here is compared with these codes and then replaced by them,
    // so every later node consumes the forced codes.
    std::map<std::string, std::vector<int32_t>> forced;
    std::vector<std::string> comparisons;  // tensor, mismatched, count, max difference, first index, mine, forced.

    size_t width() const { return spec.kv_heads * spec.head_dim; }
    size_t length() const { return keys.size() / width(); }

    // Runs one token. Nothing of this object changes unless the whole step succeeds.
    void step(const float *hidden, const float *rope, bool prefix_only) {
        const size_t position = length(), len = position + 1, d = spec.head_dim, half = d / 2;
        std::map<std::string, std::vector<int32_t>> codes;
        std::vector<Stat> stats;
        std::vector<double> v_direct;  // v_out, taken from the v BiasAdd inputs.

        auto record = [&](const std::string &name, const std::vector<double> &real, const Encoding &e, Policy rule) {
            Stat stat{position, name, 0, 0, {}};
            std::vector<int32_t> result(real.size());
            quantize(real.data(), real.size(), e, rule, result.data(), stat.counts);
            const auto range = std::minmax_element(result.begin(), result.end());
            stat.minimum = *range.first;
            stat.maximum = *range.second;
            stats.push_back(stat);
            const auto given = forced.find(name);
            if (given != forced.end()) {
                if (given->second.size() != result.size()) throw std::runtime_error("forced shape differs: " + name);
                size_t mismatched = 0, first = 0;
                int64_t largest = 0;
                for (size_t i = result.size(); i-- > 0;) {
                    const int64_t difference = std::llabs(static_cast<int64_t>(result[i]) - given->second[i]);
                    if (!difference) continue;
                    ++mismatched;
                    first = i;
                    largest = std::max(largest, difference);
                }
                std::ostringstream row;
                row << name << '\t' << mismatched << '\t' << result.size() << '\t' << largest << '\t';
                if (mismatched)
                    row << first << '\t' << result[first] << '\t' << given->second[first];
                else
                    row << "-\t-\t-";
                comparisons.push_back(row.str());
                result = given->second;
            }
            codes[name] = std::move(result);
            if (name == fail_at) throw std::runtime_error("injected failure at " + name);
        };
        auto emit = [&](const std::string &name, const std::vector<double> &real) {
            record(name, real, spec.encoding(name), policy);
        };
        auto real_of = [&](const std::string &name) -> std::vector<double> {
            const auto constant = spec.constants.find(name);
            if (constant != spec.constants.end()) return constant->second;
            const auto found = codes.find(name);
            if (found == codes.end()) throw std::runtime_error("tensor used before produced: " + name);
            std::vector<double> real(found->second.size());
            dequantize(found->second.data(), real.size(), spec.encoding(name), real.data());
            return real;
        };
        // Past KV rows, regrouped to [kv_head][row][head_dim].
        auto past = [&](const std::string &name, const std::string &stored, const std::vector<uint16_t> &rows) {
            const Encoding &a = spec.encoding(name), &b = spec.encoding(stored);
            if (a.scale != b.scale || a.offset != b.offset)
                throw std::runtime_error(name + " and " + stored + " encodings differ");
            std::vector<int32_t> grouped(spec.kv_heads * position * d);
            for (size_t g = 0; g < spec.kv_heads; ++g)
                for (size_t j = 0; j < position; ++j)
                    for (size_t i = 0; i < d; ++i)
                        grouped[(g * position + j) * d + i] = rows[j * width() + g * d + i];
            codes[name] = std::move(grouped);
        };

        emit("hidden_in", std::vector<double>(hidden, hidden + spec.hidden));
        for (const char *name : {"cos", "sin"}) {
            const float *table = rope + (name[0] == 'c' ? 0 : half);
            std::vector<double> full(d);
            for (size_t i = 0; i < d; ++i) full[i] = table[i % half];
            emit(name, full);
        }
        if (spec.encodings.count("past_k")) {
            past("past_k", "k_out", keys);
            past("past_v", "v_out", values);
            emit("mask", std::vector<double>(len, 0.0));  // Only valid slots are evaluated.
        } else if (position) {
            throw std::runtime_error("the L0 graph accepts no history");
        }

        bool have_k = false, have_v = false;
        for (const Node &node : spec.nodes) {
            const std::string &op = node.op, &out = node.output;
            const std::string &a = node.inputs.at(0);
            if (op == "RmsNorm") {
                const auto x = real_of(a), gamma = real_of(node.inputs.at(1));
                const auto &bias = spec.constants.at(out + "_bias_reshape");
                double sum = 0;
                for (const double value : x) sum += value * value;
                const double root = std::sqrt(sum / x.size() + spec.epsilon);
                std::vector<double> y(x.size());
                for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] / root * gamma.at(i) + bias.at(i);
                // Adjudicated: FP64 internals, output truncated toward minus infinity.
                record(out, y, spec.encoding(out), Policy::Fp64CombinedFloor);
            } else if (op == "WeightMatMul") {
                emit(out, htp_matmul(spec.weights.at(node.inputs.at(1)), codes.at(a), spec.encoding(a),
                                     spec.encoding(out)));
            } else if (op == "BiasAdd") {
                // The bias is a constant with its own encoding; recover its codes from the values.
                const std::string &name = node.inputs.at(1);
                const auto &bias = spec.constants.at(name);
                std::vector<int32_t> narrow(bias.size());
                Counts counts;
                quantize(bias.data(), bias.size(), spec.encoding(name), Policy::Fp64CombinedHalfAway, narrow.data(),
                         counts);
                if (bias.size() != codes.at(a).size()) throw std::runtime_error("bad BiasAdd shape");
                emit(out, htp_add(codes.at(a), spec.encoding(a), narrow, spec.encoding(name), spec.encoding(out)));
                // Adjudicated: v_out is not derived from the quantized (and possibly saturated) v.
                if (out == "v")
                    v_direct = htp_add(codes.at(a), spec.encoding(a), narrow, spec.encoding(name),
                                       spec.encoding("v_out"));
            } else if (op == "Add") {
                const std::string &b = node.inputs.at(1);
                emit(out, htp_add(codes.at(a), spec.encoding(a), codes.at(b), spec.encoding(b), spec.encoding(out)));
            } else if (op == "Reorder") {  // Layout only: with one token the element order is unchanged.
                emit(out, out == "v_out" ? v_direct : real_of(a));
            } else if (op == "SliceHigh" || op == "SliceLow") {
                const auto x = real_of(a);
                std::vector<double> y;
                for (size_t h = 0; h < x.size() / d; ++h)
                    for (size_t i = 0; i < half; ++i) y.push_back(x[h * d + (op == "SliceHigh" ? half : 0) + i]);
                emit(out, y);
            } else if (op == "ConcatHalves") {
                const auto high = real_of(a), low = real_of(node.inputs.at(1));
                std::vector<double> y;
                for (size_t h = 0; h < high.size() / half; ++h) {
                    y.insert(y.end(), high.begin() + h * half, high.begin() + (h + 1) * half);
                    y.insert(y.end(), low.begin() + h * half, low.begin() + (h + 1) * half);
                }
                emit(out, y);
            } else if (op == "Sign" || op == "Mul" || op == "AddZero" || op == "Scale") {
                auto x = real_of(a);
                const auto y = real_of(node.inputs.at(1));
                if (y.empty() || x.size() % y.size()) throw std::runtime_error("bad broadcast: " + out);
                const bool add = op == "AddZero";
                for (size_t i = 0; i < x.size(); ++i) x[i] = add ? x[i] + y[i % y.size()] : x[i] * y[i % y.size()];
                emit(out, x);
            } else if (op == "ConcatPast") {
                const auto old = real_of(a), now = real_of(node.inputs.at(1));
                std::vector<double> y;
                for (size_t g = 0; g < spec.kv_heads; ++g) {
                    y.insert(y.end(), old.begin() + g * position * d, old.begin() + (g + 1) * position * d);
                    y.insert(y.end(), now.begin() + g * d, now.begin() + (g + 1) * d);
                }
                emit(out, y);
            } else if (op == "GatherHeads") {
                const auto x = real_of(a);
                const size_t rows = x.size() / (spec.kv_heads * d);
                std::vector<double> y;
                for (size_t h = 0; h < spec.heads; ++h) {
                    const size_t g = h / (spec.heads / spec.kv_heads);
                    y.insert(y.end(), x.begin() + g * rows * d, x.begin() + (g + 1) * rows * d);
                }
                emit(out, y);
                const Encoding &e = spec.kv8.at(out.substr(0, 1));
                record(out + "_converted", htp_narrow(codes.at(out), spec.encoding(out), e), e, policy);
            } else if (op == "Softmax") {
                const auto &x = codes.at(a);
                if (x.size() != spec.heads * len) throw std::runtime_error("bad Softmax shape: " + out);
                std::vector<double> y(x.size());
                for (size_t h = 0; h < spec.heads; ++h)
                    htp_softmax(x.data() + h * len, len, spec.encoding(a), spec.encoding(out), y.data() + h * len);
                emit(out, y);
            } else if (op == "ScoreMatMul" || op == "ValueMatMul") {
                // Same HTP form as the projections: the converted K or V plays the signed weight.
                const bool score = op == "ScoreMatMul";
                const std::string &kv = node.inputs.at(1);
                const Encoding &in = spec.encoding(a), &narrow = spec.kv8.at(kv.substr(0, 1));
                const Encoding &e = spec.encoding(out);
                const auto &x = codes.at(a);
                const auto &w = codes.at(kv + "_converted");
                if (x.size() != spec.heads * (score ? d : len) || w.size() != spec.heads * len * d)
                    throw std::runtime_error("bad attention shape: " + out);
                const size_t columns = score ? len : d, terms = score ? d : len;
                const double multiplier = narrow.scale * in.scale / e.scale;
                std::vector<double> y(spec.heads * columns);
                for (size_t h = 0; h < spec.heads; ++h)
                    for (size_t n = 0; n < columns; ++n) {
                        int64_t product = 0, sum = 0;
                        for (size_t k = 0; k < terms; ++k) {
                            const size_t row = score ? n : k, element = score ? k : n;
                            const int64_t weight = w[(h * len + row) * d + element] + narrow.offset;
                            product += weight * x[h * terms + k];
                            sum += weight;
                        }
                        y[h * columns + n] = e.scale * htp_code(product, sum, in.offset, multiplier);
                    }
                emit(out, y);
            } else if (op == "Sigmoid") {
                auto x = real_of(a);
                for (double &value : x) value = 1.0 / (1.0 + std::exp(-value));
                emit(out, x);
            } else {
                throw std::runtime_error("unknown operation: " + op);
            }
            have_k |= out == "k_out";
            have_v |= out == "v_out";
            if (prefix_only && have_k && have_v) break;
        }

        // Stage everything that can still fail, then commit.
        std::vector<uint16_t> new_k(codes.at("k_out").begin(), codes.at("k_out").end());
        std::vector<uint16_t> new_v(codes.at("v_out").begin(), codes.at("v_out").end());
        if (new_k.size() != width() || new_v.size() != width()) throw std::runtime_error("bad KV shape");
        std::vector<float> real_output;
        std::vector<uint16_t> output_step;
        if (!prefix_only) {
            for (const double value : real_of("hidden_out")) real_output.push_back(static_cast<float>(value));
            output_step.assign(codes.at("hidden_out").begin(), codes.at("hidden_out").end());
        }
        keys.insert(keys.end(), new_k.begin(), new_k.end());
        values.insert(values.end(), new_v.begin(), new_v.end());
        output.insert(output.end(), real_output.begin(), real_output.end());
        output_codes.insert(output_codes.end(), output_step.begin(), output_step.end());
        trace.insert(trace.end(), stats.begin(), stats.end());
        for (auto &dump : dumps) {
            const auto found = codes.find(dump.first);
            if (found != codes.end())
                dump.second.insert(dump.second.end(), found->second.begin(), found->second.end());
        }
    }
};

// WSL1 refuses to rename a directory while another process still holds one of its new files open, so a
// refused publish is retried for a bounded time. Any other error, or a persistent refusal, is thrown.
template <class Rename>
void publish(Rename rename, int attempts = 100, std::chrono::milliseconds pause = std::chrono::milliseconds(100)) {
    for (int attempt = 1;; ++attempt) {
        try {
            rename();
            return;
        } catch (const std::filesystem::filesystem_error &error) {
            if (error.code() != std::errc::permission_denied || attempt >= attempts) throw;
            std::this_thread::sleep_for(pause);
        }
    }
}

}  // namespace qnn_fixed
