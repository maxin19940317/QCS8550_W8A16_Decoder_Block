// Host reference of the fixed-encoding route. It shares no code with src/fixed/dsp, src/dynamic/dsp or decoder_block_ref.cpp.
// Build with -std=c++17 -O2 -ffp-contract=off -I tools/fixed/qnn_fixed.
#include "block.hpp"

#include <iostream>

using namespace qnn_fixed;
namespace fs = std::filesystem;

namespace {

template <class T>
void save(const fs::path &path, const std::vector<T> &values) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(T));
    out.close();
}

void run(int argc, char **argv) {
    std::map<std::string, std::string> options;
    std::vector<std::string> dumps;
    bool prefix = false;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--prefix") {
            prefix = true;
        } else if (i + 1 >= argc) {
            throw std::runtime_error("missing value for " + key);
        } else if (key == "--dump") {
            dumps.push_back(argv[++i]);
        } else {
            options[key] = argv[++i];
        }
    }
    for (const char *key : {"--policy", "--spec", "--hidden", "--rope", "--first", "--steps", "--out"})
        if (!options.count(key)) throw std::runtime_error(std::string("missing ") + key);
    const Spec spec = read_spec(options["--spec"]);
    Session session{spec, parse_policy(options["--policy"]), {}, {}, {}, {}, {}, {}, options["--fail-at"], {}, {}};
    if (options.count("--force")) {  // One <tensor>.i32 file per forced tensor; single step only.
        for (const auto &entry : fs::directory_iterator(options["--force"]))
            if (entry.path().extension() == ".i32")
                session.forced[entry.path().stem().string()] = read_file<int32_t>(entry.path());
        if (session.forced.empty() || options["--steps"] != "1") throw std::runtime_error("bad forcing request");
    }
    for (const auto &name : dumps) session.dumps[name];
    const size_t first = std::stoul(options["--first"]), steps = std::stoul(options["--steps"]);
    if (options.count("--kv-in")) {
        const fs::path dir = options["--kv-in"];
        session.keys = read_file<uint16_t>(dir / "k.u16");
        session.values = read_file<uint16_t>(dir / "v.u16");
    }
    if (session.keys.size() != first * session.width() || session.values.size() != session.keys.size())
        throw std::runtime_error("KV length differs from --first");
    const auto hidden = read_file<float>(options["--hidden"]);
    const auto rope = read_file<float>(options["--rope"]);
    if (!steps || hidden.size() < (first + steps) * spec.hidden || rope.size() < (first + steps) * spec.head_dim)
        throw std::runtime_error("inputs are shorter than the requested steps");
    const fs::path out = options["--out"], staged = out.string() + ".partial";
    if (fs::exists(out) || fs::exists(staged)) throw std::runtime_error("output already exists");
    for (size_t p = first; p < first + steps; ++p)
        session.step(hidden.data() + p * spec.hidden, rope.data() + p * spec.head_dim, prefix);

    // The whole call becomes visible at once.
    if (!fs::create_directory(staged)) throw std::runtime_error("cannot create output");
    try {
        save(staged / "k.u16", session.keys);
        save(staged / "v.u16", session.values);
        if (!prefix) {
            save(staged / "hidden_out.u16", session.output_codes);
            save(staged / "hidden_out.f32", session.output);
        }
        if (!session.forced.empty()) {
            std::ofstream table(staged / "compare.tsv");
            table.exceptions(std::ios::badbit | std::ios::failbit);
            table << "tensor\tmismatched\tcount\tmax_code_diff\tfirst_index\tmine\tforced\n";
            for (const auto &row : session.comparisons) table << row << '\n';
        }
        for (const auto &dump : session.dumps) save(staged / (dump.first + ".dump.u16"), dump.second);
        std::ofstream trace(staged / "trace.tsv");
        trace.exceptions(std::ios::badbit | std::ios::failbit);
        trace << "position\ttensor\tmin_code\tmax_code\tlow\thigh\tcount\n";
        for (const Stat &s : session.trace)
            trace << s.position << '\t' << s.tensor << '\t' << s.minimum << '\t' << s.maximum << '\t' << s.counts.low
                  << '\t' << s.counts.high << '\t' << s.counts.low + s.counts.high + s.counts.inside << '\n';
        trace.close();
        std::ofstream length(staged / "length.txt");
        length.exceptions(std::ios::badbit | std::ios::failbit);
        length << session.length() << '\n';
        length.close();
        publish([&] { fs::rename(staged, out); });
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(staged, ignored);
        throw;
    }
}

}  // namespace

int main(int argc, char **argv) {
    try {
        run(argc, argv);
    } catch (const std::exception &error) {
        std::cerr << "qnn reference error: " << error.what() << '\n';
        return 1;
    }
}
