// Independent macOS reference for the pinned Qwen2.5-Coder 0.5B checkpoint.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include "slie/qwen2.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <stdexcept>

using namespace std;
using Vec = vector<float>;

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    slie::Qwen2 model(argv[1]);
    const auto& file = model.file();
    auto lib = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!lib) throw runtime_error(dlerror());
    using Decode = void (*)(const void*, float*, int64_t);
    auto reference = [&](const string& name, size_t count, size_t offset = 0) {
        const auto& t = file.tensor(name);
        auto bytes = file.raw(name);
        if (count + offset > t.elements) throw runtime_error("reference bounds");
        auto source = bytes.data() + offset*t.bytes/t.elements;
        Vec v(count);
        if (t.type == "F32") memcpy(v.data(), source, count*sizeof(float));
        else {
            auto fn = reinterpret_cast<Decode>(dlsym(lib, ("dequantize_row_q"+t.type.substr(1)).c_str()));
            if (!fn) throw runtime_error(dlerror());
            fn(source, v.data(), static_cast<int64_t>(count));
        }
        return v;
    };
    size_t checked = 0;
    double max_error = 0;
    auto check = [&](const string& label, const Vec& actual, const Vec& expected) {
        if (actual.size() != expected.size()) throw runtime_error(label + " width");
        for (size_t i = 0; i < expected.size(); ++i) {
            double error = abs(double(actual[i]) - expected[i]);
            if (!isfinite(error) || error > 1e-6 + 1e-5*abs(expected[i]))
                throw runtime_error(label + " mismatch at " + to_string(i));
            max_error = max(max_error, error);
            ++checked;
        }
    };

    constexpr int h = 896;
    constexpr array<uint32_t,4> ids{0,42,151645,151935};
    Vec embedded(h * ids.size());
    model.embed(ids, embedded);
    try { model.project_qkv(24, span(embedded).first(h)); return 1; } catch (const out_of_range&) {}
    try { model.project_qkv(0, {}); return 1; } catch (const invalid_argument&) {}
    // Only layer zero consumes embeddings in inference. Later layers get fixed
    // test vectors here to verify each projection independently.
    for (int layer = 0; layer < 24; ++layer) {
        auto prefix = "blk." + to_string(layer) + ".attn_";
        auto scale = reference(prefix+"norm.weight", h);
        for (size_t i = 0; i < ids.size(); ++i) {
            auto actual = model.project_qkv(layer, span(embedded).subspan(i*h, h));
            auto input = reference("token_embd.weight", h, size_t(ids[i])*h);
            vector<double> x(input.begin(), input.end());
            double rms = hypot(cblas_dnrm2(h, x.data(), 1)/sqrt(double(h)), sqrt(double(1e-6f)));
            Vec norm(h);
            for (int j = 0; j < h; ++j) {
                norm[j] = float(x[j] * scale[j] / rms);
                x[j] = norm[j];
            }
            check(prefix+"norm", actual.normalized, norm);
            auto projection = [&](string key, int rows, const Vec& result) {
                string name = prefix + key;
                auto w = reference(name+".weight", rows*h);
                auto bias = reference(name+".bias", rows);
                vector<double> matrix(w.begin(), w.end()), y(rows);
                cblas_dgemv(CblasRowMajor, CblasNoTrans, rows, h, 1.0, matrix.data(), h,
                            x.data(), 1, 0.0, y.data(), 1);
                Vec expected(rows);
                for (int j = 0; j < rows; ++j) expected[j] = float(y[j] + bias[j]);
                check(name, result, expected);
                if (layer == 0 && ids[i] == 42)
                    cout << name << " RMS before bias " << cblas_dnrm2(rows,y.data(),1)/sqrt(rows)
                         << ", bias RMS " << cblas_snrm2(rows,bias.data(),1)/sqrt(rows) << '\n';
            };
            projection("q", h, actual.query);
            projection("k", 128, actual.key);
            projection("v", 128, actual.value);
        }
    }
    dlclose(lib);
    cout << "Checked " << checked << " components, max absolute error " << max_error << '\n';
}
