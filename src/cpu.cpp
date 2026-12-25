#if SLIE_BLAS
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif
#include "slie/cpu.hpp"
#include <limits>
#include "parallel.hpp"
#include "swiglu.hpp"
#include "neon.hpp"
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace slie::cpu {
void swiglu(std::span<float> gate, Values up) {
    if (gate.size()!=up.size()) throw std::invalid_argument("SwiGLU size mismatch");
    auto activate=[&](std::size_t first,std::size_t last) {
#if SLIE_BLAS
        constexpr int width=256;
        alignas(64) double input[width], output[width];
        for (;last-first>=width;first+=width) {
            for (std::size_t k=0;k<width;++k) input[k]=-double(gate[first+k]);
            vvexp(output,input,&width);
            for (std::size_t k=0;k<width;++k)
                gate[first+k]=float(-input[k]/(1.0+output[k])*up[first+k]);
        }
#endif
        for (;first<last;++first) {
            double z=gate[first];
            gate[first]=float(z/(1.0+std::exp(-z))*up[first]);
        }
    };
    if (gate.size()>=32768) parallel_rows(gate.size(),activate);
    else activate(0,gate.size());
}

namespace {
// Accumulate in double for the reference CPU path. Store activations in float.
void multiply_rows(Values matrix, Values input, Values bias, std::span<float> output) {
    for (std::size_t i = 0; i < output.size(); ++i) {
        double sum = bias.empty() ? 0.0 : bias[i];
        double lanes[8]{};
        std::size_t j=0;
        for (; j+8<=input.size(); j+=8)
            for (std::size_t k=0; k<8; ++k)
                lanes[k] += static_cast<double>(matrix[j+k]) * input[j+k];
        for (double lane : lanes) sum += lane;
        for (; j<input.size(); ++j) sum += static_cast<double>(matrix[j])*input[j];
        output[i] = static_cast<float>(sum);
        matrix = matrix.subspan(input.size());
    }
}

void check_bias(Values bias, std::size_t rows) {
    if (!bias.empty() && bias.size() != rows)
        throw std::invalid_argument("bias length must match matrix rows");
}
}

std::vector<float> matvec(Values matrix, Values input, Values bias) {
    if (input.empty() || matrix.empty() || matrix.size() % input.size())
        throw std::invalid_argument("invalid matrix or input width");
    const auto rows = matrix.size() / input.size();
    check_bias(bias, rows);
    std::vector<float> output(rows);
    multiply_rows(matrix, input, bias, output);
    return output;
}

std::vector<float> matvec(const MappedModel& file, std::string_view weight,
                          Values input, Values bias) {
    const auto& t = file.tensor(weight);
    if (!t.fits_rank(2) || t.shape.front() != input.size())
        throw std::invalid_argument("matrix shape mismatch: " + t.name);
    const std::size_t rows = t.shape[1];
    check_bias(bias, rows);
    std::vector<float> output(rows);
#if defined(__aarch64__) && defined(__ARM_NEON)
    static const bool packed = std::getenv("SLIE_DISABLE_NEON") == nullptr;
    if (packed && (t.type=="Q5_0" || t.type=="Q8_0")) {
        const auto data = file.raw(weight);
        const auto stride = data.size()/rows;
        const auto dot = t.type=="Q5_0" ? neon::dot<true> : neon::dot<false>;
        auto run_packed = [&](std::size_t begin, std::size_t end) {
            for (std::size_t i=begin; i<end; ++i)
                output[i]=dot(data.data()+i*stride,input.data(),input.size(),bias.empty()?0.f:bias[i]);
        };
        if (t.elements >= 262144) parallel_rows(rows,run_packed);
        else run_packed(0,rows);
        return output;
    }
#endif
    auto run = [&](std::size_t begin, std::size_t end) {
        const auto batch = std::min(end-begin, std::max<std::size_t>(1,16384/input.size()));
        thread_local std::vector<float> tile;
        tile.resize(batch * input.size());
        for (std::size_t i=begin; i<end; i+=batch) {
            auto n=std::min(batch, end-i);
            auto data=std::span(tile).first(n * input.size());
            file.decode(weight, i * input.size(), data);
            multiply_rows(data, input, bias.empty() ? bias : bias.subspan(i,n),
                          std::span(output).subspan(i,n));
        }
    };
    if (t.elements >= 262144) parallel_rows(rows, run);
    else run(0,rows);
    return output;
}

std::vector<float> matmul(const MappedModel& file, std::string_view weight,
                          Values input, Values bias) {
    const auto& t = file.tensor(weight);
    const std::size_t width = t.shape.front();
    const auto rows = t.fits_rank(2) ? t.shape[1] : 0;
    if (!rows || input.empty() || input.size()%width)
        throw std::invalid_argument("invalid matrix batch: " + t.name);
    auto tokens = input.size()/width;
    if (tokens==1) return matvec(file,weight,input,bias);
    check_bias(bias,rows);
    constexpr auto maxdim = std::numeric_limits<int>::max();
    if (rows>maxdim || width>maxdim || tokens>maxdim || rows>std::vector<float>().max_size()/tokens)
        throw std::length_error("matrix batch too large");
    std::vector<float> output(tokens*rows);
    parallel_rows(rows,[&](std::size_t begin, std::size_t end){
        const auto tile_rows = std::min(end-begin,std::max<std::size_t>(1,262144/width));
        thread_local std::vector<float> tile;
        tile.resize(tile_rows*width);
        for (auto i=begin; i<end; i+=tile_rows) {
            auto n=std::min(tile_rows,end-i);
            auto matrix=std::span(tile).first(n*width);
            file.decode(weight,i*width,matrix);
#if SLIE_BLAS
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,
                        int(tokens),int(n),int(width),1.f,input.data(),int(width),
                        matrix.data(),int(width),0.f,output.data()+i,int(rows));
            if (!bias.empty())
                for (std::size_t k=0; k<tokens; ++k)
                    for (std::size_t j=i; j<i+n; ++j) output[k*rows+j] += bias[j];
#else
            for (std::size_t k=0; k<tokens; ++k)
                multiply_rows(matrix,input.subspan(k*width,width),
                              bias.empty()?bias:bias.subspan(i,n),
                              std::span(output).subspan(k*rows+i,n));
#endif
        }
    });
    return output;
}

std::vector<float> rms_norm(Values input, Values scale, float epsilon) {
    if (input.empty() || input.size() != scale.size())
        throw std::invalid_argument("RMS normalization requires matching nonempty vectors");
    if (!std::isfinite(epsilon) || epsilon <= 0)
        throw std::invalid_argument("invalid RMS epsilon");
    double squares = 0;
    for (float v : input) squares += static_cast<double>(v) * v;
    const double inverse = 1.0 / std::sqrt(squares / static_cast<double>(input.size()) + epsilon);
    std::vector<float> output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i)
        output[i] = static_cast<float>(input[i] * inverse * scale[i]);
    return output;
}
}
