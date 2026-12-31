// SPDX-License-Identifier: BSD-3-Clause
// hipBLASLt BF16 TN matmul epilogues. The caller owns all device memory.
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <memory>
#include <vector>
#include <map>
#include <tuple>

namespace {
namespace ext = hipblaslt_ext;
struct Plan {
    hipblasLtHandle_t handle{};
    hipblasLtMatmulDesc_t desc{};
    hipblasLtMatrixLayout_t a{}, b{}, d{};
    hipblasLtMatmulAlgo_t algo{};
    bool ready = false;
    ~Plan() {
        if (d) hipblasLtMatrixLayoutDestroy(d);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (desc) hipblasLtMatmulDescDestroy(desc);
        if (handle) hipblasLtDestroy(handle);
    }
    template<class T>
    bool set(hipblasLtMatmulDescAttributes_t attr, T value) {
        return hipblasLtMatmulDescSetAttribute(desc, attr, &value, sizeof(T)) == HIPBLAS_STATUS_SUCCESS;
    }
    int run(int rows, int out, int inner, int id, void *x, void *w, void *bias,
            void *y, void *aux, hipStream_t stream) {
        const float alpha = 1, beta = 0;
        if (!ready) {
            if (hipblasLtCreate(&handle) ||
                hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) ||
                hipblasLtMatrixLayoutCreate(&a, HIP_R_16BF, inner, out, inner) ||
                hipblasLtMatrixLayoutCreate(&b, HIP_R_16BF, inner, rows, inner) ||
                hipblasLtMatrixLayoutCreate(&d, HIP_R_16BF, out, rows, out)) return -1;
            auto ep = id < 0 ? HIPBLASLT_EPILOGUE_BIAS : aux ? HIPBLASLT_EPILOGUE_GELU_AUX_BIAS : HIPBLASLT_EPILOGUE_GELU_BIAS;
            if (!set(HIPBLASLT_MATMUL_DESC_TRANSA, HIPBLAS_OP_T) ||
                !set(HIPBLASLT_MATMUL_DESC_EPILOGUE, ep) ||
                (aux && !set(HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, int64_t(out)))) return -2;
        }
        if (!set(HIPBLASLT_MATMUL_DESC_BIAS_POINTER, bias) ||
            (aux && !set(HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, aux))) return -3;
        if (!ready) {
            std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
            std::vector<int> ids{id < 0 ? -id : id};
            if (ext::getAlgosFromIndex(handle, ids, candidates) || candidates.size()!=1) return -4;
            algo = candidates.front().algo;
            size_t bytes = 0;
            if (ext::matmulIsAlgoSupported(handle, desc, &alpha, a, b, &beta, d, d, algo, bytes)
                || bytes != 0) return -5;
            ready = true;
        }
        return int(hipblasLtMatmul(handle, desc, &alpha, w, a, x, b, &beta, y, d, y, d,
                                  &algo, nullptr, 0, stream));
    }
};
}
extern "C" int gelu_lt(int rows, int out, int inner, int id, void *x, void *w,
                       void *bias, void *y, void *aux, void *stream) noexcept {
    try {
        int device;
        if (hipGetDevice(&device) != hipSuccess) return -6;
        using Key = std::tuple<int,int,int,int,int,bool>;
        thread_local std::map<Key, std::unique_ptr<Plan>> plans;
        Key key{device, rows, out, inner, id, aux != nullptr};
        auto &p = plans[key];
        if (!p) p = std::make_unique<Plan>();
        int status = p->run(rows, out, inner, id, x, w, bias, y, aux, (hipStream_t)stream);
        if (status) plans.erase(key);
        return status;
    } catch (...) { return -7; }
}
