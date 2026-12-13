// GEMM benchmark: runs every optimization step on the same N x N matrices,
// checks the result against a double-precision reference and reports GFLOPS.
//
// Usage: ./gemm_bench [N=1024] [reps=3] [--csv results/gemm.csv]
// Threads for the OpenMP / OpenBLAS variants: OMP_NUM_THREADS / OPENBLAS_NUM_THREADS.

#include "gemm.hpp"

#ifdef HAVE_OPENBLAS
#include <cblas.h>
#endif
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using GemmFn = std::function<void(const float*, const float*, float*, int)>;

struct Variant {
    const char* name;
    GemmFn fn;
    bool multiThreaded;
};

// Reference in double precision, i-k-j order (fast enough for N=1024 and more accurate
// than any float variant, so it is a fair yardstick for all of them)
std::vector<double> reference(const std::vector<float>& A, const std::vector<float>& B, int N) {
    std::vector<double> C(static_cast<size_t>(N) * N, 0.0);
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k) {
            const double a = A[i * N + k];
            for (int j = 0; j < N; ++j) C[i * N + j] += a * B[k * N + j];
        }
    return C;
}

// Max error relative to the largest |C| entry (sums of N products -> some float error is expected)
double maxRelError(const std::vector<float>& C, const std::vector<double>& ref) {
    double maxErr = 0.0, maxRef = 0.0;
    for (size_t i = 0; i < C.size(); ++i) {
        maxErr = std::max(maxErr, std::abs(C[i] - ref[i]));
        maxRef = std::max(maxRef, std::abs(ref[i]));
    }
    return maxErr / maxRef;
}

}  // namespace

int main(int argc, char* argv[]) {
    int N = 1024, reps = 3;
    std::string csv;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) csv = argv[++i];
        else positional.push_back(argv[i]);
    }
    if (positional.size() > 0) N = std::stoi(positional[0]);
    if (positional.size() > 1) reps = std::stoi(positional[1]);
    if (N % 64 != 0) {
        std::fprintf(stderr, "N must be a multiple of 64\n");
        return 1;
    }

    // Random inputs in [-1, 1]
    const size_t count = static_cast<size_t>(N) * N;
    std::vector<float> A(count), B(count), C(count);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : A) x = dist(rng);
    for (auto& x : B) x = dist(rng);

    std::printf("Computing double-precision reference (N=%d)...\n", N);
    const auto ref = reference(A, B, N);

    std::vector<Variant> variants = {
        {"naive (i-j-k)", gemmNaive, false},
        {"reorder (i-k-j)", gemmReorder, false},
        {"tiled 64x64", gemmTiled, false},
        {"AVX2+FMA 4x16", gemmAvx2, false},
        {"AVX2 + packed B", gemmAvx2Packed, false},
        {"packed + OpenMP", gemmAvx2OpenMP, true},
    };
#ifdef HAVE_OPENBLAS
    variants.push_back({"OpenBLAS sgemm",
                        [](const float* a, const float* b, float* c, int n) {
                            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f,
                                        a, n, b, n, 0.0f, c, n);
                        },
                        true});
#endif

    const double flops = 2.0 * N * N * N;  // N^3 multiply-adds
    const int threads = omp_get_max_threads();
    std::printf("N=%d, reps=%d (best of), OpenMP threads=%d\n\n", N, reps, threads);
    std::printf("%-18s %10s %9s %9s %11s\n", "variant", "time ms", "GFLOPS", "speedup", "rel. error");

    std::ofstream out;
    if (!csv.empty()) {
        out.open(csv);
        out << "variant,N,threads,time_ms,gflops,speedup_vs_naive,rel_error\n";
    }

    double naiveMs = 0.0;
    for (const auto& v : variants) {
        double best = 1e30;
        // Naive (always first) is slow and very stable - one run is enough
        const int runs = (&v == &variants.front()) ? 1 : reps;
        for (int r = 0; r < runs; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            v.fn(A.data(), B.data(), C.data(), N);
            const auto t1 = std::chrono::steady_clock::now();
            best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        if (naiveMs == 0.0) naiveMs = best;
        const double gflops = flops / (best * 1e6);
        const double err = maxRelError(C, ref);
        std::printf("%-18s %10.1f %9.2f %8.1fx %11.2e%s\n", v.name, best, gflops, naiveMs / best, err,
                    err > 1e-4 ? "  <-- WRONG" : "");
        if (out) {
            out << v.name << "," << N << "," << (v.multiThreaded ? threads : 1) << "," << best << ","
                << gflops << "," << naiveMs / best << "," << err << "\n";
        }
    }
    return 0;
}
