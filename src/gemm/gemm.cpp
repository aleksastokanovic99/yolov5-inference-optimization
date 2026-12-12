#include "gemm.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstring>

namespace {

void zero(float* C, int N) { std::memset(C, 0, sizeof(float) * N * N); }

// Block sizes for the AVX2 versions (floats).
//   KC x NC block of B = 256 x 256 x 4 B = 256 KiB -> fits the 512 KiB L2 of a Zen 1 core.
//   One micro-kernel streams a KC x 16 slice of B = 16 KiB -> fits the 32 KiB L1D.
constexpr int KC = 256;
constexpr int NC = 256;
constexpr int MR = 4;   // micro-kernel rows    (4 rows of A broadcast)
constexpr int NR = 16;  // micro-kernel columns (2 YMM registers of 8 floats)

// C[i..i+3][j..j+15] += A[i..i+3][k0..k1) * B[k0..k1)[j..j+15]
// 8 accumulators + 2 B vectors + 1 broadcast = 11 of the 16 YMM registers.
inline void microKernel4x16(const float* A, const float* B, float* C, int N, int i, int j,
                            int k0, int k1) {
    float* c0 = C + (i + 0) * N + j;
    float* c1 = C + (i + 1) * N + j;
    float* c2 = C + (i + 2) * N + j;
    float* c3 = C + (i + 3) * N + j;

    // Load the C tile once, accumulate in registers for the whole k range, store once
    __m256 c00 = _mm256_loadu_ps(c0), c01 = _mm256_loadu_ps(c0 + 8);
    __m256 c10 = _mm256_loadu_ps(c1), c11 = _mm256_loadu_ps(c1 + 8);
    __m256 c20 = _mm256_loadu_ps(c2), c21 = _mm256_loadu_ps(c2 + 8);
    __m256 c30 = _mm256_loadu_ps(c3), c31 = _mm256_loadu_ps(c3 + 8);

    const float* a0 = A + (i + 0) * N;
    const float* a1 = A + (i + 1) * N;
    const float* a2 = A + (i + 2) * N;
    const float* a3 = A + (i + 3) * N;

    for (int k = k0; k < k1; ++k) {
        const float* b = B + k * N + j;
        const __m256 b0 = _mm256_loadu_ps(b);      // B[k][j..j+7]
        const __m256 b1 = _mm256_loadu_ps(b + 8);  // B[k][j+8..j+15]

        __m256 a = _mm256_broadcast_ss(a0 + k);    // A[i][k] in all 8 lanes
        c00 = _mm256_fmadd_ps(a, b0, c00);         // c += a * b, one instruction (FMA)
        c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(a1 + k);
        c10 = _mm256_fmadd_ps(a, b0, c10);
        c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(a2 + k);
        c20 = _mm256_fmadd_ps(a, b0, c20);
        c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(a3 + k);
        c30 = _mm256_fmadd_ps(a, b0, c30);
        c31 = _mm256_fmadd_ps(a, b1, c31);
    }

    _mm256_storeu_ps(c0, c00); _mm256_storeu_ps(c0 + 8, c01);
    _mm256_storeu_ps(c1, c10); _mm256_storeu_ps(c1 + 8, c11);
    _mm256_storeu_ps(c2, c20); _mm256_storeu_ps(c2 + 8, c21);
    _mm256_storeu_ps(c3, c30); _mm256_storeu_ps(c3 + 8, c31);
}

// Blocked loop nest for rows [iBegin, iEnd) of C
void avx2Rows(const float* A, const float* B, float* C, int N, int iBegin, int iEnd) {
    for (int kk = 0; kk < N; kk += KC) {
        const int kEnd = std::min(kk + KC, N);
        for (int jj = 0; jj < N; jj += NC) {
            const int jEnd = std::min(jj + NC, N);
            for (int i = iBegin; i < iEnd; i += MR) {
                for (int j = jj; j < jEnd; j += NR) {
                    microKernel4x16(A, B, C, N, i, j, kk, kEnd);
                }
            }
        }
    }
}

}  // namespace

void gemmNaive(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];  // B: jumps N floats every iteration
            }
            C[i * N + j] = sum;
        }
    }
}

void gemmReorder(const float* A, const float* B, float* C, int N) {
    zero(C, N);
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            const float a = A[i * N + k];        // constant for the inner loop
            const float* b = B + k * N;          // row k of B: contiguous
            float* c = C + i * N;                // row i of C: contiguous
            for (int j = 0; j < N; ++j) {
                c[j] += a * b[j];
            }
        }
    }
}

void gemmTiled(const float* A, const float* B, float* C, int N) {
    // 64 x 64 floats = 16 KiB per tile; the A, B and C tiles together (48 KiB) live in L1/L2
    constexpr int BLOCK = 64;
    zero(C, N);
    for (int ii = 0; ii < N; ii += BLOCK) {
        for (int kk = 0; kk < N; kk += BLOCK) {
            for (int jj = 0; jj < N; jj += BLOCK) {
                // i-k-j inside the tile, same as gemmReorder
                for (int i = ii; i < ii + BLOCK; ++i) {
                    for (int k = kk; k < kk + BLOCK; ++k) {
                        const float a = A[i * N + k];
                        const float* b = B + k * N + jj;
                        float* c = C + i * N + jj;
                        for (int j = 0; j < BLOCK; ++j) {
                            c[j] += a * b[j];
                        }
                    }
                }
            }
        }
    }
}

void gemmAvx2(const float* A, const float* B, float* C, int N) {
    zero(C, N);
    avx2Rows(A, B, C, N, 0, N);
}

void gemmAvx2OpenMP(const float* A, const float* B, float* C, int N) {
    zero(C, N);
    // Each thread owns a band of 64 rows of C: no two threads write the same memory.
    constexpr int ROWS = 64;
#pragma omp parallel for schedule(static)
    for (int i0 = 0; i0 < N; i0 += ROWS) {
        avx2Rows(A, B, C, N, i0, std::min(i0 + ROWS, N));
    }
}
