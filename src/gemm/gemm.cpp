#include "gemm.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace {

void zero(float* C, int N) { std::memset(C, 0, sizeof(float) * N * N); }

// Block sizes for the AVX2 versions (floats).
//   KC x NC block of B = 256 x 256 x 4 B = 256 KiB -> fits the 512 KiB L2 of a Zen 1 core.
//   One micro-kernel streams a KC x 16 slice of B = 16 KiB -> fits the 32 KiB L1D.
constexpr int KC = 256;
constexpr int NC = 256;
constexpr int MR = 4;   // micro-kernel rows    (4 rows of A broadcast)
constexpr int NR = 16;  // micro-kernel columns (2 YMM registers of 8 floats)

// C[0..3][0..15] += A[0..3][0..kc) * B[0..kc)[0..15]
//   a: first row of the A sliver (row stride lda), b: first row of the B sliver (row stride ldb)
//   c: top-left of the C tile (row stride ldc)
// Unpacked B: ldb = N. Packed B: ldb = 16 (the sliver is one contiguous KC x 16 panel).
// 8 accumulators + 2 B vectors + 1 broadcast = 11 of the 16 YMM registers.
inline void microKernel4x16(const float* a, int lda, const float* b, int ldb, float* c, int ldc,
                            int kc) {
    float* c0 = c;
    float* c1 = c + ldc;
    float* c2 = c + 2 * ldc;
    float* c3 = c + 3 * ldc;

    // Load the C tile once, accumulate in registers for the whole k range, store once
    __m256 c00 = _mm256_loadu_ps(c0), c01 = _mm256_loadu_ps(c0 + 8);
    __m256 c10 = _mm256_loadu_ps(c1), c11 = _mm256_loadu_ps(c1 + 8);
    __m256 c20 = _mm256_loadu_ps(c2), c21 = _mm256_loadu_ps(c2 + 8);
    __m256 c30 = _mm256_loadu_ps(c3), c31 = _mm256_loadu_ps(c3 + 8);

    const float* a0 = a;
    const float* a1 = a + lda;
    const float* a2 = a + 2 * lda;
    const float* a3 = a + 3 * lda;

    for (int k = 0; k < kc; ++k) {
        const __m256 b0 = _mm256_loadu_ps(b);      // B[k][j..j+7]
        const __m256 b1 = _mm256_loadu_ps(b + 8);  // B[k][j+8..j+15]
        b += ldb;

        __m256 av = _mm256_broadcast_ss(a0 + k);   // A[i][k] in all 8 lanes
        c00 = _mm256_fmadd_ps(av, b0, c00);        // c += a * b, one instruction (FMA)
        c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a1 + k);
        c10 = _mm256_fmadd_ps(av, b0, c10);
        c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(a2 + k);
        c20 = _mm256_fmadd_ps(av, b0, c20);
        c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(a3 + k);
        c30 = _mm256_fmadd_ps(av, b0, c30);
        c31 = _mm256_fmadd_ps(av, b1, c31);
    }

    _mm256_storeu_ps(c0, c00); _mm256_storeu_ps(c0 + 8, c01);
    _mm256_storeu_ps(c1, c10); _mm256_storeu_ps(c1 + 8, c11);
    _mm256_storeu_ps(c2, c20); _mm256_storeu_ps(c2 + 8, c21);
    _mm256_storeu_ps(c3, c30); _mm256_storeu_ps(c3 + 8, c31);
}

// Copy the B block [kk, kk+kc) x [jj, jj+nc) into Bp as consecutive KC x 16 panels:
//   panel p holds columns jj+16p .. jj+16p+15, row after row (16 contiguous floats per k).
// The micro-kernel then reads Bp strictly sequentially instead of jumping N floats per k.
void packB(const float* B, int N, int kk, int kc, int jj, int nc, float* Bp) {
    for (int p = 0; p < nc / NR; ++p) {
        const float* src = B + kk * N + jj + p * NR;
        float* dst = Bp + p * kc * NR;
        for (int k = 0; k < kc; ++k) {
            std::memcpy(dst + k * NR, src + k * N, NR * sizeof(float));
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
    for (int kk = 0; kk < N; kk += KC) {
        const int kc = std::min(KC, N - kk);
        for (int jj = 0; jj < N; jj += NC) {
            const int nc = std::min(NC, N - jj);
            for (int i = 0; i < N; i += MR) {
                for (int j = jj; j < jj + nc; j += NR) {
                    // B read in place: consecutive k rows are N floats apart
                    microKernel4x16(A + i * N + kk, N, B + kk * N + j, N, C + i * N + j, N, kc);
                }
            }
        }
    }
}

void gemmAvx2Packed(const float* A, const float* B, float* C, int N) {
    zero(C, N);
    std::vector<float> Bp(KC * NC);
    for (int kk = 0; kk < N; kk += KC) {
        const int kc = std::min(KC, N - kk);
        for (int jj = 0; jj < N; jj += NC) {
            const int nc = std::min(NC, N - jj);
            packB(B, N, kk, kc, jj, nc, Bp.data());  // cost O(kc*nc), reused N/4 times below
            for (int i = 0; i < N; i += MR) {
                for (int j = jj; j < jj + nc; j += NR) {
                    const float* panel = Bp.data() + (j - jj) * kc;  // panel (j-jj)/16, KC*16 floats each
                    microKernel4x16(A + i * N + kk, N, panel, NR, C + i * N + j, N, kc);
                }
            }
        }
    }
}

void gemmAvx2OpenMP(const float* A, const float* B, float* C, int N) {
    zero(C, N);
#pragma omp parallel
    {
        // Every thread packs its OWN copy of each B block (6x the packing work, which is
        // O(N^2) vs O(N^3) compute) instead of sharing one buffer. Sharing needed two
        // barriers per block and bounced cache lines between the two CCX clusters of
        // Zen 1 - measured slower with 6 threads than with 3.
        std::vector<float> Bp(KC * NC);
        for (int kk = 0; kk < N; kk += KC) {
            const int kc = std::min(KC, N - kk);
            for (int jj = 0; jj < N; jj += NC) {
                const int nc = std::min(NC, N - jj);
                packB(B, N, kk, kc, jj, nc, Bp.data());

                // static schedule + same trip count -> every thread gets the SAME rows of C
                // in every block, so no barrier is needed between blocks (nowait)
#pragma omp for schedule(static) nowait
                for (int i = 0; i < N; i += MR) {
                    for (int j = jj; j < jj + nc; j += NR) {
                        const float* panel = Bp.data() + (j - jj) * kc;
                        microKernel4x16(A + i * N + kk, N, panel, NR, C + i * N + j, N, kc);
                    }
                }
            }
        }
    }
}
