#pragma once

// Single-precision GEMM, C = A * B, square N x N matrices, row-major.
// Each function is one optimization step; all of them overwrite C.
//
// The tiled / AVX2 / OpenMP versions require N to be a multiple of 64
// (no edge handling - keeps the kernels readable).

// 1. Textbook i-j-k. Inner loop walks B down a column: stride N floats -> a cache miss
//    on almost every access, and the k-reduction cannot be vectorized without -ffast-math.
void gemmNaive(const float* A, const float* B, float* C, int N);

// 2. i-k-j. Inner loop walks B and C along a row: contiguous, so every cache line is fully
//    used and the compiler auto-vectorizes it (no reduction, just C[j] += a * B[j]).
void gemmReorder(const float* A, const float* B, float* C, int N);

// 3. Cache tiling (blocking) on top of i-k-j: work on BLOCK x BLOCK tiles so the B tile
//    is reused from cache instead of being streamed from RAM for every row of A.
void gemmTiled(const float* A, const float* B, float* C, int N);

// 4. AVX2 + FMA intrinsics: a 4x16 register-blocked micro-kernel (8 YMM accumulators)
//    inside a cache-blocked loop nest. Each loaded B vector is reused for 4 rows of A.
void gemmAvx2(const float* A, const float* B, float* C, int N);

// 5. Same kernel, but each KC x NC block of B is first copied ("packed") into contiguous
//    KC x 16 panels. Fixes cache-set aliasing when N is a power of two (B rows 4 KiB apart
//    all map to the same L1 set) and makes the kernel's B reads purely sequential.
void gemmAvx2Packed(const float* A, const float* B, float* C, int N);

// 6. Packed kernel + OpenMP: threads pack each B block together, then split the rows of C
//    (no shared writes -> no locks; two barriers per block).
void gemmAvx2OpenMP(const float* A, const float* B, float* C, int N);
