#define TRIPWIRE_BUILDING_DLL
#include "tripwire_slm.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace {

// ---------------------------------------------------------------------------
// Constants & GGUF v3 Definitions
// ---------------------------------------------------------------------------

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF" little-endian
constexpr uint32_t kGgufVersion = 3u;
constexpr size_t kGgufAlignment = 32;

constexpr uint32_t kGgufTypeUint32 = 4;
constexpr uint32_t kGgufTypeFloat32 = 6;
constexpr uint32_t kGgufTypeBool = 7;
constexpr uint32_t kGgufTypeString = 8;
constexpr uint32_t kGgufTypeArray = 9;

constexpr uint32_t kGgmlTypeF32 = 0;
constexpr uint32_t kGgmlTypeQ4_0 = 2;

#pragma pack(push, 1)
struct Q4Block {
    uint16_t d;
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(Q4Block) == 18, "Q4Block must be 18 bytes");

// ---------------------------------------------------------------------------
// FP16 <-> FP32 Conversion & LUT
// ---------------------------------------------------------------------------

float f16_to_f32_scalar(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(float));
    return res;
}

uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(uint32_t));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t rounded = mant + 0x1000u;
    if (rounded & 0x800000u) {
        rounded = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

struct F16Lut {
    float table[65536];
    F16Lut() {
        for (uint32_t i = 0; i < 65536; ++i) {
            table[i] = f16_to_f32_scalar(static_cast<uint16_t>(i));
        }
    }
};

const F16Lut g_f16_lut;

inline float f16_to_f32(uint16_t h) {
    return g_f16_lut.table[h];
}

// ---------------------------------------------------------------------------
// Q4_0 Quantize & Dequantize
// ---------------------------------------------------------------------------

void quantize_q4_0_block(const float* src32, Q4Block* dst) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = std::fabs(src32[i]);
        if (a > amax) amax = a;
    }
    float d = amax / 7.0f;
    if (d < 1e-12f) {
        dst->d = 0;
        std::memset(dst->qs, 0x88, 16);
        return;
    }
    uint16_t d16 = f32_to_f16(d);
    float d_actual = f16_to_f32(d16);
    if (d_actual <= 0.0f) {
        dst->d = 0;
        std::memset(dst->qs, 0x88, 16);
        return;
    }
    dst->d = d16;
    float inv_d = 1.0f / d_actual;
    for (int j = 0; j < 16; ++j) {
        int q0 = static_cast<int>(std::lround(src32[j] * inv_d)) + 8;
        int q1 = static_cast<int>(std::lround(src32[j + 16] * inv_d)) + 8;
        q0 = std::max(0, std::min(15, q0));
        q1 = std::max(0, std::min(15, q1));
        dst->qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
}

inline void dequantize_q4_0_block(const Q4Block& blk, float* dst32) {
    const float d = f16_to_f32(blk.d);
#ifdef __AVX2__
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
    const __m256i mask_lo = _mm256_set1_epi32(0x0F);
    const __m256i bias = _mm256_set1_epi32(8);
    const __m256 vd = _mm256_set1_ps(d);

    // Lower 8 bytes -> lo[0..7] and hi[16..23]
    __m256i b0 = _mm256_cvtepu8_epi32(bytes);
    __m256i lo0 = _mm256_sub_epi32(_mm256_and_si256(b0, mask_lo), bias);
    __m256i hi0 = _mm256_sub_epi32(_mm256_srli_epi32(b0, 4), bias);
    _mm256_storeu_ps(dst32 + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(lo0), vd));
    _mm256_storeu_ps(dst32 + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(hi0), vd));

    // Upper 8 bytes -> lo[8..15] and hi[24..31]
    __m128i bytes_hi = _mm_srli_si128(bytes, 8);
    __m256i b1 = _mm256_cvtepu8_epi32(bytes_hi);
    __m256i lo1 = _mm256_sub_epi32(_mm256_and_si256(b1, mask_lo), bias);
    __m256i hi1 = _mm256_sub_epi32(_mm256_srli_epi32(b1, 4), bias);
    _mm256_storeu_ps(dst32 + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(lo1), vd));
    _mm256_storeu_ps(dst32 + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(hi1), vd));
#else
    for (int j = 0; j < 16; ++j) {
        uint8_t byte = blk.qs[j];
        int q0 = static_cast<int>(byte & 0x0F) - 8;
        int q1 = static_cast<int>(byte >> 4) - 8;
        dst32[j] = static_cast<float>(q0) * d;
        dst32[j + 16] = static_cast<float>(q1) * d;
    }
#endif
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG
// ---------------------------------------------------------------------------

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t s) : state(s ? s : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float next_unit() {
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
    float next_normal() {
        // Approximate N(0, 1) via sum of 4 uniforms minus 2, scaled by sqrt(3)
        float s = next_unit() + next_unit() + next_unit() + next_unit() - 2.0f;
        return s * 1.7320508f;
    }
};

// ---------------------------------------------------------------------------
// Self-Written SHA-256
// ---------------------------------------------------------------------------

std::vector<uint8_t> sha256_bytes(const uint8_t* data, size_t len) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    size_t padded_len = ((len + 9 + 63) / 64) * 64;
    std::vector<uint8_t> buf(padded_len, 0);
    if (len > 0) std::memcpy(buf.data(), data, len);
    buf[len] = 0x80;
    for (int i = 0; i < 8; ++i) {
        buf[padded_len - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
    }
    for (size_t off = 0; off < padded_len; off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(buf[off + i * 4]) << 24) |
                   (static_cast<uint32_t>(buf[off + i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(buf[off + i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(buf[off + i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    std::vector<uint8_t> digest(32);
    for (int i = 0; i < 8; ++i) {
        digest[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        digest[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        digest[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        digest[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return digest;
}

// ---------------------------------------------------------------------------
// Persistent Thread Pool
// ---------------------------------------------------------------------------

class ThreadPool {
public:
    explicit ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        for (int i = 1; i < n_threads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int num_threads() const { return n_threads_; }

    template <typename Fn>
    void parallel_for(int count, Fn&& fn) {
        if (count <= 0) return;
        if (n_threads_ == 1 || count == 1) {
            fn(0, 0, count);
            return;
        }
        int active = std::min(n_threads_, count);
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = [&](int tid) {
                int start = (count * tid) / active;
                int end = (count * (tid + 1)) / active;
                if (start < end) {
                    fn(tid, start, end);
                }
            };
            active_workers_ = active - 1;
            remaining_.store(active - 1, std::memory_order_release);
            ++gen_;
        }
        cv_work_.notify_all();

        // Main thread runs tid = 0
        task_(0);

        if (active > 1) {
            std::unique_lock<std::mutex> lk(mu_done_);
            cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            std::function<void(int)> local_task;
            bool run = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return gen_ != seen_gen; });
                seen_gen = gen_;
                if (stop_) return;
                if (tid <= active_workers_) {
                    local_task = task_;
                    run = true;
                }
            }
            if (run) {
                local_task(tid);
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu_done_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::mutex mu_done_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void(int)> task_;
    uint64_t gen_ = 0;
    int active_workers_ = 0;
    std::atomic<int> remaining_{0};
    bool stop_ = false;
};

// ---------------------------------------------------------------------------
// Matrix & LoRA Data Structures
// ---------------------------------------------------------------------------

struct Q4Matrix {
    uint32_t ne0 = 0;  // in_dim (contiguous, divisible by 32)
    uint32_t ne1 = 0;  // out_dim (rows)
    std::vector<Q4Block> blocks;

    size_t blocks_per_row() const { return static_cast<size_t>(ne0) / 32; }
};

struct LoraAdapter {
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    int32_t rank = 0;
    float alpha = 64.0f;
    std::vector<float> A;     // [rank, in_dim]
    std::vector<float> B;     // [out_dim, rank]
    std::vector<float> gA;    // grad A
    std::vector<float> gB;    // grad B
    std::vector<float> mA;    // AdamW m for A
    std::vector<float> vA;    // AdamW v for A
    std::vector<float> mB;    // AdamW m for B
    std::vector<float> vB;    // AdamW v for B

    void allocate(uint32_t in_d, uint32_t out_d, int32_t r, float a) {
        in_dim = in_d;
        out_dim = out_d;
        rank = r;
        alpha = a;
        size_t szA = static_cast<size_t>(r) * in_d;
        size_t szB = static_cast<size_t>(out_d) * r;
        A.assign(szA, 0.0f);
        B.assign(szB, 0.0f);
        gA.assign(szA, 0.0f);
        gB.assign(szB, 0.0f);
        mA.assign(szA, 0.0f);
        vA.assign(szA, 0.0f);
        mB.assign(szB, 0.0f);
        vB.assign(szB, 0.0f);
    }

    void zero_grad() {
        std::fill(gA.begin(), gA.end(), 0.0f);
        std::fill(gB.begin(), gB.end(), 0.0f);
    }
};

struct LayerWeights {
    std::vector<float> attn_norm;
    Q4Matrix wq;
    Q4Matrix wk;
    Q4Matrix wv;
    Q4Matrix wo;
    std::vector<float> ffn_norm;
    Q4Matrix wgate;
    Q4Matrix wup;
    Q4Matrix wdown;

    LoraAdapter lora_q;
    LoraAdapter lora_k;
    LoraAdapter lora_v;
    LoraAdapter lora_o;
};

// ---------------------------------------------------------------------------
// Fast AVX2 + Scalar Q4_0 GEMM / GEMV Kernels
// ---------------------------------------------------------------------------

void q4_gemv_row_dot(
    const Q4Block* row_blocks,
    size_t n_blocks,
    const float* x,
    float& out_sum
) {
#ifdef __AVX2__
    const __m256i mask_lo = _mm256_set1_epi32(0x0F);
    const __m256i bias = _mm256_set1_epi32(8);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = f16_to_f32(row_blocks[b].d);
        const __m256 vd = _mm256_set1_ps(d);
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_blocks[b].qs));
        const float* xp = x + b * 32;

        __m256i b0 = _mm256_cvtepu8_epi32(bytes);
        __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b0, mask_lo), bias)), vd);
        __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b0, 4), bias)), vd);

        __m128i bytes_hi = _mm_srli_si128(bytes, 8);
        __m256i b1 = _mm256_cvtepu8_epi32(bytes_hi);
        __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b1, mask_lo), bias)), vd);
        __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b1, 4), bias)), vd);

        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc1);
        acc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), acc2);
        acc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), acc3);
    }

    __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 s128 = _mm_add_ps(lo, hi);
    s128 = _mm_hadd_ps(s128, s128);
    s128 = _mm_hadd_ps(s128, s128);
    out_sum = _mm_cvtss_f32(s128);
#else
    float sum = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = f16_to_f32(row_blocks[b].d);
        const uint8_t* qs = row_blocks[b].qs;
        const float* xp = x + b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            int q0 = static_cast<int>(qs[j] & 0x0F) - 8;
            int q1 = static_cast<int>(qs[j] >> 4) - 8;
            bsum += static_cast<float>(q0) * xp[j] + static_cast<float>(q1) * xp[j + 16];
        }
        sum += bsum * d;
    }
    out_sum = sum;
#endif
}

inline float hsum_m256(__m256 v) {
#ifdef __AVX2__
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
#else
    (void)v;
    return 0.0f;
#endif
}

// Y[T, out] = X[T, in] @ W^T
void q4_matmul_forward(
    ThreadPool& pool,
    const Q4Matrix& W,
    const float* X,
    float* Y,
    int T
) {
    const int out_dim = static_cast<int>(W.ne1);
    const int in_dim = static_cast<int>(W.ne0);
    const size_t n_blocks = W.blocks_per_row();

    if (T == 1) {
        pool.parallel_for(out_dim, [&](int, int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                q4_gemv_row_dot(W.blocks.data() + static_cast<size_t>(r) * n_blocks, n_blocks, X, Y[r]);
            }
        });
        return;
    }

    // Batched T > 1: tile 8 tokens at once to amortize Q4_0 unpacking 8x
    pool.parallel_for(out_dim, [&](int, int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const Q4Block* row_blk = W.blocks.data() + static_cast<size_t>(r) * n_blocks;
            int t = 0;
            for (; t + 8 <= T; t += 8) {
                const float* xs[8];
                for (int k = 0; k < 8; ++k) {
                    xs[k] = X + static_cast<size_t>(t + k) * in_dim;
                }
#ifdef __AVX2__
                const __m256i mask_lo = _mm256_set1_epi32(0x0F);
                const __m256i bias = _mm256_set1_epi32(8);
                __m256 acc[8];
                for (int k = 0; k < 8; ++k) acc[k] = _mm256_setzero_ps();

                for (size_t b = 0; b < n_blocks; ++b) {
                    const float d = f16_to_f32(row_blk[b].d);
                    const __m256 vd = _mm256_set1_ps(d);
                    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_blk[b].qs));
                    const size_t off = b * 32;

                    __m256i b0 = _mm256_cvtepu8_epi32(bytes);
                    __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b0, mask_lo), bias)), vd);
                    __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b0, 4), bias)), vd);
                    __m128i bytes_hi = _mm_srli_si128(bytes, 8);
                    __m256i b1 = _mm256_cvtepu8_epi32(bytes_hi);
                    __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b1, mask_lo), bias)), vd);
                    __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b1, 4), bias)), vd);

                    for (int k = 0; k < 8; ++k) {
                        const float* xk = xs[k] + off;
                        acc[k] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xk + 0), acc[k]);
                        acc[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xk + 8), acc[k]);
                        acc[k] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xk + 16), acc[k]);
                        acc[k] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xk + 24), acc[k]);
                    }
                }
                for (int k = 0; k < 8; ++k) {
                    Y[static_cast<size_t>(t + k) * out_dim + r] = hsum_m256(acc[k]);
                }
#else
                float sums[8] = {0};
                for (size_t b = 0; b < n_blocks; ++b) {
                    float w[32];
                    dequantize_q4_0_block(row_blk[b], w);
                    size_t off = b * 32;
                    for (int k = 0; k < 32; ++k) {
                        float wk = w[k];
                        for (int m = 0; m < 8; ++m) sums[m] += wk * xs[m][off + k];
                    }
                }
                for (int m = 0; m < 8; ++m) {
                    Y[static_cast<size_t>(t + m) * out_dim + r] = sums[m];
                }
#endif
            }
            for (; t < T; ++t) {
                q4_gemv_row_dot(row_blk, n_blocks, X + static_cast<size_t>(t) * in_dim,
                                Y[static_cast<size_t>(t) * out_dim + r]);
            }
        }
    });
}

// dX[T, in] += dY[T, out] @ W
void q4_matmul_backward_dx(
    ThreadPool& pool,
    const Q4Matrix& W,
    const float* dY,
    float* dX,
    int T,
    std::vector<std::vector<float>>& thread_scratch
) {
    const int out_dim = static_cast<int>(W.ne1);
    const int in_dim = static_cast<int>(W.ne0);
    const size_t n_blocks = W.blocks_per_row();
    const int nt = pool.num_threads();
    static constexpr int kTileT = 8;

    if (static_cast<int>(thread_scratch.size()) < nt) {
        thread_scratch.resize(nt);
    }
    for (int tid = 0; tid < nt; ++tid) {
        size_t need = static_cast<size_t>(kTileT + 1) * in_dim;
        if (thread_scratch[tid].size() < need) {
            thread_scratch[tid].resize(need);
        }
    }

    for (int t0 = 0; t0 < T; t0 += kTileT) {
        const int tc = std::min(kTileT, T - t0);
        for (int tid = 0; tid < nt; ++tid) {
            std::fill_n(thread_scratch[tid].data(), static_cast<size_t>(tc) * in_dim, 0.0f);
        }

        pool.parallel_for(out_dim, [&](int tid, int r0, int r1) {
            float* dx_loc = thread_scratch[tid].data();
            float* w_row = dx_loc + static_cast<size_t>(kTileT) * in_dim;
            for (int r = r0; r < r1; ++r) {
                const Q4Block* row_blk = W.blocks.data() + static_cast<size_t>(r) * n_blocks;
                float dy_t[kTileT];
                bool any_nz = false;
                for (int tt = 0; tt < tc; ++tt) {
                    dy_t[tt] = dY[static_cast<size_t>(t0 + tt) * out_dim + r];
                    if (dy_t[tt] != 0.0f) any_nz = true;
                }
                if (!any_nz) continue;

                // Dequantize row once into L1-resident w_row[in_dim]
                for (size_t b = 0; b < n_blocks; ++b) {
                    dequantize_q4_0_block(row_blk[b], w_row + b * 32);
                }

                int tt = 0;
                for (; tt + 4 <= tc; tt += 4) {
                    float* d0 = dx_loc + static_cast<size_t>(tt + 0) * in_dim;
                    float* d1 = dx_loc + static_cast<size_t>(tt + 1) * in_dim;
                    float* d2 = dx_loc + static_cast<size_t>(tt + 2) * in_dim;
                    float* d3 = dx_loc + static_cast<size_t>(tt + 3) * in_dim;
                    int k = 0;
#ifdef __AVX2__
                    const __m256 g0 = _mm256_set1_ps(dy_t[tt + 0]);
                    const __m256 g1 = _mm256_set1_ps(dy_t[tt + 1]);
                    const __m256 g2 = _mm256_set1_ps(dy_t[tt + 2]);
                    const __m256 g3 = _mm256_set1_ps(dy_t[tt + 3]);
                    for (; k + 8 <= in_dim; k += 8) {
                        __m256 vw = _mm256_loadu_ps(w_row + k);
                        _mm256_storeu_ps(d0 + k, _mm256_fmadd_ps(g0, vw, _mm256_loadu_ps(d0 + k)));
                        _mm256_storeu_ps(d1 + k, _mm256_fmadd_ps(g1, vw, _mm256_loadu_ps(d1 + k)));
                        _mm256_storeu_ps(d2 + k, _mm256_fmadd_ps(g2, vw, _mm256_loadu_ps(d2 + k)));
                        _mm256_storeu_ps(d3 + k, _mm256_fmadd_ps(g3, vw, _mm256_loadu_ps(d3 + k)));
                    }
#endif
                    const float s0 = dy_t[tt + 0], s1 = dy_t[tt + 1], s2 = dy_t[tt + 2], s3 = dy_t[tt + 3];
                    for (; k < in_dim; ++k) {
                        float wk = w_row[k];
                        d0[k] += s0 * wk;
                        d1[k] += s1 * wk;
                        d2[k] += s2 * wk;
                        d3[k] += s3 * wk;
                    }
                }
                for (; tt < tc; ++tt) {
                    float* dst = dx_loc + static_cast<size_t>(tt) * in_dim;
                    const float s = dy_t[tt];
                    if (s == 0.0f) continue;
                    int k = 0;
#ifdef __AVX2__
                    const __m256 gs = _mm256_set1_ps(s);
                    for (; k + 8 <= in_dim; k += 8) {
                        __m256 vw = _mm256_loadu_ps(w_row + k);
                        _mm256_storeu_ps(dst + k, _mm256_fmadd_ps(gs, vw, _mm256_loadu_ps(dst + k)));
                    }
#endif
                    for (; k < in_dim; ++k) {
                        dst[k] += s * w_row[k];
                    }
                }
            }
        });

        // Reduce thread scratch into dX
        for (int tt = 0; tt < tc; ++tt) {
            float* dst = dX + static_cast<size_t>(t0 + tt) * in_dim;
            for (int tid = 0; tid < nt; ++tid) {
                const float* src = thread_scratch[tid].data() + static_cast<size_t>(tt) * in_dim;
                int k = 0;
#ifdef __AVX2__
                for (; k + 8 <= in_dim; k += 8) {
                    _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(dst + k), _mm256_loadu_ps(src + k)));
                }
#endif
                for (; k < in_dim; ++k) {
                    dst[k] += src[k];
                }
            }
        }
    }
}

void lora_forward_add(
    const LoraAdapter& lora,
    const float* X,
    float* Y,
    int T,
    std::vector<float>& H_out
) {
    if (lora.rank <= 0) return;
    const int r = lora.rank;
    const int in_d = static_cast<int>(lora.in_dim);
    const int out_d = static_cast<int>(lora.out_dim);
    const float scale = lora.alpha / static_cast<float>(r);

    H_out.resize(static_cast<size_t>(T) * r);
    for (int t = 0; t < T; ++t) {
        const float* x = X + static_cast<size_t>(t) * in_d;
        float* h = H_out.data() + static_cast<size_t>(t) * r;
        for (int k = 0; k < r; ++k) {
            const float* ak = lora.A.data() + static_cast<size_t>(k) * in_d;
            float sum = 0.0f;
            int i = 0;
#ifdef __AVX2__
            __m256 acc = _mm256_setzero_ps();
            for (; i + 8 <= in_d; i += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(ak + i), acc);
            }
            sum = hsum_m256(acc);
#endif
            for (; i < in_d; ++i) sum += x[i] * ak[i];
            h[k] = sum;
        }

        float* y = Y + static_cast<size_t>(t) * out_d;
        for (int o = 0; o < out_d; ++o) {
            const float* bo = lora.B.data() + static_cast<size_t>(o) * r;
            float s = 0.0f;
            for (int k = 0; k < r; ++k) {
                s += bo[k] * h[k];
            }
            y[o] += scale * s;
        }
    }
}

void lora_backward_add(
    LoraAdapter& lora,
    const float* X,
    const float* dY,
    float* dX,
    int T,
    const std::vector<float>& H_saved
) {
    if (lora.rank <= 0) return;
    const int r = lora.rank;
    const int in_d = static_cast<int>(lora.in_dim);
    const int out_d = static_cast<int>(lora.out_dim);
    const float scale = lora.alpha / static_cast<float>(r);

    std::vector<float> dH(static_cast<size_t>(T) * r, 0.0f);

    for (int t = 0; t < T; ++t) {
        const float* dy = dY + static_cast<size_t>(t) * out_d;
        const float* h = H_saved.data() + static_cast<size_t>(t) * r;
        float* dh = dH.data() + static_cast<size_t>(t) * r;

        for (int o = 0; o < out_d; ++o) {
            const float g = scale * dy[o];
            if (g == 0.0f) continue;
            const float* bo = lora.B.data() + static_cast<size_t>(o) * r;
            float* gbo = lora.gB.data() + static_cast<size_t>(o) * r;
            for (int k = 0; k < r; ++k) {
                gbo[k] += g * h[k];
                dh[k] += g * bo[k];
            }
        }

        const float* x = X + static_cast<size_t>(t) * in_d;
        float* dx = dX + static_cast<size_t>(t) * in_d;
        for (int k = 0; k < r; ++k) {
            const float dhk = dh[k];
            if (dhk == 0.0f) continue;
            const float* ak = lora.A.data() + static_cast<size_t>(k) * in_d;
            float* gak = lora.gA.data() + static_cast<size_t>(k) * in_d;
            int i = 0;
#ifdef __AVX2__
            __m256 vdhk = _mm256_set1_ps(dhk);
            for (; i + 8 <= in_d; i += 8) {
                __m256 vx = _mm256_loadu_ps(x + i);
                __m256 vak = _mm256_loadu_ps(ak + i);
                _mm256_storeu_ps(gak + i, _mm256_fmadd_ps(vdhk, vx, _mm256_loadu_ps(gak + i)));
                _mm256_storeu_ps(dx + i, _mm256_fmadd_ps(vdhk, vak, _mm256_loadu_ps(dx + i)));
            }
#endif
            for (; i < in_d; ++i) {
                gak[i] += dhk * x[i];
                dx[i] += dhk * ak[i];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// RMSNorm & RoPE
// ---------------------------------------------------------------------------

void rmsnorm_forward(
    const float* x,
    const float* w,
    float* y,
    float* inv_rms_out,
    int T,
    int dim,
    float eps
) {
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * dim;
        float* yt = y + static_cast<size_t>(t) * dim;
        float ss = 0.0f;
        for (int i = 0; i < dim; ++i) ss += xt[i] * xt[i];
        float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
        if (inv_rms_out) inv_rms_out[t] = inv_rms;
        for (int i = 0; i < dim; ++i) yt[i] = xt[i] * inv_rms * w[i];
    }
}

void rmsnorm_backward(
    const float* x,
    const float* w,
    const float* dy,
    const float* inv_rms_in,
    float* dx,
    int T,
    int dim
) {
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * dim;
        const float* dyt = dy + static_cast<size_t>(t) * dim;
        float* dxt = dx + static_cast<size_t>(t) * dim;
        const float inv_rms = inv_rms_in[t];
        float dot_gw_u = 0.0f;
        for (int i = 0; i < dim; ++i) {
            float u = xt[i] * inv_rms;
            float gw = dyt[i] * w[i];
            dot_gw_u += gw * u;
        }
        dot_gw_u /= static_cast<float>(dim);
        for (int i = 0; i < dim; ++i) {
            float u = xt[i] * inv_rms;
            float gw = dyt[i] * w[i];
            dxt[i] += inv_rms * (gw - u * dot_gw_u);
        }
    }
}

void apply_rope_inplace(
    float* vec,
    int n_heads,
    int head_dim,
    int pos,
    float theta,
    bool inverse
) {
    const int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* vh = vec + static_cast<size_t>(h) * head_dim;
        for (int k = 0; k < half; ++k) {
            float freq = 1.0f / std::pow(theta, static_cast<float>(2 * k) / static_cast<float>(head_dim));
            float ang = static_cast<float>(pos) * freq;
            float c = std::cos(ang);
            float s = std::sin(ang);
            if (inverse) s = -s;
            float v0 = vh[2 * k];
            float v1 = vh[2 * k + 1];
            vh[2 * k] = v0 * c - v1 * s;
            vh[2 * k + 1] = v0 * s + v1 * c;
        }
    }
}

// ---------------------------------------------------------------------------
// GGUF v3 Binary Serialization Helpers
// ---------------------------------------------------------------------------

void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_f32(std::ofstream& f, float v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_u8(std::ofstream& f, uint8_t v) { f.write(reinterpret_cast<const char*>(&v), 1); }

void write_gguf_str(std::ofstream& f, const std::string& s) {
    write_u64(f, static_cast<uint64_t>(s.size()));
    if (!s.empty()) f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_kv_str(std::ofstream& f, const std::string& k, const std::string& v) {
    write_gguf_str(f, k);
    write_u32(f, kGgufTypeString);
    write_gguf_str(f, v);
}

void write_kv_u32(std::ofstream& f, const std::string& k, uint32_t v) {
    write_gguf_str(f, k);
    write_u32(f, kGgufTypeUint32);
    write_u32(f, v);
}

void write_kv_f32(std::ofstream& f, const std::string& k, float v) {
    write_gguf_str(f, k);
    write_u32(f, kGgufTypeFloat32);
    write_f32(f, v);
}

void write_kv_bool(std::ofstream& f, const std::string& k, bool v) {
    write_gguf_str(f, k);
    write_u32(f, kGgufTypeBool);
    write_u8(f, v ? 1 : 0);
}

void write_kv_str_array(std::ofstream& f, const std::string& k, const std::vector<std::string>& arr) {
    write_gguf_str(f, k);
    write_u32(f, kGgufTypeArray);
    write_u32(f, kGgufTypeString);
    write_u64(f, static_cast<uint64_t>(arr.size()));
    for (const auto& s : arr) write_gguf_str(f, s);
}

bool read_exact(std::ifstream& f, void* dst, size_t n) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)));
}

bool read_u32(std::ifstream& f, uint32_t& v) { return read_exact(f, &v, 4); }
bool read_u64(std::ifstream& f, uint64_t& v) { return read_exact(f, &v, 8); }
bool read_f32(std::ifstream& f, float& v) { return read_exact(f, &v, 4); }
bool read_u8(std::ifstream& f, uint8_t& v) { return read_exact(f, &v, 1); }

bool read_gguf_str(std::ifstream& f, std::string& s) {
    uint64_t len = 0;
    if (!read_u64(f, len) || len > 16777216ULL) return false;
    s.resize(static_cast<size_t>(len));
    if (len > 0 && !read_exact(f, s.data(), static_cast<size_t>(len))) return false;
    return true;
}

bool skip_gguf_value(std::ifstream& f, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: { uint8_t b; return read_u8(f, b); }
        case 2: case 3: { uint16_t u; return read_exact(f, &u, 2); }
        case 4: case 5: case 6: { uint32_t u; return read_u32(f, u); }
        case 8: { std::string s; return read_gguf_str(f, s); }
        case 9: {
            uint32_t elem_t = 0;
            uint64_t cnt = 0;
            if (!read_u32(f, elem_t) || !read_u64(f, cnt)) return false;
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_gguf_value(f, elem_t)) return false;
            }
            return true;
        }
        case 10: case 11: case 12: { uint64_t u; return read_u64(f, u); }
        default: return false;
    }
}

struct TensorEntry {
    std::string name;
    uint32_t n_dims;
    uint64_t dims[2];
    uint32_t type;
    uint64_t offset;
    size_t byte_size;
    const void* data_ptr;
};

}  // namespace

// ---------------------------------------------------------------------------
// Handle Definition
// ---------------------------------------------------------------------------

struct TripwireSLMHandle {
    TripwireSLMConfig cfg{};
    bool loaded = false;
    bool is_merged = false;
    bool has_lora = false;
    uint64_t adam_step = 0;
    std::string last_error;

    std::unique_ptr<ThreadPool> pool;

    Q4Matrix token_embd;
    std::vector<LayerWeights> layers;
    std::vector<float> output_norm;
    Q4Matrix output;
    LoraAdapter lora_output;

    std::vector<std::string> vocab_tokens;

    // KV Cache for inference
    std::vector<std::vector<float>> k_cache;
    std::vector<std::vector<float>> v_cache;

    // Reusable scratch buffers
    std::vector<std::vector<float>> bwd_scratch;

    TripwireSLMHandle() {
        unsigned int hc = std::thread::hardware_concurrency();
        int nt = hc > 0 ? static_cast<int>(std::min(hc, 16u)) : 4;
        pool = std::make_unique<ThreadPool>(nt);
    }
};

namespace {

void init_q4_matrix_random(
    ThreadPool& pool,
    Q4Matrix& mat,
    uint32_t ne0,
    uint32_t ne1,
    uint64_t seed,
    float scale
) {
    mat.ne0 = ne0;
    mat.ne1 = ne1;
    size_t n_blocks_row = ne0 / 32;
    mat.blocks.resize(static_cast<size_t>(ne1) * n_blocks_row);
    pool.parallel_for(static_cast<int>(ne1), [&](int, int r0, int r1) {
        float buf[32];
        for (int r = r0; r < r1; ++r) {
            Rng row_rng(seed ^ (static_cast<uint64_t>(r + 1) * 0x9E3779B97F4A7C15ULL));
            for (size_t b = 0; b < n_blocks_row; ++b) {
                for (int k = 0; k < 32; ++k) {
                    buf[k] = row_rng.next_normal() * scale;
                }
                quantize_q4_0_block(buf, &mat.blocks[static_cast<size_t>(r) * n_blocks_row + b]);
            }
        }
    });
}

void allocate_model_storage(TripwireSLMHandle* h, const TripwireSLMConfig& cfg) {
    h->cfg = cfg;
    const uint32_t V = static_cast<uint32_t>(cfg.vocab_size);
    const uint32_t D = static_cast<uint32_t>(cfg.hidden_dim);
    const uint32_t I = static_cast<uint32_t>(cfg.intermediate_dim);
    const uint32_t KV = static_cast<uint32_t>(cfg.n_kv_heads * cfg.head_dim);
    const uint32_t Q = static_cast<uint32_t>(cfg.n_heads * cfg.head_dim);

    h->token_embd.ne0 = D;
    h->token_embd.ne1 = V;
    h->token_embd.blocks.resize(static_cast<size_t>(V) * (D / 32));

    h->layers.resize(static_cast<size_t>(cfg.n_layers));
    for (int i = 0; i < cfg.n_layers; ++i) {
        auto& L = h->layers[i];
        L.attn_norm.assign(D, 1.0f);
        L.wq.ne0 = D; L.wq.ne1 = Q; L.wq.blocks.resize(static_cast<size_t>(Q) * (D / 32));
        L.wk.ne0 = D; L.wk.ne1 = KV; L.wk.blocks.resize(static_cast<size_t>(KV) * (D / 32));
        L.wv.ne0 = D; L.wv.ne1 = KV; L.wv.blocks.resize(static_cast<size_t>(KV) * (D / 32));
        L.wo.ne0 = Q; L.wo.ne1 = D; L.wo.blocks.resize(static_cast<size_t>(D) * (Q / 32));
        L.ffn_norm.assign(D, 1.0f);
        L.wgate.ne0 = D; L.wgate.ne1 = I; L.wgate.blocks.resize(static_cast<size_t>(I) * (D / 32));
        L.wup.ne0 = D; L.wup.ne1 = I; L.wup.blocks.resize(static_cast<size_t>(I) * (D / 32));
        L.wdown.ne0 = I; L.wdown.ne1 = D; L.wdown.blocks.resize(static_cast<size_t>(D) * (I / 32));
    }

    h->output_norm.assign(D, 1.0f);
    h->output.ne0 = D;
    h->output.ne1 = V;
    h->output.blocks.resize(static_cast<size_t>(V) * (D / 32));

    h->k_cache.assign(cfg.n_layers, std::vector<float>(static_cast<size_t>(cfg.max_seq_len) * KV, 0.0f));
    h->v_cache.assign(cfg.n_layers, std::vector<float>(static_cast<size_t>(cfg.max_seq_len) * KV, 0.0f));
}

bool write_gguf_file(
    TripwireSLMHandle* h,
    const char* path,
    const std::vector<std::string>& tokens,
    bool merged_flag
) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        h->last_error = std::string("Failed to open GGUF for writing: ") + path;
        return false;
    }

    std::vector<TensorEntry> entries;
    entries.reserve(255);
    uint64_t offset = 0;

    auto add_q4 = [&](const std::string& name, const Q4Matrix& m) {
        size_t bytes = m.blocks.size() * sizeof(Q4Block);
        entries.push_back({name, 2, {m.ne0, m.ne1}, kGgmlTypeQ4_0, offset, bytes, m.blocks.data()});
        size_t padded = ((bytes + kGgufAlignment - 1) / kGgufAlignment) * kGgufAlignment;
        offset += padded;
    };
    auto add_f32 = [&](const std::string& name, const std::vector<float>& v) {
        size_t bytes = v.size() * sizeof(float);
        entries.push_back({name, 1, {static_cast<uint64_t>(v.size()), 0}, kGgmlTypeF32, offset, bytes, v.data()});
        size_t padded = ((bytes + kGgufAlignment - 1) / kGgufAlignment) * kGgufAlignment;
        offset += padded;
    };

    add_q4("token_embd.weight", h->token_embd);
    for (int i = 0; i < h->cfg.n_layers; ++i) {
        const auto& L = h->layers[i];
        std::string p = "blk." + std::to_string(i) + ".";
        add_f32(p + "attn_norm.weight", L.attn_norm);
        add_q4(p + "attn_q.weight", L.wq);
        add_q4(p + "attn_k.weight", L.wk);
        add_q4(p + "attn_v.weight", L.wv);
        add_q4(p + "attn_output.weight", L.wo);
        add_f32(p + "ffn_norm.weight", L.ffn_norm);
        add_q4(p + "ffn_gate.weight", L.wgate);
        add_q4(p + "ffn_up.weight", L.wup);
        add_q4(p + "ffn_down.weight", L.wdown);
    }
    add_f32("output_norm.weight", h->output_norm);
    add_q4("output.weight", h->output);

    const uint64_t kv_count = 18ULL;
    write_u32(f, kGgufMagic);
    write_u32(f, kGgufVersion);
    write_u64(f, static_cast<uint64_t>(entries.size()));
    write_u64(f, kv_count);

    write_kv_str(f, "general.architecture", "llama");
    write_kv_str(f, "general.name", "tripwire-1.5b");
    write_kv_u32(f, "llama.context_length", static_cast<uint32_t>(h->cfg.max_seq_len));
    write_kv_u32(f, "llama.embedding_length", static_cast<uint32_t>(h->cfg.hidden_dim));
    write_kv_u32(f, "llama.block_count", static_cast<uint32_t>(h->cfg.n_layers));
    write_kv_u32(f, "llama.feed_forward_length", static_cast<uint32_t>(h->cfg.intermediate_dim));
    write_kv_u32(f, "llama.attention.head_count", static_cast<uint32_t>(h->cfg.n_heads));
    write_kv_u32(f, "llama.attention.head_count_kv", static_cast<uint32_t>(h->cfg.n_kv_heads));
    write_kv_u32(f, "llama.rope.dimension_count", static_cast<uint32_t>(h->cfg.head_dim));
    write_kv_f32(f, "llama.rope.freq_base", h->cfg.rope_theta);
    write_kv_f32(f, "llama.attention.layer_norm_rms_epsilon", h->cfg.rms_norm_eps);
    write_kv_str(f, "tokenizer.ggml.model", "tripwire_bpe");
    write_kv_str_array(f, "tokenizer.ggml.tokens", tokens);
    write_kv_u32(f, "tokenizer.ggml.pad_token_id", 0u);
    write_kv_u32(f, "tokenizer.ggml.bos_token_id", 1u);
    write_kv_u32(f, "tokenizer.ggml.eos_token_id", 2u);
    write_kv_u32(f, "tokenizer.ggml.unk_token_id", 3u);
    write_kv_bool(f, "tripwire.lora_merged", merged_flag);

    for (const auto& te : entries) {
        write_gguf_str(f, te.name);
        write_u32(f, te.n_dims);
        for (uint32_t d = 0; d < te.n_dims; ++d) write_u64(f, te.dims[d]);
        write_u32(f, te.type);
        write_u64(f, te.offset);
    }

    auto pos = static_cast<size_t>(f.tellp());
    size_t aligned_pos = ((pos + kGgufAlignment - 1) / kGgufAlignment) * kGgufAlignment;
    std::vector<char> zeros(kGgufAlignment, 0);
    if (aligned_pos > pos) {
        f.write(zeros.data(), static_cast<std::streamsize>(aligned_pos - pos));
    }

    for (const auto& te : entries) {
        f.write(reinterpret_cast<const char*>(te.data_ptr), static_cast<std::streamsize>(te.byte_size));
        size_t pad = ((te.byte_size + kGgufAlignment - 1) / kGgufAlignment) * kGgufAlignment - te.byte_size;
        if (pad > 0) f.write(zeros.data(), static_cast<std::streamsize>(pad));
    }

    f.flush();
    if (!f) {
        h->last_error = "I/O error writing GGUF file";
        return false;
    }
    return true;
}

void merge_lora_into_q4(ThreadPool& pool, Q4Matrix& W, const LoraAdapter& lora) {
    if (lora.rank <= 0) return;
    const uint32_t out_d = W.ne1;
    const uint32_t in_d = W.ne0;
    const size_t n_blocks = W.blocks_per_row();
    const float scale = lora.alpha / static_cast<float>(lora.rank);
    const int r = lora.rank;

    pool.parallel_for(static_cast<int>(out_d), [&](int, int r0, int r1) {
        float buf[32];
        for (int row = r0; row < r1; ++row) {
            const float* b_row = lora.B.data() + static_cast<size_t>(row) * r;
            for (size_t blk = 0; blk < n_blocks; ++blk) {
                Q4Block& qb = W.blocks[static_cast<size_t>(row) * n_blocks + blk];
                dequantize_q4_0_block(qb, buf);
                size_t base_c = blk * 32;
                for (int k = 0; k < r; ++k) {
                    float bk = scale * b_row[k];
                    if (bk == 0.0f) continue;
                    const float* a_row = lora.A.data() + static_cast<size_t>(k) * in_d + base_c;
                    for (int j = 0; j < 32; ++j) {
                        buf[j] += bk * a_row[j];
                    }
                }
                quantize_q4_0_block(buf, &qb);
            }
        }
    });
}

void adamw_update_adapter(LoraAdapter& lora, float lr, uint64_t step_num) {
    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float eps = 1e-8f;
    const float wd = 0.01f;
    const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step_num));
    const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step_num));

    // MuP + LoRA-alpha width-normalized step size so large hidden_dim=2048 stays stable at lr=0.03
    const float lora_scale = std::max(1.0f, lora.alpha / static_cast<float>(std::max(1, lora.rank)));
    const float lr_A = lr / (lora_scale * std::sqrt(static_cast<float>(lora.in_dim) / 16.0f));
    const float lr_B = lr / (lora_scale * 2.5f);

    auto update_vec = [&](std::vector<float>& p, std::vector<float>& g,
                          std::vector<float>& m, std::vector<float>& v, float eff_lr) {
        for (size_t i = 0; i < p.size(); ++i) {
            float gi = g[i];
            if (gi > 5.0f) gi = 5.0f;
            if (gi < -5.0f) gi = -5.0f;
            m[i] = beta1 * m[i] + (1.0f - beta1) * gi;
            v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
            float m_hat = m[i] / bc1;
            float v_hat = v[i] / bc2;
            p[i] = p[i] * (1.0f - eff_lr * wd) - eff_lr * (m_hat / (std::sqrt(v_hat) + eps));
        }
    };

    update_vec(lora.A, lora.gA, lora.mA, lora.vA, lr_A);
    update_vec(lora.B, lora.gB, lora.mB, lora.vB, lr_B);
}

void embed_tokens_q4(const Q4Matrix& emb, const int32_t* ids, int T, float* out) {
    const size_t n_blocks = emb.blocks_per_row();
    const int dim = static_cast<int>(emb.ne0);
    for (int t = 0; t < T; ++t) {
        int id = ids[t];
        if (id < 0 || id >= static_cast<int>(emb.ne1)) id = 0;
        const Q4Block* row = emb.blocks.data() + static_cast<size_t>(id) * n_blocks;
        float* dst = out + static_cast<size_t>(t) * dim;
        for (size_t b = 0; b < n_blocks; ++b) {
            dequantize_q4_0_block(row[b], dst + b * 32);
        }
    }
}

void forward_layer_train(
    TripwireSLMHandle* h,
    int layer_idx,
    const float* x_in,
    float* x_out,
    int batch_size,
    int seq_len,
    bool use_lora,
    // Saved intermediates for backward (pass nullptr during eval)
    std::vector<float>* inv_rms_attn_out,
    std::vector<float>* xn_attn_out,
    std::vector<float>* q_out,
    std::vector<float>* k_out,
    std::vector<float>* v_out,
    std::vector<float>* attn_probs_out,
    std::vector<float>* attn_ctx_out,
    std::vector<float>* h_lora_q,
    std::vector<float>* h_lora_k,
    std::vector<float>* h_lora_v,
    std::vector<float>* h_lora_o,
    std::vector<float>* x_mid_out,
    std::vector<float>* inv_rms_ffn_out,
    std::vector<float>* xn_ffn_out,
    std::vector<float>* gate_out,
    std::vector<float>* up_out
) {
    const auto& cfg = h->cfg;
    const auto& L = h->layers[layer_idx];
    const int D = cfg.hidden_dim;
    const int I = cfg.intermediate_dim;
    const int H = cfg.n_heads;
    const int KVH = cfg.n_kv_heads;
    const int HD = cfg.head_dim;
    const int QDIM = H * HD;
    const int KVDIM = KVH * HD;
    const int T = batch_size * seq_len;
    const int group_size = H / KVH;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    std::vector<float> inv_rms_a_local(T), xn_a_local(static_cast<size_t>(T) * D);
    float* inv_rms_a = inv_rms_attn_out ? (inv_rms_attn_out->resize(T), inv_rms_attn_out->data()) : inv_rms_a_local.data();
    float* xn_a = xn_attn_out ? (xn_attn_out->resize(static_cast<size_t>(T) * D), xn_attn_out->data()) : xn_a_local.data();

    rmsnorm_forward(x_in, L.attn_norm.data(), xn_a, inv_rms_a, T, D, cfg.rms_norm_eps);

    std::vector<float> q_local, k_local, v_local;
    std::vector<float>& q = q_out ? *q_out : q_local;
    std::vector<float>& k = k_out ? *k_out : k_local;
    std::vector<float>& v = v_out ? *v_out : v_local;
    q.resize(static_cast<size_t>(T) * QDIM);
    k.resize(static_cast<size_t>(T) * KVDIM);
    v.resize(static_cast<size_t>(T) * KVDIM);

    q4_matmul_forward(*h->pool, L.wq, xn_a, q.data(), T);
    q4_matmul_forward(*h->pool, L.wk, xn_a, k.data(), T);
    q4_matmul_forward(*h->pool, L.wv, xn_a, v.data(), T);

    std::vector<float> hq_tmp, hk_tmp, hv_tmp, ho_tmp;
    if (use_lora) {
        lora_forward_add(L.lora_q, xn_a, q.data(), T, h_lora_q ? *h_lora_q : hq_tmp);
        lora_forward_add(L.lora_k, xn_a, k.data(), T, h_lora_k ? *h_lora_k : hk_tmp);
        lora_forward_add(L.lora_v, xn_a, v.data(), T, h_lora_v ? *h_lora_v : hv_tmp);
    }

    for (int b = 0; b < batch_size; ++b) {
        for (int s = 0; s < seq_len; ++s) {
            int t = b * seq_len + s;
            apply_rope_inplace(q.data() + static_cast<size_t>(t) * QDIM, H, HD, s, cfg.rope_theta, false);
            apply_rope_inplace(k.data() + static_cast<size_t>(t) * KVDIM, KVH, HD, s, cfg.rope_theta, false);
        }
    }

    std::vector<float> ctx_local;
    std::vector<float>& ctx = attn_ctx_out ? *attn_ctx_out : ctx_local;
    ctx.assign(static_cast<size_t>(T) * QDIM, 0.0f);

    if (attn_probs_out) {
        attn_probs_out->assign(static_cast<size_t>(batch_size) * H * seq_len * seq_len, 0.0f);
    }

    std::vector<float> scores(seq_len);
    for (int b = 0; b < batch_size; ++b) {
        for (int head = 0; head < H; ++head) {
            int kvh = head / group_size;
            for (int sq = 0; sq < seq_len; ++sq) {
                const float* qvec = q.data() + (static_cast<size_t>(b * seq_len + sq) * H + head) * HD;
                float max_sc = -1e30f;
                for (int sk = 0; sk <= sq; ++sk) {
                    const float* kvec = k.data() + (static_cast<size_t>(b * seq_len + sk) * KVH + kvh) * HD;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qvec[d] * kvec[d];
                    float sc = dot * scale;
                    scores[sk] = sc;
                    if (sc > max_sc) max_sc = sc;
                }
                float sum_e = 0.0f;
                for (int sk = 0; sk <= sq; ++sk) {
                    scores[sk] = std::exp(scores[sk] - max_sc);
                    sum_e += scores[sk];
                }
                float inv_se = 1.0f / sum_e;
                float* out_vec = ctx.data() + (static_cast<size_t>(b * seq_len + sq) * H + head) * HD;
                for (int sk = 0; sk <= sq; ++sk) {
                    float p = scores[sk] * inv_se;
                    if (attn_probs_out) {
                        size_t pidx = ((static_cast<size_t>(b) * H + head) * seq_len + sq) * seq_len + sk;
                        (*attn_probs_out)[pidx] = p;
                    }
                    const float* vvec = v.data() + (static_cast<size_t>(b * seq_len + sk) * KVH + kvh) * HD;
                    for (int d = 0; d < HD; ++d) out_vec[d] += p * vvec[d];
                }
            }
        }
    }

    std::vector<float> o_proj(static_cast<size_t>(T) * D);
    q4_matmul_forward(*h->pool, L.wo, ctx.data(), o_proj.data(), T);
    if (use_lora) {
        lora_forward_add(L.lora_o, ctx.data(), o_proj.data(), T, h_lora_o ? *h_lora_o : ho_tmp);
    }

    std::vector<float> x_mid_local;
    std::vector<float>& x_mid = x_mid_out ? *x_mid_out : x_mid_local;
    x_mid.resize(static_cast<size_t>(T) * D);
    for (size_t i = 0; i < static_cast<size_t>(T) * D; ++i) {
        x_mid[i] = x_in[i] + o_proj[i];
    }

    std::vector<float> inv_rms_f_local(T), xn_f_local(static_cast<size_t>(T) * D);
    float* inv_rms_f = inv_rms_ffn_out ? (inv_rms_ffn_out->resize(T), inv_rms_ffn_out->data()) : inv_rms_f_local.data();
    float* xn_f = xn_ffn_out ? (xn_ffn_out->resize(static_cast<size_t>(T) * D), xn_ffn_out->data()) : xn_f_local.data();

    rmsnorm_forward(x_mid.data(), L.ffn_norm.data(), xn_f, inv_rms_f, T, D, cfg.rms_norm_eps);

    std::vector<float> gate_local, up_local;
    std::vector<float>& gate = gate_out ? *gate_out : gate_local;
    std::vector<float>& up = up_out ? *up_out : up_local;
    gate.resize(static_cast<size_t>(T) * I);
    up.resize(static_cast<size_t>(T) * I);

    q4_matmul_forward(*h->pool, L.wgate, xn_f, gate.data(), T);
    q4_matmul_forward(*h->pool, L.wup, xn_f, up.data(), T);

    std::vector<float> ffn_hid(static_cast<size_t>(T) * I);
    for (size_t i = 0; i < static_cast<size_t>(T) * I; ++i) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + std::exp(-g));
        ffn_hid[i] = (g * sig) * up[i];
    }

    std::vector<float> ffn_out(static_cast<size_t>(T) * D);
    q4_matmul_forward(*h->pool, L.wdown, ffn_hid.data(), ffn_out.data(), T);

    for (size_t i = 0; i < static_cast<size_t>(T) * D; ++i) {
        x_out[i] = x_mid[i] + ffn_out[i];
    }
}

float compute_batch_loss_and_grad(
    TripwireSLMHandle* h,
    const int32_t* input_ids,
    const int32_t* target_ids,
    int batch_size,
    int seq_len,
    bool do_backward
) {
    const auto& cfg = h->cfg;
    const int D = cfg.hidden_dim;
    const int I = cfg.intermediate_dim;
    const int H = cfg.n_heads;
    const int KVH = cfg.n_kv_heads;
    const int HD = cfg.head_dim;
    const int V = cfg.vocab_size;
    const int T = batch_size * seq_len;
    const bool use_lora = h->has_lora && !h->is_merged;

    struct SavedLayerActs {
        std::vector<float> x_in;
        std::vector<float> inv_rms_a, xn_a, q, k, v, attn_probs, attn_ctx;
        std::vector<float> hq, hk, hv, ho, x_mid, inv_rms_f, xn_f, gate, up;
    };
    const bool cache_acts = do_backward && T <= 128;
    std::vector<std::vector<float>> layer_inputs;
    std::vector<SavedLayerActs> saved_acts;
    if (do_backward) {
        if (cache_acts) {
            saved_acts.resize(cfg.n_layers);
        } else {
            layer_inputs.resize(cfg.n_layers);
        }
    }

    std::vector<float> x_cur(static_cast<size_t>(T) * D);
    std::vector<float> x_next(static_cast<size_t>(T) * D);
    embed_tokens_q4(h->token_embd, input_ids, T, x_cur.data());

    for (int l = 0; l < cfg.n_layers; ++l) {
        if (cache_acts) {
            auto& S = saved_acts[l];
            S.x_in = x_cur;
            forward_layer_train(
                h, l, x_cur.data(), x_next.data(), batch_size, seq_len, use_lora,
                &S.inv_rms_a, &S.xn_a, &S.q, &S.k, &S.v, &S.attn_probs, &S.attn_ctx,
                &S.hq, &S.hk, &S.hv, &S.ho, &S.x_mid, &S.inv_rms_f, &S.xn_f, &S.gate, &S.up);
        } else {
            if (do_backward) layer_inputs[l] = x_cur;
            forward_layer_train(
                h, l, x_cur.data(), x_next.data(), batch_size, seq_len, use_lora,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        }
        std::swap(x_cur, x_next);
    }

    std::vector<float> inv_rms_out(T);
    std::vector<float> x_norm_out(static_cast<size_t>(T) * D);
    rmsnorm_forward(x_cur.data(), h->output_norm.data(), x_norm_out.data(), inv_rms_out.data(), T, D, cfg.rms_norm_eps);

    std::vector<float> logits(static_cast<size_t>(T) * V);
    q4_matmul_forward(*h->pool, h->output, x_norm_out.data(), logits.data(), T);
    std::vector<float> h_lora_out;
    if (use_lora) {
        lora_forward_add(h->lora_output, x_norm_out.data(), logits.data(), T, h_lora_out);
    }

    int valid_cnt = 0;
    for (int t = 0; t < T; ++t) {
        if (target_ids[t] >= 0 && target_ids[t] < V) ++valid_cnt;
    }
    if (valid_cnt == 0) return 0.0f;

    double total_loss = 0.0;
    std::vector<float> d_logits;
    if (do_backward) {
        d_logits.assign(static_cast<size_t>(T) * V, 0.0f);
    }
    const float inv_valid = 1.0f / static_cast<float>(valid_cnt);

    for (int t = 0; t < T; ++t) {
        int tgt = target_ids[t];
        if (tgt < 0 || tgt >= V) continue;
        const float* lt = logits.data() + static_cast<size_t>(t) * V;
        float max_l = lt[0];
        for (int v = 1; v < V; ++v) {
            if (lt[v] > max_l) max_l = lt[v];
        }
        double sum_e = 0.0;
        for (int v = 0; v < V; ++v) {
            sum_e += std::exp(static_cast<double>(lt[v] - max_l));
        }
        double log_z = static_cast<double>(max_l) + std::log(sum_e);
        total_loss += (log_z - static_cast<double>(lt[tgt]));

        if (do_backward) {
            float* dlt = d_logits.data() + static_cast<size_t>(t) * V;
            float inv_se = static_cast<float>(1.0 / sum_e);
            for (int v = 0; v < V; ++v) {
                float p = std::exp(lt[v] - max_l) * inv_se;
                dlt[v] = (p - (v == tgt ? 1.0f : 0.0f)) * inv_valid;
            }
        }
    }

    float avg_loss = static_cast<float>(total_loss / static_cast<double>(valid_cnt));
    if (!do_backward) return avg_loss;

    // Zero all LoRA grads
    h->lora_output.zero_grad();
    for (int l = 0; l < cfg.n_layers; ++l) {
        h->layers[l].lora_q.zero_grad();
        h->layers[l].lora_k.zero_grad();
        h->layers[l].lora_v.zero_grad();
        h->layers[l].lora_o.zero_grad();
    }

    std::vector<float> dx_norm(static_cast<size_t>(T) * D, 0.0f);
    q4_matmul_backward_dx(*h->pool, h->output, d_logits.data(), dx_norm.data(), T, h->bwd_scratch);
    if (use_lora) {
        lora_backward_add(h->lora_output, x_norm_out.data(), d_logits.data(), dx_norm.data(), T, h_lora_out);
    }

    std::vector<float> dx(static_cast<size_t>(T) * D, 0.0f);
    rmsnorm_backward(x_cur.data(), h->output_norm.data(), dx_norm.data(), inv_rms_out.data(), dx.data(), T, D);

    // Backprop through 28 layers with per-layer activation recomputation
    const int QDIM = H * HD;
    const int KVDIM = KVH * HD;
    const int group_size = H / KVH;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    for (int l = cfg.n_layers - 1; l >= 0; --l) {
        auto& L = h->layers[l];
        SavedLayerActs local_acts;
        if (!cache_acts) {
            local_acts.x_in = std::move(layer_inputs[l]);
            std::vector<float> dummy_xout(static_cast<size_t>(T) * D);
            forward_layer_train(
                h, l, local_acts.x_in.data(), dummy_xout.data(), batch_size, seq_len, use_lora,
                &local_acts.inv_rms_a, &local_acts.xn_a, &local_acts.q, &local_acts.k, &local_acts.v,
                &local_acts.attn_probs, &local_acts.attn_ctx,
                &local_acts.hq, &local_acts.hk, &local_acts.hv, &local_acts.ho,
                &local_acts.x_mid, &local_acts.inv_rms_f, &local_acts.xn_f, &local_acts.gate, &local_acts.up);
        }
        SavedLayerActs& act = cache_acts ? saved_acts[l] : local_acts;
        const auto& x_in = act.x_in;
        const auto& inv_rms_a = act.inv_rms_a;
        const auto& xn_a = act.xn_a;
        const auto& q = act.q;
        const auto& k = act.k;
        const auto& v = act.v;
        const auto& attn_probs = act.attn_probs;
        const auto& attn_ctx = act.attn_ctx;
        const auto& hq = act.hq;
        const auto& hk = act.hk;
        const auto& hv = act.hv;
        const auto& ho = act.ho;
        const auto& x_mid = act.x_mid;
        const auto& inv_rms_f = act.inv_rms_f;
        const auto& gate = act.gate;
        const auto& up = act.up;

        // Residual after FFN: dx flows into both dx_mid and d_ffn_out
        std::vector<float> dx_mid = dx;
        std::vector<float> d_ffn_hid(static_cast<size_t>(T) * I, 0.0f);
        q4_matmul_backward_dx(*h->pool, L.wdown, dx.data(), d_ffn_hid.data(), T, h->bwd_scratch);

        std::vector<float> dgate(static_cast<size_t>(T) * I);
        std::vector<float> dup(static_cast<size_t>(T) * I);
        for (size_t i = 0; i < static_cast<size_t>(T) * I; ++i) {
            float g = gate[i];
            float sig = 1.0f / (1.0f + std::exp(-g));
            float silu = g * sig;
            float dh = d_ffn_hid[i];
            dup[i] = dh * silu;
            dgate[i] = dh * up[i] * (sig + g * sig * (1.0f - sig));
        }

        std::vector<float> dxn_f(static_cast<size_t>(T) * D, 0.0f);
        q4_matmul_backward_dx(*h->pool, L.wgate, dgate.data(), dxn_f.data(), T, h->bwd_scratch);
        q4_matmul_backward_dx(*h->pool, L.wup, dup.data(), dxn_f.data(), T, h->bwd_scratch);

        rmsnorm_backward(x_mid.data(), L.ffn_norm.data(), dxn_f.data(), inv_rms_f.data(), dx_mid.data(), T, D);

        // Residual after Attention: dx_mid flows into dx_in_prev and d_o_proj
        std::vector<float> dx_prev = dx_mid;
        std::vector<float> d_ctx(static_cast<size_t>(T) * QDIM, 0.0f);
        q4_matmul_backward_dx(*h->pool, L.wo, dx_mid.data(), d_ctx.data(), T, h->bwd_scratch);
        if (use_lora) {
            lora_backward_add(L.lora_o, attn_ctx.data(), dx_mid.data(), d_ctx.data(), T, ho);
        }

        // Attention backward
        std::vector<float> dq(static_cast<size_t>(T) * QDIM, 0.0f);
        std::vector<float> dk(static_cast<size_t>(T) * KVDIM, 0.0f);
        std::vector<float> dv(static_cast<size_t>(T) * KVDIM, 0.0f);
        std::vector<float> dp(seq_len);

        for (int b = 0; b < batch_size; ++b) {
            for (int head = 0; head < H; ++head) {
                int kvh = head / group_size;
                for (int sq = 0; sq < seq_len; ++sq) {
                    const float* d_ovec = d_ctx.data() + (static_cast<size_t>(b * seq_len + sq) * H + head) * HD;
                    const float* qvec = q.data() + (static_cast<size_t>(b * seq_len + sq) * H + head) * HD;
                    float* dqvec = dq.data() + (static_cast<size_t>(b * seq_len + sq) * H + head) * HD;

                    float dot_p_dp = 0.0f;
                    for (int sk = 0; sk <= sq; ++sk) {
                        size_t pidx = ((static_cast<size_t>(b) * H + head) * seq_len + sq) * seq_len + sk;
                        float p = attn_probs[pidx];
                        const float* vvec = v.data() + (static_cast<size_t>(b * seq_len + sk) * KVH + kvh) * HD;
                        float* dvvec = dv.data() + (static_cast<size_t>(b * seq_len + sk) * KVH + kvh) * HD;
                        float d_prob = 0.0f;
                        for (int d = 0; d < HD; ++d) {
                            d_prob += d_ovec[d] * vvec[d];
                            dvvec[d] += p * d_ovec[d];
                        }
                        dp[sk] = d_prob;
                        dot_p_dp += p * d_prob;
                    }

                    for (int sk = 0; sk <= sq; ++sk) {
                        size_t pidx = ((static_cast<size_t>(b) * H + head) * seq_len + sq) * seq_len + sk;
                        float p = attn_probs[pidx];
                        float ds = p * (dp[sk] - dot_p_dp) * attn_scale;
                        const float* kvec = k.data() + (static_cast<size_t>(b * seq_len + sk) * KVH + kvh) * HD;
                        float* dkvec = dk.data() + (static_cast<size_t>(b * seq_len + sk) * KVH + kvh) * HD;
                        for (int d = 0; d < HD; ++d) {
                            dqvec[d] += ds * kvec[d];
                            dkvec[d] += ds * qvec[d];
                        }
                    }
                }
            }
        }

        // Inverse RoPE on dq, dk
        for (int b = 0; b < batch_size; ++b) {
            for (int s = 0; s < seq_len; ++s) {
                int t = b * seq_len + s;
                apply_rope_inplace(dq.data() + static_cast<size_t>(t) * QDIM, H, HD, s, cfg.rope_theta, true);
                apply_rope_inplace(dk.data() + static_cast<size_t>(t) * KVDIM, KVH, HD, s, cfg.rope_theta, true);
            }
        }

        std::vector<float> dxn_a(static_cast<size_t>(T) * D, 0.0f);
        q4_matmul_backward_dx(*h->pool, L.wq, dq.data(), dxn_a.data(), T, h->bwd_scratch);
        q4_matmul_backward_dx(*h->pool, L.wk, dk.data(), dxn_a.data(), T, h->bwd_scratch);
        q4_matmul_backward_dx(*h->pool, L.wv, dv.data(), dxn_a.data(), T, h->bwd_scratch);
        if (use_lora) {
            lora_backward_add(L.lora_q, xn_a.data(), dq.data(), dxn_a.data(), T, hq);
            lora_backward_add(L.lora_k, xn_a.data(), dk.data(), dxn_a.data(), T, hk);
            lora_backward_add(L.lora_v, xn_a.data(), dv.data(), dxn_a.data(), T, hv);
        }

        rmsnorm_backward(x_in.data(), L.attn_norm.data(), dxn_a.data(), inv_rms_a.data(), dx_prev.data(), T, D);
        dx = std::move(dx_prev);
        if (cache_acts) {
            saved_acts[l] = SavedLayerActs{};
        }
    }

    return avg_loss;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public C ABI
// ---------------------------------------------------------------------------

extern "C" {

TRIPWIRE_API TripwireSLMHandle* tripwire_slm_create(void) {
    return new (std::nothrow) TripwireSLMHandle();
}

TRIPWIRE_API void tripwire_slm_destroy(TripwireSLMHandle* handle) {
    delete handle;
}

TRIPWIRE_API const char* tripwire_slm_last_error(TripwireSLMHandle* handle) {
    if (!handle) return "Null handle";
    return handle->last_error.c_str();
}

TRIPWIRE_API int32_t tripwire_slm_init_base_and_save_gguf(
    TripwireSLMHandle* handle,
    const TripwireSLMConfig* cfg,
    const char* gguf_path,
    const char* const* vocab_tokens,
    int32_t vocab_len,
    uint64_t seed
) {
    if (!handle || !cfg || !gguf_path || !vocab_tokens || vocab_len != cfg->vocab_size) {
        if (handle) handle->last_error = "Invalid arguments to init_base_and_save_gguf";
        return -1;
    }

    allocate_model_storage(handle, *cfg);
    handle->vocab_tokens.clear();
    handle->vocab_tokens.reserve(vocab_len);
    for (int32_t i = 0; i < vocab_len; ++i) {
        handle->vocab_tokens.emplace_back(vocab_tokens[i] ? vocab_tokens[i] : "");
    }

    uint64_t s_cur = seed ? seed : 42ULL;
    auto next_seed = [&]() {
        s_cur = s_cur * 6364136223846793005ULL + 1442695040888963407ULL;
        return s_cur;
    };
    const float emb_scale = 0.04f;
    const float qkv_scale = 1.0f / std::sqrt(static_cast<float>(cfg->hidden_dim));
    const float ffn_down_scale = 1.0f / std::sqrt(static_cast<float>(cfg->intermediate_dim));

    init_q4_matrix_random(*handle->pool, handle->token_embd, handle->token_embd.ne0, handle->token_embd.ne1, next_seed(), emb_scale);
    for (int i = 0; i < cfg->n_layers; ++i) {
        auto& L = handle->layers[i];
        std::fill(L.attn_norm.begin(), L.attn_norm.end(), 1.0f);
        init_q4_matrix_random(*handle->pool, L.wq, L.wq.ne0, L.wq.ne1, next_seed(), qkv_scale);
        init_q4_matrix_random(*handle->pool, L.wk, L.wk.ne0, L.wk.ne1, next_seed(), qkv_scale);
        init_q4_matrix_random(*handle->pool, L.wv, L.wv.ne0, L.wv.ne1, next_seed(), qkv_scale);
        init_q4_matrix_random(*handle->pool, L.wo, L.wo.ne0, L.wo.ne1, next_seed(), qkv_scale);
        std::fill(L.ffn_norm.begin(), L.ffn_norm.end(), 1.0f);
        init_q4_matrix_random(*handle->pool, L.wgate, L.wgate.ne0, L.wgate.ne1, next_seed(), qkv_scale);
        init_q4_matrix_random(*handle->pool, L.wup, L.wup.ne0, L.wup.ne1, next_seed(), qkv_scale);
        init_q4_matrix_random(*handle->pool, L.wdown, L.wdown.ne0, L.wdown.ne1, next_seed(), ffn_down_scale);
    }
    std::fill(handle->output_norm.begin(), handle->output_norm.end(), 1.0f);
    init_q4_matrix_random(*handle->pool, handle->output, handle->output.ne0, handle->output.ne1, next_seed(), qkv_scale);

    handle->loaded = true;
    handle->is_merged = false;
    handle->has_lora = false;

    if (!write_gguf_file(handle, gguf_path, handle->vocab_tokens, false)) {
        return -1;
    }
    return 0;
}

TRIPWIRE_API int32_t tripwire_slm_load_gguf(
    TripwireSLMHandle* handle,
    const char* gguf_path,
    int32_t allow_double_lora
) {
    if (!handle || !gguf_path) return -1;
    std::ifstream f(gguf_path, std::ios::binary);
    if (!f) {
        handle->last_error = std::string("Cannot open GGUF file: ") + gguf_path;
        return -1;
    }

    uint32_t magic = 0, version = 0;
    uint64_t tensor_count = 0, kv_count = 0;
    if (!read_u32(f, magic) || !read_u32(f, version) || !read_u64(f, tensor_count) || !read_u64(f, kv_count)) {
        handle->last_error = "Failed reading GGUF header";
        return -1;
    }
    if (magic != kGgufMagic || version != kGgufVersion) {
        handle->last_error = "Invalid GGUF magic or version";
        return -1;
    }

    TripwireSLMConfig cfg{};
    cfg.lora_rank = 8;
    cfg.lora_alpha = 64.0f;
    bool merged_flag = false;
    std::vector<std::string> tokens;

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_gguf_str(f, key) || !read_u32(f, vtype)) {
            handle->last_error = "Corrupt GGUF KV entry";
            return -1;
        }
        if (key == "llama.context_length" && vtype == kGgufTypeUint32) {
            uint32_t v = 0; if (!read_u32(f, v)) return -1; cfg.max_seq_len = static_cast<int32_t>(v);
        } else if (key == "llama.embedding_length" && vtype == kGgufTypeUint32) {
            uint32_t v = 0; if (!read_u32(f, v)) return -1; cfg.hidden_dim = static_cast<int32_t>(v);
        } else if (key == "llama.block_count" && vtype == kGgufTypeUint32) {
            uint32_t v = 0; if (!read_u32(f, v)) return -1; cfg.n_layers = static_cast<int32_t>(v);
        } else if (key == "llama.feed_forward_length" && vtype == kGgufTypeUint32) {
            uint32_t v = 0; if (!read_u32(f, v)) return -1; cfg.intermediate_dim = static_cast<int32_t>(v);
        } else if (key == "llama.attention.head_count" && vtype == kGgufTypeUint32) {
            uint32_t v = 0; if (!read_u32(f, v)) return -1; cfg.n_heads = static_cast<int32_t>(v);
        } else if (key == "llama.attention.head_count_kv" && vtype == kGgufTypeUint32) {
            uint32_t v = 0; if (!read_u32(f, v)) return -1; cfg.n_kv_heads = static_cast<int32_t>(v);
        } else if (key == "llama.rope.dimension_count" && vtype == kGgufTypeUint32) {
            uint32_t v = 0; if (!read_u32(f, v)) return -1; cfg.head_dim = static_cast<int32_t>(v);
        } else if (key == "llama.rope.freq_base" && vtype == kGgufTypeFloat32) {
            if (!read_f32(f, cfg.rope_theta)) return -1;
        } else if (key == "llama.attention.layer_norm_rms_epsilon" && vtype == kGgufTypeFloat32) {
            if (!read_f32(f, cfg.rms_norm_eps)) return -1;
        } else if (key == "tripwire.lora_merged" && vtype == kGgufTypeBool) {
            uint8_t b = 0; if (!read_u8(f, b)) return -1; merged_flag = (b != 0);
        } else if (key == "tokenizer.ggml.tokens" && vtype == kGgufTypeArray) {
            uint32_t elem_t = 0; uint64_t cnt = 0;
            if (!read_u32(f, elem_t) || !read_u64(f, cnt) || elem_t != kGgufTypeString) return -1;
            tokens.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) {
                if (!read_gguf_str(f, tokens[static_cast<size_t>(j)])) return -1;
            }
            cfg.vocab_size = static_cast<int32_t>(cnt);
        } else {
            if (!skip_gguf_value(f, vtype)) {
                handle->last_error = "Failed skipping GGUF KV value";
                return -1;
            }
        }
    }

    if (cfg.vocab_size <= 0) cfg.vocab_size = 4096;
    if (handle->has_lora && merged_flag && !allow_double_lora) {
        handle->last_error = "Refusing to combine merged ft GGUF with runtime LoRA without allow_double_lora";
        return -2;
    }

    struct RawTensorInfo {
        std::string name;
        uint32_t n_dims;
        uint64_t dims[4];
        uint32_t type;
        uint64_t offset;
    };
    std::vector<RawTensorInfo> tinfos(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        auto& ti = tinfos[static_cast<size_t>(i)];
        if (!read_gguf_str(f, ti.name) || !read_u32(f, ti.n_dims) || ti.n_dims == 0 || ti.n_dims > 4) {
            handle->last_error = "Invalid tensor info";
            return -1;
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (!read_u64(f, ti.dims[d])) return -1;
        }
        if (!read_u32(f, ti.type) || !read_u64(f, ti.offset)) return -1;
    }

    uint64_t cur_pos = static_cast<uint64_t>(f.tellg());
    uint64_t data_base = ((cur_pos + kGgufAlignment - 1) / kGgufAlignment) * kGgufAlignment;

    allocate_model_storage(handle, cfg);
    handle->vocab_tokens = std::move(tokens);

    auto load_q4 = [&](Q4Matrix& dst, const RawTensorInfo& ti) -> bool {
        if (ti.type != kGgmlTypeQ4_0 || ti.n_dims != 2 ||
            ti.dims[0] != dst.ne0 || ti.dims[1] != dst.ne1) {
            handle->last_error = "Shape/type mismatch on Q4_0 tensor: " + ti.name;
            return false;
        }
        f.seekg(static_cast<std::streamoff>(data_base + ti.offset), std::ios::beg);
        return read_exact(f, dst.blocks.data(), dst.blocks.size() * sizeof(Q4Block));
    };
    auto load_f32 = [&](std::vector<float>& dst, const RawTensorInfo& ti) -> bool {
        if (ti.type != kGgmlTypeF32 || ti.n_dims != 1 || ti.dims[0] != dst.size()) {
            handle->last_error = "Shape/type mismatch on F32 tensor: " + ti.name;
            return false;
        }
        f.seekg(static_cast<std::streamoff>(data_base + ti.offset), std::ios::beg);
        return read_exact(f, dst.data(), dst.size() * sizeof(float));
    };

    for (const auto& ti : tinfos) {
        if (ti.name == "token_embd.weight") {
            if (!load_q4(handle->token_embd, ti)) return -1;
        } else if (ti.name == "output_norm.weight") {
            if (!load_f32(handle->output_norm, ti)) return -1;
        } else if (ti.name == "output.weight") {
            if (!load_q4(handle->output, ti)) return -1;
        } else if (ti.name.rfind("blk.", 0) == 0) {
            size_t dot2 = ti.name.find('.', 4);
            if (dot2 == std::string::npos) return -1;
            int idx = std::stoi(ti.name.substr(4, dot2 - 4));
            if (idx < 0 || idx >= cfg.n_layers) return -1;
            std::string suf = ti.name.substr(dot2 + 1);
            auto& L = handle->layers[idx];
            if (suf == "attn_norm.weight") { if (!load_f32(L.attn_norm, ti)) return -1; }
            else if (suf == "attn_q.weight") { if (!load_q4(L.wq, ti)) return -1; }
            else if (suf == "attn_k.weight") { if (!load_q4(L.wk, ti)) return -1; }
            else if (suf == "attn_v.weight") { if (!load_q4(L.wv, ti)) return -1; }
            else if (suf == "attn_output.weight") { if (!load_q4(L.wo, ti)) return -1; }
            else if (suf == "ffn_norm.weight") { if (!load_f32(L.ffn_norm, ti)) return -1; }
            else if (suf == "ffn_gate.weight") { if (!load_q4(L.wgate, ti)) return -1; }
            else if (suf == "ffn_up.weight") { if (!load_q4(L.wup, ti)) return -1; }
            else if (suf == "ffn_down.weight") { if (!load_q4(L.wdown, ti)) return -1; }
        }
    }

    handle->loaded = true;
    handle->is_merged = merged_flag;
    return 0;
}

TRIPWIRE_API int32_t tripwire_slm_init_lora(
    TripwireSLMHandle* handle,
    int32_t lora_rank,
    float lora_alpha,
    uint64_t seed
) {
    if (!handle || !handle->loaded || lora_rank <= 0) return -1;
    handle->cfg.lora_rank = lora_rank;
    handle->cfg.lora_alpha = lora_alpha;
    handle->adam_step = 0;

    Rng rng(seed);
    auto init_a = [&](LoraAdapter& ad, uint32_t in_d, uint32_t out_d) {
        ad.allocate(in_d, out_d, lora_rank, lora_alpha);
        float s = 1.0f / std::sqrt(static_cast<float>(in_d));
        for (float& v : ad.A) v = rng.next_normal() * s;
        std::fill(ad.B.begin(), ad.B.end(), 0.0f);
    };

    const uint32_t D = static_cast<uint32_t>(handle->cfg.hidden_dim);
    const uint32_t Q = static_cast<uint32_t>(handle->cfg.n_heads * handle->cfg.head_dim);
    const uint32_t KV = static_cast<uint32_t>(handle->cfg.n_kv_heads * handle->cfg.head_dim);
    const uint32_t V = static_cast<uint32_t>(handle->cfg.vocab_size);

    for (int i = 0; i < handle->cfg.n_layers; ++i) {
        auto& L = handle->layers[i];
        init_a(L.lora_q, D, Q);
        init_a(L.lora_k, D, KV);
        init_a(L.lora_v, D, KV);
        init_a(L.lora_o, Q, D);
    }
    init_a(handle->lora_output, D, V);
    handle->has_lora = true;
    return 0;
}

TRIPWIRE_API int32_t tripwire_slm_save_lora(TripwireSLMHandle* handle, const char* lora_path) {
    if (!handle || !handle->has_lora || !lora_path) return -1;
    std::vector<uint8_t> buf;
    auto push_bytes = [&](const void* p, size_t n) {
        const auto* bp = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), bp, bp + n);
    };

    const char magic[8] = {'T', 'R', 'W', 'L', 'O', 'R', 'A', '1'};
    push_bytes(magic, 8);
    int32_t ver = 1;
    int32_t kv_dim = handle->cfg.n_kv_heads * handle->cfg.head_dim;
    push_bytes(&ver, 4);
    push_bytes(&handle->cfg.lora_rank, 4);
    push_bytes(&handle->cfg.lora_alpha, 4);
    push_bytes(&handle->cfg.n_layers, 4);
    push_bytes(&handle->cfg.hidden_dim, 4);
    push_bytes(&kv_dim, 4);
    push_bytes(&handle->cfg.vocab_size, 4);

    auto push_adapter = [&](const LoraAdapter& ad) {
        push_bytes(ad.A.data(), ad.A.size() * sizeof(float));
        push_bytes(ad.B.data(), ad.B.size() * sizeof(float));
    };
    for (int i = 0; i < handle->cfg.n_layers; ++i) {
        const auto& L = handle->layers[i];
        push_adapter(L.lora_q);
        push_adapter(L.lora_k);
        push_adapter(L.lora_v);
        push_adapter(L.lora_o);
    }
    push_adapter(handle->lora_output);

    std::vector<uint8_t> digest = sha256_bytes(buf.data(), buf.size());
    push_bytes(digest.data(), 32);

    std::ofstream f(lora_path, std::ios::binary | std::ios::trunc);
    if (!f) return -1;
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    f.flush();
    return f ? 0 : -1;
}

TRIPWIRE_API int32_t tripwire_slm_load_lora(
    TripwireSLMHandle* handle,
    const char* lora_path,
    int32_t allow_double_lora
) {
    if (!handle || !handle->loaded || !lora_path) return -1;
    if (handle->is_merged && !allow_double_lora) {
        handle->last_error = "Cannot load LoRA onto an already-merged ft GGUF without allow_double_lora";
        return -2;
    }

    std::ifstream f(lora_path, std::ios::binary | std::ios::ate);
    if (!f) {
        handle->last_error = std::string("Cannot open LoRA file: ") + lora_path;
        return -1;
    }
    auto sz = static_cast<size_t>(f.tellg());
    if (sz < 36 + 32) return -1;
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz))) return -1;

    if (std::memcmp(buf.data(), "TRWLORA1", 8) != 0) {
        handle->last_error = "Invalid TRWLORA1 magic";
        return -1;
    }
    std::vector<uint8_t> digest = sha256_bytes(buf.data(), sz - 32);
    if (std::memcmp(digest.data(), buf.data() + (sz - 32), 32) != 0) {
        handle->last_error = "LoRA SHA-256 checksum mismatch";
        return -1;
    }

    size_t off = 8;
    auto pull = [&](void* dst, size_t n) -> bool {
        if (off + n > sz - 32) return false;
        std::memcpy(dst, buf.data() + off, n);
        off += n;
        return true;
    };

    int32_t ver = 0, rank = 0, n_layers = 0, hidden_dim = 0, kv_dim = 0, vocab_size = 0;
    float alpha = 0.0f;
    if (!pull(&ver, 4) || !pull(&rank, 4) || !pull(&alpha, 4) ||
        !pull(&n_layers, 4) || !pull(&hidden_dim, 4) || !pull(&kv_dim, 4) || !pull(&vocab_size, 4)) {
        return -1;
    }
    if (ver != 1 || n_layers != handle->cfg.n_layers || hidden_dim != handle->cfg.hidden_dim ||
        vocab_size != handle->cfg.vocab_size) {
        handle->last_error = "LoRA dimensions do not match loaded GGUF model";
        return -1;
    }

    handle->cfg.lora_rank = rank;
    handle->cfg.lora_alpha = alpha;

    const uint32_t D = static_cast<uint32_t>(hidden_dim);
    const uint32_t Q = static_cast<uint32_t>(handle->cfg.n_heads * handle->cfg.head_dim);
    const uint32_t KV = static_cast<uint32_t>(kv_dim);
    const uint32_t V = static_cast<uint32_t>(vocab_size);

    auto pull_adapter = [&](LoraAdapter& ad, uint32_t in_d, uint32_t out_d) -> bool {
        ad.allocate(in_d, out_d, rank, alpha);
        return pull(ad.A.data(), ad.A.size() * sizeof(float)) &&
               pull(ad.B.data(), ad.B.size() * sizeof(float));
    };

    for (int i = 0; i < n_layers; ++i) {
        auto& L = handle->layers[i];
        if (!pull_adapter(L.lora_q, D, Q) ||
            !pull_adapter(L.lora_k, D, KV) ||
            !pull_adapter(L.lora_v, D, KV) ||
            !pull_adapter(L.lora_o, Q, D)) {
            return -1;
        }
    }
    if (!pull_adapter(handle->lora_output, D, V)) return -1;

    handle->has_lora = true;
    return 0;
}

TRIPWIRE_API int32_t tripwire_slm_merge_and_save_gguf(
    TripwireSLMHandle* handle,
    const char* out_gguf_path,
    const char* const* vocab_tokens,
    int32_t vocab_len
) {
    if (!handle || !handle->loaded || !handle->has_lora || !out_gguf_path) return -1;

    for (int i = 0; i < handle->cfg.n_layers; ++i) {
        auto& L = handle->layers[i];
        merge_lora_into_q4(*handle->pool, L.wq, L.lora_q);
        merge_lora_into_q4(*handle->pool, L.wk, L.lora_k);
        merge_lora_into_q4(*handle->pool, L.wv, L.lora_v);
        merge_lora_into_q4(*handle->pool, L.wo, L.lora_o);
    }
    merge_lora_into_q4(*handle->pool, handle->output, handle->lora_output);

    std::vector<std::string> tokens;
    if (vocab_tokens && vocab_len == handle->cfg.vocab_size) {
        tokens.reserve(vocab_len);
        for (int32_t i = 0; i < vocab_len; ++i) {
            tokens.emplace_back(vocab_tokens[i] ? vocab_tokens[i] : "");
        }
    } else {
        tokens = handle->vocab_tokens;
    }

    handle->is_merged = true;
    handle->has_lora = false;
    if (!write_gguf_file(handle, out_gguf_path, tokens, true)) {
        return -1;
    }
    return 0;
}

TRIPWIRE_API int32_t tripwire_slm_eval_loss(
    TripwireSLMHandle* handle,
    const int32_t* input_ids,
    const int32_t* target_ids,
    int32_t batch_size,
    int32_t seq_len,
    float* out_loss
) {
    if (!handle || !handle->loaded || !input_ids || !target_ids || !out_loss) return -1;
    *out_loss = compute_batch_loss_and_grad(handle, input_ids, target_ids, batch_size, seq_len, false);
    return 0;
}

TRIPWIRE_API int32_t tripwire_slm_train_lora(
    TripwireSLMHandle* handle,
    const int32_t* input_ids,
    const int32_t* target_ids,
    int32_t batch_size,
    int32_t seq_len,
    int32_t steps,
    float lr,
    float* out_losses
) {
    if (!handle || !handle->loaded || !handle->has_lora || !input_ids || !target_ids || steps <= 0) {
        return -1;
    }
    for (int32_t s = 0; s < steps; ++s) {
        const int32_t* inp = input_ids + static_cast<size_t>(s) * batch_size * seq_len;
        const int32_t* tgt = target_ids + static_cast<size_t>(s) * batch_size * seq_len;
        float loss = compute_batch_loss_and_grad(handle, inp, tgt, batch_size, seq_len, true);
        if (out_losses) out_losses[s] = loss;

        ++handle->adam_step;
        for (int l = 0; l < handle->cfg.n_layers; ++l) {
            auto& L = handle->layers[l];
            adamw_update_adapter(L.lora_q, lr, handle->adam_step);
            adamw_update_adapter(L.lora_k, lr, handle->adam_step);
            adamw_update_adapter(L.lora_v, lr, handle->adam_step);
            adamw_update_adapter(L.lora_o, lr, handle->adam_step);
        }
        adamw_update_adapter(handle->lora_output, lr, handle->adam_step);
    }
    return 0;
}

TRIPWIRE_API int32_t tripwire_slm_reset_kv(TripwireSLMHandle* handle) {
    if (!handle || !handle->loaded) return -1;
    for (auto& kc : handle->k_cache) std::fill(kc.begin(), kc.end(), 0.0f);
    for (auto& vc : handle->v_cache) std::fill(vc.begin(), vc.end(), 0.0f);
    return 0;
}

TRIPWIRE_API int32_t tripwire_slm_forward_step(
    TripwireSLMHandle* handle,
    int32_t token_id,
    int32_t pos,
    float* out_logits
) {
    if (!handle || !handle->loaded || !out_logits) return -1;
    const auto& cfg = handle->cfg;
    if (pos < 0 || pos >= cfg.max_seq_len) return -1;

    const int D = cfg.hidden_dim;
    const int I = cfg.intermediate_dim;
    const int H = cfg.n_heads;
    const int KVH = cfg.n_kv_heads;
    const int HD = cfg.head_dim;
    const int QDIM = H * HD;
    const int KVDIM = KVH * HD;
    const int group_size = H / KVH;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const bool use_lora = handle->has_lora && !handle->is_merged;

    std::vector<float> x(D), xn(D), q(QDIM), ctx(QDIM), o_proj(D);
    std::vector<float> gate(I), up(I), ffn_hid(I), ffn_out(D), h_lora;
    embed_tokens_q4(handle->token_embd, &token_id, 1, x.data());

    for (int l = 0; l < cfg.n_layers; ++l) {
        const auto& L = handle->layers[l];
        rmsnorm_forward(x.data(), L.attn_norm.data(), xn.data(), nullptr, 1, D, cfg.rms_norm_eps);

        float* k_pos = handle->k_cache[l].data() + static_cast<size_t>(pos) * KVDIM;
        float* v_pos = handle->v_cache[l].data() + static_cast<size_t>(pos) * KVDIM;

        q4_matmul_forward(*handle->pool, L.wq, xn.data(), q.data(), 1);
        q4_matmul_forward(*handle->pool, L.wk, xn.data(), k_pos, 1);
        q4_matmul_forward(*handle->pool, L.wv, xn.data(), v_pos, 1);

        if (use_lora) {
            lora_forward_add(L.lora_q, xn.data(), q.data(), 1, h_lora);
            lora_forward_add(L.lora_k, xn.data(), k_pos, 1, h_lora);
            lora_forward_add(L.lora_v, xn.data(), v_pos, 1, h_lora);
        }

        apply_rope_inplace(q.data(), H, HD, pos, cfg.rope_theta, false);
        apply_rope_inplace(k_pos, KVH, HD, pos, cfg.rope_theta, false);

        std::fill(ctx.begin(), ctx.end(), 0.0f);
        std::vector<float> scores(static_cast<size_t>(pos) + 1);
        for (int head = 0; head < H; ++head) {
            int kvh = head / group_size;
            const float* qvec = q.data() + static_cast<size_t>(head) * HD;
            float max_sc = -1e30f;
            for (int sk = 0; sk <= pos; ++sk) {
                const float* kvec = handle->k_cache[l].data() + (static_cast<size_t>(sk) * KVH + kvh) * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += qvec[d] * kvec[d];
                float sc = dot * attn_scale;
                scores[sk] = sc;
                if (sc > max_sc) max_sc = sc;
            }
            float sum_e = 0.0f;
            for (int sk = 0; sk <= pos; ++sk) {
                scores[sk] = std::exp(scores[sk] - max_sc);
                sum_e += scores[sk];
            }
            float inv_se = 1.0f / sum_e;
            float* out_vec = ctx.data() + static_cast<size_t>(head) * HD;
            for (int sk = 0; sk <= pos; ++sk) {
                float p = scores[sk] * inv_se;
                const float* vvec = handle->v_cache[l].data() + (static_cast<size_t>(sk) * KVH + kvh) * HD;
                for (int d = 0; d < HD; ++d) out_vec[d] += p * vvec[d];
            }
        }

        q4_matmul_forward(*handle->pool, L.wo, ctx.data(), o_proj.data(), 1);
        if (use_lora) {
            lora_forward_add(L.lora_o, ctx.data(), o_proj.data(), 1, h_lora);
        }
        for (int i = 0; i < D; ++i) x[i] += o_proj[i];

        rmsnorm_forward(x.data(), L.ffn_norm.data(), xn.data(), nullptr, 1, D, cfg.rms_norm_eps);
        q4_matmul_forward(*handle->pool, L.wgate, xn.data(), gate.data(), 1);
        q4_matmul_forward(*handle->pool, L.wup, xn.data(), up.data(), 1);
        for (int i = 0; i < I; ++i) {
            float g = gate[i];
            ffn_hid[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
        q4_matmul_forward(*handle->pool, L.wdown, ffn_hid.data(), ffn_out.data(), 1);
        for (int i = 0; i < D; ++i) x[i] += ffn_out[i];
    }

    rmsnorm_forward(x.data(), handle->output_norm.data(), xn.data(), nullptr, 1, D, cfg.rms_norm_eps);
    q4_matmul_forward(*handle->pool, handle->output, xn.data(), out_logits, 1);
    if (use_lora) {
        lora_forward_add(handle->lora_output, xn.data(), out_logits, 1, h_lora);
    }
    return 0;
}

TRIPWIRE_API int32_t tripwire_slm_sample_masked_argmax(
    float* logits,
    const uint8_t* allow_mask,
    int32_t vocab_size
) {
    if (!logits || vocab_size <= 0) return 0;
    int32_t best_id = 0;
    float best_val = -1e35f;
    for (int32_t v = 0; v < vocab_size; ++v) {
        if (allow_mask && allow_mask[v] == 0) {
            logits[v] = -1e30f;
            continue;
        }
        if (logits[v] > best_val) {
            best_val = logits[v];
            best_id = v;
        }
    }
    return best_id;
}

TRIPWIRE_API int32_t tripwire_slm_is_merged(TripwireSLMHandle* handle) {
    return (handle && handle->is_merged) ? 1 : 0;
}

TRIPWIRE_API int32_t tripwire_slm_has_lora(TripwireSLMHandle* handle) {
    return (handle && handle->has_lora) ? 1 : 0;
}

TRIPWIRE_API int64_t tripwire_slm_param_count(TripwireSLMHandle* handle) {
    if (!handle || !handle->loaded) return 0;
    int64_t total = static_cast<int64_t>(handle->token_embd.ne0) * handle->token_embd.ne1;
    for (const auto& L : handle->layers) {
        total += static_cast<int64_t>(L.attn_norm.size());
        total += static_cast<int64_t>(L.wq.ne0) * L.wq.ne1;
        total += static_cast<int64_t>(L.wk.ne0) * L.wk.ne1;
        total += static_cast<int64_t>(L.wv.ne0) * L.wv.ne1;
        total += static_cast<int64_t>(L.wo.ne0) * L.wo.ne1;
        total += static_cast<int64_t>(L.ffn_norm.size());
        total += static_cast<int64_t>(L.wgate.ne0) * L.wgate.ne1;
        total += static_cast<int64_t>(L.wup.ne0) * L.wup.ne1;
        total += static_cast<int64_t>(L.wdown.ne0) * L.wdown.ne1;
    }
    total += static_cast<int64_t>(handle->output_norm.size());
    total += static_cast<int64_t>(handle->output.ne0) * handle->output.ne1;
    return total;
}

}  // extern "C"
