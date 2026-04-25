#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <string.h>

#define TRIALS    10000000
#define N_256     70   // ~HQC-1 size: ceil(17669/256)

// Fill dummy data
static __m256i data[N_256];

// ---- OLD: shift-and-mask method ----
uint64_t popcount_old(const __m256i* d, uint32_t n) {
    __m256i count = _mm256_setzero_si256();
    __m256i m1 = _mm256_set1_epi8(0x55), m2 = _mm256_set1_epi8(0x33), m4 = _mm256_set1_epi8(0x0F);
    for (uint32_t i = 0; i < n; i++) {
        __m256i v = _mm256_loadu_si256(&d[i]);
        v = _mm256_sub_epi8(v, _mm256_and_si256(_mm256_srli_epi16(v, 1), m1));
        v = _mm256_add_epi8(_mm256_and_si256(v, m2), _mm256_and_si256(_mm256_srli_epi16(v, 2), m2));
        v = _mm256_and_si256(_mm256_add_epi8(v, _mm256_srli_epi16(v, 4)), m4);
        count = _mm256_add_epi64(count, _mm256_sad_epu8(v, _mm256_setzero_si256()));
    }
    uint64_t res[4]; _mm256_storeu_si256((__m256i*)res, count);
    return res[0]+res[1]+res[2]+res[3];
}

// ---- NEW: PSHUFB lookup method ----
uint64_t popcount_new(const __m256i* d, uint32_t n) {
    __m256i count = _mm256_setzero_si256();
    __m256i lookup = _mm256_setr_epi8(
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    __m256i low_mask = _mm256_set1_epi8(0x0F);
    for (uint32_t i = 0; i < n; i++) {
        __m256i v = _mm256_loadu_si256(&d[i]);
        __m256i lo = _mm256_and_si256(v, low_mask);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        __m256i c  = _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo), _mm256_shuffle_epi8(lookup, hi));
        count = _mm256_add_epi64(count, _mm256_sad_epu8(c, _mm256_setzero_si256()));
    }
    uint64_t res[4]; _mm256_storeu_si256((__m256i*)res, count);
    return res[0]+res[1]+res[2]+res[3];
}

static inline uint64_t now_ns() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + t.tv_nsec;
}

int main() {
    // init data with random-ish values
    for (int i = 0; i < N_256; i++)
        data[i] = _mm256_set_epi64x(0xDEADBEEFCAFEBABEULL, 0x123456789ABCDEF0ULL,
                                     0xFEDCBA9876543210ULL, 0xA5A5A5A5A5A5A5A5ULL);

    volatile uint64_t result = 0;

    // Warm up
    for (int i = 0; i < 100000; i++) result += popcount_old(data, N_256);
    for (int i = 0; i < 100000; i++) result += popcount_new(data, N_256);

    // Benchmark OLD
    uint64_t t0 = now_ns();
    for (int i = 0; i < TRIALS; i++) result += popcount_old(data, N_256);
    uint64_t t1 = now_ns();

    // Benchmark NEW
    uint64_t t2 = now_ns();
    for (int i = 0; i < TRIALS; i++) result += popcount_new(data, N_256);
    uint64_t t3 = now_ns();

    double old_ns = (double)(t1 - t0) / TRIALS;
    double new_ns = (double)(t3 - t2) / TRIALS;

    printf("=== vect_popcount Benchmark (HQC-1 size, %d trials) ===\n", TRIALS);
    printf("OLD (shift-and-mask): %.2f ns/call\n", old_ns);
    printf("NEW (PSHUFB lookup):  %.2f ns/call\n", new_ns);
    printf("Speedup:              %.2fx\n", old_ns / new_ns);
    printf("(result=%llu to prevent dead-code elimination)\n", (unsigned long long)result);
    return 0;
}
