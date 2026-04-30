/**
 * @file gf.c
 * @brief Galois field implementation optimized with dynamic lookup table inversion.
 */

#include "gf.h"
#include <stdint.h>
#include "parameters.h"

static uint16_t gf_reduce(uint16_t x);

// Global state for the optimized inversion table
static uint8_t fast_inv_table[256];
static int table_initialized = 0;

/**
 * @brief Internal helper to initialize the inversion table using the 
 * repository's existing field generation logic.
 */
static void init_inv_table() {
    uint16_t exp[258];
    uint16_t log[256];
    
    // Use the existing generator to ensure 100% mathematical compatibility
    gf_generate(exp, log, 8); 
    
    fast_inv_table[0] = 0; // By convention, inverse of 0 is 0
    for (int i = 0; i < 255; i++) {
        // Field property: alpha^i * alpha^(255-i) = alpha^255 = 1
        fast_inv_table[exp[i]] = (uint8_t)exp[255 - i];
    }
    table_initialized = 1;
}

/**
 * @brief Optimized Inversion using O(1) Lookup Table.
 * Replaces the 11-step squaring/multiplication addition chain.
 */
uint16_t gf_inverse(uint16_t a) {
    if (!table_initialized) {
        init_inv_table();
    }
    return (uint16_t)fast_inv_table[a & 0xFF];
}

/**
 * @brief Reduce a polynomial modulo PARAM_GF_POLY in GF(2^8).
 */
static uint16_t gf_reduce(uint16_t x) {
    uint64_t mod;
    const int reduction_steps = 2;
    const size_t gf_reduction_tap_count = 3;
    static const uint8_t gf_reduction_taps[] = {4, 3, 2};

    for (int i = 0; i < reduction_steps; ++i) {
        mod = x >> PARAM_M;
        x &= (1 << PARAM_M) - 1;
        x ^= mod;

        uint16_t z1 = 0;
        for (size_t j = gf_reduction_tap_count; j; --j) {
            uint16_t z2 = gf_reduction_taps[j - 1];
            uint16_t dist = z2 - z1;
            mod <<= dist;
            x ^= mod;
            z1 = z2;
        }
    }
    return x;
}

#ifndef USE_TOWER_FIELD
/**
 * Multiplies two elements of GF(2^8) using pclmulqdq.
 */
uint16_t gf_mul(uint16_t a, uint16_t b) {
    __m128i va = _mm_cvtsi32_si128(a);
    __m128i vb = _mm_cvtsi32_si128(b);
    __m128i vab = _mm_clmulepi64_si128(va, vb, 0);
    uint32_t ab = _mm_cvtsi128_si32(vab);

    return gf_reduce(ab);
}

/**
 * Vectorized 16-way multiplication in GF(2^8).
 */
__m256i gf_mul_vect(__m256i a, __m256i b) {
    __m128i al = _mm256_extractf128_si256(a, 0);
    __m128i ah = _mm256_extractf128_si256(a, 1);
    __m128i bl = _mm256_extractf128_si256(b, 0);
    __m128i bh = _mm256_extractf128_si256(b, 1);

    __m128i abl0 = _mm_clmulepi64_si128(al & maskl, bl & maskl, 0x0);
    abl0 &= middlemaskl;
    abl0 ^= (_mm_clmulepi64_si128(al & maskh, bl & maskh, 0x0) & middlemaskh);

    __m128i abh0 = _mm_clmulepi64_si128(al & maskl, bl & maskl, 0x11);
    abh0 &= middlemaskl;
    abh0 ^= (_mm_clmulepi64_si128(al & maskh, bl & maskh, 0x11) & middlemaskh);

    abl0 = _mm_shuffle_epi8(abl0, indexl);
    abl0 ^= _mm_shuffle_epi8(abh0, indexh);

    __m128i abl1 = _mm_clmulepi64_si128(ah & maskl, bh & maskl, 0x0);
    abl1 &= middlemaskl;
    abl1 ^= (_mm_clmulepi64_si128(ah & maskh, bh & maskh, 0x0) & middlemaskh);

    __m128i abh1 = _mm_clmulepi64_si128(ah & maskl, bh & maskl, 0x11);
    abh1 &= middlemaskl;
    abh1 ^= (_mm_clmulepi64_si128(ah & maskh, bh & maskh, 0x11) & middlemaskh);

    abl1 = _mm_shuffle_epi8(abl1, indexl);
    abl1 ^= _mm_shuffle_epi8(abh1, indexh);

    __m256i ret = _mm256_set_m128i(abl1, abl0);
    __m256i aux = mr0;

    for (int32_t i = 0; i < 7; i++) {
        ret ^= red[i] & _mm256_cmpeq_epi16((ret & aux), aux);
        aux = aux << 1;
    }

    ret &= lastMask;
    return ret;
}
#endif /* !USE_TOWER_FIELD */

/**
 * Standard GF(2^8) squaring.
 */
uint16_t gf_square(uint16_t a) {
    uint32_t b = a;
    uint32_t s = b & 1;
    for (size_t i = 1; i < PARAM_M; ++i) {
        b <<= 1;
        s ^= b & (1 << 2 * i);
    }
    return gf_reduce(s);
}

/**
 * Standard field generator (exported for initialization).
 */
void gf_generate(uint16_t *exp, uint16_t *log, const int16_t m) {
    uint16_t elt = 1;
    uint16_t alpha = 2;
    uint16_t gf_poly = PARAM_GF_POLY;

    for (size_t i = 0; i < (1U << m) - 1; ++i) {
        exp[i] = elt;
        log[elt] = (uint16_t)i;
        elt *= alpha;
        if (elt >= 1 << m) elt ^= gf_poly;
    }
    exp[(1 << m) - 1] = 1;
    exp[1 << m] = 2;
    exp[(1 << m) + 1] = 4;
    log[0] = 0;
}