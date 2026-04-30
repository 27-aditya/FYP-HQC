/**
 * @file gf_tower.c
 * @brief Tower field GF(2^2) ⊂ GF(2^4) ⊂ GF(2^8) — constant-time implementation.
 *
 * Tower construction
 * ==================
 *   Level 0 – GF(2)   (single bits)
 *   Level 1 – GF(2^2) with poly  p1(x) = x² + x + 1
 *               Elements: 2-bit values {0,1,ω,ω+1}, ω=2 primitive.
 *   Level 2 – GF(2^4) = GF(2^2)[y] / (y² + y + ω)
 *               Element (a1,a0): bits[3:2]=a1, bits[1:0]=a0.
 *   Level 3 – GF(2^8) = GF(2^4)[z] / (z² + z + δ)
 *               Element (A1,A0): bits[7:4]=A1, bits[3:0]=A0.
 *               δ = 4 (= the element y in GF(2^4), encoded as 0b0100).
 *
 * Basis conversion
 * ================
 *   HQC uses the standard polynomial basis for GF(2^8) modulo 0x11D.
 *   A one-time init discovers the image of the primitive element α=2 inside
 *   the tower field and builds two 256-byte tables (poly→tower, tower→poly).
 *   These tables are used only for basis conversion (never secret-indexed in
 *   the fast path); the vectorised version performs the same conversion via
 *   PSHUFB nibble substitution, which is constant-time on x86.
 *
 * Constant-time guarantees
 * ========================
 *   gf2_mul, gf4_mul, gf8_tower_mul: only AND / XOR, no branches on secrets.
 *   gf_mul_vect_tower: AVX2 AND / XOR / PSHUFB only, no secret-indexed loads.
 */

#include "gf_tower.h"
#include "parameters.h"

#include <immintrin.h>
#include <stdint.h>
#include <string.h>

/* Forward declaration: implemented in gf.c (same translation unit group) */
void gf_generate(uint16_t *exp, uint16_t *log, const int16_t m);

/* =========================================================================
 *  GF(2^2) arithmetic  –  poly x²+x+1,  ω = 2  is primitive
 * ========================================================================= */

/**
 * @brief Multiply two elements of GF(2^2).
 *
 * Uses the closed-form formula derived from poly x²+x+1:
 *   r0 = a0·b0  ⊕  a1·b1
 *   r1 = a0·b1  ⊕  a1·b0  ⊕  a1·b1
 * All operations are single-bit AND / XOR — branch-free.
 *
 * @param a 2-bit GF(2^2) element (bits [1:0]).
 * @param b 2-bit GF(2^2) element (bits [1:0]).
 * @return  a * b as a 2-bit GF(2^2) element.
 */
static inline uint8_t gf2_mul(uint8_t a, uint8_t b) {
    uint8_t a0 = a & 1U;
    uint8_t a1 = (a >> 1) & 1U;
    uint8_t b0 = b & 1U;
    uint8_t b1 = (b >> 1) & 1U;
    uint8_t a1b1 = a1 & b1;
    uint8_t r0 = (a0 & b0) ^ a1b1;
    uint8_t r1 = (a0 & b1) ^ (a1 & b0) ^ a1b1;
    return (r1 << 1) | r0;
}

/**
 * @brief Square an element of GF(2^2).
 *
 * In GF(2^2): a² for a=(a1,a0) gives (a1, a0⊕a1).
 * Derived from a·a using the formula above.
 */
static inline uint8_t gf2_sq(uint8_t a) {
    /* a1b1 = a1^2 = a1, a0b0 = a0^2 = a0 */
    uint8_t a0 = a & 1U;
    uint8_t a1 = (a >> 1) & 1U;
    /* r0 = a0 ^ a1,  r1 = a1 */
    return (a1 << 1) | (a0 ^ a1);
}

/**
 * @brief Multiply an element of GF(2^2) by ω = 2.
 *
 * In GF(2^2) with poly x²+x+1:  ω·(a1,a0) = (a0⊕a1, a1).
 */
static inline uint8_t gf2_mul_w(uint8_t a) {
    uint8_t a0 = a & 1U;
    uint8_t a1 = (a >> 1) & 1U;
    return ((a0 ^ a1) << 1) | a1;
}

/* =========================================================================
 *  GF(2^4) arithmetic  –  GF(2^2)[y] / (y²+y+ω),  ω=2
 *  Element (a1,a0): bits[3:2]=a1, bits[1:0]=a0, a1,a0 ∈ GF(2^2)
 * ========================================================================= */

/**
 * @brief Multiply two elements of GF(2^4).
 *
 * Schoolbook multiplication modulo y²+y+ω:
 *   c1 = (a0⊕a1)·(b0⊕b1) ⊕ a0·b0   [Karatsuba cross-term + a1·b1 cancel]
 *   c0 = a0·b0  ⊕  ω·(a1·b1)
 * Branch-free: only gf2_mul, gf2_mul_w, XOR.
 *
 * @param a 4-bit GF(2^4) element.
 * @param b 4-bit GF(2^4) element.
 * @return  a * b as a 4-bit GF(2^4) element.
 */
static inline uint8_t gf4_mul(uint8_t a, uint8_t b) {
    uint8_t a0 = a & 3U;
    uint8_t a1 = (a >> 2) & 3U;
    uint8_t b0 = b & 3U;
    uint8_t b1 = (b >> 2) & 3U;
    uint8_t a0b0 = gf2_mul(a0, b0);
    uint8_t a1b1 = gf2_mul(a1, b1);
    uint8_t c1 = gf2_mul(a0 ^ a1, b0 ^ b1) ^ a0b0;
    uint8_t c0 = a0b0 ^ gf2_mul_w(a1b1);
    return (c1 << 2) | c0;
}

/**
 * @brief Square an element of GF(2^4).
 *
 * (a1,a0)² = (a1², a0² ⊕ ω·a1²) because (a1·y+a0)² = a1²·y² + a0²
 * and y² = y+ω, so a1²·(y+ω)+a0² = a1²·y + (a1²·ω ⊕ a0²).
 */
static inline uint8_t gf4_sq(uint8_t a) {
    uint8_t a0 = a & 3U;
    uint8_t a1 = (a >> 2) & 3U;
    uint8_t a0s = gf2_sq(a0);
    uint8_t a1s = gf2_sq(a1);
    return (a1s << 2) | (a0s ^ gf2_mul_w(a1s));
}

/**
 * @brief Multiply a GF(2^4) element by δ = 0x04 (= y in the tower).
 *
 * δ = (1,0) in GF(2^4) representation (a1=1, a0=0), i.e. the element y.
 * (a1,a0)·y  =  a1·y² + a0·y
 *            =  a1·(y+ω) + a0·y       since y²=y+ω
 *            =  (a1⊕a0)·y + a1·ω
 * c1 = a1⊕a0,  c0 = gf2_mul_w(a1)
 */
static inline uint8_t gf4_mul_delta(uint8_t a) {
    uint8_t a0 = a & 3U;
    uint8_t a1 = (a >> 2) & 3U;
    uint8_t c1 = a1 ^ a0;
    uint8_t c0 = gf2_mul_w(a1);
    return (c1 << 2) | c0;
}

/* =========================================================================
 *  GF(2^8) arithmetic  –  GF(2^4)[z] / (z²+z+δ),  δ = 4 (= y ∈ GF(2^4))
 *  Element (A1,A0): bits[7:4]=A1, bits[3:0]=A0, A1,A0 ∈ GF(2^4)
 * ========================================================================= */

/**
 * @brief Multiply two elements of GF(2^8) in the tower basis.
 *
 * Schoolbook mod z²+z+δ:
 *   C1 = (A0⊕A1)·(B0⊕B1) ⊕ A0·B0
 *   C0 = A0·B0  ⊕  δ·(A1·B1)
 * Branch-free: only gf4_mul, gf4_mul_delta, XOR.
 *
 * @param a 8-bit GF(2^8) element in tower basis.
 * @param b 8-bit GF(2^8) element in tower basis.
 * @return  a * b in GF(2^8) in tower basis.
 */
static inline uint8_t gf8_tower_mul(uint8_t a, uint8_t b) {
    uint8_t A0 = a & 0x0FU;
    uint8_t A1 = (a >> 4) & 0x0FU;
    uint8_t B0 = b & 0x0FU;
    uint8_t B1 = (b >> 4) & 0x0FU;
    uint8_t A0B0 = gf4_mul(A0, B0);
    uint8_t A1B1 = gf4_mul(A1, B1);
    uint8_t C1 = gf4_mul(A0 ^ A1, B0 ^ B1) ^ A0B0;
    uint8_t C0 = A0B0 ^ gf4_mul_delta(A1B1);
    return (C1 << 4) | C0;
}

/* =========================================================================
 *  Basis conversion initialisation
 * ========================================================================= */

/* Conversion tables from poly basis (0x11D) ↔ tower basis */
static uint8_t poly_to_tower[256];
static uint8_t tower_to_poly[256];

/* 4-bit PSHUFB tables for vectorised basis conversion (lo/hi nibble) */
static uint8_t p2t_lo[16];  /* poly→tower, low  nibble */
static uint8_t p2t_hi[16];  /* poly→tower, high nibble */
static uint8_t t2p_lo[16];  /* tower→poly, low  nibble */
static uint8_t t2p_hi[16];  /* tower→poly, high nibble */

static int tower_ready = 0;

/**
 * @brief Power in the tower field.  Computes base^exp.
 */
static uint8_t tower_pow(uint8_t base, int exp) {
    uint8_t result = 1; /* multiplicative identity in tower */
    /* identity in tower: (A1=0, A0=(a1=0,a0=1)) = 0x01 */
    for (int i = 0; i < exp; i++) {
        result = gf8_tower_mul(result, base);
    }
    return result;
}

/**
 * @brief Evaluate the HQC irreducible polynomial 0x11D at a tower element.
 *
 * p(x) = x^8 + x^4 + x^3 + x^2 + 1
 * Returns 0 iff x is a root, i.e. a valid image of the poly-basis generator.
 */
static uint8_t eval_poly_11D(uint8_t x) {
    /* In tower arithmetic: all XOR, no branches */
    uint8_t x2 = gf8_tower_mul(x, x);
    uint8_t x3 = gf8_tower_mul(x2, x);
    uint8_t x4 = gf8_tower_mul(x2, x2);
    uint8_t x8 = gf8_tower_mul(x4, x4);
    /* 1 in tower basis = 0x01 */
    return x8 ^ x4 ^ x3 ^ x2 ^ 0x01U;
}

void gf_tower_init(void) {
    if (tower_ready) {
        return;
    }

    /* Build local exp/log tables via the existing generator */
    uint16_t gf_exp_local[258];
    uint16_t gf_log_local[256];
    gf_generate(gf_exp_local, gf_log_local, PARAM_M);

    /*
     * Step 1: Find a root of x^8+x^4+x^3+x^2+1 = 0 in the tower field.
     * This root is the image of the standard poly-basis generator α=2.
     */
    uint8_t alpha_tower = 0;
    for (int t = 1; t < 256; t++) {
        if (eval_poly_11D((uint8_t)t) == 0) {
            alpha_tower = (uint8_t)t;
            break;
        }
    }

    /*
     * Step 2: Build poly→tower table.
     *   poly_to_tower[0]                = 0
     *   poly_to_tower[gf_exp_local[i]]  = tower_pow(alpha_tower, i)
     */
    poly_to_tower[0] = 0;
    for (int i = 0; i < PARAM_GF_MUL_ORDER; i++) {
        poly_to_tower[gf_exp_local[i]] = tower_pow(alpha_tower, i);
    }

    /*
     * Step 3: Build tower→poly table (inverse).
     */
    tower_to_poly[0] = 0;
    for (int a = 1; a < 256; a++) {
        tower_to_poly[poly_to_tower[a]] = (uint8_t)a;
    }

    /*
     * Step 4: Build 4-bit nibble tables for PSHUFB-based vectorised conversion.
     */
    for (int n = 0; n < 16; n++) {
        p2t_lo[n] = poly_to_tower[n];
        p2t_hi[n] = poly_to_tower[n << 4];
        t2p_lo[n] = tower_to_poly[n];
        t2p_hi[n] = tower_to_poly[n << 4];
    }

    tower_ready = 1;
}

/* =========================================================================
 *  Scalar interface — for direct use / testing
 * ========================================================================= */

uint16_t gf_poly_to_tower(uint16_t a) {
    if (!tower_ready) {
        gf_tower_init();
    }
    return poly_to_tower[a & 0xFFU];
}

uint16_t gf_tower_to_poly(uint16_t a) {
    if (!tower_ready) {
        gf_tower_init();
    }
    return tower_to_poly[a & 0xFFU];
}

uint16_t gf_mul_tower_noconv(uint16_t a, uint16_t b) {
    return gf8_tower_mul((uint8_t)a, (uint8_t)b);
}

uint16_t gf_sq_tower_noconv(uint16_t a) {
    return gf8_tower_mul((uint8_t)a, (uint8_t)a);
}

uint16_t gf_mul_tower(uint16_t a, uint16_t b) {
    if (!tower_ready) {
        gf_tower_init();
    }
    uint8_t ta = poly_to_tower[a & 0xFFU];
    uint8_t tb = poly_to_tower[b & 0xFFU];
    uint8_t tc = gf8_tower_mul(ta, tb);
    return (uint16_t)tower_to_poly[tc];
}

/* =========================================================================
 *  Vectorised 16-way GF(2^8) multiplication using the tower field
 * ========================================================================= */

/**
 * @brief Apply a nibble-split substitution box via PSHUFB (constant-time).
 *
 * For each byte x in the input, computes:
 *   tbl_hi[x >> 4]  ^  tbl_lo[x & 0xF]
 * This is a standard CT byte-substitution technique requiring only
 * PSHUFB + PAND + XOR — no secret-indexed memory loads.
 *
 * @param v      Input: 32 bytes (low byte of each 16-bit lane matters).
 * @param tbl_lo 16-byte substitution for low nibble.
 * @param tbl_hi 16-byte substitution for high nibble.
 * @return       Substituted result.
 */
static inline __m256i nibble_sub(__m256i v,
                                 const uint8_t *tbl_lo,
                                 const uint8_t *tbl_hi) {
    /* Broadcast the two 16-byte tables into 256-bit registers */
    __m128i tlo128 = _mm_loadu_si128((const __m128i *)tbl_lo);
    __m128i thi128 = _mm_loadu_si128((const __m128i *)tbl_hi);
    __m256i TLO = _mm256_broadcastsi128_si256(tlo128);
    __m256i THI = _mm256_broadcastsi128_si256(thi128);

    /* Low-nibble mask: 0x0F repeated in every byte */
    __m256i LO_MASK = _mm256_set1_epi8(0x0F);

    /* Low nibble of each byte → index into TLO */
    __m256i lo_idx = _mm256_and_si256(v, LO_MASK);
    __m256i sub_lo = _mm256_shuffle_epi8(TLO, lo_idx);

    /* High nibble of each byte → index into THI */
    __m256i hi_idx = _mm256_and_si256(_mm256_srli_epi16(v, 4), LO_MASK);
    __m256i sub_hi = _mm256_shuffle_epi8(THI, hi_idx);

    return _mm256_xor_si256(sub_lo, sub_hi);
}

/*
 * Tower-basis vectorised GF(2^4) multiplication helpers.
 *
 * Each 16-bit lane of the AVX2 register holds one GF(2^4) element
 * in its low 4 bits.  We compute 16 GF(2^4) multiplications in parallel
 * using 4-bit slices mapped to the 8 individual GF(2^2) sub-elements
 * and combine them.
 *
 * For clarity the implementation follows the same algebraic path as
 * the scalar helpers above, but operates lane-wise on __m256i.
 */

/* GF(2^2) multiplication: operates on 2-bit fields packed in 16-bit lanes.
 * a and b each have 2-bit GF(2^2) values in bits[1:0] of each 16-bit lane. */
static inline __m256i gf2_mul_v(__m256i a, __m256i b) {
    __m256i mask1 = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_and_si256(a, mask1);
    __m256i a1 = _mm256_and_si256(_mm256_srli_epi16(a, 1), mask1);
    __m256i b0 = _mm256_and_si256(b, mask1);
    __m256i b1 = _mm256_and_si256(_mm256_srli_epi16(b, 1), mask1);
    /* a1b1 = a1 AND b1 */
    __m256i a1b1 = _mm256_and_si256(a1, b1);
    /* r0 = (a0&b0) ^ a1b1 */
    __m256i r0 = _mm256_xor_si256(_mm256_and_si256(a0, b0), a1b1);
    /* r1 = (a0&b1) ^ (a1&b0) ^ a1b1 */
    __m256i r1 = _mm256_xor_si256(
                     _mm256_xor_si256(_mm256_and_si256(a0, b1),
                                      _mm256_and_si256(a1, b0)),
                     a1b1);
    return _mm256_or_si256(r0, _mm256_slli_epi16(r1, 1));
}

/* GF(2^2) multiply-by-ω (ω=2): (a1,a0) → (a0^a1, a1) */
static inline __m256i gf2_mul_w_v(__m256i a) {
    __m256i mask1 = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_and_si256(a, mask1);
    __m256i a1 = _mm256_and_si256(_mm256_srli_epi16(a, 1), mask1);
    __m256i r1 = _mm256_xor_si256(a0, a1);
    return _mm256_or_si256(a1, _mm256_slli_epi16(r1, 1));
}

/* GF(2^4) multiplication on low 4 bits of each 16-bit lane */
static inline __m256i gf4_mul_v(__m256i a, __m256i b) {
    __m256i mask2 = _mm256_set1_epi16(3);
    __m256i A0 = _mm256_and_si256(a, mask2);
    __m256i A1 = _mm256_and_si256(_mm256_srli_epi16(a, 2), mask2);
    __m256i B0 = _mm256_and_si256(b, mask2);
    __m256i B1 = _mm256_and_si256(_mm256_srli_epi16(b, 2), mask2);
    __m256i A0B0 = gf2_mul_v(A0, B0);
    __m256i A1B1 = gf2_mul_v(A1, B1);
    __m256i C1 = _mm256_xor_si256(gf2_mul_v(_mm256_xor_si256(A0, A1),
                                              _mm256_xor_si256(B0, B1)),
                                   A0B0);
    __m256i C0 = _mm256_xor_si256(A0B0, gf2_mul_w_v(A1B1));
    return _mm256_or_si256(_mm256_and_si256(C0, mask2),
                           _mm256_slli_epi16(_mm256_and_si256(C1, mask2), 2));
}

/* GF(2^4) multiply-by-δ (δ=y=(1,0)): c1=a1^a0, c0=gf2_mul_w(a1) */
static inline __m256i gf4_mul_delta_v(__m256i a) {
    __m256i mask2 = _mm256_set1_epi16(3);
    __m256i A0 = _mm256_and_si256(a, mask2);
    __m256i A1 = _mm256_and_si256(_mm256_srli_epi16(a, 2), mask2);
    __m256i C1 = _mm256_xor_si256(A1, A0);
    __m256i C0 = gf2_mul_w_v(A1);
    return _mm256_or_si256(_mm256_and_si256(C0, mask2),
                           _mm256_slli_epi16(_mm256_and_si256(C1, mask2), 2));
}

/* GF(2^8) tower multiplication on low 8 bits of each 16-bit lane */
static inline __m256i gf8_tower_mul_v(__m256i a, __m256i b) {
    __m256i maskF = _mm256_set1_epi16(0x0F);
    __m256i A0 = _mm256_and_si256(a, maskF);
    __m256i A1 = _mm256_and_si256(_mm256_srli_epi16(a, 4), maskF);
    __m256i B0 = _mm256_and_si256(b, maskF);
    __m256i B1 = _mm256_and_si256(_mm256_srli_epi16(b, 4), maskF);
    __m256i A0B0 = gf4_mul_v(A0, B0);
    __m256i A1B1 = gf4_mul_v(A1, B1);
    __m256i C1 = _mm256_xor_si256(gf4_mul_v(_mm256_xor_si256(A0, A1),
                                              _mm256_xor_si256(B0, B1)),
                                   A0B0);
    __m256i C0 = _mm256_xor_si256(A0B0, gf4_mul_delta_v(A1B1));
    return _mm256_or_si256(_mm256_and_si256(C0, maskF),
                           _mm256_slli_epi16(_mm256_and_si256(C1, maskF), 4));
}

__m256i gf_poly_to_tower_vect(__m256i a) {
    if (!tower_ready) {
        gf_tower_init();
    }
    return nibble_sub(a, p2t_lo, p2t_hi);
}

__m256i gf_tower_to_poly_vect(__m256i a) {
    if (!tower_ready) {
        gf_tower_init();
    }
    return nibble_sub(a, t2p_lo, t2p_hi);
}

__m256i gf_mul_vect_tower_noconv(__m256i a, __m256i b) {
    return gf8_tower_mul_v(a, b);
}

__m256i gf_mul_vect_tower(__m256i a, __m256i b) {
    if (!tower_ready) {
        gf_tower_init();
    }

    /* Convert poly basis → tower basis using nibble substitution (CT PSHUFB).
     * The input is 16 elements, one in the low byte of each 16-bit lane.
     * The high bytes are 0, and since poly_to_tower[0] = 0, the high bytes remain 0. */
    __m256i ta = nibble_sub(a, p2t_lo, p2t_hi);
    __m256i tb = nibble_sub(b, p2t_lo, p2t_hi);

    /* Multiply in tower basis (pure AND/XOR on 16-bit lanes, low 8 bits used) */
    __m256i tc = gf8_tower_mul_v(ta, tb);

    /* Convert tower basis → poly basis */
    return nibble_sub(tc, t2p_lo, t2p_hi);
}
