/**
 * @file gf_tower.h
 * @brief Tower field arithmetic: GF(2^2) ⊂ GF(2^4) ⊂ GF(2^8)
 *
 * Implements GF(2^8) multiplication via a three-level tower:
 *   - GF(2^2)  with irreducible poly  p(x) = x² + x + 1
 *   - GF(2^4)  = GF(2^2)[y] / (y² + y + ω),   ω = 0x2 in GF(2^2)
 *   - GF(2^8)  = GF(2^4)[z] / (z² + z + δ),   δ chosen to be irreducible
 *
 * All inner operations are purely algebraic (AND / XOR on bits) with no
 * data-dependent branches or table look-ups, giving a provably
 * constant-time multiplication.
 *
 * A one-time initialisation step (gf_tower_init) builds two 256-byte
 * conversion tables so that elements can be translated between HQC's
 * standard polynomial basis (irreducible poly 0x11D) and the tower basis.
 * The vectorised path (gf_mul_vect_tower) converts to tower basis, performs
 * the tower multiplication, and converts back using PSHUFB-based nibble
 * substitution — all constant-time.
 */

#ifndef HQC_GF_TOWER_H
#define HQC_GF_TOWER_H

#include <immintrin.h>
#include <stdint.h>

/**
 * @brief Initialise the tower-field conversion tables.
 *
 * Must be called once before any gf_mul_tower / gf_mul_vect_tower call.
 * Subsequent calls are idempotent (guarded by an internal flag).
 */
void gf_tower_init(void);

/**
 * @brief Multiply two GF(2^8) elements in the standard (polynomial) basis.
 *
 * Equivalent to gf_mul() but implemented via the three-level tower.
 * Constant-time: no branches, no secret-indexed loads.
 *
 * @param a Element of GF(2^8) in the standard polynomial basis (0x11D).
 * @param b Element of GF(2^8) in the standard polynomial basis.
 * @return  a * b in GF(2^8), in the standard polynomial basis.
 */
uint16_t gf_mul_tower(uint16_t a, uint16_t b);

/**
 * @brief Vectorised 16-way GF(2^8) multiplication using the tower field.
 *
 * Multiplies 16 packed GF(2^8) elements stored as 16-bit lanes (upper byte
 * ignored) in AVX2 registers.  Constant-time: basis conversion uses PSHUFB
 * nibble substitution; multiplication uses only AND / XOR on AVX2 registers.
 *
 * @param a 16 GF(2^8) elements (one per 16-bit lane, low byte used).
 * @param b 16 GF(2^8) elements (one per 16-bit lane, low byte used).
 * @return  Componentwise a[i] * b[i] in GF(2^8), same lane packing.
 */
__m256i gf_mul_vect_tower(__m256i a, __m256i b);

/**
 * @brief Convert a scalar from polynomial basis to tower basis.
 */
uint16_t gf_poly_to_tower(uint16_t a);

/**
 * @brief Convert a scalar from tower basis to polynomial basis.
 */
uint16_t gf_tower_to_poly(uint16_t a);

/**
 * @brief Multiply two GF(2^8) elements already in the tower basis.
 */
uint16_t gf_mul_tower_noconv(uint16_t a, uint16_t b);

/**
 * @brief Square a GF(2^8) element already in the tower basis.
 */
uint16_t gf_sq_tower_noconv(uint16_t a);

/**
 * @brief Convert 16 GF(2^8) elements (packed in AVX2) from polynomial to tower basis.
 */
__m256i gf_poly_to_tower_vect(__m256i a);

/**
 * @brief Convert 16 GF(2^8) elements (packed in AVX2) from tower to polynomial basis.
 */
__m256i gf_tower_to_poly_vect(__m256i a);

/**
 * @brief Vectorised 16-way multiplication for elements already in the tower basis.
 */
__m256i gf_mul_vect_tower_noconv(__m256i a, __m256i b);

#endif /* HQC_GF_TOWER_H */
