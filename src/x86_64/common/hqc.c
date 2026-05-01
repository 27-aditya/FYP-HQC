#include "hqc.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "code.h"
#include "crypto_memset.h"
#include "gf2x.h"
#include "parameters.h"
#include "symmetric.h"
#include "vector.h"
#ifdef VERBOSE
#include <stdio.h>
#endif

// Helper for alignment
static void* malloc_aligned(size_t size) {
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64, size) != 0) return NULL;
    memset(ptr, 0, size);
    return ptr;
}

void hqc_pke_keygen(uint8_t *ek_pke, uint8_t *dk_pke, uint8_t *seed) {
    uint8_t keypair_seed[2 * SEED_BYTES] = {0};
    uint8_t *seed_dk = keypair_seed;
    uint8_t *seed_ek = keypair_seed + SEED_BYTES;
    shake256_xof_ctx dk_xof_ctx = {0};
    shake256_xof_ctx ek_xof_ctx = {0};

    __m256i *h = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));
    __m256i *y = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));
    __m256i *x = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));
    __m256i *tmp = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));

    hash_i(keypair_seed, seed);
    xof_init(&dk_xof_ctx, seed_dk, SEED_BYTES);
    uint32_t y_support[PARAM_OMEGA] = {0};
    vect_sample_fixed_weight1_support(&dk_xof_ctx, y, y_support, PARAM_OMEGA);
    vect_sample_fixed_weight1(&dk_xof_ctx, x, PARAM_OMEGA);

    xof_init(&ek_xof_ctx, seed_ek, SEED_BYTES);
    vect_set_random(&ek_xof_ctx, (uint64_t *)h);
    vect_mul_sparse(tmp, h, y_support, PARAM_OMEGA);

    uint64_t s[VEC_N_256_SIZE_64] = {0};
    vect_add(s, (uint64_t *)x, (uint64_t *)tmp, VEC_N_256_SIZE_64);

    memcpy(ek_pke, seed_ek, SEED_BYTES);
    memcpy(ek_pke + SEED_BYTES, s, VEC_N_SIZE_BYTES);
    memcpy(dk_pke, seed_dk, SEED_BYTES);

#ifdef VERBOSE
    printf("\n\nseed_dk: ");
    for (int i = 0; i < SEED_BYTES; ++i) printf("%02x", seed_dk[i]);
    printf("\n\nseed_ek: ");
    for (int i = 0; i < SEED_BYTES; ++i) printf("%02x", seed_ek[i]);
    printf("\n\ny: ");
    vect_print((uint64_t *)y, VEC_N_SIZE_BYTES);
    printf("\n\nx: ");
    vect_print((uint64_t *)x, VEC_N_SIZE_BYTES);
    printf("\n\nh: ");
    vect_print((uint64_t *)h, VEC_N_SIZE_BYTES);
    printf("\n\ns: ");
    vect_print(s, VEC_N_SIZE_BYTES);
#endif

    // Zeroize sensitive data
    memset_zero(keypair_seed, sizeof keypair_seed);
    memset_zero(&dk_xof_ctx, sizeof dk_xof_ctx);
    memset_zero(y_support, sizeof y_support);

    free(h); free(y); free(x); free(tmp);
}

void hqc_pke_encrypt(ciphertext_pke_t *c_pke, const uint8_t *ek_pke, const uint64_t *m, const uint8_t *theta) {
    shake256_xof_ctx theta_xof_ctx = {0};
    __m256i *h = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));
    __m256i *s = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));
    __m256i *r1 = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));
    __m256i *r2 = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));
    __m256i *e = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));
    __m256i *tmp = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));

    xof_init(&theta_xof_ctx, theta, SEED_BYTES);
    hqc_ek_pke_from_string((uint64_t *)h, (uint64_t *)s, ek_pke);
    uint32_t r2_support[PARAM_OMEGA_R] = {0};
    vect_sample_fixed_weight2_support(&theta_xof_ctx, r2, r2_support, PARAM_OMEGA_R);
    vect_sample_fixed_weight2(&theta_xof_ctx, e, PARAM_OMEGA_E);
    vect_sample_fixed_weight2(&theta_xof_ctx, r1, PARAM_OMEGA_R);

    // Compute u = r1 + r2.h
    vect_mul_sparse(tmp, h, r2_support, PARAM_OMEGA_R);
    vect_add(c_pke->u, (uint64_t *)r1, (uint64_t *)tmp, VEC_N_256_SIZE_64);

    // Compute v = C.encode(m)
    code_encode(c_pke->v, m);

    // Compute v = C.encode(m) + Truncate(s.r2 + e)
    vect_mul_sparse(tmp, s, r2_support, PARAM_OMEGA_R);
    uint64_t tmp_v[VEC_N_256_SIZE_64] = {0};
    vect_add(tmp_v, (uint64_t *)e, (uint64_t *)tmp, VEC_N_256_SIZE_64);
    vect_truncate(tmp_v);
    vect_add(c_pke->v, c_pke->v, tmp_v, VEC_N1N2_SIZE_64);

#ifdef VERBOSE
    printf("\n\nh: ");
    vect_print((uint64_t *)h, VEC_N_SIZE_BYTES);
    printf("\n\ns: ");
    vect_print((uint64_t *)s, VEC_N_SIZE_BYTES);
    printf("\n\nr1: ");
    vect_print((uint64_t *)r1, VEC_N_SIZE_BYTES);
    printf("\n\nr2: ");
    vect_print((uint64_t *)r2, VEC_N_SIZE_BYTES);
    printf("\n\ne: ");
    vect_print((uint64_t *)e, VEC_N_SIZE_BYTES);
    printf("\n\nTruncate(s.r2 + e): ");
    vect_print(tmp_v, VEC_N1N2_SIZE_BYTES);
    printf("\n\nc_pke->u: ");
    vect_print(c_pke->u, VEC_N_SIZE_BYTES);
    printf("\n\nc_pke->v: ");
    vect_print(c_pke->v, VEC_N1N2_SIZE_BYTES);
#endif

    // Zeroize sensitive data
    memset_zero((uint64_t *)r1, VEC_N_256_NUM_WORDS * sizeof(__m256i));
    memset_zero((uint64_t *)r2, VEC_N_256_NUM_WORDS * sizeof(__m256i));
    memset_zero(r2_support, sizeof r2_support);
    memset_zero((uint64_t *)e, VEC_N_256_NUM_WORDS * sizeof(__m256i));
    memset_zero(tmp_v, sizeof tmp_v);
    memset_zero(&theta_xof_ctx, sizeof theta_xof_ctx);

    free(h); free(s); free(r1); free(r2); free(e); free(tmp);
}

uint8_t hqc_pke_decrypt(uint64_t *m, const uint8_t *dk_pke, const ciphertext_pke_t *c_pke) {
    __m256i *y   = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));
    __m256i *u   = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));
    __m256i *tmp = malloc_aligned(VEC_N_256_NUM_WORDS * sizeof(__m256i));

    for (size_t i = 0; i < VEC_N_256_NUM_WORDS; ++i) {
        u[i] = _mm256_loadu_si256((__m256i*)&c_pke->u[i * 4]);
    }

    hqc_dk_pke_from_string(y, dk_pke);

    // Compute u.y, truncate, compute v - Truncate(u.y)
    vect_mul(tmp, y, u);
    vect_truncate((uint64_t *)tmp);

    uint64_t tmp2[VEC_N_256_SIZE_64] = {0};
    vect_add(tmp2, c_pke->v, (uint64_t *)tmp, VEC_N1N2_SIZE_64);

#ifdef VERBOSE
    printf("\n\nc_pke.u: ");
    vect_print((uint64_t *)c_pke->u, VEC_N_SIZE_BYTES);
    printf("\n\nc_pke.v: ");
    vect_print(c_pke->v, VEC_N1N2_SIZE_BYTES);
    printf("\n\ny: ");
    vect_print((uint64_t *)y, VEC_N_SIZE_BYTES);
    printf("\n\nTruncate(u.y): ");
    vect_print((uint64_t *)tmp, VEC_N1N2_SIZE_BYTES);
    printf("\n\nv - Truncate(u.y): ");
    vect_print(tmp2, VEC_N1N2_SIZE_BYTES);
#endif

    code_decode(m, tmp2);

    // Zeroize sensitive data
    memset_zero((uint64_t *)y, VEC_N_256_NUM_WORDS * sizeof(__m256i));
    memset_zero((uint64_t *)tmp, VEC_N_256_NUM_WORDS * sizeof(__m256i));
    memset_zero(tmp2, sizeof tmp2);

    free(y); free(u); free(tmp);
    return 0;
}