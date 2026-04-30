#include "vector.h"
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "parameters.h"

#define LOOP_SIZE CEIL_DIVIDE(PARAM_N, 256)

static inline uint32_t compare_u32(const uint32_t v1, const uint32_t v2) {
    return 1 ^ (((v1 - v2) | (v2 - v1)) >> 31);
}

static inline uint32_t barrett_reduce(uint32_t x) {
    uint64_t q = ((uint64_t)x * PARAM_N_MU) >> 32;
    uint32_t r = x - (uint32_t)(q * PARAM_N);
    uint32_t reduce_flag = (((r - PARAM_N) >> 31) ^ 1);
    uint32_t mask = -reduce_flag;
    r -= mask & PARAM_N;
    return r;
}

void vect_generate_random_support1(shake256_xof_ctx *ctx, uint32_t *support, uint16_t weight) {
    uint8_t rand_buffer[3 * PARAM_OMEGA] = {0};
    size_t rand_buffer_pos = 0;
    size_t rand_buffer_size = 3 * PARAM_OMEGA;
    xof_get_bytes(ctx, rand_buffer, sizeof(rand_buffer));
    for (size_t i = 0; i < weight;) {
        if (rand_buffer_pos >= rand_buffer_size) {
            rand_buffer_size = 3 * (size_t)(weight - i);
            xof_get_bytes(ctx, rand_buffer, (uint32_t)rand_buffer_size);
            rand_buffer_pos = 0;
        }
        uint32_t candidate = (uint32_t)rand_buffer[rand_buffer_pos] | ((uint32_t)rand_buffer[rand_buffer_pos + 1] << 8) | ((uint32_t)rand_buffer[rand_buffer_pos + 2] << 16);
        rand_buffer_pos += 3;
        if (candidate >= UTILS_REJECTION_THRESHOLD) continue;
        candidate = barrett_reduce(candidate);
        int is_available = 1;
        for (size_t j = 0; j < i; j++) { if (candidate == support[j]) { is_available = 0; break; } }
        if (is_available) { support[i] = candidate; i++; }
    }
}

void vect_generate_random_support2(shake256_xof_ctx *ctx, uint32_t *support, uint16_t weight) {
    uint32_t rand_u32[PARAM_OMEGA_R] = {0};
    xof_get_bytes(ctx, (uint8_t *)&rand_u32, 4 * weight);
    for (size_t i = 0; i < weight; ++i) {
        uint64_t buff = rand_u32[i];
        support[i] = i + ((buff * (PARAM_N - i)) >> 32);
    }
    for (int32_t i = (weight - 1); i-- > 0;) {
        uint32_t found = 0;
        for (size_t j = i + 1; j < weight; ++j) found |= compare_u32(support[j], support[i]);
        uint32_t mask = -found;
        support[i] = (mask & i) ^ (~mask & support[i]);
    }
}

void vect_write_support_to_vector(__m256i *v, uint32_t *support, uint16_t weight) {
#ifdef USE_TOWER_FIELD
    __m256i bit256[PARAM_OMEGA_R], bloc256[PARAM_OMEGA_R];
    __m256i posCmp256 = _mm256_set_epi64x(3, 2, 1, 0);
    for (uint32_t i = 0; i < weight; i++) {
        uint64_t bloc = support[i] >> 6;
        bloc256[i] = _mm256_set1_epi64x(bloc >> 2);
        __m256i pos256 = _mm256_set1_epi64x(bloc & 0x3UL);
        __m256i mask256 = _mm256_cmpeq_epi64(pos256, posCmp256);
        uint64_t bit64 = 1ULL << (support[i] & 0x3f);
        bit256[i] = _mm256_set1_epi64x(bit64) & mask256;
    }
    for (uint32_t i = 0; i < LOOP_SIZE; i++) {
        _mm_prefetch((const char*)&v[i + 4], _MM_HINT_T0);
        __m256i aux = _mm256_setzero_si256();
        __m256i i256 = _mm256_set1_epi64x(i);
        for (uint32_t j = 0; j < weight; j++) aux ^= bit256[j] & _mm256_cmpeq_epi64(bloc256[j], i256);
        _mm256_storeu_si256(&v[i], _mm256_xor_si256(_mm256_loadu_si256(&v[i]), aux));
    }
#else
    __m256i accum[LOOP_SIZE];
    for (uint32_t i = 0; i < LOOP_SIZE; i++) {
        accum[i] = _mm256_setzero_si256();
    }

    for (uint32_t i = 0; i < weight; i++) {
        uint32_t vec_idx = support[i] >> 8;
        uint32_t lane = (support[i] >> 6) & 0x3U;
        uint64_t bit64 = 1ULL << (support[i] & 0x3FU);

        uint64_t m0 = bit64 & (uint64_t)-(lane == 0U);
        uint64_t m1 = bit64 & (uint64_t)-(lane == 1U);
        uint64_t m2 = bit64 & (uint64_t)-(lane == 2U);
        uint64_t m3 = bit64 & (uint64_t)-(lane == 3U);
        __m256i bit256 = _mm256_set_epi64x((long long)m3, (long long)m2, (long long)m1, (long long)m0);

        accum[vec_idx] = _mm256_xor_si256(accum[vec_idx], bit256);
    }

    for (uint32_t i = 0; i < LOOP_SIZE; i++) {
        _mm_prefetch((const char*)&v[i + 4], _MM_HINT_T0);
        _mm256_storeu_si256(&v[i], _mm256_xor_si256(_mm256_loadu_si256(&v[i]), accum[i]));
    }
#endif
}

void vect_sample_fixed_weight1(shake256_xof_ctx *ctx, __m256i *v, uint16_t weight) {
    uint32_t support[PARAM_OMEGA_R] = {0};
    vect_generate_random_support1(ctx, support, weight);
    vect_write_support_to_vector(v, support, weight);
}

void vect_sample_fixed_weight2(shake256_xof_ctx *ctx, __m256i *v, uint16_t weight) {
    uint32_t support[PARAM_OMEGA_R] = {0};
    vect_generate_random_support2(ctx, support, weight);
    vect_write_support_to_vector(v, support, weight);
}

void vect_set_random(shake256_xof_ctx *ctx, uint64_t *v) {
    xof_get_bytes(ctx, (uint8_t *)v, VEC_N_SIZE_BYTES);
    v[VEC_N_SIZE_64 - 1] &= BITMASK(PARAM_N, 64);
}

uint64_t vect_popcount(const __m256i* data, uint32_t n_256) {
    __m256i count = _mm256_setzero_si256();
    __m256i lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    __m256i low_mask = _mm256_set1_epi8(0x0F);
    for (uint32_t i = 0; i < n_256; i++) {
        _mm_prefetch((const char*)&data[i + 4], _MM_HINT_T0);
        __m256i v = _mm256_loadu_si256(&data[i]);
        __m256i lo = _mm256_and_si256(v, low_mask);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        __m256i popcnt1 = _mm256_shuffle_epi8(lookup, lo);
        __m256i popcnt2 = _mm256_shuffle_epi8(lookup, hi);
        __m256i local_count = _mm256_add_epi8(popcnt1, popcnt2);
        count = _mm256_add_epi64(count, _mm256_sad_epu8(local_count, _mm256_setzero_si256()));
    }
    uint64_t res[4]; _mm256_storeu_si256((__m256i*)res, count);
    return res[0] + res[1] + res[2] + res[3];
}

void vect_add(uint64_t *o, const uint64_t *v1, const uint64_t *v2, uint32_t size) {
    uint32_t i = 0;
    for (; i + 3 < size; i += 4) {
        _mm_prefetch((const char*)&v1[i + 16], _MM_HINT_T0);
        _mm_prefetch((const char*)&v2[i + 16], _MM_HINT_T0);
        _mm_prefetch((const char*)&o[i + 16], _MM_HINT_T0);
        _mm256_storeu_si256((__m256i*)&o[i], _mm256_xor_si256(_mm256_loadu_si256((__m256i*)&v1[i]), _mm256_loadu_si256((__m256i*)&v2[i])));
    }
    for (; i < size; i++) o[i] = v1[i] ^ v2[i];
}

uint8_t vect_compare(const uint8_t *v1, const uint8_t *v2, uint32_t size) {
    uint16_t r = 0x0100;
    for (size_t i = 0; i < size; i++) r |= v1[i] ^ v2[i];
    return (r - 1) >> 8;
}

void vect_truncate(uint64_t *v) {
    size_t words = (PARAM_N + 63) / 64;
    size_t new_words = PARAM_N1N2 / 64;
    if (PARAM_N1N2 % 64) { v[new_words] &= (UINT64_C(1) << (PARAM_N1N2 % 64)) - 1; new_words++; }
    for (size_t i = new_words; i < words; i++) v[i] = 0;
}

void vect_print(const uint64_t *v, const uint32_t size) {
    uint8_t tmp[VEC_N_SIZE_BYTES] = {0}; memcpy(tmp, v, (size < VEC_N_SIZE_BYTES) ? size : VEC_N_SIZE_BYTES);
    for (uint32_t i = 0; i < size; ++i) printf("%02x", tmp[i]);
}