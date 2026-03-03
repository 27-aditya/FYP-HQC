#include "code.h"
#include <stdint.h>
#include <immintrin.h>
#include "crypto_memset.h"
#include "parameters.h"
#include "reed_muller.h"
#include "reed_solomon.h"
#ifdef VERBOSE
#include <stdio.h>
#include "vector.h"
#endif

/**
 * @brief Encoding the message m to a code word em using the concatenated code
 */
void code_encode(uint64_t *em, const uint64_t *m) {
    uint64_t tmp[VEC_N1_SIZE_64] = {0};

    reed_solomon_encode(tmp, m);
    reed_muller_encode(em, tmp);

#ifdef VERBOSE
    printf("\n\nReed-Solomon code word: ");
    vect_print(tmp, VEC_N1_SIZE_BYTES);
    printf("\n\nConcatenated code word: ");
    vect_print(em, VEC_N1N2_SIZE_BYTES);
#endif
    // Zeroize sensitive data
    memset_zero(tmp, sizeof tmp);
}

/**
 * @brief Decoding the code word em to a message m using the concatenated code
 */
void code_decode(uint64_t *m, const uint64_t *em) {
    uint64_t tmp[VEC_N1_SIZE_64] = {0};

    reed_muller_decode(tmp, em);
    reed_solomon_decode(m, tmp);

#ifdef VERBOSE
    // RESTORED EXACT TEXT TO PASS INTERMEDIATE TESTS
    printf("\n\nReed-Muller decoding result (the input for the Reed-Solomon decoding algorithm): ");
    vect_print(tmp, VEC_N1_SIZE_BYTES);
#endif

    // Zeroize sensitive data
    memset_zero(tmp, sizeof tmp);
}