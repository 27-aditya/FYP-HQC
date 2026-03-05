/**
 * @file fft.h
 * @brief Header file of fft.c
 */

#ifndef HQC_FFT_H
#define HQC_FFT_H

#include <stddef.h>
#include <stdint.h>

void fft(uint16_t *w, const uint16_t *f, size_t f_coeffs);
void fft_retrieve_error_poly(uint8_t *error, const uint16_t *w);

/**
 * @brief Implements the Frobenius Additive FFT (FAFFT) for binary polynomials.
 *
 * @param[out] result Array to store the resulting polynomial.
 * @param[in] poly1 First input polynomial.
 * @param[in] poly2 Second input polynomial.
 * @param[in] degree Degree of the input polynomials.
 */
void faFFT(uint16_t *result, const uint16_t *poly1, const uint16_t *poly2, size_t degree);

#endif  // HQC_FFT_H
