// Scalar kernels of the fixed-encoding route: real = scale * (code + offset).
// Integer nodes follow the adjudicated QNN rules code for code; the others are FP32.
#ifndef DECODER_BLOCK_FIXED_KERNELS_H
#define DECODER_BLOCK_FIXED_KERNELS_H
#include <stddef.h>
#include <stdint.h>

struct fixed_encoding {
    double scale;
    int32_t offset;
};

// FP32 quantization to `0..top`, half away from zero.
int32_t fixed_quantize(float real, struct fixed_encoding e, int32_t top);
static inline float fixed_real(int32_t code, struct fixed_encoding e) {
    return (float)e.scale * (float)(code + e.offset);
}

// QNN host-input U16 mapping. Validation completes before any output is written.
int fixed_encode_host_input(const float *input, size_t count, struct fixed_encoding out, uint16_t *codes);

#ifdef DECODER_BLOCK_FIXED_T512_INPUT_HVX
int fixed_input_finite_hvx(const float *input, size_t count);
int fixed_encode_host_input_hvx(const float *input, size_t count, struct fixed_encoding out, uint16_t *codes);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
struct fixed_input_range { float low, span; };
int fixed_input_range_prepare(struct fixed_encoding out, struct fixed_input_range *range);
// Converts a previously validated finite range and input with the reference expression.
void fixed_input_encode_finite(const float *input, size_t count, struct fixed_input_range range,
                               struct fixed_encoding out, uint16_t *codes);
#endif


// One output of a matrix product, as a U16 code of `out`. `product` is sum(w * u) over unsigned input codes.
uint16_t fixed_product_code(int64_t product, int64_t weight_sum, int32_t input_offset, double multiplier,
                            struct fixed_encoding out);
// Projection of one token: `codes` is rows * width INT8 weights.
void fixed_matmul(const int8_t *codes, const float *scales, size_t rows, size_t width, const uint16_t *x,
                  struct fixed_encoding in, struct fixed_encoding out, uint16_t *y);
// Add and BiasAdd; `b` repeats every `period` elements.
void fixed_add(const uint16_t *a, struct fixed_encoding ea, const uint16_t *b, struct fixed_encoding eb, size_t period,
               size_t n, struct fixed_encoding out, uint16_t *y);
// K/V U16 to U8; the two scales must differ by exactly 256.
void fixed_narrow(const uint16_t *x, size_t n, struct fixed_encoding in, struct fixed_encoding out, uint8_t *y);

// RmsNorm follows the independently adjudicated FP64 node expression and floors its output codes.
int fixed_rmsnorm(const uint16_t *x, struct fixed_encoding in, const double *gamma, const double *bias, size_t n,
                  double epsilon, struct fixed_encoding out, uint16_t *y);
// Exact QNN Eltwise_Binary multiply from two quantized inputs; `b` repeats every `period` elements.
void fixed_mul_codes(const uint16_t *a, struct fixed_encoding ea, const uint16_t *b, struct fixed_encoding eb,
                     size_t period, size_t n, struct fixed_encoding out, uint16_t *y);
// Remaining floating-point nodes use FP32.
void fixed_mul(const uint16_t *a, struct fixed_encoding ea, const float *b, size_t period, size_t n,
               struct fixed_encoding out, uint16_t *y);
void fixed_softmax(const uint16_t *x, size_t n, struct fixed_encoding in, struct fixed_encoding out, float *scratch,
                   uint16_t *y);
void fixed_sigmoid(const uint16_t *x, size_t n, struct fixed_encoding in, struct fixed_encoding out, uint16_t *y);
// silu depends on the gate code alone: one entry per U16 code, computed by the two nodes it replaces.
void fixed_silu_table(struct fixed_encoding gate, struct fixed_encoding sigmoid, struct fixed_encoding silu,
                      uint16_t *table);
// silu_product from the table and the up codes.
void fixed_swiglu(const uint16_t *gate, const uint16_t *up, const uint16_t *table, struct fixed_encoding silu,
                  struct fixed_encoding up_in, struct fixed_encoding out, size_t n, uint16_t *y);
#endif
