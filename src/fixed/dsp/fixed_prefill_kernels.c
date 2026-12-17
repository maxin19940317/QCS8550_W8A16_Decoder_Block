#include "fixed_prefill_kernels.h"

#include <limits.h>
#include <math.h>
#ifdef __hexagon__
#include <hexagon_types.h>
#endif

static int valid_u16_encoding(struct fixed_encoding e) {
    const int64_t low = e.offset, high = (int64_t)65535 + e.offset;
    const int64_t magnitude = -low > high ? -low : high;
    return isfinite(e.scale) && e.scale > 0.0 && e.offset <= 0 && e.offset >= -65535 &&
           isfinite(e.scale * (double)magnitude);
}

static uint16_t clamp_u16(double code) {
    return (uint16_t)(code < 0.0 ? 0 : code > 65535.0 ? 65535 : code);
}

static uint16_t node_code(double real, struct fixed_encoding e) {
    return clamp_u16(floor(real / e.scale - e.offset + 0.5));
}

static double code_real(uint16_t code, struct fixed_encoding e) {
    return e.scale * ((int64_t)code + e.offset);
}

int fixed_prefill_encode_rows(const float *input, size_t rows, size_t width,
                              struct fixed_encoding out, uint16_t *codes) {
    if (!input || !codes || !rows || !width || rows > SIZE_MAX / width || !valid_u16_encoding(out)) return -1;
    const size_t count = rows * width;
#if !defined(FIXED_RMSNORM_INPUT_MUTATION) || FIXED_RMSNORM_INPUT_MUTATION != 1
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_HVX
    return fixed_encode_host_input_hvx(input, count, out, codes);
#else
    return fixed_encode_host_input(input, count, out, codes);
#endif
#else
    const float low = (float)(out.offset * out.scale);
    const double high = ((int64_t)65535 + out.offset) * out.scale;
    const double span = high - (double)low;
    if (!isfinite(low) || !isfinite(high) || !isfinite(span) || !(span > 0.0)) return -1;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(input[i])) return -1;
    for (size_t i = 0; i < count; ++i)
        codes[i] = clamp_u16(floor(65535.0 * ((double)input[i] - (double)low) / span + 0.5));
    return 0;
#endif
}

static int project_one(int64_t product, int32_t weight_sum, float weight_scale,
                       struct fixed_encoding in, struct fixed_encoding out, uint16_t *code) {
    if (!isfinite(weight_scale) || !(weight_scale > 0.0f)) return -1;
    const int64_t correction = (int64_t)weight_sum * in.offset;
    const int64_t a = product >> 8;
    const int64_t b = (correction + 127) >> 8;
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return -1;
    const int64_t blocks = a + b;
    if (blocks > INT64_MAX / 256 || blocks < INT64_MIN / 256) return -1;
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 1
    const int64_t acc = product + correction;
#else
    const int64_t acc = blocks * 256;
#endif
    const double multiplier = (double)weight_scale * in.scale / out.scale;
    const double value = (double)acc * multiplier;
    if (!isfinite(multiplier) || !isfinite(value)) return -1;
    const double recovered = floor(floor(value * 256.0 + 0.5) / 256.0 + 0.5) - out.offset;
    if (!isfinite(recovered)) return -1;
    *code = clamp_u16(recovered);
    return 0;
}

int fixed_prefill_project_codes(const int64_t *sum, const int32_t *row_sum,
                                const float *weight_scale, size_t rows, size_t outputs,
                                struct fixed_encoding in, struct fixed_encoding out,
                                uint16_t *codes) {
    if (!sum || !row_sum || !weight_scale || !codes || !rows || !outputs || rows > SIZE_MAX / outputs ||
        !valid_u16_encoding(in) || !valid_u16_encoding(out)) return -1;
    const size_t count = rows * outputs;
    uint16_t ignored;
    for (size_t i = 0; i < count; ++i)
        if (project_one(sum[i], row_sum[i % outputs], weight_scale[i % outputs], in, out, &ignored)) return -1;
    for (size_t i = 0; i < count; ++i)
        if (project_one(sum[i], row_sum[i % outputs], weight_scale[i % outputs], in, out, &codes[i])) return -1;
    return 0;
}

struct add_parameters {
    int exponent, shift;
    int64_t a, b;
};

static int prepare_add(struct fixed_encoding a, struct fixed_encoding b, struct fixed_encoding out,
                       struct add_parameters *p) {
    const double ma = a.scale / out.scale, mb = b.scale / out.scale;
    if (!isfinite(ma) || !isfinite(mb) || !(ma > 0.0) || !(mb > 0.0)) return -1;
    frexp(ma > mb ? ma : mb, &p->exponent);
    p->shift = 15 - p->exponent;
    if (p->shift < -30 || p->shift > 60) return -1;
    const double ia = ldexp(ma, p->shift), ib = ldexp(mb, p->shift);
    if (!isfinite(ia) || !isfinite(ib) || ia > (double)INT64_MAX || ib > (double)INT64_MAX) return -1;
    p->a = llround(ia);
    p->b = llround(ib);
    if (p->a <= 0 || p->b <= 0 || p->a > INT64_MAX - p->b) return -1;
    return p->a + p->b <= INT64_MAX / 65535 ? 0 : -1;
}

static uint16_t add_code(uint16_t a, struct fixed_encoding ea, uint16_t b, struct fixed_encoding eb,
                         struct fixed_encoding out, const struct add_parameters *p) {
    const int64_t sum = ((int64_t)a + ea.offset) * p->a + ((int64_t)b + eb.offset) * p->b;
    const double rounded = floor(ldexp((double)sum, p->exponent - 15) + 0.5) - out.offset;
    return clamp_u16(rounded);
}

int fixed_prefill_rope_rows(const uint16_t *x, size_t rows, size_t heads,
                            const uint16_t *cos, const uint16_t *sin,
                            const float *sign, const struct fixed_rope_encodings *e,
                            uint16_t *output) {
    enum { DIM = 64, HALF = 32 };
    if (!x || !cos || !sin || !sign || !e || !output || output == x || !rows || !heads ||
        heads > SIZE_MAX / DIM || rows > SIZE_MAX / (heads * DIM) ||
        (e->output_layout != FIXED_ROPE_ROW_MAJOR && e->output_layout != FIXED_ROPE_HEAD_MAJOR)) return -1;
    const struct fixed_encoding encodings[] = {
        e->input, e->swap, e->signed_value, e->cos, e->sin, e->by_cos, e->by_sin, e->output};
    for (size_t i = 0; i < sizeof encodings / sizeof encodings[0]; ++i)
        if (!valid_u16_encoding(encodings[i])) return -1;
    for (size_t i = 0; i < DIM; ++i)
        if (!isfinite(sign[i])) return -1;
    struct add_parameters add;
    if (prepare_add(e->by_cos, e->by_sin, e->output, &add)) return -1;

    for (size_t row = 0; row < rows; ++row) {
        for (size_t head = 0; head < heads; ++head) {
            const size_t base = (row * heads + head) * DIM;
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 4
            const size_t output_base = base;
#elif defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 5
            const size_t output_base = (head * rows + row) * DIM;
#else
            const size_t output_base = e->output_layout == FIXED_ROPE_HEAD_MAJOR
                ? (head * rows + row) * DIM : base;
#endif
            for (size_t i = 0; i < DIM; ++i) {
                const size_t swapped_i = i < HALF ? i + HALF : i - HALF;
                const uint16_t swapped = node_code(code_real(x[base + swapped_i], e->input), e->swap);
                const uint16_t signed_code = node_code(code_real(swapped, e->swap) * sign[i], e->signed_value);
                const uint16_t by_cos = node_code(code_real(x[base + i], e->input) *
                                                  code_real(cos[row * DIM + i], e->cos), e->by_cos);
                const uint16_t by_sin = node_code(code_real(signed_code, e->signed_value) *
                                                  code_real(sin[row * DIM + i], e->sin), e->by_sin);
                output[output_base + i] = add_code(by_cos, e->by_cos, by_sin, e->by_sin, e->output, &add);
            }
        }
    }
    return 0;
}

static int valid_narrow_pair(struct fixed_encoding in, struct fixed_encoding out) {
    const int64_t low = out.offset, high = (int64_t)255 + out.offset;
    const int64_t magnitude = -low > high ? -low : high;
    return valid_u16_encoding(in) && isfinite(out.scale) && out.scale > 0.0 && out.offset <= 0 && out.offset >= -255 &&
           isfinite(out.scale * (double)magnitude) && fabs(out.scale / in.scale - 256.0) < 1e-4;
}

static uint8_t narrow_code(uint16_t input, struct fixed_encoding in, struct fixed_encoding out) {
    const int32_t correction = in.offset - 256 * out.offset;
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 2
    const int32_t bias = 128;
#else
    const int32_t bias = 128 + (correction & 1);
#endif
    const int32_t code = ((int32_t)input + correction + bias) >> 8;
    return (uint8_t)(code < 0 ? 0 : code > 255 ? 255 : code);
}

int fixed_prefill_narrow_kv_rows(const uint16_t *k, const uint16_t *v, size_t rows,
                                 struct fixed_encoding k16, struct fixed_encoding k8,
                                 struct fixed_encoding v16, struct fixed_encoding v8,
                                 uint8_t *k_codes, uint8_t *v_codes) {
    enum { KV_WIDTH = 128 };
    if (!k || !v || !k_codes || !v_codes || !rows || rows > SIZE_MAX / KV_WIDTH ||
        !valid_narrow_pair(k16, k8) || !valid_narrow_pair(v16, v8)) return -1;
    const size_t count = rows * KV_WIDTH;
    for (size_t i = 0; i < count; ++i) {
        k_codes[i] = narrow_code(k[i], k16, k8);
        v_codes[i] = narrow_code(v[i], v16, v8);
    }
    return 0;
}

int fixed_prefill_silu_table(struct fixed_encoding gate, struct fixed_encoding sigmoid,
                             struct fixed_encoding silu, uint16_t *table, size_t entries) {
    if (!table || entries != 65536 || !valid_u16_encoding(gate) || !valid_u16_encoding(sigmoid) ||
        !valid_u16_encoding(silu)) return -1;
    for (uint32_t code = 0; code < 65536; ++code) {
        const double gate_real = gate.scale * ((int64_t)code + gate.offset);
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 3
        const double sigmoid_real = 1.0f / (1.0f + expf((float)-gate_real));
#else
        const double sigmoid_real = 1.0 / (1.0 + exp(-gate_real));
#endif
        const uint16_t sigmoid_code = node_code(sigmoid_real, sigmoid);
        const double decoded_sigmoid = sigmoid.scale * ((int64_t)sigmoid_code + sigmoid.offset);
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 3
        table[code] = node_code((double)((float)gate_real * (float)decoded_sigmoid), silu);
#else
        table[code] = node_code(gate_real * decoded_sigmoid, silu);
#endif
    }
    return 0;
}

int fixed_prefill_swiglu_codes(const uint16_t *gate, const uint16_t *up, size_t count,
                               const uint16_t *table, struct fixed_encoding silu,
                               struct fixed_encoding up_encoding, struct fixed_encoding out,
                               uint16_t *product) {
    if (!gate || !up || !table || !product || !count || count > SIZE_MAX / sizeof *product ||
        !valid_u16_encoding(silu) ||
        !valid_u16_encoding(up_encoding) || !valid_u16_encoding(out)) return -1;
    for (size_t i = 0; i < count; ++i) {
        const double silu_real = silu.scale * ((int64_t)table[gate[i]] + silu.offset);
        const double up_real = up_encoding.scale * ((int64_t)up[i] + up_encoding.offset);
        product[i] = node_code(silu_real * up_real, out);
    }
    return 0;
}

int fixed_prefill_swiglu_hvx(const uint16_t *gate, const uint16_t *up, size_t count,
                             const uint16_t *table, struct fixed_encoding silu,
                             struct fixed_encoding up_encoding, struct fixed_encoding out,
                             uint16_t *product) {
    if (!gate || !up || !table || !product || !count || count > SIZE_MAX / sizeof *product ||
        !valid_u16_encoding(silu) || !valid_u16_encoding(up_encoding) || !valid_u16_encoding(out))
        return -1;
#ifdef __hexagon__
    if (((uintptr_t)gate | (uintptr_t)up | (uintptr_t)table | (uintptr_t)product) & 127) return -1;
    for (size_t begin = 0; begin < count; begin += 64) {
        const size_t lanes = count - begin < 64 ? count - begin : 64;
        uint16_t gate_lanes[64] __attribute__((aligned(128)));
        uint16_t up_lanes[64] __attribute__((aligned(128)));
        uint16_t out_lanes[64] __attribute__((aligned(128)));
        if (lanes == 64) {
            *(HVX_Vector *)gate_lanes = *(const HVX_Vector *)(gate + begin);
            *(HVX_Vector *)up_lanes = *(const HVX_Vector *)(up + begin);
        } else {
            for (size_t lane = 0; lane < lanes; ++lane) {
                gate_lanes[lane] = gate[begin + lane];
                up_lanes[lane] = up[begin + lane];
            }
        }
        for (size_t lane = 0; lane < lanes; ++lane) {
            const double silu_real = silu.scale * ((int64_t)table[gate_lanes[lane]] + silu.offset);
            const double up_real = up_encoding.scale * ((int64_t)up_lanes[lane] + up_encoding.offset);
            out_lanes[lane] = node_code(silu_real * up_real, out);
        }
        if (lanes == 64)
            *(HVX_Vector *)(product + begin) = *(const HVX_Vector *)out_lanes;
        else
            for (size_t lane = 0; lane < lanes; ++lane) product[begin + lane] = out_lanes[lane];
    }
    return 0;
#else
    return fixed_prefill_swiglu_codes(gate, up, count, table, silu, up_encoding, out, product);
#endif
}
