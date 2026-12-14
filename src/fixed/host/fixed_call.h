// One fixed-route call as the caller sees it: the U16 output is committed only after the transport and the
// reply envelope have been checked.
#ifndef QCS_DECODER_BLOCK_HOST_FIXED_CALL_H
#define QCS_DECODER_BLOCK_HOST_FIXED_CALL_H
#include "decoder_block.h"
#include "qcs_decoder_block.h"
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// `stage` and `output` hold rows * DECODER_BLOCK_HIDDEN codes. Returns 1 only after output is committed.
static inline int decoder_block_fixed_batch_call(remote_handle64 handle, unsigned expected, unsigned rows,
                                                 const float *input, uint16_t *stage, uint16_t *output,
                                                 struct decoder_block_response *reply, int *transport) {
    if (!input || !stage || !output || !reply || !transport) return 0;
    memset(reply, 0, sizeof(*reply));
    *transport = -1;
    if (!rows || expected > INT_MAX || rows > INT_MAX || rows > UINT_MAX - expected) return 0;
    const size_t width = DECODER_BLOCK_HIDDEN;
    if ((size_t)rows > SIZE_MAX / width) return 0;
    const size_t elements = (size_t)rows * width;
    if (elements > (size_t)INT_MAX / sizeof(*input) || elements > (size_t)INT_MAX / sizeof(*stage)) return 0;
    const size_t input_bytes = elements * sizeof(*input), output_bytes = elements * sizeof(*stage);
    memset(stage, 0xff, output_bytes);
    *transport = qcs_decoder_block_run(handle, (int)expected, (int)rows, (const unsigned char *)input,
                                       (int)input_bytes, (unsigned char *)stage, (int)output_bytes,
                                       (unsigned char *)reply, sizeof(*reply));
    if (*transport || reply->magic != DECODER_BLOCK_MAGIC || reply->version != DECODER_BLOCK_VERSION ||
        reply->status != DECODER_BLOCK_OK || reply->backend != DECODER_BLOCK_FIXED || reply->workers != DECODER_BLOCK_FIXED_WORKERS ||
        reply->length != expected + rows)
        return 0;
    memcpy(output, stage, output_bytes);
    return 1;
}

static inline int decoder_block_fixed_call(remote_handle64 handle, unsigned length, const float *input,
                                           uint16_t *stage, uint16_t *output,
                                           struct decoder_block_response *reply, int *transport) {
    return decoder_block_fixed_batch_call(handle, length, 1, input, stage, output, reply, transport);
}
#endif
