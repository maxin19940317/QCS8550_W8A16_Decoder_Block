// One block call as the caller sees it. The RPC writes a staging buffer; the caller's output is
// written only after the transport, the reply envelope and every value have been checked.
// FastRPC copies a rout buffer back even when the DSP leaves it unwritten.
#ifndef QCS_DECODER_BLOCK_HOST_CALL_H
#define QCS_DECODER_BLOCK_HOST_CALL_H
#include "decoder_block.h"
#include "qcs_decoder_block.h"
#include <math.h>
#include <string.h>

// `wire` is the value sent as `expected`; AB builds put an arm in bits 16 and up.
// `stage` and `output` hold rows * DECODER_BLOCK_HIDDEN floats. Returns 1 when `output` was committed.
static inline int decoder_block_call(remote_handle64 handle, unsigned wire, unsigned length, unsigned rows,
                          unsigned workers, const float *input, float *stage, float *output,
                          struct decoder_block_response *reply, int *transport) {
    const size_t n = (size_t)rows * DECODER_BLOCK_HIDDEN;
    memset(reply, 0, sizeof(*reply));
    memset(stage, 0xff, n * sizeof(float));
    *transport = qcs_decoder_block_run(handle, wire, rows, (const unsigned char *)input, n * 4,
                              (unsigned char *)stage, n * 4, (unsigned char *)reply, sizeof(*reply));
    if (*transport || reply->magic != DECODER_BLOCK_MAGIC || reply->version != DECODER_BLOCK_VERSION ||
        reply->status != DECODER_BLOCK_OK || reply->backend != DECODER_BLOCK_BACKEND || reply->workers != workers ||
        reply->length != length + rows)
        return 0;
    for (size_t i = 0; i < n; ++i)
        if (!isfinite(stage[i])) return 0;
    memcpy(output, stage, n * sizeof(float));
    return 1;
}
#endif
