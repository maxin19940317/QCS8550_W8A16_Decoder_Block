// One fixed-route call as the caller sees it: the U16 output is committed only after the transport and the
// reply envelope have been checked.
#ifndef QCS_DECODER_BLOCK_HOST_FIXED_CALL_H
#define QCS_DECODER_BLOCK_HOST_FIXED_CALL_H
#include "decoder_block.h"
#include "qcs_decoder_block.h"
#include <string.h>

// `stage` and `output` hold DECODER_BLOCK_HIDDEN codes. Returns 1 when `output` was committed.
static inline int decoder_block_fixed_call(remote_handle64 handle, unsigned length, const float *input,
                                           uint16_t *stage, uint16_t *output,
                                           struct decoder_block_response *reply, int *transport) {
    const int bytes = DECODER_BLOCK_HIDDEN * 2;
    memset(reply, 0, sizeof(*reply));
    memset(stage, 0xff, bytes);
    *transport = qcs_decoder_block_run(handle, length, 1, (const unsigned char *)input, DECODER_BLOCK_HIDDEN * 4,
                                       (unsigned char *)stage, bytes, (unsigned char *)reply, sizeof(*reply));
    if (*transport || reply->magic != DECODER_BLOCK_MAGIC || reply->version != DECODER_BLOCK_VERSION ||
        reply->status != DECODER_BLOCK_OK || reply->backend != DECODER_BLOCK_FIXED || reply->workers != DECODER_BLOCK_FIXED_WORKERS ||
        reply->length != length + 1)
        return 0;
    memcpy(output, stage, bytes);
    return 1;
}
#endif
