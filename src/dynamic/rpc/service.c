#include "decoder_block.h"
#include "qcs_decoder_block.h"
#include <AEEStdErr.h>
#include <stdlib.h>
#include <string.h>
// HMX builds vote TURBO unless a corner is given: without a vote they are slower than the HVX default.
#if defined(DECODER_BLOCK_HMX) && !defined(DECODER_BLOCK_DSP_CORNER)
#define DECODER_BLOCK_DSP_CORNER HAP_DCVS_VCORNER_TURBO
#endif
#ifdef DECODER_BLOCK_DSP_CORNER
#include <HAP_power.h>
#endif

struct session {
    struct decoder_block *block;
    void *weight, *constants;
};

#ifdef DECODER_BLOCK_DSP_CORNER
// Pins the core and bus votes of this client to DECODER_BLOCK_DSP_CORNER. The vote ends with the process.
static int vote_corner(void *context) {
    HAP_power_request_t request;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_apptype;
    request.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if (HAP_power_set(context, &request)) return -1;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_DCVS_v3;
    request.dcvs_v3.set_dcvs_enable = TRUE;
    request.dcvs_v3.dcvs_enable = FALSE;
    request.dcvs_v3.set_core_params = TRUE;
    request.dcvs_v3.core_params.min_corner = DECODER_BLOCK_DSP_CORNER;
    request.dcvs_v3.core_params.max_corner = DECODER_BLOCK_DSP_CORNER;
    request.dcvs_v3.core_params.target_corner = DECODER_BLOCK_DSP_CORNER;
    request.dcvs_v3.set_bus_params = TRUE;
    request.dcvs_v3.bus_params.min_corner = DECODER_BLOCK_DSP_CORNER;
    request.dcvs_v3.bus_params.max_corner = DECODER_BLOCK_DSP_CORNER;
    request.dcvs_v3.bus_params.target_corner = DECODER_BLOCK_DSP_CORNER;
    return HAP_power_set(context, &request);
}
#endif

int qcs_decoder_block_open(const char *uri, remote_handle64 *handle) {
    (void)uri;
    struct session *s = calloc(1, sizeof(*s));
    if (!s) return AEE_ENOMEMORY;
    *handle = (uintptr_t)s;
    return AEE_SUCCESS;
}

int qcs_decoder_block_close(remote_handle64 handle) {
    struct session *s = (void *)(uintptr_t)handle;
    if (!s) return AEE_EBADPARM;
    if (s->block) decoder_block_destroy(s->block);
    free(s->constants);
    free(s->weight);
    free(s);
    return AEE_SUCCESS;
}

int qcs_decoder_block_load(remote_handle64 handle, const unsigned char *weight, int wn,
                 const unsigned char *constants, int cn, int *status) {
    struct session *s = (void *)(uintptr_t)handle;
    *status = DECODER_BLOCK_ARGUMENT;
    if (!s || s->block || wn != DECODER_BLOCK_WEIGHT_BYTES || cn != DECODER_BLOCK_CONSTANT_BYTES)
        return AEE_SUCCESS;
#ifdef DECODER_BLOCK_DSP_CORNER
    if (vote_corner(s)) {
        *status = DECODER_BLOCK_RESOURCE;
        return AEE_SUCCESS;
    }
#endif
    void *w = memalign(128, wn);
    void *c = memalign(128, cn);
    *status = DECODER_BLOCK_RESOURCE;
    if (w && c) {
        memcpy(w, weight, wn);
        memcpy(c, constants, cn);
        *status = decoder_block_create(w, c, &s->block);
        if (*status == DECODER_BLOCK_OK) {
            s->weight = w;
            s->constants = c;
            return AEE_SUCCESS;
        }
    }
    free(c);
    free(w);
    return AEE_SUCCESS;
}

int qcs_decoder_block_run(remote_handle64 handle, int expected, int rows,
                const unsigned char *hidden, int hidden_n, unsigned char *y, int y_n,
                unsigned char *response, int response_n) {
    struct session *s = (void *)(uintptr_t)handle;
    if (response_n != sizeof(struct decoder_block_response)) return AEE_EBADPARM;
    struct decoder_block_response reply = {.magic = DECODER_BLOCK_MAGIC, .version = DECODER_BLOCK_VERSION, .status = DECODER_BLOCK_ARGUMENT};
    if (s && s->block) {
#ifdef DECODER_BLOCK_FF_AB
        if (decoder_block_set_ffn_parts(s->block, expected >> 16) == DECODER_BLOCK_OK) expected &= 0xffff;
#endif
#ifdef DECODER_BLOCK_PF_AB
        if (decoder_block_set_prefill_block(s->block, expected >> 16) == DECODER_BLOCK_OK) expected &= 0xffff;
#endif
#ifdef DECODER_BLOCK_T512_ATTN_AB
        if (decoder_block_set_t512_attn(s->block, expected >> 16) == DECODER_BLOCK_OK) expected &= 0xffff;
#endif
#ifdef DECODER_BLOCK_T512_NORM_AB
        if (decoder_block_set_t512_norm(s->block, expected >> 16) == DECODER_BLOCK_OK) expected &= 0xffff;
#endif
#ifdef DECODER_BLOCK_T512_QK16_AB
        if (decoder_block_set_t512_qk16(s->block, expected >> 16) == DECODER_BLOCK_OK) expected &= 0xffff;
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
        if (decoder_block_set_t512_proj(s->block, expected >> 16) == DECODER_BLOCK_OK) expected &= 0xffff;
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
        if (decoder_block_set_t512_swiglu(s->block, expected >> 16) == DECODER_BLOCK_OK) expected &= 0xffff;
#endif
#ifdef DECODER_BLOCK_MT_AB
        const int code = expected >> 16;
        int workers = 0;
        if (decoder_block_set_workers(s->block, code >> 4, code & 15) == DECODER_BLOCK_OK) {
            workers = (code >> 4) > (code & 15) ? code >> 4 : code & 15;
            expected &= 0xffff;
        }
#endif
#ifdef DECODER_BLOCK_ATTN_AB
        const int mode = expected >> 16;
        if (mode >= 0 && mode < DECODER_BLOCK_ATTN_MODES) {
            decoder_block_set_attn(s->block, mode);
            expected &= 0xffff;
        }
#endif
        if (expected >= 0 && rows > 0 && rows <= DECODER_BLOCK_BATCH &&
            hidden_n == rows * DECODER_BLOCK_HIDDEN * 4 && y_n == hidden_n &&
            !(((uintptr_t)hidden | (uintptr_t)y) & 3)) {
            reply.status = decoder_block_run(s->block, expected, rows, (const float *)hidden, (float *)y);
            if (reply.status == DECODER_BLOCK_OK) {
                reply.backend = DECODER_BLOCK_BACKEND;
#ifdef DECODER_BLOCK_MT_AB
                reply.workers = workers;
#else
                reply.workers = DECODER_BLOCK_WORKERS;
#endif
#ifdef DECODER_BLOCK_PROFILE
                memcpy(reply.ticks, decoder_block_ticks(s->block), sizeof(reply.ticks));
                memcpy(reply.exp_calls, decoder_block_exp_calls(s->block), sizeof(reply.exp_calls));
                memcpy(reply.exp_skippable, decoder_block_exp_skippable(s->block), sizeof(reply.exp_skippable));
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
                memcpy(reply.av16_detail, decoder_block_av16_detail(s->block), sizeof(reply.av16_detail));
#endif
#ifdef DECODER_BLOCK_T512_PROFILE_AB
                decoder_block_t512_attn_profile(s->block, &reply);
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
                decoder_block_t512_proj_profile(s->block, &reply);
#endif
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
                memcpy(reply.audit, decoder_block_audit(s->block), sizeof(reply.audit));
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
                memcpy(reply.ffn, decoder_block_ffn_audit(s->block), sizeof(reply.ffn));
#endif
            }
        }
        reply.length = decoder_block_length(s->block);
    }
    memcpy(response, &reply, sizeof(reply));
    return AEE_SUCCESS;
}

int qcs_decoder_block_truncate(remote_handle64 handle, int length, int *status) {
    struct session *s = (void *)(uintptr_t)handle;
    *status = s && s->block && length >= 0 ? decoder_block_reset(s->block, length) : DECODER_BLOCK_ARGUMENT;
    return AEE_SUCCESS;
}

int qcs_decoder_block_read_kv(remote_handle64 handle, int length, unsigned char *key, int kn,
                    unsigned char *value, int vn) {
    struct session *s = (void *)(uintptr_t)handle;
    if (!s || !s->block || length <= 0 || length > DECODER_BLOCK_CAPACITY ||
        (unsigned)length != decoder_block_length(s->block) || kn != length * DECODER_BLOCK_KV * 4 || vn != kn)
        return AEE_EBADPARM;
    decoder_block_export(s->block, (float *)key, (float *)value);
    return AEE_SUCCESS;
}

int qcs_decoder_block_read_dump(remote_handle64 handle, unsigned char *dump, int dump_n) {
    (void)handle, (void)dump, (void)dump_n;
    return AEE_EBADPARM;
}

int qcs_decoder_block_write_kv(remote_handle64 handle, int length, const unsigned char *key, int kn,
                    const unsigned char *value, int vn, int *status) {
    (void)handle, (void)length, (void)key, (void)kn, (void)value, (void)vn;
    *status = DECODER_BLOCK_ARGUMENT;
    return AEE_SUCCESS;
}
