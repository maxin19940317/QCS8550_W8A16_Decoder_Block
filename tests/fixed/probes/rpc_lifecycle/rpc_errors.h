#ifndef RPC_LIFECYCLE_ERRORS_H
#define RPC_LIFECYCLE_ERRORS_H
#include <AEEStdErr.h>
#include <stdint.h>

/* SDK 6.6.0.0 incs/stddef/AEEStdErr.h:37-41 defines this offset for __hexagon__.
 * Match exact local/DSP encodings; never discard arbitrary high bits. */
#define RPC_DSP_AEE_OFFSET UINT32_C(0x80000400)
static inline int rpc_error_is(int raw, int local_code) {
    const uint32_t code = (uint32_t)local_code - (uint32_t)AEE_EOFFSET;
    return (uint32_t)raw == (uint32_t)local_code || (uint32_t)raw == RPC_DSP_AEE_OFFSET + code;
}
static inline const char *rpc_error_name(int raw) {
    if (!raw) return "SUCCESS";
    if (rpc_error_is(raw, AEE_EITEMBUSY)) return "ITEMBUSY";
    if (rpc_error_is(raw, AEE_EBADSTATE)) return "BADSTATE";
    if (rpc_error_is(raw, AEE_EBADPARM)) return "BADPARM";
    return "OTHER_ERROR";
}
#endif
