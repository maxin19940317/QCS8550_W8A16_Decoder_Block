// Lets the fixed-route host link straight to the service: the only FastRPC runtime call is the session control.
#include <remote.h>

int remote_session_control(uint32_t request, void *data, uint32_t bytes) {
    (void)request, (void)data, (void)bytes;
    return 0;
}

#ifdef DECODER_BLOCK_FIXED_PERF_BURST
#include <HAP_power.h>

int HAP_power_set(void *context, HAP_power_request_t *request) {
    return context && request ? 0 : -1;
}

int HAP_power_destroy_client(void *context) {
    return context ? 0 : -1;
}

int remote_handle64_control(remote_handle64 handle, uint32_t request, void *data, uint32_t bytes) {
    if (!handle || request != DSPRPC_CONTROL_LATENCY || !data ||
        bytes != sizeof(struct remote_rpc_control_latency))
        return -1;
    const struct remote_rpc_control_latency *latency = data;
    return latency->enable == RPC_PM_QOS && latency->latency == 100 ? 0 : -1;
}
#endif
