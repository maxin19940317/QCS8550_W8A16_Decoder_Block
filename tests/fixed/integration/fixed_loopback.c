// Lets the fixed-route host link straight to the service: the only FastRPC runtime call is the session control.
#include <remote.h>

int remote_session_control(uint32_t request, void *data, uint32_t bytes) {
    (void)request, (void)data, (void)bytes;
    return 0;
}
