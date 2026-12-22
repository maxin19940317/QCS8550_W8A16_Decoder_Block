#define _POSIX_C_SOURCE 200809L
#include "decoder_block.h"
#include "qcs_decoder_block.h"
#include "rpc_errors.h"
#include <AEEStdErr.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int length;
static pthread_t owner;
static unsigned runs;
static int released;

static int encoded(int code) {
    return getenv("FAKE_REMOTE_ERRORS") ? (int)(RPC_DSP_AEE_OFFSET + (uint32_t)code) : code;
}

static int acquire(void) {
    int busy = getenv("FAKE_SERIALIZE") ? pthread_mutex_lock(&lock) : pthread_mutex_trylock(&lock);
    if (busy) return getenv("FAKE_UNKNOWN_PREFIX") ? (int)UINT32_C(0x90000420) : encoded(AEE_EITEMBUSY);
    if (!pthread_equal(pthread_self(), owner) && !getenv("FAKE_ALLOW_CROSS_THREAD")) {
        pthread_mutex_unlock(&lock);
        return encoded(AEE_EBADSTATE);
    }
    return 0;
}

int remote_session_control(uint32_t request, void *data, uint32_t size) {
    (void)request; (void)data; (void)size; return 0;
}
int qcs_decoder_block_open(const char *uri, remote_handle64 *h) { (void)uri; *h = 1; return 0; }
int qcs_decoder_block_close(remote_handle64 h) {
    (void)h;
    if (!pthread_equal(pthread_self(), owner)) abort();
    if (!released) abort();
    if (pthread_mutex_trylock(&lock)) abort();
    pthread_mutex_unlock(&lock);
    return getenv("FAKE_CLOSE_FAIL") ? encoded(AEE_EBADSTATE) : 0;
}
int qcs_decoder_block_release(remote_handle64 h, int *status) {
    (void)h;
    int rc = acquire();
    if (rc) return rc;
    if (getenv("FAKE_RELEASE_TRANSPORT_FAIL")) {
        /* Even an apparently successful rout status must not override a transport failure. */
        *status = 0;
        pthread_mutex_unlock(&lock);
        return encoded(AEE_EBADSTATE);
    }
    *status = getenv("FAKE_RELEASE_STATUS_FAIL") ? 7 : 0;
    if (!*status) released = 1;
    pthread_mutex_unlock(&lock);
    return 0;
}
int qcs_decoder_block_load(remote_handle64 h, const unsigned char *w, int wn,
                           const unsigned char *p, int pn, int *status) {
    (void)h; (void)w; (void)wn; (void)p; (void)pn;
    owner = pthread_self(); *status = 0; return 0;
}
int qcs_decoder_block_run(remote_handle64 h, int expected, int rows, const unsigned char *input,
                          int input_n, unsigned char *y, int yn, unsigned char *response, int rn) {
    (void)h; (void)input; (void)input_n;
    int rc = acquire();
    if (rc) {
        if (getenv("FAKE_MUTATE_RUN")) { memset(y, 0, (size_t)yn); memset(response, 0, (size_t)rn); }
        if (getenv("FAKE_FORGE_RUN") || getenv("FAKE_INVALID_ENVELOPE")) {
            struct decoder_block_response reply = {.magic = DECODER_BLOCK_MAGIC, .version = DECODER_BLOCK_VERSION,
                .status = DECODER_BLOCK_OK, .backend = DECODER_BLOCK_FIXED,
                .workers = DECODER_BLOCK_FIXED_WORKERS, .length = DECODER_BLOCK_BATCH};
            if (getenv("FAKE_INVALID_ENVELOPE")) reply.magic = 0;
            memset(y, 0x17, (size_t)yn); memcpy(response, &reply, sizeof(reply));
            if (getenv("FAKE_INVALID_ENVELOPE")) return 0;
        }
        return rc;
    }
    struct timespec pause = {0, 40000000}; nanosleep(&pause, NULL);
    ++runs;
    if (runs == 2 && getenv("FAKE_PRIMARY_BADSTATE")) {
        pthread_mutex_unlock(&lock);
        return encoded(AEE_EBADSTATE);
    }
    struct decoder_block_response reply = {.magic = DECODER_BLOCK_MAGIC, .version = DECODER_BLOCK_VERSION,
        .backend = DECODER_BLOCK_FIXED, .workers = DECODER_BLOCK_FIXED_WORKERS};
    if (length != expected) reply.status = DECODER_BLOCK_ARGUMENT;
    else { memset(y, 0x17, (size_t)yn); length += rows; }
    reply.length = (unsigned)length;
    if (rn != sizeof(reply)) abort();
    memcpy(response, &reply, sizeof(reply));
    pthread_mutex_unlock(&lock);
    return 0;
}
int qcs_decoder_block_truncate(remote_handle64 h, int n, int *status) {
    (void)h;
    int rc = acquire(); if (rc) return rc;
    length = n; *status = 0; pthread_mutex_unlock(&lock); return 0;
}
int qcs_decoder_block_read_kv(remote_handle64 h, int n, unsigned char *k, int kn, unsigned char *v, int vn) {
    (void)h;
    int rc = acquire();
    if (rc) {
        if (getenv("FAKE_MUTATE_READ")) { memset(k, 0, (size_t)kn); memset(v, 0, (size_t)vn); }
        return rc;
    }
    if (n != length) rc = AEE_EBADPARM;
    else { memset(k, 0x23, (size_t)kn); memset(v, 0x35, (size_t)vn); }
    if (!rc && runs >= 2 && getenv("FAKE_CORRUPT_KV")) k[0] ^= 1;
    pthread_mutex_unlock(&lock); return rc;
}
int qcs_decoder_block_write_kv(remote_handle64 h, int n, const unsigned char *k, int kn,
                               const unsigned char *v, int vn, int *status) {
    (void)h; (void)k; (void)kn; (void)v; (void)vn;
    int rc = acquire(); if (rc) return rc;
    length = n; *status = 0; pthread_mutex_unlock(&lock); return 0;
}
