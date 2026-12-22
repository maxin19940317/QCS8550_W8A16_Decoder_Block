#include "fixed_call.h"
#include <stdio.h>

static int injected, calls, run_calls, run_rc;
static struct decoder_block_response run_reply;
static int run_fill_reply;
static uint16_t run_fill_code = 0x1357;
static int release_rc, release_status, release_fail_count, release_calls, close_rc, close_calls;
static int open_rc, load_rc, load_status, truncate_rc, truncate_status, write_kv_rc, write_kv_status;

int qcs_decoder_block_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    if (open_rc) return open_rc;
    *h = 42;
    return 0;
}
int qcs_decoder_block_load(remote_handle64 h, const unsigned char *w, int wn,
                           const unsigned char *c, int cn, int *status) {
    (void)h; (void)w; (void)wn; (void)c; (void)cn;
    *status = load_status;
    return load_rc;
}
int qcs_decoder_block_truncate(remote_handle64 h, int length, int *status) {
    (void)h; (void)length;
    *status = truncate_status;
    return truncate_rc;
}
int qcs_decoder_block_write_kv(remote_handle64 h, int length, const unsigned char *k, int kn,
                               const unsigned char *v, int vn, int *status) {
    (void)h; (void)length; (void)k; (void)kn; (void)v; (void)vn;
    *status = write_kv_status;
    return write_kv_rc;
}
int qcs_decoder_block_release(remote_handle64 h, int *status) {
    (void)h;
    ++release_calls;
    if (release_fail_count > 0) {
        --release_fail_count;
        *status = release_status;
        return release_rc;
    }
    *status = 0;
    return 0;
}
int qcs_decoder_block_close(remote_handle64 h) { (void)h; ++close_calls; return close_rc; }
int qcs_decoder_block_run(remote_handle64 h, int expected, int rows, const unsigned char *hidden, int hidden_n,
                          unsigned char *y, int y_n, unsigned char *response, int response_n) {
    (void)h; (void)expected; (void)rows; (void)hidden; (void)hidden_n;
    ++run_calls;
    if (y && y_n > 0) {
        uint16_t *dst = (uint16_t *)y;
        for (int i = 0; i < y_n / 2; ++i) dst[i] = run_fill_code;
    }
    if (run_fill_reply && response && response_n == (int)sizeof(run_reply)) {
        memcpy(response, &run_reply, sizeof(run_reply));
    }
    return run_rc;
}
int qcs_decoder_block_read_kv(remote_handle64 h, int length, unsigned char *k, int kn,
                              unsigned char *v, int vn) {
    (void)h; (void)length; ++calls;
    memset(k, 0x12, (size_t)kn); memset(v, 0x34, (size_t)vn);
    return injected;
}
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed at line %d\n", __LINE__); return __LINE__; } } while (0)

static struct decoder_block_response valid_reply(unsigned status, unsigned length) {
    struct decoder_block_response r;
    memset(&r, 0, sizeof(r));
    r.magic = DECODER_BLOCK_MAGIC;
    r.version = DECODER_BLOCK_VERSION;
    r.status = status;
    if (status == DECODER_BLOCK_OK) {
        r.backend = DECODER_BLOCK_FIXED;
        r.workers = DECODER_BLOCK_FIXED_WORKERS;
    }
    r.length = length;
    return r;
}

int main(void) {
    release_status = -72; release_fail_count = 1;
    CHECK(decoder_block_fixed_close_call(1) == -72 && close_calls == 0);
    release_rc = -73; release_fail_count = 1;
    CHECK(decoder_block_fixed_close_call(1) == -73 && close_calls == 0);
    release_rc = release_status = release_fail_count = 0;
    CHECK(decoder_block_fixed_close_call(1) == 0 && close_calls == 1);

    // Retryable release recovery vs close ambiguity (R8-P1-03).
    int rrc = -1, rstatus = -1, crc = -1;
    release_rc = 0; release_status = -72; release_fail_count = 2; close_rc = 0; close_calls = 0;
    CHECK(decoder_block_fixed_close_retry_call(1, 2, &rrc, &rstatus, &crc) == -72);
    CHECK(rrc == 0 && rstatus == -72 && crc == 0 && close_calls == 0);
    release_fail_count = 2;
    CHECK(decoder_block_fixed_close_retry_call(1, 3, &rrc, &rstatus, &crc) == 0);
    CHECK(rrc == 0 && rstatus == 0 && crc == 0 && close_calls == 1);
    close_rc = -74; close_calls = 0;
    CHECK(decoder_block_fixed_close_retry_call(1, 1, &rrc, &rstatus, &crc) == -74);
    CHECK(rrc == 0 && rstatus == 0 && crc == -74 && close_calls == 1);
    close_rc = 0;

    // KV read transaction + alias rejection (R8-P2-03).
    uint16_t k[128], v[128], overlap[192];
    memset(k, 0xa5, sizeof k); memset(v, 0xa5, sizeof v); memset(overlap, 0x5a, sizeof overlap);
    injected = (int)0x80000420u;
    CHECK(decoder_block_fixed_read_kv_call(1, 1, (unsigned char *)k, sizeof k,
                                          (unsigned char *)v, sizeof v) == injected);
    for (unsigned i = 0; i < 128; ++i) CHECK(k[i] == 0xa5a5 && v[i] == 0xa5a5);
    CHECK(decoder_block_fixed_read_kv_call(1, INT_MAX, (unsigned char *)k, sizeof k,
                                          (unsigned char *)v, sizeof v) == AEE_EBADPARM);
    CHECK(decoder_block_fixed_read_kv_call(1, 1, (unsigned char *)k, sizeof k,
                                          (unsigned char *)k, sizeof k) == AEE_EBADPARM);
    CHECK(decoder_block_fixed_read_kv_call(1, 1, (unsigned char *)overlap, sizeof k,
                                          (unsigned char *)(overlap + 64), sizeof k) == AEE_EBADPARM);
    CHECK(calls == 1);
    injected = 0;
    CHECK(!decoder_block_fixed_read_kv_call(1, 1, (unsigned char *)k, sizeof k,
                                           (unsigned char *)v, sizeof v));
    for (unsigned i = 0; i < 128; ++i) CHECK(k[i] == 0x1212 && v[i] == 0x3434);

    // Batch call alias rejection must not clobber output with stage sentinel (R8-P2-03).
    float in_buf[DECODER_BLOCK_HIDDEN] = {0};
    uint16_t stage_buf[DECODER_BLOCK_HIDDEN];
    uint16_t out_buf[DECODER_BLOCK_HIDDEN + 64];
    for (size_t i = 0; i < DECODER_BLOCK_HIDDEN + 64; ++i) out_buf[i] = 0x5a5a;
    struct decoder_block_response reply;
    int transport = 0;
    uint16_t *volatile alias0 = out_buf;
    uint16_t *volatile alias32 = out_buf + 32;
    CHECK(decoder_block_fixed_batch_call_checked(1, 0, 1, in_buf, alias0, out_buf, &reply, &transport)
          == DECODER_BLOCK_FIXED_CALL_LOCAL_INVALID);
    CHECK(run_calls == 0);
    for (size_t i = 0; i < DECODER_BLOCK_HIDDEN; ++i) CHECK(out_buf[i] == 0x5a5a);
    CHECK(decoder_block_fixed_batch_call_checked(1, 0, 1, in_buf, alias0, alias32, &reply, &transport)
          == DECODER_BLOCK_FIXED_CALL_LOCAL_INVALID);
    CHECK(run_calls == 0);
    for (size_t i = 0; i < DECODER_BLOCK_HIDDEN + 64; ++i) CHECK(out_buf[i] == 0x5a5a);

    // R10-P1-01 & R10-P1-03 full lifecycle + typed client state machine + fault injection matrix:
    struct decoder_block_fixed_client cli;
    decoder_block_fixed_client_init(&cli);
    unsigned char dummy_w[4] = {1, 2, 3, 4}, dummy_c[4] = {5, 6, 7, 8};
    int st = -1;
    CHECK(decoder_block_fixed_client_open(&cli, "mock://cdsp") == 0);
    CHECK(cli.state == DECODER_BLOCK_FIXED_CLIENT_OPEN && cli.open == 1 && cli.loaded == 0);
    CHECK(decoder_block_fixed_client_load(&cli, dummy_w, 4, dummy_c, 4, &st) == 0 && st == 0);
    CHECK(cli.state == DECODER_BLOCK_FIXED_CLIENT_READY && cli.loaded == 1 && cli.length == 0);
    CHECK(decoder_block_fixed_client_write_kv(&cli, 10, (const unsigned char *)k, sizeof k,
                                              (const unsigned char *)v, sizeof v, &st) == 0);
    CHECK(cli.length == 10);

    // 1) Local validation failure: no RPC, not poisoned, length unchanged, output untouched.
    CHECK(decoder_block_fixed_client_batch_call(&cli, 0, in_buf, stage_buf, out_buf, &reply, &transport)
          == DECODER_BLOCK_FIXED_CALL_LOCAL_INVALID);
    CHECK(run_calls == 0 && !cli.poisoned && cli.length == 10 && out_buf[0] == 0x5a5a);

    // 2) Documented fixed-route business rejections with exact service_fixed.c non-OK envelope
    //    (backend == 0, workers == 0, unchanged length) -> REJECTED, NOT poisoned.
    const unsigned allowed_rejections[4] = {
        DECODER_BLOCK_ARGUMENT, DECODER_BLOCK_NONFINITE, DECODER_BLOCK_RESOURCE, DECODER_BLOCK_FORMAT
    };
    run_rc = 0; run_fill_reply = 1;
    for (int i = 0; i < 4; ++i) {
        run_reply = valid_reply(allowed_rejections[i], 10);
        CHECK(decoder_block_fixed_client_batch_call(&cli, 1, in_buf, stage_buf, out_buf, &reply, &transport)
              == DECODER_BLOCK_FIXED_CALL_REJECTED);
        CHECK(!cli.poisoned && cli.state == DECODER_BLOCK_FIXED_CLIENT_READY &&
              cli.length == 10 && out_buf[0] == 0x5a5a);
    }

    // 3) Committed success advances length and copies output.
    run_reply = valid_reply(DECODER_BLOCK_OK, 11);
    CHECK(decoder_block_fixed_client_batch_call(&cli, 1, in_buf, stage_buf, out_buf, &reply, &transport)
          == DECODER_BLOCK_FIXED_CALL_OK);
    CHECK(cli.length == 11 && !cli.poisoned && out_buf[0] == run_fill_code);

    // 4) Malformed/untrusted replies & UNKNOWN business statuses (R10-P1-01) with transport == 0
    //    MUST yield UNKNOWN, poison session, leave output untouched, and block subsequent RPCs!
    for (size_t i = 0; i < DECODER_BLOCK_HIDDEN; ++i) out_buf[i] = 0x7777;
    struct decoder_block_response bad_cases[12];
    bad_cases[0] = valid_reply(DECODER_BLOCK_OK, 12); bad_cases[0].magic ^= 1u;
    bad_cases[1] = valid_reply(DECODER_BLOCK_OK, 12); bad_cases[1].version += 1u;
    bad_cases[2] = valid_reply(DECODER_BLOCK_OK, 12); bad_cases[2].backend = 99u;
    bad_cases[3] = valid_reply(DECODER_BLOCK_OK, 12); bad_cases[3].workers = 1u;
    bad_cases[4] = valid_reply(DECODER_BLOCK_OK, 11); // OK but wrong length!
    bad_cases[5] = valid_reply(DECODER_BLOCK_RESOURCE, 12); // Known error status but length mutated!
    bad_cases[6] = valid_reply(DECODER_BLOCK_ARGUMENT, 11); bad_cases[6].backend = DECODER_BLOCK_FIXED; // Non-zero backend on non-OK!
    bad_cases[7] = valid_reply(DECODER_BLOCK_ARGUMENT, 11); bad_cases[7].workers = DECODER_BLOCK_FIXED_WORKERS; // Non-zero workers on non-OK!
    bad_cases[8] = valid_reply(999u, 11); // R10-P1-01: undefined status 999!
    bad_cases[9] = valid_reply(DECODER_BLOCK_BLOCK_NUMERIC, 11); // Dynamic-only status on fixed route!
    bad_cases[10] = valid_reply(DECODER_BLOCK_LINEAR_NUMERIC, 11); // Dynamic-only status on fixed route!
    bad_cases[11] = valid_reply(DECODER_BLOCK_DIAGNOSTIC_STOP, 11); // Diagnostic stop in non-dump build!
    for (int tc = 0; tc < 12; ++tc) {
        cli.poisoned = 0; cli.state = DECODER_BLOCK_FIXED_CLIENT_READY; cli.length = 11;
        run_rc = 0; run_fill_reply = 1; run_reply = bad_cases[tc];
        const int before = run_calls;
        CHECK(decoder_block_fixed_client_batch_call(&cli, 1, in_buf, stage_buf, out_buf, &reply, &transport)
              == DECODER_BLOCK_FIXED_CALL_UNKNOWN);
        CHECK(cli.poisoned == 1 && cli.state == DECODER_BLOCK_FIXED_CLIENT_POISONED &&
              cli.length == 11 && out_buf[0] == 0x7777);
        // Subsequent call while poisoned must be rejected locally without issuing RPC.
        CHECK(decoder_block_fixed_client_batch_call(&cli, 1, in_buf, stage_buf, out_buf, &reply, &transport)
              == DECODER_BLOCK_FIXED_CALL_POISONED);
        CHECK(run_calls == before + 1);
    }

    // 5) Transport failure (response lost after DSP commit) yields UNKNOWN and poisons session.
    cli.poisoned = 0; cli.state = DECODER_BLOCK_FIXED_CLIENT_READY; cli.length = 11;
    run_rc = (int)0x80000406u; run_fill_reply = 1; run_reply = valid_reply(DECODER_BLOCK_OK, 12);
    CHECK(decoder_block_fixed_client_batch_call(&cli, 1, in_buf, stage_buf, out_buf, &reply, &transport)
          == DECODER_BLOCK_FIXED_CALL_UNKNOWN);
    CHECK(cli.poisoned == 1 && cli.state == DECODER_BLOCK_FIXED_CLIENT_POISONED &&
          cli.length == 11 && out_buf[0] == 0x7777);

    // 5b) R11-P1-02: Separate commit certainty from engine health. DECODER_BLOCK_ENGINE_FAULT with
    //     unchanged length proves KV was NOT committed, yet poisons session so compute cannot retry.
    cli.poisoned = 0; cli.state = DECODER_BLOCK_FIXED_CLIENT_READY; cli.length = 11;
    run_rc = 0; run_fill_reply = 1; run_reply = valid_reply(DECODER_BLOCK_ENGINE_FAULT, 11);
    {
        const int before = run_calls;
        CHECK(decoder_block_fixed_client_batch_call(&cli, 1, in_buf, stage_buf, out_buf, &reply, &transport)
              == DECODER_BLOCK_FIXED_CALL_ENGINE_FAULT);
        CHECK(cli.poisoned == 1 && cli.state == DECODER_BLOCK_FIXED_CLIENT_POISONED &&
              cli.length == 11 && out_buf[0] == 0x7777);
        CHECK(decoder_block_fixed_client_batch_call(&cli, 1, in_buf, stage_buf, out_buf, &reply, &transport)
              == DECODER_BLOCK_FIXED_CALL_POISONED);
        CHECK(run_calls == before + 1);
    }

    // 6) Recoverable close_retry: RELEASE_PENDING keeps handle open so release can be retried.
    release_rc = 0; release_status = -72; release_fail_count = 3; close_rc = 0; close_calls = 0;
    CHECK(decoder_block_fixed_client_close_retry(&cli, 2) == -72);
    CHECK(cli.open == 1 && cli.poisoned == 1 && cli.state == DECODER_BLOCK_FIXED_CLIENT_RELEASE_PENDING &&
          close_calls == 0);
    CHECK(decoder_block_fixed_client_close_retry(&cli, 2) == 0);
    CHECK(cli.open == 0 && cli.loaded == 0 && cli.poisoned == 0 &&
          cli.state == DECODER_BLOCK_FIXED_CLIENT_CLOSED && close_calls == 1);

    // 7) R10-P1-03: Release succeeds but raw close fails -> CLOSE_UNKNOWN (open=0, poisoned=1),
    //    subsequent close_retry MUST NOT re-issue release on unknown handle!
    CHECK(decoder_block_fixed_client_open(&cli, "mock://cdsp") == 0);
    CHECK(decoder_block_fixed_client_load(&cli, dummy_w, 4, dummy_c, 4, &st) == 0);
    release_fail_count = 0; close_rc = -74; close_calls = 0;
    const int rel_before = release_calls;
    CHECK(decoder_block_fixed_client_close_retry(&cli, 1) == -74);
    CHECK(cli.open == 0 && cli.loaded == 0 && cli.poisoned == 1 &&
          cli.state == DECODER_BLOCK_FIXED_CLIENT_CLOSE_UNKNOWN &&
          cli.last_close_rc == -74 && close_calls == 1 && release_calls == rel_before + 1);
    // Retrying close_retry in CLOSE_UNKNOWN must NOT call release or close again!
    CHECK(decoder_block_fixed_client_close_retry(&cli, 3) == -74);
    CHECK(release_calls == rel_before + 1 && close_calls == 1);
    CHECK(decoder_block_fixed_client_batch_call(&cli, 1, in_buf, stage_buf, out_buf, &reply, &transport)
          == DECODER_BLOCK_FIXED_CALL_POISONED);

    puts("FIXED_READ_KV_TRANSACTION PASS");
    return 0;
}
