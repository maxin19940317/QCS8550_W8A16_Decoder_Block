// Real-target Android ARM64 Concurrency, Owner-Thread Guard, & Multi-Session/Multi-PD VTCM/HMX Arbitration Probe
// (Closes R13-P1-03 real-target concurrency gap & R13-P2-02 QKVO VTCM multi-session admission audit).
#define _POSIX_C_SOURCE 200809L
#define QCS_DECODER_FIXED_SESSION 1
#include "decoder_block.h"
#include "fixed_call.h"
#include "qcs_decoder_block.h"
#include <remote.h>
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int64_t mono_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void *load_blob(const char *path, size_t expected, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    if (fseek(f, 0, SEEK_END)) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n <= 0 || (expected && (size_t)n != expected) || fseek(f, 0, SEEK_SET)) {
        fclose(f);
        return NULL;
    }
    void *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    if (out_len) *out_len = (size_t)n;
    return buf;
}

struct run_stats {
    int rc;
    int exact_pf;
    int exact_nx;
    double total_pf_ms;
    double total_nx_ms;
};

static void run_owned_iterations(struct decoder_block_fixed_client *client,
                                 const float *hidden_512, const float *hidden_next,
                                 const uint16_t *ref_pf, const uint16_t *ref_nx,
                                 int iters, struct run_stats *out) {
    memset(out, 0, sizeof(*out));
    const size_t pf_elems = (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_HIDDEN;
    uint16_t *stage_pf = malloc(pf_elems * sizeof(uint16_t));
    uint16_t *out_pf = malloc(pf_elems * sizeof(uint16_t));
    uint16_t *stage_nx = malloc(DECODER_BLOCK_HIDDEN * sizeof(uint16_t));
    uint16_t *out_nx = malloc(DECODER_BLOCK_HIDDEN * sizeof(uint16_t));
    if (!stage_pf || !out_pf || !stage_nx || !out_nx) {
        free(stage_pf); free(out_pf); free(stage_nx); free(out_nx);
        out->rc = -10;
        return;
    }
    for (int it = 0; it < iters; ++it) {
        int st = -1;
        int trc = decoder_block_fixed_client_truncate(client, 0, &st);
        if (trc != 0 || st != DECODER_BLOCK_OK) {
            out->rc = -100 - st;
            break;
        }
        struct decoder_block_response rep = {0};
        int tr = -1;
        int64_t t0 = mono_ns();
        enum decoder_block_fixed_call_outcome o1 = decoder_block_fixed_client_batch_call(
            client, DECODER_BLOCK_BATCH, hidden_512, stage_pf, out_pf, &rep, &tr);
        int64_t t1 = mono_ns();
        if (o1 != DECODER_BLOCK_FIXED_CALL_OK) {
            out->rc = -200 - (int)o1;
            break;
        }
        out->total_pf_ms += (double)(t1 - t0) / 1e6;
        if (memcmp(out_pf, ref_pf, pf_elems * sizeof(uint16_t)) != 0) {
            out->rc = -20;
            break;
        }
        out->exact_pf++;

        t0 = mono_ns();
        enum decoder_block_fixed_call_outcome o2 = decoder_block_fixed_client_batch_call(
            client, 1, hidden_next, stage_nx, out_nx, &rep, &tr);
        t1 = mono_ns();
        if (o2 != DECODER_BLOCK_FIXED_CALL_OK) {
            out->rc = -300 - (int)o2;
            break;
        }
        out->total_nx_ms += (double)(t1 - t0) / 1e6;
        if (memcmp(out_nx, ref_nx, DECODER_BLOCK_HIDDEN * sizeof(uint16_t)) != 0) {
            out->rc = -40;
            break;
        }
        out->exact_nx++;
    }
    free(stage_pf); free(out_pf); free(stage_nx); free(out_nx);
}

struct intruder_arg {
    remote_handle64 handle;
    int rpc_rc;
    int status;
};

static void *non_owner_intruder(void *arg) {
    struct intruder_arg *ia = (struct intruder_arg *)arg;
    ia->status = -1;
    ia->rpc_rc = qcs_decoder_block_truncate(ia->handle, 0, &ia->status);
    return NULL;
}

struct mp_child_msg {
    int open_rc;
    int load_rc;
    int load_status;
    double load_ms;
    int run_rc;
    int exact_pf;
    int exact_nx;
    double mean_pf_ms;
    double mean_nx_ms;
    int close_rc;
};

static int write_exact(int fd, const void *buf, size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static int read_exact(int fd, void *buf, size_t len) {
    unsigned char *p = (unsigned char *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = read(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static int run_child_pd_worker(int write_fd, int ready_write_fd, int go_read_fd,
                               const void *w, const void *p, size_t p_bytes,
                               const float *hidden_512, const float *hidden_next,
                               const uint16_t *ref_pf, const uint16_t *ref_nx, int iters) {
    struct mp_child_msg msg;
    memset(&msg, 0, sizeof(msg));
    msg.open_rc = -1; msg.load_rc = -1; msg.load_status = -1; msg.run_rc = -1; msg.close_rc = -1;

    struct remote_rpc_control_unsigned_module ctl = {CDSP_DOMAIN_ID, 1};
    if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &ctl, sizeof(ctl)) != 0) {
        (void)write_exact(ready_write_fd, "E", 1);
        (void)write_exact(write_fd, &msg, sizeof(msg));
        return 1;
    }
    struct decoder_block_fixed_client c;
    decoder_block_fixed_client_init(&c);
    msg.open_rc = decoder_block_fixed_client_open(&c, qcs_decoder_block_URI CDSP_DOMAIN);
    if (msg.open_rc == 0) {
        int64_t t0 = mono_ns();
        msg.load_rc = decoder_block_fixed_client_load(
            &c, (const unsigned char *)w, DECODER_BLOCK_WEIGHT_BYTES,
            (const unsigned char *)p, (int)p_bytes, &msg.load_status);
        int64_t t1 = mono_ns();
        msg.load_ms = (double)(t1 - t0) / 1e6;
    }
    // Signal parent that open+load finished, then wait for simultaneous GO barrier!
    if (write_exact(ready_write_fd, "R", 1) != 0) {
        if (c.open) (void)decoder_block_fixed_client_close_retry(&c, 3);
        return 2;
    }
    char go = 0;
    if (read_exact(go_read_fd, &go, 1) != 0 || go != 'G') {
        if (c.open) (void)decoder_block_fixed_client_close_retry(&c, 3);
        return 3;
    }

    if (msg.open_rc == 0 && msg.load_rc == 0 && msg.load_status == DECODER_BLOCK_OK) {
        struct run_stats rs;
        run_owned_iterations(&c, hidden_512, hidden_next, ref_pf, ref_nx, iters, &rs);
        msg.run_rc = rs.rc;
        msg.exact_pf = rs.exact_pf;
        msg.exact_nx = rs.exact_nx;
        msg.mean_pf_ms = rs.total_pf_ms / iters;
        msg.mean_nx_ms = rs.total_nx_ms / iters;
    } else {
        msg.run_rc = 0; // Not admitted -> cleanly skipped compute
    }
    if (c.open) {
        msg.close_rc = decoder_block_fixed_client_close_retry(&c, 3);
    }
    if (write_exact(write_fd, &msg, sizeof(msg)) != 0) return 4;
    return 0;
}

int main(int argc, char **argv) {
    const int iters = (argc >= 2) ? atoi(argv[1]) : 4;
    if (iters <= 0) {
        fprintf(stderr, "iters must be positive (got %d)\n", iters);
        return 2;
    }
    size_t p_bytes = 0;
    void *w = load_blob("fixed_weights.bin", DECODER_BLOCK_WEIGHT_BYTES, NULL);
    void *p = load_blob("fixed_t512.bin", 0, &p_bytes);
    const float *hidden_512 = load_blob("hidden_short.f32", 512u * DECODER_BLOCK_HIDDEN * 4u, NULL);
    const float *hidden_next = load_blob("hidden_next.f32", DECODER_BLOCK_HIDDEN * 4u, NULL);
    const uint16_t *ref_pf = load_blob("prefill.hidden_out.u16", 512u * DECODER_BLOCK_HIDDEN * 2u, NULL);
    const uint16_t *ref_nx = load_blob("next.hidden_out.u16", DECODER_BLOCK_HIDDEN * 2u, NULL);
    if (!w || !p || !hidden_512 || !hidden_next || !ref_pf || !ref_nx) {
        fprintf(stderr, "missing inputs\n");
        return 2;
    }

    // PART 1: Two simultaneous OS processes (two independent CDSP user PDs) BEFORE parent opens CDSP!
    // Tests real inter-PD VTCM (8 MiB total) + HMX lock arbitration on QCS8550 silicon!
    int msg_pipe[2][2], rdy_pipe[2][2], go_pipe[2][2];
    pid_t pids[2] = {-1, -1};
    for (int i = 0; i < 2; ++i) {
        if (pipe(msg_pipe[i]) || pipe(rdy_pipe[i]) || pipe(go_pipe[i])) return 3;
        pids[i] = fork();
        if (pids[i] < 0) return 3;
        if (pids[i] == 0) {
            close(msg_pipe[i][0]); close(rdy_pipe[i][0]); close(go_pipe[i][1]);
            // Slight stagger on child 1 (200 ms) so child 0 deterministically acquires first if only 1 fits
            if (i == 1) {
                struct timespec ts = {0, 200000000L};
                nanosleep(&ts, NULL);
            }
            int crc = run_child_pd_worker(msg_pipe[i][1], rdy_pipe[i][1], go_pipe[i][0],
                                          w, p, p_bytes, hidden_512, hidden_next, ref_pf, ref_nx, iters);
            _exit(crc);
        }
        close(msg_pipe[i][1]); close(rdy_pipe[i][1]); close(go_pipe[i][0]);
    }
    int any_err = 0;
    char rch[2] = {0, 0};
    for (int i = 0; i < 2; ++i) {
        if (read_exact(rdy_pipe[i][0], &rch[i], 1) != 0 || rch[i] != 'R') {
            any_err = 1 + i;
        }
    }
    int64_t mp_t0 = mono_ns();
    for (int i = 0; i < 2; ++i) {
        if (write_exact(go_pipe[i][1], "G", 1) != 0 && any_err == 0) {
            any_err = 3 + i;
        }
    }
    struct mp_child_msg mp[2];
    memset(mp, 0, sizeof(mp));
    for (int i = 0; i < 2; ++i) {
        if (read_exact(msg_pipe[i][0], &mp[i], sizeof(mp[i])) != 0 && any_err == 0) {
            any_err = 5 + i;
        }
        int wst = 0;
        pid_t wr = waitpid(pids[i], &wst, 0);
        if ((wr != pids[i] || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0) && any_err == 0) {
            any_err = 7 + i;
        }
        close(msg_pipe[i][0]); close(rdy_pipe[i][0]); close(go_pipe[i][1]);
    }
    int64_t mp_t1 = mono_ns();
    double mp_wall_ms = (double)(mp_t1 - mp_t0) / 1e6;
    int mp_admitted = 0;
    for (int i = 0; i < 2; ++i) {
        if (mp[i].open_rc == 0 && mp[i].load_rc == 0 && mp[i].load_status == DECODER_BLOCK_OK) {
            mp_admitted++;
            if (mp[i].run_rc != 0 || mp[i].exact_pf != iters || mp[i].exact_nx != iters || mp[i].close_rc != 0) {
                any_err = 10 + i;
            }
        } else {
            // Rejected PD must reject cleanly with DECODER_BLOCK_RESOURCE and close cleanly!
            if (mp[i].load_status != DECODER_BLOCK_RESOURCE || mp[i].close_rc != 0) {
                any_err = 20 + i;
            }
        }
    }
    if (mp_admitted < 1) any_err = 30;

    // PART 2: Single-PD multi-session admission + cross-thread owner_thread guard + 4-worker ACTPAR/Gather parity + post-teardown reload!
    struct remote_rpc_control_unsigned_module ctl = {CDSP_DOMAIN_ID, 1};
    if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &ctl, sizeof(ctl)) != 0) return 4;

    enum { MAX_SESS = 3 };
    struct decoder_block_fixed_client sess[MAX_SESS];
    int open_rc[MAX_SESS] = {-1, -1, -1};
    int load_rc[MAX_SESS] = {-1, -1, -1};
    int load_st[MAX_SESS] = {-1, -1, -1};
    double load_ms[MAX_SESS] = {0, 0, 0};
    int same_pd_admitted = 0;

    for (int i = 0; i < MAX_SESS; ++i) {
        decoder_block_fixed_client_init(&sess[i]);
        open_rc[i] = decoder_block_fixed_client_open(&sess[i], qcs_decoder_block_URI CDSP_DOMAIN);
        if (open_rc[i] != 0) break;
        int64_t t0 = mono_ns();
        load_rc[i] = decoder_block_fixed_client_load(
            &sess[i], (const unsigned char *)w, DECODER_BLOCK_WEIGHT_BYTES,
            (const unsigned char *)p, (int)p_bytes, &load_st[i]);
        int64_t t1 = mono_ns();
        load_ms[i] = (double)(t1 - t0) / 1e6;
        if (load_rc[i] == 0 && load_st[i] == DECODER_BLOCK_OK) {
            same_pd_admitted++;
        } else {
            if (load_st[i] != DECODER_BLOCK_RESOURCE || decoder_block_fixed_client_close_retry(&sess[i], 3) != 0) {
                any_err = 40 + i;
            }
            break;
        }
    }
    if (same_pd_admitted < 1) any_err = 50;

    // Cross-thread owner_thread guard check on sess[0]: non-owner pthread must be rejected without corrupting sess[0]!
    struct intruder_arg intr = {sess[0].handle, -1, -1};
    pthread_t ith;
    if (pthread_create(&ith, NULL, non_owner_intruder, &intr) != 0) return 5;
    pthread_join(ith, NULL);
    const int cross_thread_rejected = (intr.rpc_rc == 0 && intr.status != DECODER_BLOCK_OK) || (intr.rpc_rc != 0);
    if (!cross_thread_rejected) any_err = 60;

    // Owning main thread runs 4 iterations of multi-worker T=512 (ACTPAR + SwiGLU VTCM Gather + QK/AV/Proj pipelines) + T=1!
    struct run_stats own_rs;
    run_owned_iterations(&sess[0], hidden_512, hidden_next, ref_pf, ref_nx, iters, &own_rs);
    if (own_rs.rc != 0 || own_rs.exact_pf != iters || own_rs.exact_nx != iters) any_err = 70;

    for (int i = 0; i < same_pd_admitted; ++i) {
        if (decoder_block_fixed_client_close_retry(&sess[i], 3) != 0) any_err = 80 + i;
    }

    // Post-teardown zero-leak reload verification
    struct decoder_block_fixed_client post;
    decoder_block_fixed_client_init(&post);
    int post_open = decoder_block_fixed_client_open(&post, qcs_decoder_block_URI CDSP_DOMAIN);
    int post_st = -1;
    int64_t pt0 = mono_ns();
    int post_load = (post_open == 0)
        ? decoder_block_fixed_client_load(&post, (const unsigned char *)w, DECODER_BLOCK_WEIGHT_BYTES,
                                          (const unsigned char *)p, (int)p_bytes, &post_st)
        : -1;
    int64_t pt1 = mono_ns();
    double post_load_ms = (double)(pt1 - pt0) / 1e6;
    struct run_stats post_rs = {-1, 0, 0, 0.0, 0.0};
    if (post_load == 0 && post_st == DECODER_BLOCK_OK) {
        run_owned_iterations(&post, hidden_512, hidden_next, ref_pf, ref_nx, 1, &post_rs);
    }
    int post_close = post.open ? decoder_block_fixed_client_close_retry(&post, 3) : -1;
    if (post_open != 0 || post_load != 0 || post_st != DECODER_BLOCK_OK || post_rs.rc != 0 || post_close != 0) {
        any_err = 90;
    }

    printf("{\n");
    printf("  \"two_process_multi_pd\": {\n");
    printf("    \"admitted_pds\": %d,\n", mp_admitted);
    printf("    \"concurrent_wall_ms\": %.3f,\n", mp_wall_ms);
    printf("    \"pd0\": {\"open_rc\": %d, \"load_rc\": %d, \"load_status\": %d, \"load_ms\": %.3f, \"run_rc\": %d, \"exact_pf\": %d, \"exact_nx\": %d, \"mean_pf_ms\": %.3f, \"mean_nx_ms\": %.3f, \"close_rc\": %d},\n",
           mp[0].open_rc, mp[0].load_rc, mp[0].load_status, mp[0].load_ms, mp[0].run_rc, mp[0].exact_pf, mp[0].exact_nx, mp[0].mean_pf_ms, mp[0].mean_nx_ms, mp[0].close_rc);
    printf("    \"pd1\": {\"open_rc\": %d, \"load_rc\": %d, \"load_status\": %d, \"load_ms\": %.3f, \"run_rc\": %d, \"exact_pf\": %d, \"exact_nx\": %d, \"mean_pf_ms\": %.3f, \"mean_nx_ms\": %.3f, \"close_rc\": %d}\n",
           mp[1].open_rc, mp[1].load_rc, mp[1].load_status, mp[1].load_ms, mp[1].run_rc, mp[1].exact_pf, mp[1].exact_nx, mp[1].mean_pf_ms, mp[1].mean_nx_ms, mp[1].close_rc);
    printf("  },\n");
    printf("  \"same_pd_multi_session\": {\n");
    printf("    \"admitted_simultaneous_sessions\": %d,\n", same_pd_admitted);
    printf("    \"attempts\": [\n");
    for (int i = 0; i < MAX_SESS && open_rc[i] != -1; ++i) {
        const int more = (i + 1 < MAX_SESS && open_rc[i + 1] != -1);
        printf("      {\"idx\": %d, \"open_rc\": %d, \"load_rc\": %d, \"load_status\": %d, \"load_ms\": %.3f}%s\n",
               i, open_rc[i], load_rc[i], load_st[i], load_ms[i], more ? "," : "");
    }
    printf("    ],\n");
    printf("    \"cross_thread_intruder\": {\"rpc_rc\": %d, \"status\": %d, \"rejected\": %s},\n",
           intr.rpc_rc, intr.status, cross_thread_rejected ? "true" : "false");
    printf("    \"owner_4worker_compute\": {\"rc\": %d, \"exact_pf\": %d, \"exact_nx\": %d, \"mean_pf_ms\": %.3f, \"mean_nx_ms\": %.3f}\n",
           own_rs.rc, own_rs.exact_pf, own_rs.exact_nx, own_rs.total_pf_ms / iters, own_rs.total_nx_ms / iters);
    printf("  },\n");
    printf("  \"post_teardown_reload\": {\"open_rc\": %d, \"load_rc\": %d, \"load_status\": %d, \"load_ms\": %.3f, \"run_rc\": %d, \"close_rc\": %d, \"pf_ms\": %.3f},\n",
           post_open, post_load, post_st, post_load_ms, post_rs.rc, post_close, post_rs.total_pf_ms);
    printf("  \"overall_status\": \"%s\",\n", any_err == 0 ? "PASS" : "FAIL");
    printf("  \"err_code\": %d\n", any_err);
    printf("}\n");

    free((void *)ref_nx); free((void *)ref_pf); free((void *)hidden_next); free((void *)hidden_512);
    free(p); free(w);
    return any_err == 0 ? 0 : 1;
}
