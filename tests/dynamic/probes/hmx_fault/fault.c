// HMX 故障注入：创建失败要释放已取得的资源；调用失败要返回 RESOURCE，且不改调用方输出、KV 长度和已提交的 KV，
// 之后同一会话重做同一调用须与干净运行逐字节一致。权重与输入是合成数据。
#include "decoder_block.h"
#include <HAP_compute_res.h>
#include <HAP_power.h>
#include <hexkl_micro.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NONE, POWER, ACQUIRE, VTCM_PTR, LAYOUT, LOCK, SETUP, MM, READ, KINDS };
static const char *const names[KINDS] = {"none", "power", "acquire", "vtcm_ptr", "layout", "lock", "setup", "mm", "acc_read"};
static int armed, nth, seen[KINDS], fired;
static int powered, held, locked;  // 当前持有数，结束时须为 0

static int fault(int kind) {
    if (++seen[kind] != nth || armed != kind) return 0;
    fired = 1;
    return 1;
}
static void arm(int kind, int at) {
    armed = kind;
    nth = at;
    fired = 0;
    memset(seen, 0, sizeof(seen));
}
#ifdef HMX_FAULT_MUT
#define SWALLOW 1  // 反向对照：注入点触发但不报错，测试必须因此失败
#else
#define SWALLOW 0
#endif

int hook_power_set(void *context, HAP_power_request_t *request) {
    const int on = request->hmx.power_up;
    if (on && fault(POWER)) return -1;
    const int rc = HAP_power_set(context, request);
    if (!rc) powered += on ? 1 : -1;
    return rc;
}
unsigned int hook_acquire(compute_res_attr_t *attr, unsigned int timeout) {
    if (fault(ACQUIRE)) return 0;
    const unsigned int id = HAP_compute_res_acquire(attr, timeout);
    held += id != 0;
    return id;
}
int hook_release(unsigned int id) {
    const int rc = HAP_compute_res_release(id);
    if (!rc) --held;
    return rc;
}
void *hook_vtcm_ptr(compute_res_attr_t *attr) { return fault(VTCM_PTR) ? NULL : HAP_compute_res_attr_get_vtcm_ptr(attr); }
int hook_lock(unsigned int id) {
    if (fault(LOCK)) return -1;
    const int rc = HAP_compute_res_hmx_lock(id);
    if (!rc) ++locked;
    return rc;
}
int hook_unlock(unsigned int id) {
    const int rc = HAP_compute_res_hmx_unlock(id);
    if (!rc) --locked;
    return rc;
}
int hook_layout(uint8_t *vtcm, uint32_t offset, const int8_t *wt, uint32_t row, uint32_t column, uint32_t n) {
    return fault(LAYOUT) ? -1 : hexkl_micro_hmx_rm_to_wh_i8(vtcm, offset, wt, row, column, n);
}
int hook_setup(uint8_t *vtcm, uint32_t offset) {
    return fault(SETUP) ? -1 : hexkl_micro_hmx_setup_acc_read_int32(vtcm, offset);
}
int hook_mm(uint8_t *vtcm, uint32_t activation, uint32_t weight) {
    if (fault(MM) && !SWALLOW) return -1;
    return hexkl_micro_hmx_mm_u8i8(vtcm, activation, weight);
}
int hook_read(uint8_t *vtcm, uint32_t offset, uint32_t out) {
    if (fault(READ) && !SWALLOW) return -1;
    return hexkl_micro_hmx_acc_read_int32(vtcm, offset, out);
}

enum { H = DECODER_BLOCK_HIDDEN, KV = DECODER_BLOCK_KV, PREFIX = 3, PREFILL = 19, BLOCKS = 3, ROWS = PREFIX + PREFILL };
static FILE *report;
static int cases, failed;
#define SAY(...) do { fprintf(report, __VA_ARGS__); fflush(report); } while (0)

static void check(int ok, const char *what, const char *kind, int rows, int at) {
    ++cases;
    if (ok) return;
    ++failed;
    SAY("FAIL %s kind=%s rows=%d nth=%d\n", what, kind, rows, at);
}

static uint32_t state = 1;
static uint32_t next_random(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void fill(int8_t *w, float *constants, float *input) {
    static const int width[7] = {H, H, H, H, H, H, DECODER_BLOCK_FFN};
    static const int count[7] = {H, KV, KV, H, DECODER_BLOCK_FFN, DECODER_BLOCK_FFN, H};
    for (int op = 0; op < 7; ++op) {
        for (size_t i = 0; i < (size_t)width[op] * count[op]; ++i) w[i] = (int8_t)((int)(next_random() % 255) - 127);
        w += (size_t)width[op] * count[op];
        for (int n = 0; n < count[op]; ++n) ((float *)w)[n] = 1e-4f;
        w += (size_t)count[op] * 4;
    }
    memset(constants, 0, DECODER_BLOCK_CONSTANT_BYTES);
    for (int i = 0; i < 2 * H; ++i) constants[i] = 1.0f;
    float *rope = constants + 3 * H + 2 * KV;
    for (size_t i = 0; i < (size_t)DECODER_BLOCK_ROPE_ROWS * DECODER_BLOCK_HEAD; ++i) rope[i] = i % 64 < 32 ? 1.0f : 0.0f;
    for (int i = 0; i < ROWS * H; ++i) input[i] = (float)(int)(next_random() % 2001 - 1000) * 1e-3f;
}

static float input[ROWS * H], output[PREFILL * H], got_k[ROWS * KV], got_v[ROWS * KV];
static float want_k[ROWS * KV], want_v[ROWS * KV], want_one[H], want_many[PREFILL * H];

// 已提交前缀 PREFIX 行时，对第 PREFIX 行起的 rows 行注入一次故障，再原样重做。
static void inject(struct decoder_block *b, int rows, int kind, int at) {
    const float *x = input + PREFIX * H, *want = rows == 1 ? want_one : want_many;
    check(decoder_block_reset(b, PREFIX) == DECODER_BLOCK_OK, "reset", names[kind], rows, at);
    memset(output, 0xa5, sizeof(output));
    arm(kind, at);
    const int rc = decoder_block_run(b, PREFIX, rows, x, output);
    const int hit = fired;
    arm(NONE, 0);
    check(hit, "fired", names[kind], rows, at);
    check(rc == DECODER_BLOCK_RESOURCE, "status", names[kind], rows, at);
    check(!locked, "unlocked", names[kind], rows, at);
    check(decoder_block_length(b) == PREFIX, "length", names[kind], rows, at);
    int untouched = 1;
    for (size_t i = 0; i < sizeof(output); ++i) untouched &= ((const unsigned char *)output)[i] == 0xa5;
    check(untouched, "output", names[kind], rows, at);
    if (decoder_block_length(b) == PREFIX) {
        decoder_block_export(b, got_k, got_v);
        check(!memcmp(got_k, want_k, PREFIX * KV * 4) && !memcmp(got_v, want_v, PREFIX * KV * 4), "prefix_kv", names[kind], rows, at);
    }
    decoder_block_reset(b, PREFIX);
    const int again = decoder_block_run(b, PREFIX, rows, x, output);
    check(again == DECODER_BLOCK_OK && decoder_block_length(b) == (unsigned)(PREFIX + rows), "retry", names[kind], rows, at);
    check(!memcmp(output, want, (size_t)rows * H * 4), "retry_output", names[kind], rows, at);
    if (decoder_block_length(b) == (unsigned)(PREFIX + rows)) {
        decoder_block_export(b, got_k, got_v);
        // 单行与多行调用的 KV 前缀相同，want_k / want_v 取自多行参考。
        check(!memcmp(got_k, want_k, (size_t)(PREFIX + rows) * KV * 4) &&
              !memcmp(got_v, want_v, (size_t)(PREFIX + rows) * KV * 4), "retry_kv", names[kind], rows, at);
    }
}

int main(int argc, char **argv) {
    report = argc > 1 ? fopen(argv[1], "w") : stdout;
    if (!report) return 4;
    int8_t *w = memalign(128, DECODER_BLOCK_WEIGHT_BYTES);
    float *constants = memalign(128, DECODER_BLOCK_CONSTANT_BYTES);
    if (!w || !constants) return 2;
    fill(w, constants, input);
    struct decoder_block *b = NULL;

    // 创建阶段：每种故障重复多次，泄漏的权重副本或资源会让后续创建失败。
    for (int kind = POWER; kind <= LAYOUT; ++kind) {
        for (int i = 0; i < 8; ++i) {
            const int at = kind == LAYOUT ? 1 + i * 100 : 1;
            b = NULL;
            arm(kind, at);
            const int rc = decoder_block_create(w, constants, &b);
            const int hit = fired;
            arm(NONE, 0);
            check(hit && rc == DECODER_BLOCK_RESOURCE && !b, "create_status", names[kind], 0, at);
            check(!powered && !held && !locked, "create_balance", names[kind], 0, at);
        }
        SAY("CREATE kind=%s done failed=%d\n", names[kind], failed);
    }
    if (decoder_block_create(w, constants, &b) != DECODER_BLOCK_OK) {
        SAY("HMX_FAULT setup_failed\n");
        return 3;
    }

    // 参考值：干净运行。
    if (decoder_block_run(b, 0, PREFIX, input, output) || decoder_block_run(b, PREFIX, 1, input + PREFIX * H, want_one)) return 3;
    decoder_block_reset(b, PREFIX);
    arm(NONE, 0);
    if (decoder_block_run(b, PREFIX, PREFILL, input + PREFIX * H, want_many)) return 3;
    const int mm_many = seen[MM], read_many = seen[READ];
    decoder_block_export(b, want_k, want_v);
    SAY("CLEAN mm=%d acc_read=%d\n", mm_many, read_many);

    static const int reads[7] = {56, 8, 8, 56, 304, 304, 56};  // 每个投影一次调用里的读回次数
    for (int pass = 0; pass < 2; ++pass) {
        const int rows = pass ? PREFILL : 1, blocks = pass ? BLOCKS : 1;
        inject(b, rows, LOCK, 1);
        inject(b, rows, SETUP, 1);
        int base = 0;
        for (int block = 0; block < blocks; ++block)
            for (int op = 0; op < 7; ++op) {
                inject(b, rows, READ, base + 1);
                inject(b, rows, READ, base + reads[op]);
                base += reads[op];
            }
        check(base == (pass ? read_many : read_many / BLOCKS), "read_count", "acc_read", rows, base);
        const int mm_total = pass ? mm_many : mm_many / BLOCKS;
        inject(b, rows, MM, 1);
        inject(b, rows, MM, mm_total / 2);
        inject(b, rows, MM, mm_total);
        SAY("RUN rows=%d done failed=%d\n", rows, failed);
    }

    // 不注入：同一进程里的第二个会话。要么拿不到资源，要么结果正确。
    struct decoder_block *second = NULL;
    const int rc = decoder_block_create(w, constants, &second);
    SAY("SECOND_SESSION create=%d\n", rc);
    check(rc == DECODER_BLOCK_RESOURCE || rc == DECODER_BLOCK_OK, "second_create", "none", 0, 0);
    if (rc == DECODER_BLOCK_OK) {
        check(!decoder_block_run(second, 0, PREFIX, input, output) &&
              !decoder_block_run(second, PREFIX, 1, input + PREFIX * H, output) && !memcmp(output, want_one, H * 4),
              "second_output", "none", 1, 0);
        decoder_block_destroy(second);
    }
    decoder_block_reset(b, PREFIX);
    check(!decoder_block_run(b, PREFIX, 1, input + PREFIX * H, output) && !memcmp(output, want_one, H * 4),
          "first_after_second", "none", 1, 0);
    decoder_block_destroy(b);
    check(!powered && !held && !locked, "final_balance", "none", 0, 0);
    SAY("HMX_FAULT cases=%d failed=%d\n", cases, failed);
    if (report != stdout) fclose(report);
    free(constants);
    free(w);
    return failed != 0;
}
