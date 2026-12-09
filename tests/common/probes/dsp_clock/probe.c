// DSP 时钟探针：按指定电压档投票（核心与总线同档，与 service.c 的 DECODER_BLOCK_DSP_CORNER 一致），
// 再用 HVX 循环把核心占满，期间读三类时钟数据：
//   1. HAP_power_get 的核心时钟（clk_Freq，加载开始、中点、结束各一次），可选 HMX 时钟；
//   2. 由 pcycles 与 qtimer 之比得到的实测核心频率（全程与后半程）；
//   3. 打印计时区间的 qtimer 起止，供与 sysMon 的 Q6 与总线（BIMC）时钟采样对齐。
// 总线频率没有 HAP 查询接口，只能由 sysMon 给出。
// 用法：<报告文件> <档位 none|svs_plus|nom|turbo|max> <秒数> [hmx]
// none 表示不投票（与固定路线默认构建一致）；hmx 表示额外 hexkl_micro_hw_init 并加 HMX 锁
// （探针与 HMX 构建的做法），用来看 HMX 上电对时钟的影响。
#include <HAP_perf.h>
#include <HAP_power.h>
#include <hexagon_types.h>
#include <hexkl_micro.h>
#include <hvx_hexagon_protos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE *report;
#define SAY(...) do { fprintf(report, __VA_ARGS__); fflush(report); } while (0)
static const double HZ = 19200000.0;

static const struct { const char *name; int corner; } corners[] = {
    {"none", -1}, {"svs_plus", HAP_DCVS_VCORNER_SVS_PLUS}, {"nom", HAP_DCVS_VCORNER_NOM},
    {"turbo", HAP_DCVS_VCORNER_TURBO}, {"max", HAP_DCVS_VCORNER_MAX}};

static uint64_t ticks(void) { return HAP_perf_get_qtimer_count(); }

static int vote(int corner) {
    HAP_power_request_t request;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_apptype;
    request.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if (HAP_power_set((void *)&report, &request)) return -1;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_DCVS_v3;
    request.dcvs_v3.set_dcvs_enable = TRUE;
    request.dcvs_v3.dcvs_enable = FALSE;
    request.dcvs_v3.set_core_params = TRUE;
    request.dcvs_v3.core_params.min_corner = (HAP_dcvs_voltage_corner_t)corner;
    request.dcvs_v3.core_params.max_corner = (HAP_dcvs_voltage_corner_t)corner;
    request.dcvs_v3.core_params.target_corner = (HAP_dcvs_voltage_corner_t)corner;
    request.dcvs_v3.set_bus_params = TRUE;
    request.dcvs_v3.bus_params.min_corner = (HAP_dcvs_voltage_corner_t)corner;
    request.dcvs_v3.bus_params.max_corner = (HAP_dcvs_voltage_corner_t)corner;
    request.dcvs_v3.bus_params.target_corner = (HAP_dcvs_voltage_corner_t)corner;
    return HAP_power_set((void *)&report, &request);
}

static unsigned query(HAP_Power_response_type type) {
    HAP_power_response_t response;
    memset(&response, 0, sizeof(response));
    response.type = type;
    if (HAP_power_get((void *)&report, &response)) return 0;
    switch (type) {
    case HAP_power_get_max_mips: return response.max_mips;
    case HAP_power_get_dcvsEnabled: return response.dcvsEnabled;
    default: return response.clkFreqHz;
    }
}

int main(int argc, char **argv) {
    if (argc < 4) return 4;
    report = fopen(argv[1], "w");
    if (!report) return 4;
    int corner = -2;
    for (unsigned i = 0; i < sizeof(corners) / sizeof(corners[0]); ++i)
        if (!strcmp(argv[2], corners[i].name)) corner = corners[i].corner;
    const int seconds = atoi(argv[3]), hmx = argc > 4 && !strcmp(argv[4], "hmx");
    if (corner == -2 || seconds <= 0) return 4;

    const int rc_vote = corner < 0 ? 0 : vote(corner);
    int rc_hmx = 0;
    if (hmx) {
        uint8_t *vtcm = NULL;
        uint32_t size = 0, rate = 0;
        rc_hmx = hexkl_micro_hw_init(&vtcm, &size, &rate) || !vtcm || hexkl_micro_hmx_lock();
    }

    HVX_Vector a = Q6_V_vsplat_R(3), b = Q6_V_vsplat_R(5), c = Q6_V_vsplat_R(7), d = Q6_V_vsplat_R(11);
    const uint64_t start = ticks(), end = start + (uint64_t)(seconds * HZ), mid = start + (end - start) / 2;
    const uint64_t pc_start = HAP_perf_get_pcycles();
    uint64_t pc_mid = 0, tick_mid = 0;
    unsigned hz_start = 0, hz_mid = 0, hz_end = 0, hmx_start = 0, hmx_end = 0;
    int sampled_start = 0, sampled_mid = 0;
    uint64_t now;
    while ((now = ticks()) < end) {
        if (!sampled_start && now > start + (uint64_t)(0.25 * (end - start))) {
            hz_start = query(HAP_power_get_clk_Freq);
            hmx_start = query(HAP_power_get_hmx_core_clk_Freq);
            sampled_start = 1;
        }
        if (!sampled_mid && now >= mid) {
            hz_mid = query(HAP_power_get_clk_Freq);
            pc_mid = HAP_perf_get_pcycles();
            tick_mid = ticks();
            sampled_mid = 1;
        }
        for (int i = 0; i < 4096; ++i) {
            a = Q6_Vw_vadd_VwVw(Q6_V_vxor_VV(a, b), a);
            b = Q6_Vw_vadd_VwVw(Q6_V_vxor_VV(b, c), b);
            c = Q6_Vw_vadd_VwVw(Q6_V_vxor_VV(c, d), c);
            d = Q6_Vw_vadd_VwVw(Q6_V_vxor_VV(d, a), d);
        }
    }
    const uint64_t pc_end = HAP_perf_get_pcycles(), tick_end = ticks();
    hz_end = query(HAP_power_get_clk_Freq);
    hmx_end = query(HAP_power_get_hmx_core_clk_Freq);
    volatile uint32_t sink = (uint32_t)Q6_R_vextract_VR(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(a, b), Q6_Vw_vadd_VwVw(c, d)), 0);
    (void)sink;

    const double mhz_all = (double)(pc_end - pc_start) / ((double)(tick_end - start) / HZ) / 1e6;
    const double mhz_half2 = (double)(pc_end - pc_mid) / ((double)(tick_end - tick_mid) / HZ) / 1e6;
    SAY("RESULT corner=%s hmx=%d vote_rc=%d hmx_rc=%d core_hz=%u,%u,%u hmx_clk_hz=%u,%u pcycle_mhz=%.1f pcycle_mhz_half2=%.1f "
        "max_mips=%u dcvs_enabled=%u start=%llu end=%llu\n",
        argv[2], hmx, rc_vote, rc_hmx, hz_start, hz_mid, hz_end, hmx_start, hmx_end, mhz_all, mhz_half2,
        query(HAP_power_get_max_mips), query(HAP_power_get_dcvsEnabled), (unsigned long long)start,
        (unsigned long long)tick_end);
    if (hmx) hexkl_micro_hmx_unlock();
    fclose(report);
    return rc_vote || rc_hmx;
}
