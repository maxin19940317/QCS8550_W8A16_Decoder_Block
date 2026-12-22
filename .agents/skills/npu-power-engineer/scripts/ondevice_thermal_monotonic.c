// Unified CLOCK_MONOTONIC Phase-Locked 1.000 Hz On-Device Thermal & Power Sampler (Closes R13-P2-03).
// Shares the exact same CLOCK_MONOTONIC nanosecond timebase as sustained_runner.c (0.000000 s clock-domain offset),
// fails fast if required nspss-* thermal zones are absent, and tracks missed_deadlines and read_errors explicitly.
#define _POSIX_C_SOURCE 200809L
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { MAX_NSP_ZONES = 16 };

struct sensor_zone {
    char type[64];
    char temp_path[256];
};

static int read_small_str(const char *path, char *buf, size_t cap) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    ssize_t n = read(fd, buf, cap - 1);
    close(fd);
    if (n <= 0) return -1;
    buf[n] = '\0';
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ' || buf[n - 1] == '\t')) {
        buf[--n] = '\0';
    }
    return 0;
}

static int read_int64_file(const char *path, int64_t *out) {
    char buf[64];
    if (read_small_str(path, buf, sizeof(buf)) != 0) return -1;
    char *end = NULL;
    errno = 0;
    long long v = strtoll(buf, &end, 10);
    if (errno != 0 || end == buf) return -1;
    *out = (int64_t)v;
    return 0;
}

static int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

static int64_t ts_to_ns(const struct timespec *ts) {
    return (int64_t)ts->tv_sec * 1000000000LL + (int64_t)ts->tv_nsec;
}

static void ns_to_ts(int64_t ns, struct timespec *ts) {
    ts->tv_sec = (time_t)(ns / 1000000000LL);
    ts->tv_nsec = (long)(ns % 1000000000LL);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s OUT_TSV META_JSON STOP_FILE\n", argv[0]);
        return 2;
    }
    const char *out_tsv = argv[1];
    const char *meta_json = argv[2];
    const char *stop_file = argv[3];

    struct sensor_zone nsp_zones[MAX_NSP_ZONES];
    int nsp_count = 0;
    char ddr_path[256] = "";
    char skin_path[256] = "";
    char socd_path[256] = "";

    DIR *dir = opendir("/sys/class/thermal");
    if (!dir) {
        perror("/sys/class/thermal");
        return 2;
    }
    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        if (strncmp(de->d_name, "thermal_zone", 12) != 0) continue;
        char tpath[256], vpath[256], ztype[64];
        snprintf(tpath, sizeof(tpath), "/sys/class/thermal/%s/type", de->d_name);
        snprintf(vpath, sizeof(vpath), "/sys/class/thermal/%s/temp", de->d_name);
        if (read_small_str(tpath, ztype, sizeof(ztype)) != 0) continue;
        int64_t probe_val = 0;
        if (read_int64_file(vpath, &probe_val) != 0) continue;

        if (strncmp(ztype, "nspss-", 6) == 0 || strncmp(ztype, "nsp-", 4) == 0) {
            if (nsp_count < MAX_NSP_ZONES) {
                snprintf(nsp_zones[nsp_count].type, sizeof(nsp_zones[nsp_count].type), "%s", ztype);
                snprintf(nsp_zones[nsp_count].temp_path, sizeof(nsp_zones[nsp_count].temp_path), "%s", vpath);
                nsp_count++;
            }
        } else if (strcmp(ztype, "ddr") == 0 && !ddr_path[0]) {
            snprintf(ddr_path, sizeof(ddr_path), "%s", vpath);
        } else if (strncmp(ztype, "skin-msm-therm", 14) == 0 && !skin_path[0]) {
            snprintf(skin_path, sizeof(skin_path), "%s", vpath);
        } else if (strcmp(ztype, "socd") == 0 && !socd_path[0]) {
            snprintf(socd_path, sizeof(socd_path), "%s", vpath);
        }
    }
    closedir(dir);

    if (nsp_count == 0) {
        fprintf(stderr, "FATAL: 0 readable nspss-*/nsp-* thermal zones discovered!\n");
        return 3;
    }

    const int has_batt_curr = file_exists("/sys/class/power_supply/battery/current_now");
    const int has_batt_volt = file_exists("/sys/class/power_supply/battery/voltage_now");
    const int has_batt_stat = file_exists("/sys/class/power_supply/battery/status");

    FILE *mf = fopen(meta_json, "w");
    if (!mf) { perror(meta_json); return 4; }
    fprintf(mf, "{\n  \"clock_domain\": \"CLOCK_MONOTONIC\",\n  \"period_ns\": 1000000000,\n  \"nsp_zone_count\": %d,\n  \"nsp_zones\": [", nsp_count);
    for (int i = 0; i < nsp_count; ++i) {
        fprintf(mf, "{\"type\": \"%s\", \"path\": \"%s\"}%s",
                nsp_zones[i].type, nsp_zones[i].temp_path, (i + 1 < nsp_count) ? ", " : "");
    }
    fprintf(mf, "],\n  \"ddr_path\": \"%s\",\n  \"skin_path\": \"%s\",\n  \"socd_path\": \"%s\",\n  \"has_batt_curr\": %d,\n  \"has_batt_volt\": %d\n}\n",
            ddr_path, skin_path, socd_path, has_batt_curr, has_batt_volt);
    fclose(mf);

    FILE *tf = fopen(out_tsv, "w");
    if (!tf) { perror(out_tsv); return 5; }
    fprintf(tf, "sample_seq\tmono_ns\tmono_s\tnsp_max_mc\tnsp_mean_mc\tddr_mc\tskin_mc\tsocd_raw\tbatt_ua\tbatt_uv\tbatt_st\tbatt_valid\tbatt_read_errors\tread_errors\tmissed_deadlines\n");
    fflush(tf);

    struct timespec now_ts;
    clock_gettime(CLOCK_MONOTONIC, &now_ts);
    int64_t next_deadline_ns = ts_to_ns(&now_ts);
    uint64_t seq = 0;
    uint64_t total_missed = 0;

    while (!file_exists(stop_file)) {
        clock_gettime(CLOCK_MONOTONIC, &now_ts);
        int64_t sample_ns = ts_to_ns(&now_ts);
        int errs = 0;
        int batt_errs = 0;
        int batt_valid = 0;
        int64_t nsp_max = -1;
        int64_t nsp_sum = 0;
        int nsp_ok = 0;
        for (int i = 0; i < nsp_count; ++i) {
            int64_t v = 0;
            if (read_int64_file(nsp_zones[i].temp_path, &v) == 0) {
                if (v > nsp_max) nsp_max = v;
                nsp_sum += v;
                nsp_ok++;
            } else {
                errs++;
            }
        }
        int64_t nsp_mean = (nsp_ok > 0) ? (nsp_sum / nsp_ok) : -1;
        int64_t ddr_mc = -1, skin_mc = -1, socd_raw = -1, batt_ua = 0, batt_uv = 0;
        if (ddr_path[0] && read_int64_file(ddr_path, &ddr_mc) != 0) errs++;
        if (skin_path[0] && read_int64_file(skin_path, &skin_mc) != 0) errs++;
        if (socd_path[0] && read_int64_file(socd_path, &socd_raw) != 0) errs++;
        int curr_ok = 0, volt_ok = 0;
        if (has_batt_curr) {
            if (read_int64_file("/sys/class/power_supply/battery/current_now", &batt_ua) == 0) curr_ok = 1;
            else batt_errs++;
        }
        if (has_batt_volt) {
            if (read_int64_file("/sys/class/power_supply/battery/voltage_now", &batt_uv) == 0) volt_ok = 1;
            else batt_errs++;
        }
        batt_valid = (curr_ok && volt_ok) ? 1 : 0;
        char bst[32] = "NA";
        if (has_batt_stat && read_small_str("/sys/class/power_supply/battery/status", bst, sizeof(bst)) != 0) {
            snprintf(bst, sizeof(bst), "NA");
            batt_errs++;
        }

        fprintf(tf, "%" PRIu64 "\t%" PRId64 "\t%.6f\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%s\t%d\t%d\t%d\t%" PRIu64 "\n",
                seq, sample_ns, (double)sample_ns / 1e9, nsp_max, nsp_mean, ddr_mc, skin_mc, socd_raw,
                batt_ua, batt_uv, bst, batt_valid, batt_errs, errs, total_missed);
        fflush(tf);
        seq++;

        next_deadline_ns += 1000000000LL;
        clock_gettime(CLOCK_MONOTONIC, &now_ts);
        int64_t after_ns = ts_to_ns(&now_ts);
        while (next_deadline_ns <= after_ns) {
            total_missed++;
            next_deadline_ns += 1000000000LL;
        }
        if (file_exists(stop_file)) break;
        struct timespec dl_ts;
        ns_to_ts(next_deadline_ns, &dl_ts);
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &dl_ts, NULL) == EINTR) {
            if (file_exists(stop_file)) break;
        }
    }

    fclose(tf);
    fprintf(stderr, "thermal_sampler_done samples=%" PRIu64 " terminal_missed_deadlines=%" PRIu64 "\n",
            seq, total_missed);
    return 0;
}
