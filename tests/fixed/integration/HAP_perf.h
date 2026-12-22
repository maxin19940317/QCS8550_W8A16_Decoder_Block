#ifndef TEST_HAP_PERF_H
#define TEST_HAP_PERF_H
#include <stdint.h>
static inline uint64_t HAP_perf_get_qtimer_count(void) {
    static uint64_t tick;
    return ++tick;
}
#endif
