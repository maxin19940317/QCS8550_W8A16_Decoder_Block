// Segment wall ticks and summed attention worker ticks, for attribution builds only.
// Without DECODER_BLOCK_PROFILE every hook compiles to nothing. The globals serve one session at a time.
#ifndef DECODER_BLOCK_FIXED_PROFILE_H
#define DECODER_BLOCK_FIXED_PROFILE_H

// Order of the ticks; they fill the DECODER_BLOCK_SEGMENTS slots of the response from the front.
#define FIXED_SEGMENTS(X) \
    X(PREP) X(PROJECT) X(BIAS_ROPE) X(ATTENTION) X(MIDDLE) X(SWIGLU) X(COMMIT) \
    X(QK_WORK) X(SCALE_MASK_WORK) X(SOFTMAX_WORK) X(AV_WORK)
#define FIXED_ID(name) FIXED_SEG_##name,
enum { FIXED_SEGMENTS(FIXED_ID) FIXED_SEGMENT_COUNT };
#undef FIXED_ID

#ifdef DECODER_BLOCK_PROFILE
#include <stdint.h>
enum { FIXED_ATTENTION_TICKS = FIXED_SEGMENT_COUNT - FIXED_SEG_QK_WORK };
uint64_t fixed_ticks_now(void);  // Provided by whoever links the profile build.
extern uint64_t fixed_ticks[FIXED_SEGMENT_COUNT], fixed_mark;
#define FIXED_START() \
    do { \
        for (int i_ = 0; i_ < FIXED_SEGMENT_COUNT; ++i_) fixed_ticks[i_] = 0; \
        fixed_mark = fixed_ticks_now(); \
    } while (0)
#define FIXED_LAP(segment) \
    do { \
        const uint64_t now_ = fixed_ticks_now(); \
        fixed_ticks[FIXED_SEG_##segment] += now_ - fixed_mark; \
        fixed_mark = now_; \
    } while (0)
#else
#define FIXED_START() do { } while (0)
#define FIXED_LAP(segment) do { } while (0)
#endif
#endif
