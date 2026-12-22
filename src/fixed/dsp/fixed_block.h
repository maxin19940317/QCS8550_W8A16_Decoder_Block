// One decode step of the fixed-encoding route with encoded U16 KV. Statuses are those of decoder_block.h.
#ifndef DECODER_BLOCK_FIXED_BLOCK_H
#define DECODER_BLOCK_FIXED_BLOCK_H
#include <stddef.h>
#include <stdint.h>

struct fixed_block;

// `weights` is fixed_weights.bin and `profile` one fixed_c*.bin; both are copied.
int fixed_block_create(const void *weights, size_t weight_bytes, const void *profile, size_t profile_bytes,
                       struct fixed_block **block);
// Direct callers must serialize access; a busy destroy retains all resources for retry.
int fixed_block_destroy(struct fixed_block *block);
int fixed_block_busy(const struct fixed_block *block);
int fixed_block_cleanup_pending(const struct fixed_block *block);
size_t fixed_block_vtcm_bytes(const struct fixed_block *block);
// Replaces the history with `rows` encoded KV rows of 128 codes each.
int fixed_block_write_kv(struct fixed_block *block, unsigned rows, const uint16_t *k, const uint16_t *v);
// `expected` must be the current length and lie inside the RoPE range of the profile. Ordinary fixed
// builds accept one row per call. A failed call changes neither the output, the KV nor the length.
int fixed_block_run(struct fixed_block *block, unsigned expected, unsigned rows,
                    const float *hidden, uint16_t *output);
// Only an already committed prefix can be retained.
int fixed_block_truncate(struct fixed_block *block, unsigned length);
unsigned fixed_block_length(const struct fixed_block *block);
// Copies the first fixed_block_length() rows.
void fixed_block_read_kv(const struct fixed_block *block, uint16_t *k, uint16_t *v);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) || defined(DECODER_BLOCK_FIXED_NEXT_DUMP)
int fixed_block_read_dump(const struct fixed_block *block, uint16_t *output, size_t count);
#endif
#if defined(DECODER_BLOCK_FIXED_T512) && defined(FIXED_PREFILL_TEST_HOOKS)
uint64_t fixed_block_test_state_digest(const struct fixed_block *block);
#endif
#endif
