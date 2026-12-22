# Session, publish and transaction ownership (R10–R14 hardened)

1. **Host recoverable state machine (`fixed_call.h`)**: Six explicit states `CLOSED / OPEN / READY / POISONED / RELEASE_PENDING / CLOSE_UNKNOWN`. Separate commit certainty from engine health:
   - `OK`: committed, output copied, length advanced, engine healthy.
   - `REJECTED`: allowlisted fixed-route business rejection (`ARGUMENT`, `NONFINITE`, `RESOURCE`, `FORMAT`) with exact non-OK envelope (`backend == 0`, `workers == 0`, `length == expected`); engine remains healthy.
   - `ENGINE_FAULT`: proven non-committing (`length == expected`) terminal accelerator/DMA/lifecycle fault -> poison client and tear down via `release()` retry (never retry compute!).
   - `UNKNOWN`: transport error, unrecognized status (not in allowlist!), or malformed envelope -> commit state unknown -> poison client; never blindly retry old `expected`.
2. **DSP 4-layer ownership & non-redundant rollback (`R13-P1-01` closed in R14)**:
   - Explicit `BUILDING / READY / CLEANUP_PENDING` lifecycle across `HMX -> Prefill -> Projector -> Block -> Session`.
   - Record acquired hardware state immediately (`h->locked = 1` right after `HAP_compute_res_hmx_lock`), clear ONLY on confirmed `HAP_compute_res_hmx_unlock == 0`; on rollback failure transition to `CLEANUP_PENDING`.
   - If any `create()` fails and its cleanup fails, retain `*out` in `CLEANUP_PENDING` and propagate upward non-redundantly (parent checks `child_cleanup_pending()` rather than hammering `child_destroy()` repeatedly in one `load()`) so `service_fixed.c` preserves the handle for retryable `release()`.
   - Never destroy an owner with unfinished cleanup (`FAILED_UNDRAINED`, power-off failure, or unlock failure).
3. **Real QCS8550 concurrency & admission (`R14` `RAW` observed)**:
   - `service_fixed.c` binds `owner_thread` at `load()`; non-owning host threads are rejected (`rpc_rc=-2147482611`) without corrupting the owning session.
   - Because `fixed_prefill_hmx_create` holds QCS8550's single HMX context (`hmx_param=1`) during `load()`, both intra-PD multi-session and two-process multi-PD admission limit is `1` loaded session; the 2nd session cleanly returns `DECODER_BLOCK_RESOURCE (3)` and closes with zero leak.
   - Verified via ASan+LSan 4-layer matrix + 6 mutations (`R14`), TSan (`199/199` frozen snapshot), and QCS8550 `target_concurrency_vtcm_probe`.
