# Cleanup & rollback owner loss (`FAILED_UNDRAINED`, power-off, lock rollback, nested create) — LIFECYCLE / CORRECTNESS

- **Category**: `CORRECTNESS / LIFECYCLE` (R11, R12, R13 — closed in R14)
- **Historical failure chain**:
  1. **R11**: Destructor freed owner while DMA was in `FAILED_UNDRAINED` state -> lost resource owner while hardware quiescence was unproven.
  2. **R12**: HMX power-off failure during `destroy()` still cleared state and freed owner (`DMA IDLE != all resources cleaned`).
  3. **R13 (`R13-P1-01`)**: `fixed_prefill_hmx_lock` set `h->locked = 1` only after `hexkl_micro_hmx_setup_acc_read_int32` succeeded; if setup failed AND rollback `HAP_compute_res_hmx_unlock` also failed, `h->locked` stayed `0`. Simultaneously, `HMX / Prefill / Projector / Block` `create()` failure paths ignored non-zero `destroy()` return values and discarded the only pointer.
- **R14 Fix & Invariant**:
  - Establish explicit 4-layer `BUILDING / READY / CLEANUP_PENDING` lifecycle (`HMX -> Prefill -> Projector -> Block -> Session`).
  - Record `h->locked = 1` immediately after `HAP_compute_res_hmx_lock`; clear ONLY when `HAP_compute_res_hmx_unlock == 0`, else transition to `CLEANUP_PENDING`.
  - If any `create()` fails and cleanup fails, retain `*out` in `CLEANUP_PENDING` and propagate non-redundantly to `service_fixed.c` for retryable `release()`.
  - Reject compute on `CLEANUP_PENDING` (`DECODER_BLOCK_ENGINE_FAULT`, non-committing KV).
- **Regression gate**: 4-layer constructor-fail × cleanup-fail matrix under ASan+LSan + 6 mutations (`FREE_UNDRAINED_OWNER`, `IGNORE_POWER_OFF`, `IGNORE_ROLLBACK_UNLOCK`, `DROP_HMX/PREFILL/BLOCK_FAILED_CREATE_OWNER`).
- **Evidence**: `evidence/reviews/R11.md`, `evidence/reviews/R12.md`, `evidence/reviews/R13.md`, `evidence/reviews/R14.md`.
