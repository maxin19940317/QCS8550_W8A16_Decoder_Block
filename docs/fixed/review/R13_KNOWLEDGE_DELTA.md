# R13 Knowledge Delta — proposed, not merged

Target: NPU Skill Library V0.2.0, review maintainer approval required. Sources: R13 independent review, R13 handoff, phase1/phase2 raw data, independent recompute and cleanup probe. Do not generalize model-specific results to all hardware.

## New knowledge / recipe updates

1. **Runtime / HMX / Verification: acquisition and rollback are transactions too.** Record acquired resources immediately, not only after configuration succeeds. Every fallible destructor invoked by failed constructors must preserve an owner or explicitly transfer cleanup responsibility. A returning error from destroy is meaningless if callers discard the only pointer. Layered tests include constructor fail + cleanup fail, setup failure + rollback failure, session retry and exactly-once release. R13 real lock rollback extracted Host mock reproduced software flag loss (hardware lock remaining is modeled). Existing normal destructor replay passes, so retain the fix; extend it to acquisition.
2. **Reviewer: immutable per-build snapshots.** Archive manifest 541/541 and TSan source 199/199 do not prove binary matches current source. Five primary R13 builds have two mismatched source files each; AV matches current snapshot but not its control. Compare hashes AND macros, bind run to binary and inputs; preserve differing source snapshots. No source-only causality from flags alone.
3. **HVX / Verification: exhaustive index coverage must be measured.** Affine odd permutation covers all U16 until boundary overrides remove entries. R13 Gather Case 1 loses 6 indices, Cases 1–3 leave four missing (13,527,784,1041). Test direct gathered table values before output saturation; retain separate boundary set, hit bitmap and lane mutants. Sequential explicit slot tests are not concurrency tests. Preserve explicit worker_idx (fixes uneven row partition collision).
4. **Performance / HVX / VTCM: small exact LUT Gather negative case.** 4492 entries (8984 B, 8.7734 KiB) derived from supplied scale; true reserved capacity 32768+512 B. MAX 62.299401->62.751041, TURBO 70.473906->70.352214. REJECT current variant; L1D residency and bank conflict are hypotheses, not universal rule. Compare locality/index distribution, actual counters, workload. Maintain variable-length first zero, causal mask and saturated panel sum. Do not blindly move every small table into VTCM.
5. **Performance: manual hoisting negative case.** AV 62.295781->62.612708, REJECT promotion. Source hashes differ, cannot isolate macro; compiler hoisting and spill explanation not proven. In current source hoisted multiplier computed per tile; verify actual loop disassembly and same source, not mere source-level impression.
6. **Power: measured telemetry cadence and clock domain.** R13 max gap <=1.25 s, median 1.21–1.22 s, not exact 1 Hz. Current gate >=45 and max<=2.5 s passes. `/proc/uptime` and `CLOCK_MONOTONIC` differ by ~100 s in raw logs; calibrate or same clock before alignment. Validate required sensors discovered/numeric, record parse/read failures and missed deadlines. 90/60s charging test is useful short sustained load, not thermal equilibrium or energy proof.
7. **Verification: actual formal verdict can fail multiple independent gates.** R13 exit=1 (not CLI error); 6 numeric +2 repeat PASS, build/bundle/acceptance FAIL. Exact route scene list, separate experimental runs, do not edit metadata to make failure pass. No production promotion without approved build, full scope and stack budgets.

## Ledger proposals

| Experiment | Decision | Evidence |
|---|---|---|
| MAX/Base vs Gather 62.299401/62.751041 ms | REJECT | RAW ABBA, both old snapshot hashes recorded |
| TURBO/Base vs Gather 70.473906/70.352214 ms | REJECT | RAW ABBA |
| TURBO/Gather vs MAX/Gather 69.645468/62.526432 ms | observed | RAW ABBA, not Base corner test |
| MAX/Base vs AV_OPT 62.295781/62.612708 ms | REJECT promotion | RAW ABBA, different source snapshot; confounded |
| Normal teardown replay + dual mutations | RETAIN | REPLAY PASS |
| Lock setup + rollback unlock fault | new P1 | REPLAY model + STATIC |

Project snapshot proposal: R12 MAX 62.107474/TURBO 69.775677 immutable; R13 hardened MAX 62.299401/TURBO 70.473906 observations; P1-01 acquisition rollback, P1-02 identity, P1-03 Gather coverage/target, P1-04 release BLOCKED. No auto update to formal skills.

## Behavior eval suggestions

- Destructor passes but constructor calls it and drops error → inspect full rollback chain, retain owner on partial failure.
- Hardware lock succeeds, setup fails, unlock fails → acquired bit recorded immediately and only cleared on confirmed success.
- Bundle digest and current TSan match but historical build SHA differs → separate integrity vs provenance, block promotion.
- All-index permutation overwritten with extremes → compute hit set; do not trust label.
- Small LUT Gather slower → reject scoped candidate, avoid unsupported cache miss attribution.
- Two ABBA arms have one macro diff but different sources → confounded, not single-factor.
- Corner ABBA includes rejected feature → avoid using as retained config evidence.
- Sampling interval 1.21s / 0 errors but wrong clock domain → audit cadence separately from temporal alignment.
- Numeric PASS and bundle/build FAIL → acceptance remains FAIL; do not relax gate.
- DMA/stack target absent → distinguish Host replay and linked subtotals from true hardware proof.

## Admission criteria

Review maintainer approves proposal after evidence audit; add new failure cases and recipe limits rather than rewrite constitution. Keep original negative experiment scopes, preserve historic ledger entries. Reopen REJECT only with new testable hypothesis. Run tool tests and actual Agent evals before releasing updated skills. Target-specific new recipes remain conditional until target validation. No automated modification to .agents or production defaults.
