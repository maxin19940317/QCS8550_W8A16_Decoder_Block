# Evidence index — R2–R9 review snapshots

The eight Review files are copied byte-for-byte from the conversation artifacts. Their test results and source line numbers refer to historical builds. This release reuses their documented findings, not a fresh device rerun. Original tarballs, model/weights, SDK, production sources, raw outputs and trace logs are not included. Some historical references therefore require the owner's separate archives. `experiment-ledger.jsonl` indexes selected reported or previously replayed experiments; not every trial is recorded and rounded values may be used where only summary exists. Do not combine independent medians or promote evidence levels. Historical probes/recompute scripts in `reproduction/` are not general CLIs.

| Review | Key patterns and defects |
|---|---|
| [R2](reviews/R2.md) | Blocks32/Q40, fake/real mismatch, legacy API, fallback stats |
| [R3](reviews/R3.md) | guard proof gap, ADD_HVX, QK/AV opportunities, build identity |
| [R4](reviews/R4.md) | RoPE sign mismatch, QK/score, AV epilogue, scalar software FP |
| [R5](reviews/R5.md) | NO_STAGE, spill/blocked SoA, failure atomicity |
| [R6](reviews/R6.md) | publish race, exact root, softmax saturation, pipelines |
| [R7](reviews/R7.md) | COPY4, RMS domain, Busy/Power Vote, static vs actual stack |
| [R8](reviews/R8.md) | pre-op domain, session lifecycle, sparse mask, power vs kernel |
| [R9](reviews/R9.md) | workload tradeoff, root-once reject, short burst, DMA feasibility |

Ledger schema: stable `id`, `review`, `name`, `decision`, `metric`, `control_ms`, `candidate_ms`, `scope`, `historical_evidence`, `source`, `notes`, optional paired/T1 metrics. Null = no usable number, never zero. Do not edit prior record when superseded; append a new record referencing old ID. Scope is mandatory. For future experiments add full per-arm identity and raw evidence paths/hashes via template. Current project state separate.
