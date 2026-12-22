# Release gates (do not alter existing project policy)

This is a checklist extension, not a replacement for approved repo acceptance thresholds. For each row provide applicability, state, exact evidence, owner, next action. Missing required evidence blocks promotion. Never authorize release on behalf of owner.

| Gate | Required evidence |
|---|---|
| identity | Approved route and flags, clean/reviewed source identity, exact ELF and dependencies, per-arm run binding, inputs/weights/constants |
| numerical | Independent Oracle unchanged, edge/mutation tests and complete graph; actual target vector/packing; raw candidate/reference bytes with layout/dtype |
| QNN | Real HTP node mapping and dump, matching encodings and inputs (project currently requires 17 nodes); CPU parity not QNN parity; approved thresholds unchanged |
| concurrency | Host race mutation catches, fixture coverage, target QK/HMX/DMA visibility, owner/parallel lifetime, failure injection & drain/join |
| lifecycle | Host alias/commit, unknown transport or malformed envelope completion, release retry, vote cleanup, multi-session arbitration |
| stack | Main + all worker paths incl external/indirect/dynamic, target high-water or accepted complete bound; no budget inflation |
| build isolation | Actual macro matrix, negative builds, fake/real contract, dynamic route unaffected |
| performance | Correct same-policy ABBA, raw sample metrics, T512/T1/continuous decode, no unauthorized regressions |
| sustained | Product latency/power/thermal envelope; actual clock/thermal time series; tail coverage and long load |

Release status distinct from candidate RETAIN. If strict audit exit 2 due missing external budgets, static subtotal can PASS but full stack remains UNVERIFIED/BLOCKED. Project's 8192/4096 B budgets are historical settings, not universal hardware limits. TSan archive PASS does not imply target concurrency verified. Use original repository tools and approved procedures; the library provides only portable analysis aids, not a hardware acceptance harness.
