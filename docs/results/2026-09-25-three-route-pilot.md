# Three-route autonomous-speed pilot — completed analysis

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-09-25
- Analysis Date: 2026-09-26
- Verification Status: VERIFIED (all six jobs and collected evaluation artifacts validated; descriptive interpretation only)
- Version Label: three_route_pilot_v1

## Scope

Fresh learned-impedance policies on `Unitree-Z1-Hammer-Quintic-ThreeStarts-ImpactSpeed`: external-speed versus policy-selected-speed modes, paired training seed labels 10/11/12. Six total runs, 50 iterations and 1,024 worlds each, at most three concurrent GPUs, two-hour job caps. No changes to safety limits, reward settings or speed bounds [1.5, 2.2] m/s. No checkpoint transfer.

Evaluation: 384 initial worlds per condition, held-out seed 20260925, native and common-window protocols. External goals 1.5/1.85/2.2 m/s; autonomous mode uses its own selected target without an override. Per-route counts and outcomes, exactly-once selection evidence, and actual versus requested speed are required. Reset hashes and route signs determine whether initial-state pairing is justified; seed labels alone do not.

## Local software evidence

- Task2 implementation: `8c10247041c016c110a113011acb8c1308533633`.
- Implementer focused suite: 58 passed, 49 known deprecation warnings, 44.52 s.
- Root contact-recorder/strike-evaluation/qualification/train-routing integration: 31 passed, 42 warnings, 56.35 s.
- Task2 independent spec/quality review approved. Full continuation review found one P2: last-rollout-only telemetry could falsely reject valid earlier one-shot speed selections. Fixed in `4b1bf7e`; final focused verification: 78 passed, 53 suppressed warnings in 74.78 s. Scoped independent re-review is pending.
- An additional full-repository test run was interrupted, not passed: 824 passed and one pre-existing documentation-date assertion failed. The affected focused suite above is the verification scope for this change.
- Local test imports required a command-local PATH excluding the MiKTeX `fc-list` shim; a sampled stack verified that font helper was waiting in its filesystem watcher. No global environment or simulator settings were changed.

## Isolated staging provenance

Remote directory: `/cephhome/eunikhilr/campaigns/z1-three-route-speed-20260925.yctE0R`.

Reconstructed from verified original `source-e3fda7e.tar.gz` SHA256 `03f8fddd6affbf52f7345673fab8c0ebe301e85156eacc87a4ef8d7e79d86e5b`, existing retry patch SHA256 `9883d3f956f7102c9f5160d8cc95607ae4e5095dd1a670caf8c47c2f0cf242ab`, then committed `eafb795..8c10247` patch SHA256 `bc47db7595302dd9af6d15702098140d524623fc0d0e1c0e67607f9ef5ac4905`. The staged hash inventory contains 1,774 files. Existing campaigns are untouched.

Updated with committed `8c10247..4b1bf7e` patch SHA256 `2c1e3eb02bee0db973afc2e5bbfa030eddf2461ce342fd812d46d5957021a722`, after validating the preceding inventory. The refreshed 1,775-file inventory SHA256 is `e91ff9f60c69bc0127e3f101eddec796022f7050be6e97d1bccee1ceb46dbc36`. Remote launcher syntax check passed.

Scoped independent re-review approved `4b1bf7e`, with all findings addressed and no new important breakage. Authorized one-GPU preflight submitted as **45953544**, with an explicit 30-minute cap; its verified pass released the array below.

### Preflight passed and training released

Preflight **45953544 COMPLETED 0:0 in 5m14s**. Remote test gate: 50 passed, one deselected, 48 dependency warnings. Both fresh two-iteration modes completed strict reload and both short evaluation protocols; checkpoint hashes were independently recomputed and agreed with completion/evaluation records. These short evaluations observe initial episodes, not completed impact performance.

External mode: zero selections in both inspected saved windows, zero active selector masks, zero speed-row weight change. Policy mode: 36 and 7 selections in model_0/model_1 saved rollout windows, eight active masks at reset, stable post-selection latch, row-12 weight L2 change 0.00887784548 between those checkpoints. Every one of eight initial evaluation episodes selected exactly once in policy mode and zero times in external mode. All three route signs appeared. This proves active plumbing, not effective speed optimization or safety.

Released array **45953917**, indices **0–5**, concurrency **3**, explicit **2-hour** caps, dependency `afterok:45953544`, no requeue. Runs 0/2/4 are external-speed and 1/3/5 policy-selected speed, paired seed labels 10/11/12; all use learned impedance, 50 iterations and 1,024 worlds. Training/evaluation completion remains pending; no extra runs or retries submitted.

## Operational gates still required

1. DONE: independently verified separately owned diagnostic replay `45947897`, completed 0:0 in 8m50s; all 576 first episodes passed artifact-integrity checks. The old policies are not load-compliant; the pilot tests autonomy and route coverage, not an established safety remedy.
2. DONE: final software review resolved and exact approved revision staged/hashed.
3. DONE: bounded GPU preflight passed; both fresh speed modes, strict reload, live mask/latch, and short evaluation verified.
4. DONE: released only six authorized training slots using `0-5%3`, after successful preflight, with two-hour caps and no requeue.
5. DONE: all six run completion records, saved checkpoints, evaluation records, selector use, and raw-row/summary consistency were verified before analysis. The pairing audit found that physical initial states are not paired between modes.

These are simulation experiments, not hard-constraint or hardware-safety qualification. Three training seeds are exploratory; report misses, incomplete windows, and safety exceedances rather than filtering them out.

## Analysis contract

Use first episodes only (`episode == 0`), keyed by run/protocol/condition/world, with 384 unique worlds per condition. Keep seed and external-goal strata visible; do not pool the three external goals against a single policy-selected condition as if counts were matched. Separate native and common-window outcomes, which need not be identical trajectory prefixes after asynchronous resets.

Report selected/requested speed distribution, achieved contact speed and absolute error with valid counts; route counts and misses; precontact observed-bin RMS/max and height-bin coverage; full-window positive axial impulse with complete/censored counts; and J1–J6 load peak, peak/cap ratio, exceedance counts and durations for both observed episode and onset window. Preserve all attempts in safety denominators, and label censored observations as partial rather than successful compliance. Validate raw rows against summaries and checkpoint identities before interpreting results. Physics-sampled load fields are authoritative, not policy-cadence convenience counters.

All three routes must appear per full evaluation condition. Speed selection counts must be exactly zero for external first episodes and one for policy first episodes. Check safety/controller metadata against the frozen contract and speed bounds; compare physical reset hashes and route signs before any paired-state claim. A nonzero speed-head update establishes learning activity, not optimal terminal speed. Use seed-level comparisons and descriptive tails; three seeds cannot establish robust population superiority.

Independent read-only analysis-contract audit confirmed that top-level completion counts and `all_observed_attempts` can include later episodes and must not set denominators. Expected first-attempt total is 4,608 per protocol (three external runs × three goals × 384 plus three policy runs × 384). JSON outputs do not contain per-joint velocity peaks/velocity-cap classifications; this pilot cannot establish those from load outcomes or mean gains. Report that limitation, without claiming overall joint safety. Initial-state pairing, if verified, is not trajectory pairing. Distinguish row completion, speed-event incompleteness and onset-window censoring.

## Completed six-run pilot — 2026-09-26

All six array tasks (45953917_[0–5]) completed with exit 0 under their 2-hour caps; the saved Slurm accounting showed a maximum concurrency of three. Their observed runtimes were 12m47s–16m55s. No extra training runs or retries were submitted. The 36 run/evaluation artifacts, all six model_49 checkpoint SHA-256 declarations, and the approved 1,775-file source-inventory digest were collected under [`assets/2026-09-25_three_route_pilot/`](assets/2026-09-25_three_route_pilot/). The local analyzer JSON is [`analysis.json`](assets/2026-09-25_three_route_pilot/analysis.json). Its checkpoint digests match independently recomputed hashes from Vega recorded in [`model_49_remote.sha256`](assets/2026-09-25_three_route_pilot/model_49_remote.sha256); the model files themselves were not copied locally.

The focused analyzer suite passed **25/25**. It validated 4,608 first attempts per protocol, exactly-once speed selection for all 1,152 policy-mode first attempts, and zero selections among the 3,456 external-speed first attempts. All conditions had all three routes and 100% hit outcomes. For the policy condition, each route had complete common-window 50 ms impact measurements for every first attempt. The native protocol is censored after early success and is not used for the primary impulse comparison.

### Policy-selected speed, per route

Values pool the three policy-training seeds descriptively (144/110/130 attempts per route per seed). “Observed-bin RMS” is the pre-contact trajectory deviation summarized over height bins. Joint counts may overlap within an attempt.

| Route | Attempts / hits | Selected speed (m/s) | Achieved contact speed (m/s) | Speed MAE (m/s) | Observed-bin RMS (mm) | Positive axial impulse, 50 ms (N·s) | Any-joint cap exceedance | J1–J6 exceedance attempts |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Left (-1) | 432 / 432 | 1.806 | 1.737 | 0.365 | 8.61 | 0.388 | 196/432 | 0, 92, 1, 11, 0, 158 |
| Centre (0) | 330 / 330 | 1.722 | 1.488 | 0.380 | 4.95 | 0.453 | 155/330 | 1, 114, 2, 18, 0, 66 |
| Right (+1) | 390 / 390 | 1.599 | 1.577 | 0.218 | 7.90 | 0.577 | 239/390 | 0, 223, 25, 64, 0, 44 |

Across all routes, policy-mode cap exceedances occurred in **590/1,152 (51.2%)** attempts. Joint counts were J1=1, J2=429, J3=28, J4=93, J5=0, J6=268; per-joint counts overlap and are not additive unique attempts. Impact and speed vary by route and seed. The pooled policy's highest impulse is on the right route, but this does not establish it as better because the comparison states are not physically paired.

### External-speed reference by route and goal

Each cell aggregates three external-mode seeds (432 left, 330 centre, or 390 right attempts per goal). These are descriptive references, not paired counterfactuals.

| Route | External target (m/s) | Achieved speed (m/s) | Speed MAE (m/s) | Observed-bin RMS (mm) | Positive axial impulse, 50 ms (N·s) | Any-joint cap exceedance |
|---|---:|---:|---:|---:|---:|---:|
| Left (-1) | 1.50 | 1.686 | 0.336 | 8.38 | 0.425 | 202/432 |
| Left (-1) | 1.85 | 1.885 | 0.344 | 8.82 | 0.385 | 112/432 |
| Left (-1) | 2.20 | 1.920 | 0.351 | 9.88 | 0.374 | 76/432 |
| Centre (0) | 1.50 | 1.509 | 0.184 | 8.00 | 0.364 | 66/330 |
| Centre (0) | 1.85 | 1.615 | 0.260 | 5.94 | 0.442 | 94/330 |
| Centre (0) | 2.20 | 1.803 | 0.421 | 4.18 | 0.448 | 75/330 |
| Right (+1) | 1.50 | 1.937 | 0.441 | 6.01 | 0.536 | 210/390 |
| Right (+1) | 1.85 | 1.688 | 0.229 | 7.04 | 0.537 | 266/390 |
| Right (+1) | 2.20 | 1.638 | 0.562 | 8.79 | 0.525 | 233/390 |

### What 50 iterations do and do not tell us

In all six runs, the first-five versus last-five iteration mean reward increased: external runs 0/2/4 went 1.61/1.65/1.66 to 2.40/2.36/2.39; policy runs 1/3/5 went 1.71/1.64/1.73 to 2.34/2.42/2.39. The final-window trend does not show a plateau, but reward is not a convergence or safety metric. Policy evaluation speed means varied substantially by training seed: 1.500, 1.633, and 2.002 m/s; corresponding achieved means were 1.632, 1.521, and 1.681 m/s, with any-joint exceedances 264/384, 179/384, and 147/384. These three seeds show selector activity and seed sensitivity, not a learned optimum.

**Updated recommendation after the paired follow-up:** the six-run training pilot remains too short to establish convergence, and the earlier standalone external/policy evaluation was not physically paired. A separate, bounded matched-reset speed intervention is now complete; its results are documented in the [paired impact-speed evaluation](2026-09-27-paired-impact-speed-evaluation.md). That experiment addresses the comparison-design gap, but does not establish a matched-state global impact advantage or resolve the frequent J2/J6 and other impulse-cap crossings. Do not spend more training iterations immediately: first inspect the completed gain/torque/velocity/load traces and define a reviewed follow-up that preserves prescribed limits. If a longer multi-seed training comparison is later authorized, predeclare stopping criteria and use the paired evaluation set. The pilot JSON lacks per-joint velocity peaks/cap classification, and none of these simulations establish hardware safety.
