# U22 tracking + one measured impulse payment — 2026-11-21

Implemented in scripts/z1_u22_timed_pair.py. No twelve-run campaign launch or GPU training. Four-world one-update CPU smoke optimizations are verification only.

## Optimized reward

tracking =0.5*control_dt*exp(-100*sum(position_error_m**2)) if step<=ceil(recorded_duration/control_dt), else0. Tracking remains eligible after contact until the inclusive reference endpoint(step21 forU22). No continuation tracking payments.

impulse =0.5*f(k*J50/Js), exactly once at first control boundary at/after first-contact+delay. f(x)=1-exp(-x) or tanh(x); k1; Js0.1370849907398224Ns, explicitly labelled localCPU2ms provisional calibration. No extra dt factor on impulse. Full first50ms onset-inclusive physics measurement; no early depth finalization, productivity/contact-quality gate, completion bonus, offsets or fallback early payout. A timeout before deadline censors the payment. Native first-contact+200ms true termination and5s fallback unchanged. Total is the sum of the two named components.

New training defaults exponential/50ms; CLI exposes all four variants and positive finite k/weight/reference. Tracking coefficient defaults100. Metadata records shape, scaling, measurement, payment and cutoff. Historical checkpoints infer their original tracking-only objective and full original critic layout unless their metadata specifies otherwise. Explicit shape changes/removal during checkpoint evaluation are rejected. The independent working-copy2ms setting is preserved, not introduced by this reward change.

Actor/critic observation normalization and recorded phase remain. Four privileged payment-context features are removed at the critic network-input boundary, not replaced with zeros. Native recipe retains its47-column internal observations for existing contract validation; new critic takes43native columns+12preview+1phase=56. Actor also56. No action-space or model/asset/physics changes. Current timed runner still forcesCaTdelta0: joint constraints are measured, not enforced by this implementation.

## Reset and PPO correctness

Reward computed in full-step metric capture after physics and before automatic reset. Payment latch updated once, terminal component captured independently, latch cleared only for reset worlds. Repeated resets of already-reset worlds do not compare stale pre-reset data. PPO storage assertions verify exact total reward and dones, zero soft-dones, no finite-horizon timeout bootstrap, and normalization updates. Reward logs expose tracking, impulse and total separately; legacy native raw reward remains discarded by the established timed wrapper.

All four variants passed live4-world/1-update CPU verification. Each recorded1contact/payout;50ms variants paid mid-episode,200ms variants paid on terminal transition and survived reset intoPPO storage. Final200ms tanh smoke rerun after reset-guard edit passed. Four variants had identical initial actor/critic hashes. These CPU receipts do not qualify GPU,1024world or all3seed campaign execution. Planned12settings are in planned-12-runs.json; statuses explicitly not launched/GPU gates outstanding.

## Test repairs and results

- Recovery optional imports now happen only after identifying an active recovery profile. This fixes unrelated controller metadata checks importing absent recovery_budget MDP code. All22 previously failing sampled-controller tests passed.
- Unit producer fixture recovered read-only from the actual Vega frozen manifest. Production validate_producer verified its pinned canonical SHA77a3e31704964e681c775d2e5c37c9ea4c15ca8d3291f639ce8cf56a478be9b1. Embedded base metadata likewise banked in tests/fixtures. Tests no longer depend on an unmounted /Volumes/Z1OldExperiments symlink. No evidence fabricated or validation bypassed.
- Read-only import-graph test now checks a clean isolated stdlib interpreter instead of pytest's already populated scientific sys.modules.
- Old guideline registration assertion now checks all original IDs remain available; later legitimate study registrations no longer violate its obsolete global whitelist. Per-task physics/config assertions unchanged.

Relevant regression:137passed,37warnings. Includes17reward tests, exhaustive all contact-onset ticks at0.25ms and2ms for both delays, two real IK tests, controller/reset/phase and repaired artifact tests. Exhaustive payment checks cover45,000 onset cases across4timing combinations, cap censorship, no early/duplicate payment. Fourteen previously reported IK-related tests remain included in broader coverage.

Full repository attempts collected6802tests. Latest attempt reached611passed/1skipped then stopped at a second missing pre031 historical trace snapshot. Both missing historical snapshots were subsequently recovered from the genuine pinned Oct30 Vega producer, each checked against its source SHA, then used as explicit self-contained pre031 unit fixtures. All63 tests in test_depth_reward031.py now pass, including both legacy byte-equivalence checks. This replaces unavailable Nov1 archive references with authenticated earlier source rather than current code. See tests/fixtures/README.md for exact provenance. Full6802-test-suite completion/green is NOT claimed; all discovered failures are fixed and separately verified.

Additional native reward/constraint regression:145passed. Across the three selected suites,137+145+63=345 tests passed. Warnings are retained in logs. No GPU qualification or twelve-job launch is implied.

## Why IK replay lagged

Private scratch IK matches requested knot positions within5.32e-11m; it is kinematic, not a dynamics solution. Native fixed PD applies clipped Kp*(q_target-q)-Kd*qdot at500Hz while q_target is updated at50Hz. It does not use desired joint velocity/acceleration feedforward in that torque formula. Position error is needed to produce movement torque against damping, inertia and gravity. Zero geometric IK residual therefore does not imply zero physical path error.

Measured baseline precontact RMSE18.562mm; a fitted constant20.738ms reference delay reduces it to6.181mm. Maximum unshifted error39.859mm at380ms. This is a descriptive post-hoc lag fit, not a controller correction or proof of actuator saturation. No saturation attribution without telemetry. Contact426.75ms follows the410ms recording end; endpoint-held robot impact is what the measured impulse represents. Neither IK nor the physical controller was tuned/retimed in this task.
