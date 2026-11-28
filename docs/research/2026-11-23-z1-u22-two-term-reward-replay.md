# U22 two-term reward replay

23 November 2026

## Reward parameters and time scales

Use dense Cartesian position tracking across all 21 reference controls and one measured nail-impulse bonus. With tracking weight 0.8, the best tracking score at each step is 0.016. Express both exponent coefficients using half-response scales. For tracking error \(e\), set \(k_x=\ln(2)/e_{1/2}^{2}\). For impulse, set \(k_J=J_s\ln(2)/J_{1/2}\) with \(J_s=0.1370861\) N·s. The event payout is \(w_J(1-2^{-J_{50}/J_{1/2}})\). The current \(k_x=100\) puts the half-score at 83.26 mm. The current \(k_J=0.02\) puts the half-payout at 4.75 N·s. With impulse well below that scale, the bonus is approximately \(w_Jk_JJ_{50}/J_s\), so many cap and sharpness choices have similar incentives.

The frozen configuration uses 20 ms controls and \(\gamma=0.99\). A bonus exactly ten controls after contact retains about 90% of its weight under return discounting, relative to paying at contact. The replay applies each rollout's actual termination index when discounting. For the original 5 mm and 10 mm gates, both trajectory and endpoint errors remain physical measurements.

## Offline evaluation

Re-scored 87 frozen policies, comprising the 84 overnight policies and three historical tracking-only controls. The comparison assigns each treatment and its matched control the same candidate reward, including hypothetical impulse payment for valid controls. Control misses contribute zero impulse. The resulting fixed-trajectory scores use return discounting and retain early termination. The grid has 200 combinations over tracking half-scores 10, 15, 20, 30 and 83.26 mm, impulse half-payouts 0.5, 1, 2 and 4.75 N·s, caps 0.0025, 0.005, 0.01, 0.02 and 0.04, and endpoint tracking multipliers 1 and 2. Tracking weight is 0.8 throughout. Endpoint weighting is an optional modification inside the position term.

Of 81 impulse policies, 76 fell short of an individual 10 mm tracking or coverage criterion. The count in the final column is how many of those 76 receive a higher hypothetical score than their matched tracking-only control. A lower count helps diagnose reward misalignment on these fixed motions. Ranking alone can favor a conservative objective and cannot establish preservation of impulse during training.

| Tracking half-score | Impulse cap | Impulse half-payout | Extra endpoint weight | Discounted return advantage of known overshoot | Failing policies favored |
|---:|---:|---:|---:|---:|---:|
| 83.26 mm | 0.010 | 1 N·s | 0 | +0.002863 | 62/76 |
| 20 mm | 0.010 | 1 N·s | 0 | +0.000267 | 2/76 |
| 20 mm | 0.005 | 1 N·s | 0 | −0.001256 | 1/76 |
| 15 mm | 0.010 | 1 N·s | 0 | −0.001436 | 1/76 |
| 15 mm | 0.005 | 1 N·s | 0 | −0.002959 | 0/76 |
| 20 mm | 0.010 | 1 N·s | One usual tracking-step weight | −0.000486 | 1/76 |

The overshoot is the prior 0.005 impulse-weight treatment in seed 2026110201. With a 1 N·s impulse half-payout and ordinary endpoint weighting, its break-even cap is 0.00912 for 20 mm tracking half-score or 0.01472 for 15 mm. With the original 83.26 mm tracking half-score the break-even cap is 0.00060. These cutoffs apply to the specific saved comparison. At 50 mm of initial tracking error, the 15 mm kernel retains 0.045% of the near-zero-error score, versus 1.31% for the 20 mm kernel. Thus a sharper objective may give poor early signal when the policy starts far from the reference.

## Evidence during learning

The audited training logs contain all 200 updates for the 12 prior lower-weight runs. In the overshooting run, the median logged mean episode length moved from 230.55 policy steps (updates 0–24) to 31.0 (175–199). The median logged mean reward rose from 0.13 to 0.21. Its tracking-only control also reached 0.21 at printed precision. As the episode length shortened, the sampled training telemetry labeled substep_delivered rose from 0.030 to 1.011 in that impulse run, versus 0.005 to 0.329 for the control. This telemetry tracks training behavior under sampled actions. The saved trace is a final policy evaluation, and the training logs give no intermediate endpoint trajectories. Reweighting those traces measures what the alternative rewards would favor.

## Smallest new training comparison

Use just the two reward terms and retain the original two physical tracking gates. Screen tracking half-scores of 15 and 20 mm (about 3081 and 1733 inverse square metres) against impulse caps 0.005 and 0.010 at a fixed 1 N·s half-payout (\(k_J\approx0.095\)). This gives four candidate policies plus a tracking-only control for each tracking sharpness on the same predeclared screen seed. Evaluate promising settings on three fresh matched seeds. Keep an endpoint multiplier as a separate ablation if the sharper uniform tracking still produces endpoint-specific error. The 200-combination offline replay informs which live comparisons can distinguish hypotheses with fewer runs.

[Replay program](../../.superpowers/sdd/2026-11-23-z1-u22-tracking-weight/reward-replay/replay.py) · [All 200 replay settings](../../.superpowers/sdd/2026-11-23-z1-u22-tracking-weight/reward-replay/replay-results.json) · [Physical rollout audit](../../output/pdf/z1-tracking-report-v1/u22-overnight-trace-audit.json) · [Published reward design comparisons](2026-11-23-z1-u22-striking-reward-weights.md)
