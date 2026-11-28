# Reward scales for U22 trajectory tracking and nail impulse

23 November 2026 · Primary-source comparison and offline calibration

The published coefficients depend on the reward's units, shape, and frequency. A per-control tracking coefficient, a terminal event cap, and an exponent coefficient specify different parts of the objective. For U22, the calibration target is enough reward sensitivity to distinguish 5 mm from 10 mm throughout the reference, with a separate interpretable scale for measured nail impulse.

## Published choices

| Work | Published weights and timing | Relevance to U22 |
|---|---|---|
| Ren et al., *Leveraging Language for Accelerated Learning of Tool Manipulation* | Hammering reward over 40 controls. Weights **0.1** for end-effector-to-tool distance, **0.1** for tool-to-nail distance, and **0.5** for nail-to-hole-end distance. Each term is clipped and normalized by its own starting distance. | Direct hammering example of putting dense terms on comparable relative scales. Its reward tracks placement and nail progress. [Table A2](https://proceedings.mlr.press/v205/ren23a/ren23a-supp.pdf#page=4) |
| Peng et al., *DeepMimic* | **0.7 imitation / 0.3 task**. The strike task pays a distance-based reward before the target is hit and a task reward of 1 on subsequent hit-state steps. | Demonstrates reference tracking plus a strike objective, with a per-step task reward that has a different cumulative scale from U22's single impulse payment. [Strike reward](https://xbpeng.github.io/projects/DeepMimic/DeepMimic_2018.pdf#page=8) · [Weights](https://xbpeng.github.io/projects/DeepMimic/DeepMimic_2018.pdf#page=10) |
| Yuan et al., *Imitation-relaxation reinforcement learning for sparse badminton strikes via dynamic trajectory generation* | Default outer mix **0.4 imitation, 0.4 smoothness and power, 0.1 collision, 0.1 sparse task**. The task subterms use **250** for a racket hit and **250** for landing in the target area, or **25** each in the published weighted formula. Table 4 varies imitation from **0.2 to 0.6** while holding the outer sparse weight at 0.1. | A nominally small outer weight can multiply a much larger subterm. The phases use a generated joint reference and hit/landing events. [Equations 5–6 and Table 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12436432/) |
| Ma et al., *Learning coordinated badminton skills for legged manipulators* | **6400** end-effector position, **1200** orientation, **1200** swing velocity. All three activate at one commanded interception step. The position term is a bounded reciprocal of metric position error scaled by a tolerance. | Prioritizes striking position within the same hit step. The three weights belong to bounded quantities on a common time gate. [Table S2 and Equations S3–S5](https://arxiv.org/pdf/2505.22974) |
| Su et al., *HITTER* | Dense imitation of the upper body plus strike-position, orientation and velocity rewards active in a short commanded hit window. Equation 7 gives symbolic outer weights. | Supports keeping a whole-motion term plus extra strike accuracy. The cited section gives no numerical weights to copy. [Section IV-B2](https://arxiv.org/pdf/2508.21043#page=5) |
| Omar et al., *DiPLO* | Tracker weights include **0.5** root position, **1.0** body position, **2.0** joint position, and **1.25** contact matching. The exponential coefficients are term-specific. | Shows distinct scales for position, joint tracking, and contact. The table describes a multi-term humanoid tracker. [Table X](https://arxiv.org/pdf/2610.24847#page=16) |
| Varin et al., *A Comparison of Action Spaces for Learning Manipulation Tasks* | Hammering reward is negative nail height plus negative nail height rate, with unit coefficients in the published equation. | Direct hammering example focused on the physical task outcome. It supplies no coefficient for following a reference path. [Equation 13](https://arxiv.org/pdf/1908.08659#page=4) |
| Strauch et al., *Robot Crash Course* | **200** nominal contact-force penalty weight, **20** root-orientation tracking, **1** joint-position tracking. The authors test force weights **50, 100, 200, 400, 800** while measuring both physical impact and pose error. | A precedent for tracking the trade-off in physical evaluation units. It penalizes force during falling and emphasizes the final pose later in the fall. [Table I and Figure 5](https://arxiv.org/pdf/2511.10635) |

Varin et al.'s released PD PPO2 configuration uses the default whole-reward scale of 1. Their PD SAC configuration multiplies the same two task terms by 100. Both enable nail height and velocity rewards and step the policy every 0.1 s. The global multiplier changes the numerical reward scale while preserving the ratio of the two task terms. [Environment implementation](https://github.com/HarvardAgileRoboticsLab/gym-kuka-mujoco/blob/master/gym_kuka_mujoco/envs/hammer_env.py#L53-L70) · [PPO2 configuration](https://raw.githubusercontent.com/HarvardAgileRoboticsLab/gym-kuka-mujoco/master/examples/param_files/working/hammer/PDHammer%3APPO2.json) · [SAC configuration](https://raw.githubusercontent.com/HarvardAgileRoboticsLab/gym-kuka-mujoco/master/examples/param_files/working_SAC/hammer/PDHammer%3ASAC.json)

## A calibrated U22 starting point

Keep the dense Cartesian position reward at every one of the 21 scheduled controls and preserve the full-trajectory and endpoint 5 mm evaluation gates. Set the reward curvature by its half-reward error \(e_{1/2}\), then set the impulse curvature by its half-payout \(J_{1/2}\). Both are interpretable in task units.

\[
r^x_t=0.8(0.020)\exp\!\left[-\ln(2)\left(\frac{\lVert e_t\rVert}{0.020\ \mathrm m}\right)^2\right],\qquad
b_J=0.01\left[1-\exp\!\left(-\ln(2)\frac{J_{50}}{1\ \mathrm{N\,s}}\right)\right].
\]

- **Full-path tracking.** A 20 mm half-reward error gives \(k_x=1732.868\ \mathrm{m^{-2}}\). Per-step reward loss from 5 to 10 mm becomes **0.001867**, up from **0.000119** at \(w_x=0.8,\ k_x=100\ \mathrm{m^{-2}}\).
- **Impulse.** \(J_{1/2}=1.0\ \mathrm{N\,s}\) gives \(k_J=0.095021\) when using the existing \(J_s=0.1370861\ \mathrm{N\,s}\) convention. Choose an initial event cap \(w_J=0.010\). At 1 N·s the payout is **0.005**, up from **0.000679** with \(w_J=0.005,\ k_J=0.02\). A change from 0.2 to 1.0 N·s gains **0.003706**, about the loss from two controls whose position error grows from 5 to 10 mm. These are undiscounted reward differences.
- **Endpoint sensitivity.** An optional extra copy of the sharpened position reward at control 21 doubles the endpoint weight and leaves all other controls scored. This is the scoped adaptation of the separate strike-position terms in the racket studies. Keep it as a separate comparison, with both original physical tracking metrics retained.

These proposed scales are U22 calibration choices. The literature supports the use of explicit error scales and separate strike accuracy. The 20 mm half-reward scale is wider than either evaluation tier, so errors in the working band still produce a graded signal. The 1 N·s half-payout is within the observed simulation impulse range. It serves as a reward scale.

## Replay check on the saved lower-weight policies

The table compares the old \(w_J=.005\) policies with their matched tracking-only controls under the proposed **same** scoring function on both traces. It uses the first 21 position errors and the final valid measured \(J_{50}\). The control miss contributes zero impulse for this descriptive calculation. No policy actions are changed during offline scoring.

| Training seed | Full-path tracking difference | Bonus difference | Total difference | Total difference with extra endpoint weight |
|---|---:|---:|---:|---:|
| 2026110201 | −0.003203 | +0.004102 | +0.000900 | −0.000020 |
| 2026110202 | −0.000550 | +0.000212 | −0.000337 | +0.000009 |
| 2026110203 | +0.006804 | +0.000081 | +0.006884 | +0.007440 |

The first seed's known endpoint overshoot still earns a small positive score difference under the sharpened full-path reward alone. Doubling the endpoint contribution puts the two archived trajectories near parity for that seed. These numbers describe the ranking of saved motions under the proposed reward. PPO learning, discounting, the control coverage failure, and fresh-seed qualification remain separate questions. [Full trace audit](../../output/pdf/z1-tracking-report-v1/u22-overnight-trace-audit.json) · [Original reward breakdown](../../.superpowers/sdd/2026-11-23-z1-u22-tracking-weight/PRIOR-RESULTS.md)
