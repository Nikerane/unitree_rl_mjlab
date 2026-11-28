# What a normalized Z1 joint-position action commands

*Primary-source fact check, 21 November 2026.*

For new timed Z1 studies, a policy can request either compiled joint limit and every position between them. DeepMimic and BeyondMimic support the broader choice of joint-space PD setpoints. Each uses a different rule for the target interval. The closest verified numerical precedent here is the absolute-position controller in NVIDIA’s IsaacGymEnvs ShadowHand manipulation example. [Z1 implementation][z1-map] · [DeepMimic hinge bounds][dm-bounds] · [BeyondMimic §III-C][bm-paper] · [ShadowHand controller][sh-control]

Let `L` and `U` be a limited hinge’s lower and upper angles in radians, `W = U − L` and `m = (L + U)/2`.

| Evidence grade | Claim | Primary evidence |
| --- | --- | --- |
| Direct, paper and implementation | **Original DeepMimic.** The paper specifies scalar angle targets for hinges and axis-angle targets for spherical joints. For a hinge with positive width, the released controller centers its action bounds on `m` and extends them to `m ± 2W`. Its normalizer gives `q_target = m + 2W·z`. Physical endpoints therefore correspond to normalized `z = ±0.25`. PPO samples a Gaussian and uses a bound loss. Its hinge target conversion passes the scalar through. | [Paper §5.1–5.2][dm-paper] · [Hinge bounds][dm-bounds] · [Hinge normalization][dm-norm] · [Network normalizer][dm-mean] · [PPO sampling and loss][dm-ppo] · [PD conversion][dm-target] |
| Direct, paper and implementation | **BeyondMimic G1 tracking.** The zero-action setpoint is a nominal pose. The per-joint scale is `0.25 × maximum torque / stiffness`. The authors intentionally allow setpoints outside kinematic limits because these setpoints shape torque at low gains. The official tracking configuration selects default-pose offsets and installs the per-actuator scales. | [Paper §III-C][bm-paper] · [Default offset][bm-offset] · [G1 scale calculation][bm-scale] · [Task binding][bm-bind] |
| Direct, pinned library | **mjlab v1.4.0.** Its G1 tracking configuration also selects default offsets and the torque/stiffness-based scale. The generic native action computes `scale × input + offset`, optionally clips the result, and accounts for encoder bias when writing the joint target. This is the configurable action term the Z1 study uses. The BeyondMimic maintainers identify mjlab as the tracking implementation’s successor. | [Tracking offset][mj-offset] · [G1 binding][mj-bind] · [Scale][mj-scale] · [Affine processing][mj-affine] · [Target writer][mj-target] · [Project lineage][bm-lineage] |
| Direct, independent manipulation example | **IsaacGymEnvs ShadowHand.** Its default task clips actions at one, uses absolute control and gives the new target unit weight. It reads the asset DOF limits, computes `L + (a + 1)W/2` for actuated coordinates, clamps the target and sends it to the simulator. That affine expression is algebraically identical to the Z1 map. This example concerns object reorientation. | [Default settings][sh-cfg] · [Input clamp][sh-input] · [Asset limits][sh-limits] · [Scale function][sh-scale] · [Target application][sh-control] |
| Direct, local source and execution record | **Z1 timed training and IK replay.** The helper resolves `joint1` through `joint6` by name, requires six limited hinges, reads their compiled MuJoCo ranges and sets the native offset to `m`, scale to `W/2` and final clip to `[L, U]`. The timed wrapper bounds the executed action at one. IK uses the inverse of the selected map. Live validation checks joint order, actuator transmissions and native affine tensors. | [Mapping and validation][z1-map] · [Timed runner][z1-timed] · [IK replay][z1-ik] · [Four-world native receipt][z1-native] |

## Consequences for the Z1 study

**Measured parameters.** The four-world receipt records the following mechanical targets. The last column divides each new radian scale by its recorded legacy scale. It describes the change in command sensitivity for an equal normalized increment within the unclipped interval. [Native action receipt][z1-native]

| Joint | Target at −1 (rad) | Target at 0 (rad) | Target at +1 (rad) | Scale relative to legacy |
| --- | ---: | ---: | ---: | ---: |
| J1 | −2.61799 | 0 | 2.61799 | 47.0× |
| J2 | 0 | 1.48353 | 2.96706 | 2.52× |
| J3 | −2.87979 | −1.439895 | 0 | 9.95× |
| J4 | −1.51844 | 0 | 1.51844 | 6.64× |
| J5 | −1.34390 | 0 | 1.34390 | 24.1× |
| J6 | −2.79253 | 0 | 2.79253 | 50.6× |

**Verified scope.** The final mapping review passed specification and quality after the legacy validation fix. It covered the timed and IK entry points and the original PD, gains, reward and physics implementations. New checkpoints store the mapping parameters. Evaluating a historical checkpoint with an unmarked objective selects the frozen banked contract. The recorded regression reproduced all 250 legacy evaluation transitions and four IK tape arrays. The original fifteen-run campaign uses its frozen source. The six-policy multi-trajectory runner requires its own implementation and qualification. [Final mapping review][z1-review] · [Legacy comparison][z1-legacy] · [Campaign provenance][z1-contract] · [Multi-trajectory decision record][z1-multi]

**Inference.** Complete per-joint target coverage removes a command-range restriction. Realizing a Cartesian reference at its recorded times also depends on joint speeds, torque limits, contact and the controller response. The affine equation alone yields neither a hardware safety margin nor a policy clipping frequency. Larger radian scales can change torque demand even with identical gains. [Local command scales and matched-target comparison][z1-native] · [BeyondMimic’s account of setpoints and torque][bm-paper]

**Recommendation.** For the future runner’s qualification, trace a lower endpoint, zero and an upper endpoint through the actual PD target on each joint. During rollouts, distinguish raw policy samples outside the normalized bounds, executed targets at a bound, measured tracking error and torque saturation. Report each by joint alongside the observed reference coverage. These checks support different claims about clipping, execution and tracking. [Native mapping receipt][z1-native] · [Multi-trajectory study decisions][z1-multi]

[dm-paper]: https://xbpeng.github.io/projects/DeepMimic/DeepMimic_2018.pdf#page=4
[dm-bounds]: https://github.com/xbpeng/DeepMimic/blob/1f915c52fcd4b95b5f5f15b759ae91bd81e9a801/DeepMimicCore/sim/CtCtrlUtil.cpp#L255-L285
[dm-norm]: https://github.com/xbpeng/DeepMimic/blob/1f915c52fcd4b95b5f5f15b759ae91bd81e9a801/DeepMimicCore/sim/CtCtrlUtil.cpp#L368-L397
[dm-mean]: https://github.com/xbpeng/DeepMimic/blob/1f915c52fcd4b95b5f5f15b759ae91bd81e9a801/learning/tf_agent.py#L103-L106
[dm-ppo]: https://github.com/xbpeng/DeepMimic/blob/1f915c52fcd4b95b5f5f15b759ae91bd81e9a801/learning/ppo_agent.py#L82-L116
[dm-target]: https://github.com/xbpeng/DeepMimic/blob/1f915c52fcd4b95b5f5f15b759ae91bd81e9a801/DeepMimicCore/sim/CtPDController.cpp#L115-L164
[bm-paper]: https://arxiv.org/html/2508.08241v1#S3.SS3
[bm-offset]: https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py#L102-L106
[bm-scale]: https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/robots/g1.py#L184-L195
[bm-bind]: https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/flat_env_cfg.py#L9-L14
[bm-lineage]: https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/README.md#L13-L17
[mj-offset]: https://github.com/mujocolab/mjlab/blob/4360096b49c1bcc478668c11ce7d458db747e49d/src/mjlab/tasks/tracking/tracking_env_cfg.py#L126-L133
[mj-bind]: https://github.com/mujocolab/mjlab/blob/4360096b49c1bcc478668c11ce7d458db747e49d/src/mjlab/tasks/tracking/config/g1/env_cfgs.py#L34-L37
[mj-scale]: https://github.com/mujocolab/mjlab/blob/4360096b49c1bcc478668c11ce7d458db747e49d/src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py#L278-L286
[mj-affine]: https://github.com/mujocolab/mjlab/blob/4360096b49c1bcc478668c11ce7d458db747e49d/src/mjlab/envs/mdp/actions/actions.py#L154-L163
[mj-target]: https://github.com/mujocolab/mjlab/blob/4360096b49c1bcc478668c11ce7d458db747e49d/src/mjlab/envs/mdp/actions/actions.py#L212-L224
[sh-cfg]: https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/cfg/task/ShadowHand.yaml#L14-L23
[sh-input]: https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/tasks/base/vec_task.py#L374-L377
[sh-limits]: https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/tasks/shadow_hand.py#L271-L287
[sh-scale]: https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/utils/torch_jit_utils.py#L233-L235
[sh-control]: https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/tasks/shadow_hand.py#L685-L698
[z1-map]: ../../src/tasks/hammer/config/z1/position_action_mapping.py
[z1-timed]: ../../scripts/z1_u22_timed_pair.py#L238-L257
[z1-ik]: ../../scripts/z1_u22_ik_replay.py#L182-L222
[z1-native]: ../../.superpowers/sdd/2026-11-21-z1-mechanical-action-mapping/receipts/native-smoke.json
[z1-review]: ../../.superpowers/sdd/2026-11-21-z1-mechanical-action-mapping/final-review.md
[z1-legacy]: ../../.superpowers/sdd/2026-11-21-z1-mechanical-action-mapping/receipts/review-round-1/legacy-comparison.json
[z1-contract]: ../experiments/2026-11-21-z1-mechanical-action-mapping.md
[z1-multi]: ../../.superpowers/sdd/2026-11-21-z1-multitrajectory-design/decisions.md
