# Z1 position actions for new timed studies

New U20/U22 timed training and new U22 IK replay default to
`z1_mechanical_midpoint_v1`. Each of the first six action coordinates is bounded
to `[-1, 1]` and commands an absolute joint position in radians.

```text
q_target = (q_max + q_min) / 2 + (q_max - q_min) / 2 * a
```

The mapping uses the compiled MuJoCo joint limits in canonical `joint1` through
`joint6` order. Internally, the native joint-position term clips to those same
limits. A zero action commands each joint's midpoint. In particular, J2 centers
at +1.48353 rad and J3 centers at −1.439895 rad. The robot still resets using the
study's reset configuration. The stiffness and speed action coordinates retain
their existing meanings, including the 500 Hz sampled PD and variable-gain
mapping for cell B.

The timed runner records the mapping version, source, joint order, limits,
affine parameters, and clipping in `objective.json` and the checkpoint's
`infos.optimized_objective`. Evaluation reconstructs the saved mapping and
checks its parameters against the live environment. Historical checkpoints
without the mapping entry use `z1_banked_default_offset_v1` and retain their
original objective metadata. The evaluation protocol records the mapping
actually used. An explicit evaluation override must match the checkpoint.

The IK replay records its mapping in `protocol.json` and inverts the same affine
transform to realize joint targets. The mechanical map admits the full compiled
joint ranges. The explicit legacy mode preserves the banked inverse and the
historical IK solver's endpoint margin. Both runners accept
`--position-action-mapping z1_banked_default_offset_v1` for a legacy run. The
[frozen fifteen-run comparison](2026-11-21-z1-u22-15-run-launch.md) uses its
original banked mapping and immutable source bundle.
