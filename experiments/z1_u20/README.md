# Z1 U20 joint-only SBTO tracking

This branch preserves the K8 experiment with **0.90 tracking of the six achieved SBTO joint angles** and **0.10 first-strike J50**. The joint term uses the phase-matched 2 ms teacher states and `exp(-8 * sum((q_actual - q_teacher)^2))` during the 380 ms reference. Hammer-head XYZ tracking has zero reward weight and remains part of evaluation. Fixed impedance, absolute targets and the measured speed, impulse and transmitted torque constraints are retained.

The actor starts from the supervised clone of the face-down moving-start SBTO teacher, including the wrist refinement and 5 mm raised finish labels. The initial critic and Adam state are fresh, and the initial adaptive PPO learning rate is `1e-5`. The 4,096-environment continuation restored the actor, critic, observation statistics and Adam state at update 100, reset the simulator, and trained another 300 updates.

The [400-update objective](objective.json), [verified 200- and 400-update results](verified-score.json), and [sealed launch sources](sealed) identify the recipe. Both checkpoints made 32/32 productive nominal strikes, crossed zero physical limits, and passed the strict Cartesian tracking gate on 0/32. The 400-update path RMSE was 23.11 mm.

## Verify the branch

From the repository root, run `python3 experiments/z1_u20/prepare_vega.py`. The source manifests pin the actor, teacher joint reference, observation probe and IK bank to the originals in the Vega project. The job scripts also check the existing Python runtime, assets and references under `$HOME/z1-checks`. Reproduction requires access to the pinned inputs and project account `d2026d06-166-users`.

## Reproduce the 200- and 400-update checkpoint tests

Use the Vega login host and an unused stage tag. The continuation deliberately reads the **frozen** 4,096-environment 100-update checkpoint. It checks SHA-256 `5d1365b5ebaf3bb8134a7831cd693ecdb11d8ca84c083a3e79054fbf339d0d2a` before training. The job runs reward, contact and unit-test preflight before GPU training. Nominal replays follow training and are written to `eval-200` and `eval-400`.

```bash
tag=joint-repro
root=/ceph/hpc/data/d2026d06-166-users
python3 experiments/z1_u20/prepare_vega.py --stage "$tag"
long="$root/$tag-z1-u20-k8-4096-to400-206-v1"
vega-submit "$long" --parsable --job-name="$tag-4096-to400" \
  --account=d2026d06-166-users --partition=gpu --qos=normal --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=6 --mem=48G --time=02:00:00 -- "$long/run.sbatch"
```

The sizing experiment can also be rerun independently using the pretrained actor for 100 PPO updates at each width. It runs on one GPU and checks the matched initialization and nominal replay contexts.

```bash
short="$root/$tag-z1-u20-k8-100-envs-206-v1"
vega-submit "$short" --parsable --job-name="$tag-100-envs" \
  --account=d2026d06-166-users --partition=gpu --qos=normal --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=6 --mem=48G --time=02:00:00 -- "$short/run.sbatch"
```

The sizing rerun writes a new checkpoint. The continuation above still uses the frozen checkpoint that anchors the reported experiment. The archived 100-update and continuation jobs were 52547849 and 52549042. To rescore a downloaded replay, run `python experiments/z1_u20/score_nominal.py /path/to/eval-directory` in the `unitree_mjlab` environment.
