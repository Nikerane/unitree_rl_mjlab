# Z1 U20 hammer-head tracking

This branch preserves the Ramp 206 experiment with **0.90 timed Cartesian hammer-head tracking** and **0.10 first-strike J50**. It uses absolute joint-position targets, fixed impedance, a fixed-speed reference, and measured speed, impulse and transmitted torque CaT. The seed-206 ramp trains from fresh actor and critic weights for 200 PPO updates at 1,024 environments. Adaptive PPO starts at `1e-5`.

The [checkpoint objective](objective.json), [matched score](verified-score.json), and [training, replay and scoring sources](sealed) identify the exact recipe. The archived ramp scored 12/32 nominal and 180/384 disturbed full passes. The matched constant control scored 0/384 on the disturbance panel.

## Verify the branch

From the repository root, run `python3 experiments/z1_u20/prepare_vega.py`. The branch embeds the source files and pins the original Vega manifest hashes. The preparer reads the IK state bank and uses the frozen control checkpoint from the Vega project. The job scripts resolve the pinned Python runtime, scene assets, reference bundles and supporting source under the existing `$HOME/z1-checks` allocation. Running the training recipe requires access to those inputs and account `d2026d06-166-users`.

## Train and score on Vega

Run from the root of this checkout on the Vega login host. Choose an unused tag to create fresh project stages and submission receipts. The staged training directory links the original constant-control checkpoint after validating its digest. The panel reuses its archived matched traces.

```bash
tag=head-repro
root=/ceph/hpc/data/d2026d06-166-users
python3 experiments/z1_u20/prepare_vega.py --stage "$tag"
train="$root/$tag-z1-u20-later-ramp206-all5-r3-v1"
panel="$root/$tag-z1-u20-later-ramp206-all5-r3-panel-v1"
score="$root/$tag-z1-u20-later-ramp206-all5-r3-score-v1"

(cd "$train" && ./submit_once.sh preflight)
training=$(cd "$train" && ./submit_once.sh train)
replay=$(vega-submit "$panel" --parsable --job-name="$tag-panel" \
  --account=d2026d06-166-users --partition=gpu --qos=normal --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=6 --mem=32G --time=00:55:00 --array=0-3%1 \
  --dependency="afterok:$training" --kill-on-invalid-dep=yes -- "$panel/run.sbatch")
vega-submit "$score" --parsable --job-name="$tag-score" \
  --account=d2026d06-166-users --partition=cpu --qos=normal --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --mem=12G --time=00:55:00 \
  --dependency="afterok:$replay" --kill-on-invalid-dep=yes -- "$score/score.sbatch" "$train" "$panel"
```

Training depends on the new reward, contact, test and one-update preflight. The frozen original job IDs were 52470114 for preflight, 52470115 for training, 52470116 for replay, and 52470117 for scoring. To check a downloaded nominal replay, run `python experiments/z1_u20/score_nominal.py /path/to/eval-directory` in the `unitree_mjlab` environment.
