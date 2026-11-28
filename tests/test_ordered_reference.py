"""Spatial ordering tests, with no simulator or training execution."""
import pytest
import torch
import json
from pathlib import Path

from src.tasks.hammer.mdp.ordered_reference import OrderedPolylineReference


PATH = torch.tensor([[0., 0., .10], [.04, 0., .14], [.08, 0., .10], [0., 0., 0.]])


def reference(points=PATH, worlds=1, **kwargs):
  return OrderedPolylineReference(points, worlds, 'cpu', **kwargs)


def anchor(ref, start=None, nail=None):
  start = PATH[0] if start is None else torch.as_tensor(start)
  head = start.expand(ref.num_envs, 3).clone()
  nail = torch.zeros_like(head) if nail is None else nail
  ref.update(head, nail, torch.zeros(ref.num_envs, dtype=torch.long))
  return head, nail


def test_exact_rise_descent_replay_has_ordered_progress_and_contact_coordinate():
  ref = reference()
  _, nail = anchor(ref)
  phases = [0.]
  # Small physical steps exercise progression across corners, not teleports.
  step = 0
  for a, b in zip(PATH[:-1], PATH[1:]):
    for u in torch.linspace(0, 1, 11)[1:]:
      step += 1
      head = ((1-u)*a+u*b)[None]
      phases.append(float(ref.update(head, nail, torch.tensor([step]))))
      assert float(ref.diagnose_ordered(head)[2]) < 1e-6
  assert phases == sorted(phases)
  assert float(ref.approach_coordinate(PATH[-1:])) == pytest.approx(1.)
  assert phases[-1] < 1.  # Existing 20 mm followthrough remains separate.


def test_same_height_does_not_alias_descent_branch():
  ref = reference()
  _, nail = anchor(ref)
  # Same Z as the starting point, but on the later descent branch.
  head = PATH[2:3]
  ref.update(head, nail, torch.tensor([1]))
  assert float(ref.peek()) == 0.
  assert float(ref.diagnose_ordered(head)[2]) > ref.axis_tol


def test_stationary_calls_and_preview_never_walk_segments_or_change_state():
  ref = reference()
  head, nail = anchor(ref)
  snapshot = {name: value.clone() for name, value in vars(ref).items() if isinstance(value, torch.Tensor)}
  for _ in range(20):
    ref.preview(head, torch.tensor([1]))
    ref.diagnose_ordered(head)
    ref.approach_coordinate(head)
    ref.guidance(head)
  for name, value in snapshot.items():
    assert torch.equal(getattr(ref, name), value), name
  for step in range(1, 20):
    assert float(ref.update(head, nail, torch.tensor([step]))) == 0.


def test_repeated_update_with_same_episode_step_is_idempotent():
  ref = reference()
  head, nail = anchor(ref)
  next_head = (PATH[:1]+PATH[1:2])/2
  first = ref.update(next_head, nail, torch.tensor([1]))
  saved_head = ref._last_head.clone()
  assert torch.equal(ref.update(PATH[1:2], nail, torch.tensor([1])), first)
  assert torch.equal(ref._last_head, saved_head)
  assert torch.equal(ref.update(head, nail, torch.tensor([1])), first)


def test_loop_shortcut_cannot_skip_the_ordered_route():
  loop = torch.tensor([[0., 0., .10], [.10, 0., .10], [.10, .10, .10],
                       [0., .10, .10], [0., 0., .10], [0., 0., 0.]])
  ref = reference(loop)
  head, nail = anchor(ref, loop[0])
  # Contact lies on a later edge directly below the start. All later corners
  # are far from the motion chord, so it must not count as route completion.
  ref.update(loop[-1:], nail, torch.tensor([1]))
  assert float(ref.peek()) == 0.
  assert float(ref.approach_coordinate(loop[-1:])) == 0.


def test_off_path_motion_freezes_progress_and_retains_recovery_guidance():
  ref = reference()
  _, nail = anchor(ref)
  head = PATH[:1]+torch.tensor([[0., .05, 0.]])
  ref.update(head, nail, torch.tensor([1]))
  assert float(ref.peek()) == 0.
  assert float(ref.diagnose_ordered(head)[2]) >= .05
  assert torch.linalg.vector_norm(ref.guidance(head)-head) > .04


def test_subset_reset_and_live_nail_translation_preserve_other_world():
  ref = reference(worlds=2)
  head, nail = anchor(ref)
  head = head+(PATH[1]-PATH[0])/2
  ref.update(head, nail, torch.ones(2, dtype=torch.long))
  old = ref.peek()[1].clone()
  ref.reset(torch.tensor([0]))
  new_nail = nail.clone(); new_nail[0] = torch.tensor([.5, .2, .1])
  new_head = head.clone(); new_head[0] = PATH[0]+new_nail[0]
  ref.update(new_head, new_nail, torch.tensor([0, 2]))
  assert float(ref.peek()[0]) == 0.
  assert torch.equal(ref.peek()[1], old)
  assert torch.allclose(ref._head0[0], PATH[0]+new_nail[0])
  assert torch.allclose(ref._target[0], PATH[-1]+new_nail[0]+torch.tensor([0., 0., -.02]))


def test_reset_detected_by_episode_clock_without_stretching_to_head():
  ref = reference()
  head, nail = anchor(ref)
  ref.update((PATH[:1]+PATH[1:2])/2, nail, torch.tensor([2]))
  displaced = head+torch.tensor([[.1, 0., 0.]])
  ref.update(displaced, nail, torch.tensor([0]))
  assert float(ref.peek()) == 0.
  assert torch.equal(ref._head0, PATH[:1])


def test_exact_duplicates_preserve_geometry_and_safe_interpolation():
  duplicated = torch.cat((PATH[:1], PATH))
  ref = reference(duplicated, overshoot=0)
  assert torch.equal(ref.original_points, duplicated)
  anchor(ref)
  assert bool((ref._lengths > 0).all())
  assert torch.allclose(ref.reference_polyline(num_points=2), PATH[[0, -1]])
  assert torch.allclose(ref.waypoint(torch.ones(1)), PATH[-1:])


@pytest.mark.parametrize('points', [torch.zeros(2, 3), torch.zeros(3),
                                   [[0., 0., 0.], [float('nan'), 0., 0.]]])
def test_invalid_paths_fail_before_use(points):
  with pytest.raises(ValueError):
    reference(points)


def saved_demo(demo):
  path = Path(__file__).parents[1] / 'src/tasks/hammer/config/z1/data/human_first_strikes.json'
  return json.loads(path.read_text())['demonstrations'][str(demo)]


@pytest.mark.parametrize('demo', [20, 22])
@pytest.mark.parametrize('stride', [1, 2, 4, 8])
@pytest.mark.parametrize('down_only', [False, True])
def test_actual_candidates_replay_ordered_shared_tail_without_geometry_change(demo, stride, down_only):
  data = saved_demo(demo)
  raw = torch.tensor(data['points_m'])
  apex = data['apex_index']
  points = raw[apex:] if down_only else raw
  ref = reference(points)
  shift = torch.tensor([[.12, -.04, .03]])
  nail = points[-1:]+shift
  ref.update(points[:1]+shift, nail, torch.zeros(1, dtype=torch.long))
  assert torch.equal(ref.original_points, points)
  assert torch.equal(ref._points[:-1], points-points[-1])
  # Different floating-point addition order may differ by one world-space ULP.
  assert torch.allclose(ref._points[:-1]+nail, points+shift,
                        atol=torch.finfo(points.dtype).eps, rtol=0)
  # The downward tail is a source slice, not a new curve fitted to the task.
  if down_only:
    assert torch.equal(ref.original_points, raw[apex:])
  ids = list(range(stride, len(points), stride))
  if not ids or ids[-1] != len(points)-1:
    ids.append(len(points)-1)
  old = 0.
  for step, index in enumerate(ids, 1):
    head = points[index:index+1]+shift
    old_distance = ref._distance.clone()
    displacement = torch.linalg.vector_norm(head-ref._last_head, dim=-1)
    phase = float(ref.update(head, nail, torch.tensor([step])))
    assert phase >= old
    assert bool((ref._distance-old_distance <= ref.motion_budget_multiplier*displacement+1e-7).all())
    # A coarse eight-frame jump can cross the apex with very little net
    # displacement. Keep its conservative cursor lag within capture width,
    # rather than invent the unobserved traveled arc through the reversal.
    limit = ref.axis_tol if stride == 8 else 1e-6
    assert float(ref.diagnose_ordered(head)[2]) < limit
    old = phase
  assert float(ref.approach_coordinate(points[-1:]+shift)) == pytest.approx(1., abs=1e-6)


def test_post_update_preview_and_old_contact_snapshot_are_pure():
  points = torch.tensor([[0., 0., .04], [0., 0., .02], [0., 0., 0.]])
  ref = reference(points)
  head, nail = anchor(ref, points[0])
  for step, z in enumerate([.03, .02, .01, 0., -.005], 1):
    head = torch.tensor([[0., 0., z]])
    ref.update(head, nail, torch.tensor([step]))
  state = {k: v.clone() for k, v in vars(ref).items() if isinstance(v, torch.Tensor)}
  for _ in range(3):
    assert float(ref.preview(head, torch.tensor([5]))) == float(ref.peek())
    # First-contact snapshot can be read after slight followthrough.
    assert float(ref.diagnose_ordered(points[-1:])[2]) < 1e-8
    ref.approach_coordinate(points[-1:])
    ref.guidance(head)
  for key, old in state.items():
    assert torch.equal(getattr(ref, key), old), key


@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_nonfinite_head_never_earns_progress_or_poisons_other_world(bad):
  ref = reference(worlds=2)
  _, nail = anchor(ref)
  old_head = ref._last_head[0].clone()
  head = ((PATH[:1]+PATH[1:2])/2).expand(2, 3).clone()
  head[0, 0] = bad
  ref.update(head, nail, torch.ones(2, dtype=torch.long))
  assert float(ref.peek()[0]) == 0.
  assert float(ref.peek()[1]) > 0.
  assert bool(torch.isfinite(ref.peek()).all())
  assert torch.equal(ref._last_head[0], old_head)
  assert torch.isinf(ref.diagnose_ordered(head)[2][0])
  assert bool(torch.isfinite(ref.guidance(head)).all())


def test_nonfinite_reset_anchor_remains_unanchored():
  ref = reference()
  head = PATH[:1]
  nail = torch.tensor([[float('nan'), 0., 0.]])
  ref.update(head, nail, torch.zeros(1, dtype=torch.long))
  assert not bool(ref._anchored[0])
  assert bool(torch.isfinite(ref._nail).all())
  assert float(ref.peek()) == 0.


def test_dense_waypoints_do_not_limit_progress_per_control_step():
  # The old four-segment search froze at zero when the head crossed 25 dense
  # 1 mm segments in one control step. The observed chord lies on every segment.
  points = torch.zeros(101, 3)
  points[:, 0] = torch.linspace(0, .1, 101)
  ref = reference(points, overshoot=0)
  nail = points[-1:]
  ref.update(points[:1], nail, torch.tensor([0]))
  for step, index in enumerate([25, 50, 75, 100], 1):
    head = points[index:index+1]
    ref.update(head, nail, torch.tensor([step]))
    assert float(ref.approach_coordinate(head)) == pytest.approx(index/100, abs=1e-6)
    assert float(ref.diagnose_ordered(head)[2]) < 1e-7


def test_anchor_error_is_pure_and_measures_declared_start():
  ref = reference()
  head, _ = anchor(ref)
  snapshot = ref.peek()
  assert float(ref.anchor_error(head)) == 0.
  assert float(ref.anchor_error(head+torch.tensor([[.003, .004, 0.]]))) == pytest.approx(.005)
  assert torch.equal(ref.peek(), snapshot)


@pytest.mark.parametrize('bad', [0., .99, float('inf'), float('nan'), True])
def test_invalid_displacement_multiplier_rejected(bad):
  with pytest.raises(ValueError):
    reference(motion_budget_multiplier=bad)


@pytest.mark.parametrize('invalid_field', ['head', 'nail'])
def test_clock_rollback_invalid_sample_clears_old_episode_before_reanchoring(invalid_field):
  ref = reference(worlds=2)
  head, nail = anchor(ref)
  head = head+(PATH[1]-PATH[0])/2
  ref.update(head, nail, torch.tensor([100, 100]))
  old_other = ref.peek()[1].clone()
  assert float(ref.peek()[0]) > 0.
  bad_head, bad_nail = head.clone(), nail.clone()
  (bad_head if invalid_field == 'head' else bad_nail)[0, 0] = float('nan')
  ref.update(bad_head, bad_nail, torch.tensor([0, 101]))
  assert not bool(ref._anchored[0])
  assert float(ref.peek()[0]) == 0.
  assert float(ref._distance[0]) == 0.
  assert torch.isinf(ref.diagnose_ordered(bad_head)[2][0])
  assert torch.equal(ref.peek()[1], old_other)
  new_nail = nail.clone();new_nail[0] = torch.tensor([.5, .1, .2])
  new_head = head.clone();new_head[0] = PATH[0]+new_nail[0]
  ref.update(new_head, new_nail, torch.tensor([1, 102]))
  assert bool(ref._anchored[0])
  assert float(ref.peek()[0]) == 0.
  assert torch.allclose(ref._head0[0], PATH[0]+new_nail[0])
  assert torch.equal(ref._nail[0], new_nail[0])
  assert torch.equal(ref.peek()[1], old_other)


def test_off_path_return_far_ahead_requires_recovering_the_missed_order():
  points = torch.zeros(101, 3)
  points[:, 0] = torch.linspace(0, .1, 101)
  ref = reference(points, overshoot=0)
  nail = points[-1:]
  ref.update(points[:1], nail, torch.tensor([0]))
  off_path = torch.tensor([[.08, .05, 0.]])
  ref.update(off_path, nail, torch.tensor([1]))
  assert float(ref.peek()) == 0.
  far_ahead = points[80:81]
  ref.update(far_ahead, nail, torch.tensor([2]))
  assert float(ref.peek()) == 0.
  assert float(ref.approach_coordinate(far_ahead)) == 0.
  assert float(ref.guidance(far_ahead)[0, 0]) < float(far_ahead[0, 0])
  # Return to the active start, then actually traverse the missed segments.
  ref.update(points[:1], nail, torch.tensor([3]))
  for step, index in enumerate([25, 50, 75, 100], 4):
    ref.update(points[index:index+1], nail, torch.tensor([step]))
  assert float(ref.approach_coordinate(points[-1:])) == pytest.approx(1.)
