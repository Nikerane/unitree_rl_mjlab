"""One policy trained on two human paths: each world follows exactly one path."""
from copy import deepcopy

import pytest
import torch

from src.tasks.hammer.config.z1.human_reference_cfg import task_id
from src.tasks.hammer.mdp import human_reference as human
from src.tasks.hammer.mdp.ordered_reference import OrderedPolylineReference
from src.tasks.hammer.config.z1.human_reference_cfg import human_env_cfg
from tests.test_human_reference import (
    metadata_env, observation_env,
    test_full_metadata_builder_uses_real_human_branch_with_synthetic_lower_plant as full_metadata_check,
)


def single(path, num_envs):
    return OrderedPolylineReference(human.reference_spec(path)['points_m'], num_envs, 'cpu')


def walk(ref, nail, points, step):
    head = points + nail
    phi = ref.update(head, nail, torch.full((len(nail),), step))
    return phi, ref.diagnose_ordered(head), ref.approach_coordinate(head), ref.guidance(head)


@pytest.mark.parametrize('mixed', human.MIXED_REFERENCE_IDS)
def test_each_world_reads_exactly_its_own_single_path_reader(mixed):
    first, second = mixed.split('+')
    ref = human.MixedPolylineReference(mixed, 4, 'cpu')
    assert ref.path_id.tolist() == [0, 1, 0, 1]
    readers = single(first, 4), single(second, 4)
    nail = torch.tensor([.5, 0., .1]).expand(4, -1)
    # Each world walks along its own path, so both readers see realistic motion.
    fractions = torch.linspace(0, .9, 80)
    for step, fraction in enumerate(fractions):
        points = torch.stack([readers[int(i)]._at_distance(fraction*readers[int(i)]._total_length)
                              for i in ref.path_id])
        got = walk(ref, nail, points, step)
        want = [walk(reader, nail, points, step) for reader in readers]
        for world, path in enumerate(ref.path_id.tolist()):
            assert got[0][world] == want[path][0][world]
            for got_part, want_part in zip(got[1], want[path][1]):
                torch.testing.assert_close(got_part[world], want_part[world])
            assert got[2][world] == want[path][2][world]
            torch.testing.assert_close(got[3][world], want[path][3][world])
    assert ref.peek().gt(.5).all()


@pytest.mark.parametrize('mixed', human.MIXED_REFERENCE_IDS)
def test_reset_places_each_world_at_its_own_start(mixed):
    env, _, writes = observation_env(mixed.split('+')[0])
    event = human_env_cfg(play=False, reference_id=mixed).events['reset_strike_route_joints']
    event.params['asset_cfg'].joint_ids = list(range(6))
    ids = torch.tensor([0, 1, 2])
    human.reset_human_joints(env, ids, **event.params)
    q = writes[-1][0]
    first, second = (torch.tensor(human.reference_spec(path)['start_q_rad']) for path in mixed.split('+'))
    torch.testing.assert_close(q, torch.stack((first, second, first)))


def test_task_identity_lists_both_paths_and_rejects_tampering():
    env = metadata_env('D22+D20')
    identity = human.human_metadata(env)
    assert task_id('D22+D20').endswith('D22+D20')
    assert identity == human.reference_identity('D22+D20')
    assert [path['reference_id'] for path in identity['paths']] == ['D22', 'D20']
    human.validate_human_identity({'human_reference': identity})
    corrupt = deepcopy(identity)
    corrupt['paths'][1]['data_sha256'] = '0'*64
    with pytest.raises(ValueError):
        human.validate_human_identity({'human_reference': corrupt})
    with pytest.raises(ValueError):
        human.path_ids('D22+U20')


@pytest.mark.parametrize('mixed', human.MIXED_REFERENCE_IDS)
def test_full_checkpoint_contract_builds_for_combined_task(monkeypatch, mixed):
    full_metadata_check(monkeypatch, mixed)


def test_identity_rejects_changed_assignment_or_missing_reset_wiring():
    env = metadata_env('D22+D20')
    env._strike_reference.path_id.zero_()
    with pytest.raises(ValueError):
        human.human_metadata(env)
    env = metadata_env('D22+D20')
    del env.cfg.events['sample_strike_route_signs']
    with pytest.raises(ValueError):
        human.human_metadata(env)


def test_forcing_one_path_makes_every_world_that_single_path():
    ref = human.MixedPolylineReference('U22+U20', 4, 'cpu')
    with pytest.raises(AttributeError):
        ref.apex_fraction
    ref.force_path('U20')
    assert ref.path_id.tolist() == [1, 1, 1, 1]
    assert ref.apex_fraction == human.reference_identity('U20')['apex_approach_fraction']
    assert torch.equal(ref._points, ref.readers[1]._points)
    with pytest.raises(ValueError):
        ref.force_path('D22')
