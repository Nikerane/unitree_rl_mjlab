"""Opt-in actor lookahead ablation on the archived U22 path recipe."""

import json

import torch

MODES = ('lookahead-off', 'lookahead-and-progress-off', 'progress-off')
MARKER = 'u22_lookahead_ablation'


def identity(mode):
    if mode not in MODES:
        raise ValueError('unknown U22 lookahead ablation')
    masked = mode != 'progress-off'
    return dict(mode=mode, actor_mask='normalized_strike_ref_error' if masked else 'none',
                actor_columns=[31, 32, 33] if masked else [],
                progress_weight=1. if mode == 'lookahead-off' else 0.)


def install(runner, mode):
    env = runner.env.unwrapped
    clock = getattr(env, '_u22_reference_clock', None)
    if (clock is None or clock.mode != 'path' or env._strike_reference.reference_id != 'U22'
            or getattr(env, MARKER, None) is not None):
        raise ValueError('ablation requires the original U22 path timing')
    manager = env.observation_manager
    for group in ('actor', 'critic'):
        names = tuple(manager.active_terms[group])
        widths = manager.group_obs_term_dim[group]
        start = names.index('strike_ref_error')
        if (names[start - 1] != 'strike_phase'
                or tuple(widths[start - 1:start + 1]) != ((1,), (3,))
                or sum(w[0] for w in widths[:start]) != 31):
            raise ValueError('lookahead observation layout differs')
    treatment = identity(mode)
    configured = env.cfg.rewards['spline_progress']
    live = env.reward_manager.get_term_cfg('spline_progress')
    if configured.weight != 1. or live.weight != 1.:
        raise ValueError('expected the baseline progress reward before installation')
    configured.weight = live.weight = treatment['progress_weight']
    setattr(env, MARKER, treatment)
    runner.alg.actor.obs_normalizer.mask_lookahead = bool(treatment['actor_columns'])


def verify_initialization(output, control, mode):
    treatment = identity(mode)
    actual = json.loads((output / 'initial-state.json').read_text())
    expected = json.loads((control / 'initial-state.json').read_text())
    if actual['cell'].pop(MARKER) != treatment or actual['contract'].pop(MARKER) != treatment:
        raise ValueError('checkpoint/recipe lookahead identity differs')
    progress = actual['contract']['reward_profile']['terms']['spline_progress']
    if progress['weight'] != treatment['progress_weight']:
        raise ValueError('unexpected live progress weight')
    progress['weight'] = 1.
    # A one-update smoke uses the production world count and first observations.
    if actual['cell']['scope'] == 'smoke':
        expected['cell'].update(updates=1, scope='smoke')
    if actual != expected:
        raise ValueError('U22 ablation initialization differs from the same-seed path control')

    recipe = json.loads((output / 'recipe.json').read_text())
    control_recipe = json.loads((control / 'recipe.json').read_text())
    if recipe['cell'].pop(MARKER) != treatment or recipe['reward_weights']['spline_progress'] != treatment['progress_weight']:
        raise ValueError('unexpected configured lookahead recipe')
    recipe['reward_weights']['spline_progress'] = 1.
    recipe['changed'] = control_recipe['changed']
    if recipe['cell']['scope'] == 'smoke':
        control_recipe['cell'].update(updates=1, scope='smoke')
        control_recipe['agent']['max_iterations'] = 1
    if recipe != control_recipe:
        raise ValueError('U22 ablation recipe differs from the same-seed path control')


def verify_actor_mask(actor, critic, obs):
    """Check the actor's lookahead input and exported normalizer."""
    normalizer = actor.obs_normalizer
    raw = obs['actor'][:4].clone()
    raw[:, 30] = torch.arange(len(raw), dtype=raw.dtype, device=raw.device) / 4.
    raw[:, 31:34] = .5
    normalized = normalizer(raw)
    expected = torch.cat((normalizer.physical(raw[:, :40]), raw[:, 40:]), dim=-1)
    torch.testing.assert_close(normalized[:, :31], expected[:, :31], rtol=0., atol=0.)
    torch.testing.assert_close(normalized[:, 34:], expected[:, 34:], rtol=0., atol=0.)
    if not torch.count_nonzero(expected[:, 31:34]):
        raise ValueError('lookahead probe must include a nonzero vector')
    if normalizer.mask_lookahead:
        if torch.count_nonzero(normalized[:, 31:34]):
            raise ValueError('actor lookahead vector was not masked')
    else:
        torch.testing.assert_close(normalized, expected, rtol=0., atol=0.)
    if critic.obs_normalizer.mask_lookahead:
        raise ValueError('critic lookahead was masked')
    torch.testing.assert_close(torch.jit.script(normalizer)(raw), normalized, rtol=0., atol=0.)
