"""Opt-in timing of U22 guidance. The ordered reader still owns geometric progress."""

import torch

MODES = ('path', 'fixed', 'adaptive')
DURATION_S = .54
TERMINAL_SPEED_MPS = 1.1
MIN_CLOCK_RATE = .85
MAX_CLOCK_RATE = 1.12


def timing_identity(mode):
    if mode not in MODES:
        raise ValueError('unknown U22 timing mode')
    return dict(mode=mode, scope='precontact_reference_guidance',
                nominal_duration_s=DURATION_S, nominal_terminal_speed_mps=TERMINAL_SPEED_MPS,
                adaptive_clock_rate=[MIN_CLOCK_RATE, MAX_CLOCK_RATE],
                adaptive_action='speed_selector_after_goal_latches')


def nominal_distance(time_s, length_m):
    phase = (time_s / DURATION_S).clamp(0., 1.)
    end_slope = TERMINAL_SPEED_MPS * DURATION_S
    return ((3 * length_m - end_slope) + (end_slope - 2 * length_m) * phase) * phase.square()


class U22ReferenceClock:
    def __init__(self, env, mode):
        self.identity = timing_identity(mode)
        self.mode = mode
        self.time_s = torch.zeros(env.num_envs, device=env.device)
        self.dt = env.step_dt
        self.last_rate = torch.ones_like(self.time_s)

    def reset(self, env_ids):
        ids = slice(None) if env_ids is None else env_ids
        self.time_s[ids] = 0.
        self.last_rate[ids] = 1.

    def advance(self, action, default_rate):
        rate = MIN_CLOCK_RATE + (MAX_CLOCK_RATE - MIN_CLOCK_RATE) * (action.clamp(-1., 1.) + 1.) / 2.
        rate = torch.where(default_rate, 1., rate)
        self.last_rate.copy_(rate)
        self.time_s.add_(rate * self.dt).clamp_max_(DURATION_S)

    def phase(self, env, ref):
        time_s = self.time_s if self.mode == 'adaptive' else env.episode_length_buf * self.dt
        return nominal_distance(time_s, ref._approach_length) / ref._total_length


def install_u22_timing(env, mode):
    if getattr(env, '_u22_reference_clock', None) is not None:
        raise ValueError('U22 timing already installed')
    clock = env._u22_reference_clock = U22ReferenceClock(env, mode)
    if mode == 'adaptive':
        term = env.action_manager.get_term('strike_speed')
        native = term.process_actions

        def process(actions):
            default_rate = term.state.pending.bool() | env._hammer_first_strike.started
            clock.advance(actions[:, 0], default_rate)
            return native(actions)

        term.process_actions = process
    return clock
