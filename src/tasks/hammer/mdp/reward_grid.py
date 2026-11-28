"""Reward-only grid event readers; physical onset and clocks stay shared."""
import torch

from src.tasks.hammer.mdp.spline_curriculum import AcceptedSplineStrikeReward
from src.tasks.hammer.mdp.spline_credit_deadline import CREDIT_EVENT_FIELDS, elapsed_contact_ticks
from src.tasks.hammer.mdp.rewards import FirstStrikeDeliveredRewardTerm


class RewardGridEvent(AcceptedSplineStrikeReward):
    """Keep accepted-event critic context even when the binary amount is zero.

    Manager weight stays one in every arm. Only the returned binary amount
    changes, so zero-weight pruning cannot remove the common event owner.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg,env)
        self.bonus = cfg.params['bonus']
        self.bonus_amount = cfg.params['bonus_amount']
        self.accepted = torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.paid = torch.zeros_like(self.accepted)
        if hasattr(env,'_reward_grid_event'):
            raise ValueError('only one reward grid event owner is allowed')
        env._reward_grid_event = self

    def reset(self, env_ids):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.accepted[ids] = False
        self.paid[ids] = False

    def __call__(self, env, robot_cfg, bonus, bonus_amount, width_m=.01):
        del robot_cfg
        if (bonus != self.bonus or bonus_amount != self.bonus_amount
                or width_m != .01 or env.step_dt != .02 or env.physics_dt != .00025):
            raise ValueError('reward grid event recipe or clocks differ')
        self.accepted |= self._accepted_onset(env,width_m)
        tracker = env._hammer_first_strike
        due = tracker.started & (elapsed_contact_ticks(env) >= 200) & ~self.paid
        eligible = tracker.started if bonus == 'physical_contact' else self.accepted
        self.paid |= due
        return (due & eligible).float() * bonus_amount / env.step_dt


def event_observation(env, *, field):
    """Common four-field accepted-event context, independent of bonus setting."""
    if field not in CREDIT_EVENT_FIELDS:
        raise ValueError('unknown reward grid event field')
    if not hasattr(env,'observation_manager'):
        return torch.zeros((env.num_envs,1),device=env.device)
    owner = getattr(env,'_reward_grid_event',None)
    if type(owner) is not RewardGridEvent:
        raise RuntimeError('reward grid observations require their exact event owner')
    elapsed = elapsed_contact_ticks(env)
    tracker = env._hammer_first_strike
    balance = (owner.accepted & ~owner.paid).float()
    onset = tracker._substep_count - elapsed
    period = round(env.step_dt/env.physics_dt)
    due = ((onset+200+period-1)//period)*period
    until = (due-tracker._substep_count).clamp_min(0).float()/800
    values = (tracker.started.float(),(elapsed.float()/800).clamp(0.,1.),
              balance,torch.where(balance > 0,until,0.))
    return values[CREDIT_EVENT_FIELDS.index(field)].unsqueeze(-1)


class RewardGridDeliveredImpulse(FirstStrikeDeliveredRewardTerm):
    """Pay full productive J50 in event units at the first boundary >=50ms."""
    def _consume(self, env):
        tracker = env._hammer_first_strike
        due = tracker.finalized & (elapsed_contact_ticks(env) >= 200) & ~self._paid
        self._paid |= due
        return tracker, due & tracker.productive

    def __call__(self, env, i_ref=1., saturate=False, **params):
        return super().__call__(env,i_ref=i_ref,saturate=saturate,**params)/env.step_dt
