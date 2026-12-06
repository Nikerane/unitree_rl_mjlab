"""Per-world reference time for U20. Physical control and contact clocks are separate."""
import torch


class ReferenceClock:
    def __init__(self, mode, size, device, intervals, apex):
        self.mode = mode
        self.intervals = intervals
        self.apex = apex
        self.step = torch.zeros(size, device=device)
        self.rate = torch.ones_like(self.step)
        self.desired = self.rate.clone()
        self.mean_rate = self.rate.clone()
        self.action = torch.zeros_like(self.step)
        self.slew_offsets = .01 * torch.arange(1, 11, device=device, dtype=self.step.dtype)
        self.progress = torch.zeros_like(self.step)

    def advance(self, action):
        self.action = action.detach().clone()
        if self.mode == "learned":
            desired = torch.exp2(action.clamp(-1., 1.))
        elif self.mode == "mixed":
            desired = torch.where(self.step < self.apex, .5, 1.)
        else:
            desired = torch.full_like(self.step, .5 if self.mode == "half" else 1.)
        # Ten consecutive 2 ms solves at 5 rate units/second; integrate every rate.
        # Startup at genuine phase zero applies the requested rate for the entire control.
        difference = (desired - self.rate)[:, None]
        rates = self.rate[:, None] + difference.sign() * difference.abs().minimum(self.slew_offsets)
        rates = torch.where(self.step[:, None] == 0., desired[:, None], rates)
        self.rate = rates[:, -1]
        self.mean_rate = rates.mean(dim=1)
        self.desired = desired
        end = (self.step + self.mean_rate).clamp_max(self.intervals)
        self.progress = (end - self.step) / self.intervals
        self.step = end

    def reset(self, ids):
        self.step[ids] = 0.
        self.rate[ids] = 1.
        self.desired[ids] = 1.
        self.mean_rate[ids] = 1.
        self.action[ids] = 0.
        self.progress[ids] = 0.


def expand_fixture(state, network, name):
    """Preserve old network outputs, inserting a zero-weight input for reference rate."""
    result = state.copy()
    for key, value in state.items():
        dest = network.state_dict()[key]
        if dest.shape == value.shape:
            continue
        if key == "mlp.0.weight":
            index = 55 if name == "actor" else 56
        elif key.startswith("obs_normalizer.") and value.ndim == 2:
            index = 54 if name == "actor" else 55
        else:
            raise ValueError(f"Unexpected fixture shape change in {key}")
        assert dest.shape == (value.shape[0], value.shape[1] + 1)
        result[key] = torch.cat((value[:, :index], dest[:, index:index+1].to(value), value[:, index:]), dim=1)
    return result
