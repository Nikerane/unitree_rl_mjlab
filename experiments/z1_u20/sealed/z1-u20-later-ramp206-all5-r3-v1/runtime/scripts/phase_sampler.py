"""Uniform sampling over every eligible U20 physics frame."""
import torch


class UniformFrames:
    def __init__(self, frames, seed, device):
        self.frames = frames
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.device = device

    def sample(self, count):
        return torch.randint(self.frames, (count,), generator=self.generator, device=self.device)


class HalfZeroFrames(UniformFrames):
    """Half the resets explicitly use phase zero; the uniform branch includes zero."""
    def sample(self, count):
        frames = super().sample(count)
        zero = torch.rand(count, generator=self.generator, device=self.device) < .5
        return frames.masked_fill(zero, 0)
