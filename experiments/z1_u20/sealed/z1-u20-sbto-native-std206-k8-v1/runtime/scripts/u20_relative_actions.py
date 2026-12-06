"""Bound each joint-position target relative to the measured start-of-control q."""
import math
import torch


class RelativeTargets:
    def __init__(self, mapping, radius_deg, device):
        if radius_deg not in (3.6, 7.2):
            raise ValueError("Choose a qualified target radius in degrees")
        self.radius = math.radians(radius_deg)
        self.offset = torch.as_tensor(mapping.offset_rad, device=device, dtype=torch.float32)
        self.scale = torch.as_tensor(mapping.scale_rad, device=device, dtype=torch.float32)
        limits = torch.as_tensor(mapping.command_bounds_rad, device=device, dtype=torch.float32)
        self.lower, self.upper = limits.unbind(dim=1)

    def convert(self, actual_q, raw_actions):
        """Return normalized absolute motor commands, targets, and ideal pre-limit targets."""
        ideal = actual_q + self.radius * raw_actions.clamp(-1., 1.)
        target = ideal.clamp(min=self.lower, max=self.upper)
        motor_command = ((target - self.offset)/self.scale).clamp(-1., 1.)
        return motor_command, target, ideal

    def metadata(self):
        return dict(version="u20_measured_q_relative_v1", radius_deg=round(math.degrees(self.radius), 1),
                    radius_rad=self.radius, raw_components=list(range(6)),
                    center="measured_joint_position_immediately_before_20ms_control",
                    order="q_start + radius * clip(raw,-1,1), then clamp to mechanical joint limits",
                    issued_channel="existing_normalized_absolute_joint_position_motor_command",
                    previous_action_observation="existing_absolute_motor_command",
                    out_of_bounds_recovery="closest admissible target if measured q lies outside both bounds",
                    joint_speed_measurement="independent 2ms substep actual speed")
