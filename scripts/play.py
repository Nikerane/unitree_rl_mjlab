"""Script to play RL agent with RSL-RL."""

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.os import get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

from src.tasks.hammer.mdp.references import SingleStrikeReference
from src.tasks.hammer.mdp.ordered_reference import OrderedPolylineReference
from src.tasks.hammer.rl.impact_speed_wrapper import (
  configure_impact_speed_experiment,
  configure_impact_speed_controller,
  install_impact_speed_controller,
  wrap_impact_speed_env,
)


REFERENCE_LINE_COLOR = (230, 30, 15)
REFERENCE_LINE_WIDTH = 1.5
REFERENCE_LINE_POINTS = 65


class ReferenceLineViewer(ViserPlayViewer):
  """Viser playback with a thin, reset-aware commanded-reference overlay."""

  def __init__(self, *args, reference: SingleStrikeReference | OrderedPolylineReference, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self.reference = reference
    self._reference_line = None
    self._reference_segments: np.ndarray | None = None

  def _line_segments(self) -> np.ndarray:
    env_id = int(self._scene.env_idx)
    points = (
      self.reference.reference_polyline(env_id, REFERENCE_LINE_POINTS)
      .detach()
      .cpu()
      .numpy()
      .astype(np.float64)
    )
    offset = np.asarray(
      getattr(self._scene, "_scene_offset", np.zeros(3)), dtype=np.float64
    ).reshape(3)
    points += offset[None, :]
    return np.stack([points[:-1], points[1:]], axis=1).astype(np.float32)

  def setup(self) -> None:
    super().setup()
    segments = self._line_segments()
    self._reference_line = self._server.scene.add_line_segments(
      "/reference_path",
      points=segments,
      colors=REFERENCE_LINE_COLOR,
      line_width=REFERENCE_LINE_WIDTH,
    )
    self._reference_segments = segments.copy()
    with self._server.gui.add_folder("Reference"):
      toggle = self._server.gui.add_checkbox("Show reference path", True)

    @toggle.on_update
    def _(_event) -> None:
      self._reference_line.visible = toggle.value

  def refresh_reference_line(self) -> bool:
    """Refresh after a reset/env switch; return whether the geometry changed."""
    if self._reference_line is None:
      return False
    segments = self._line_segments()
    if self._reference_segments is not None and np.array_equal(
      segments, self._reference_segments
    ):
      return False
    self._reference_line.points = segments
    self._reference_segments = segments.copy()
    return True

  def sync_env_to_viewer(self) -> None:
    super().sync_env_to_viewer()
    self.refresh_reference_line()


def build_viser_play_viewer(env, policy, show_reference_line: bool):
  """Build the standard viewer or the hammer reference-overlay variant."""
  reference = getattr(env.unwrapped, "_strike_reference", None)
  if show_reference_line and isinstance(reference, (SingleStrikeReference, OrderedPolylineReference)):
    return ReferenceLineViewer(env, policy, reference=reference)
  return ViserPlayViewer(env, policy)


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  checkpoint_file: str | None = None
  motion_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  camera: int | str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  show_reference_line: bool = True
  """Show the commanded hammer reference as a thin red line in Viser playback."""
  no_terminations: bool = False
  """Disable all termination conditions (useful for viewing motions with dummy agents)."""
  speed_bounds: tuple[float, float] | None = None
  speed_cost: float | None = None
  speed_mode: Literal["policy", "external"] | None = None
  sampled_pd500: bool = False
  sampled_pd500_gain_mode: Literal["fixed", "variable"] = "fixed"

  # Internal flag used by demo script.
  _demo_mode: tyro.conf.Suppress[bool] = False


def run_play(task_id: str, cfg: PlayConfig):
  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  configure_impact_speed_experiment(
    env_cfg, bounds=cfg.speed_bounds, cost=cfg.speed_cost, mode=cfg.speed_mode
  )
  configure_impact_speed_controller(env_cfg, sampled_pd500=cfg.sampled_pd500, gain_mode=cfg.sampled_pd500_gain_mode)

  DUMMY_MODE = cfg.agent in {"zero", "random"}
  TRAINED_MODE = not DUMMY_MODE

  # Disable terminations if requested (useful for viewing motions).
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in env_cfg.commands and isinstance(
    env_cfg.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task and cfg._demo_mode:
    # Demo mode: use uniform sampling to see more diversity with num_envs > 1.
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.sampling_mode = "uniform"

  if is_tracking_task:
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    # Check for local motion file first (works for both dummy and trained modes).
    if cfg.motion_file is not None and Path(cfg.motion_file).exists():
      print(f"[INFO]: Using local motion file: {cfg.motion_file}")
      motion_cmd.motion_file = cfg.motion_file
    elif DUMMY_MODE:
      if not cfg.registry_name:
        raise ValueError(
          "Tracking tasks require either:\n"
          "  --motion-file /path/to/motion.npz (local file)\n"
          "  --registry-name your-org/motions/motion-name (download from WandB)"
        )
  log_dir: Path | None = None
  resume_path: Path | None = None
  if TRAINED_MODE:
    log_root_path = (Path("logs") / "rsl_rl" / agent_cfg.experiment_name).resolve()
    if cfg.checkpoint_file is not None:
      resume_path = Path(cfg.checkpoint_file)
      if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
      print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    else:
      if cfg.wandb_run_path is None:
        raise ValueError(
          "`wandb_run_path` is required when `checkpoint_file` is not provided."
        )
      resume_path, was_cached = get_wandb_checkpoint_path(
        log_root_path, Path(cfg.wandb_run_path)
      )
      # Extract run_id and checkpoint name from path for display.
      run_id = resume_path.parent.name
      checkpoint_name = resume_path.name
      cached_str = "cached" if was_cached else "downloaded"
      print(
        f"[INFO]: Loading checkpoint: {checkpoint_name} (run: {run_id}, {cached_str})"
      )
    log_dir = resume_path.parent

  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  render_mode = "rgb_array" if (TRAINED_MODE and cfg.video) else None
  if cfg.video and DUMMY_MODE:
    print(
      "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
    )
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
  install_impact_speed_controller(env, sampled_pd500=cfg.sampled_pd500, gain_mode=cfg.sampled_pd500_gain_mode)

  if TRAINED_MODE and cfg.video:
    print("[INFO] Recording videos during play")
    assert log_dir is not None  # log_dir is set in TRAINED_MODE block
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "play",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )

  env = wrap_impact_speed_env(env, clip_actions=agent_cfg.clip_actions)
  if DUMMY_MODE:
    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
    if cfg.agent == "zero":

      class PolicyZero:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return torch.zeros(action_shape, device=env.unwrapped.device)

      policy = PolicyZero()
    else:

      class PolicyRandom:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

      policy = PolicyRandom()
  else:
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    from scripts.z1_cmdp import configure_checkpoint_agent
    saved = torch.load(str(resume_path), map_location="cpu", weights_only=False)
    configure_checkpoint_agent(agent_cfg, (saved.get("infos") or {}).get("impact_speed_contract") or {})
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(
      str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device
    )
    policy = runner.get_inference_policy(device=device)

  # Handle "auto" viewer selection.
  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved_viewer = "native" if has_display else "viser"
    del has_display
  else:
    resolved_viewer = cfg.viewer

  if resolved_viewer == "native":
    NativeMujocoViewer(env, policy).run()
  elif resolved_viewer == "viser":
    build_viser_play_viewer(env, policy, cfg.show_reference_line).run()
  else:
    raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

  env.close()


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  import src.tasks

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  # Parse the rest of the arguments + allow overriding env_cfg and agent_cfg.
  agent_cfg = load_rl_cfg(chosen_task)

  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args, agent_cfg

  run_play(chosen_task, args)


if __name__ == "__main__":
  main()
