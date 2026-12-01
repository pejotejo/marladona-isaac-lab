from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from torch import Tensor

from . import signals as s
from .world import World


@dataclass(frozen=True)
class Metric:
    name: str
    fn: Callable[[World], Tensor]
    reduce: Literal["sum", "mean", "max", "min", "last", "any"]
    description: str = ""


DEFAULT_METRICS = (
    Metric("goals_for", s.goals_for, "sum"),
    Metric("goals_against", s.goals_against, "sum"),
    Metric("possession_team", s.has_ball, "mean"),
    Metric("possession_ego", s.ego_has_ball, "mean"),
    Metric("ball_gains", s.possession_gained, "sum"),
    Metric("ball_losses", s.possession_lost, "sum"),
    Metric("ball_progress_m", s.ball_progress, "sum"),
    Metric("ball_out", s.ball_out, "any"),
    Metric("time_to_first_touch_s", s.touch_time, "min", "Missing when the learner never owned the ball."),
    Metric("mean_ego_ball_dist_m", s.ego_ball_distance, "mean"),
)
