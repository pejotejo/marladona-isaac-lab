from collections.abc import Callable
from dataclasses import dataclass, field
from math import pi
from pathlib import Path
from typing import Literal

from .metrics import Metric
from .rewards import Reward
from .spawn import Place

LEARNER = "learner"
IDLE = "idle"


@dataclass(frozen=True)
class Bot:
    role: Literal["player", "keeper"]


@dataclass(init=False)
class Scripted:
    fn: Callable
    params: dict

    def __init__(self, fn, **params):
        self.fn = fn
        self.params = params


@dataclass
class Checkpoint:
    path: Path | str


@dataclass
class Robot:
    place: Place
    yaw: tuple[float, float] | str = "face_ball"
    control: str | Bot | Scripted | Checkpoint = LEARNER


@dataclass(eq=False)
class Scenario:
    name: str
    ball: Place
    own: list[Robot]
    opp: list[Robot]
    ball_speed: tuple[float, float] = (0.0, 0.0)
    ball_heading: tuple[float, float] = (-pi, pi)
    duration_s: float = 20.0
    end_on: tuple[str, ...] = ("goal", "ball_out")

    def __post_init__(self):
        if (
            not self.own
            or self.own[0].control != LEARNER
            or any(r.control == LEARNER for r in [*self.own[1:], *self.opp])
        ):
            raise ValueError("Exactly own[0] must be the learner")


@dataclass
class Stage:
    scenarios: dict[Scenario, float]
    until_iteration: int | None = None


@dataclass
class Curriculum:
    stages: list[Stage]

    def index(self, iteration):
        return next(
            i
            for i, stage in enumerate(self.stages)
            if stage.until_iteration is None or iteration < stage.until_iteration
        )


@dataclass
class FastSAC:
    overrides: dict = field(default_factory=dict)


@dataclass
class PolicySpec:
    name: str
    algorithm: FastSAC
    rewards: list[Reward]
    train: Curriculum
    eval: list[Scenario]
    metrics: list[Metric] = field(default_factory=list)
    field_level: tuple[int, int] = (3, 3)
    num_envs: int = 1024

    def __post_init__(self):
        train = {s for stage in self.train.stages for s in stage.scenarios}
        names = [s.name for s in [*train, *self.eval]]
        if len(names) != len(set(names)):
            raise ValueError("Distinct training and evaluation scenarios require unique names")
