from dataclasses import dataclass
from math import pi

import torch


@dataclass(frozen=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True)
class Box:
    x: tuple[float, float]
    y: tuple[float, float]
    min_gap: float = 0.0


@dataclass(frozen=True)
class NearBall:
    minimum: float
    maximum: float
    angle: tuple[float, float] = (-pi, pi)
    min_gap: float = 0.0


@dataclass(frozen=True)
class NearRobot:
    team: str
    index: int
    minimum: float
    maximum: float
    angle: tuple[float, float] = (-pi, pi)
    min_gap: float = 0.0


Place = Point | Box | NearBall | NearRobot


def uniform(limits, like):
    lo, hi = limits
    if hi < lo:
        raise ValueError(f"Reversed sampling range {limits}")
    return torch.empty_like(like).uniform_(lo, hi)


def sample_place(place, size, ball=None, robots=None):
    if isinstance(place, (Point, Box)):
        x, y = ((place.x, place.x), (place.y, place.y)) if isinstance(place, Point) else (place.x, place.y)
        if min(*x, *y) < -1 or max(*x, *y) > 1:
            raise ValueError("Field coordinates must be in [-1, 1]")

        def draw(ids):
            return torch.stack([uniform(v, size[ids, 0]) for v in (x, y)], 1) * size[ids] / 2
    else:
        anchor = ball if isinstance(place, NearBall) else (robots or {}).get((place.team, place.index))
        if anchor is None or not 0 <= place.minimum <= place.maximum:
            raise ValueError(f"Invalid radius or unavailable spawn anchor: {place}")

        def draw(ids):
            r = uniform((place.minimum**2, place.maximum**2), size[ids, 0]).sqrt()
            angle = uniform(place.angle, r)
            return anchor[ids] + torch.stack((angle.cos(), angle.sin()), 1) * r[:, None]

    obstacles = [ball, *(robots or {}).values()] if ball is not None else []
    result = torch.empty_like(size)
    ids = torch.arange(len(size), device=size.device)
    for _ in range(64):
        sample = draw(ids)
        valid = (sample.abs() <= size[ids] / 2).all(dim=1)
        if getattr(place, "min_gap", 0):
            for other in obstacles:
                valid &= (sample - other[ids]).norm(dim=1) >= place.min_gap
        result[ids[valid]] = sample[valid]
        ids = ids[~valid]
        if not len(ids):
            return result
    raise ValueError(f"Cannot fit spawn region {place} with requested clearance")


def sample_spawn(scenario, size, slots):
    """Return ball metres, [N,2,T,3] poses, active mask and ball velocity."""
    from .scenario import IDLE

    ball = sample_place(scenario.ball, size)
    poses = size.new_zeros((len(size), 2, slots, 3))
    active = torch.zeros_like(poses[..., 0], dtype=torch.bool)
    robots = {}
    for team, roster in enumerate((scenario.own, scenario.opp)):
        if len(roster) > slots:
            raise ValueError(f"{scenario.name} exceeds {slots} robots per team")
        for index in range(slots):
            pose = poses[:, team, index]
            if index >= len(roster) or roster[index].control == IDLE:
                pose[:, 0] = (index - (slots - 1) / 2) * 0.45
                pose[:, 1] = (size[:, 1] / 2 + 0.65) * (1 if team else -1)
                continue
            robot = roster[index]
            xy = sample_place(robot.place, size, ball, robots)
            robots[("opp" if team else "own", index)] = xy
            delta = ball - xy
            pose[:, :2] = xy
            pose[:, 2] = (
                torch.atan2(delta[:, 1], delta[:, 0])
                if robot.yaw == "face_ball"
                else uniform(robot.yaw, size[:, 0])
            )
            active[:, team, index] = True
    speed = uniform(scenario.ball_speed, size[:, 0])
    angle = uniform(scenario.ball_heading, speed)
    return ball, poses, active, torch.stack((angle.cos(), angle.sin()), 1) * speed[:, None]
