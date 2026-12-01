"""Run paired counterfactual trajectories through the production midfield reward."""
from dataclasses import dataclass, replace
from math import pi

import torch
from soccer_eval.rewards import weighted_terms
from soccer_eval.signals import arrival_chance
from soccer_eval.world import World, last_owner

from .rewards import CONFIG, REWARDS


@dataclass
class Step:
    ball: tuple
    owner: int = -1  # 0 learner, 1 teammate, 2 opponent
    kick: tuple | None = None
    goal: int = 0
    timeout: bool = False
    yaw: float = 0.0


def worlds(a, b, opponents=((), ())):
    """Two matches per batch. Shorter paths hold their last position."""
    previous = None
    for i in range(max(len(a), len(b))):
        steps = [path[i] if i < len(path) else replace(path[-1], kick=None, goal=0, timeout=False)
                 for path in (a, b)]
        xy = torch.tensor([s.ball for s in steps], dtype=torch.float)
        pose = torch.zeros(2, 5, 3)
        pose[:, 0, :2] = xy
        pose[:, 0, 2] = torch.tensor([s.yaw for s in steps])
        own_active = torch.zeros(2, 5, dtype=torch.bool)
        own_active[:, 0] = True
        for row, path in enumerate((a, b)):
            receptions = [s for s in path if s.owner == 1]
            if receptions:
                own_active[row, 1] = True
                pose[row, 1, :2] = torch.tensor(next((s.ball for s in path[i:] if s.owner == 1),
                                                     receptions[-1].ball))
            if steps[row].owner != 0:
                pose[row, 0, :2] = torch.tensor(next(
                    (s.ball for s in reversed(path[:i + 1]) if s.owner == 0), path[0].ball
                ))
        opp = torch.zeros_like(pose)
        active = torch.zeros_like(own_active)
        for row, players in enumerate(opponents):
            if players:
                opp[row, :len(players), :2] = torch.tensor(players)
                active[row, :len(players)] = True
        team = torch.tensor([-1 if s.owner < 0 else int(s.owner == 2) for s in steps])
        slot = torch.tensor([-1 if s.owner < 0 else int(s.owner == 1) for s in steps])
        last = last_owner(team, slot, previous, torch.zeros(2, dtype=torch.bool))
        w = World(
            dt=0.1, t=torch.full((2,), i * 0.1), ball_pos=xy, ball_vel=torch.zeros_like(xy),
            own_pose=pose, own_vel=pose[..., :2] * 0, opp_pose=opp, opp_vel=opp[..., :2] * 0,
            own_active=own_active, opp_active=active, owner_team=team, owner_robot=slot,
            last_owner_team=last[0], last_owner_robot=last[1], goal=torch.tensor([s.goal for s in steps]),
            ball_in_field=(xy.abs() <= torch.tensor([3, 2])).all(1), field_length=torch.full((2,), 6.0),
            field_width=torch.full((2,), 4.0), goal_width=torch.ones(2), prev=previous,
            kicked=torch.tensor([s.kick is not None for s in steps]),
            kick_target=torch.tensor([s.kick or (0, 0) for s in steps], dtype=torch.float),
            timeout=torch.tensor([s.timeout for s in steps]),
        )
        yield w
        previous = replace(w, prev=None)


def scores(a, b, opponents=((), ())):
    total = torch.zeros(2)
    for i, world in enumerate(worlds(a, b, opponents)):
        live = torch.tensor([i < len(a), i < len(b)])
        total += live * sum(weighted_terms(REWARDS, world).values())
    return total.tolist()


def pass_path(start, target, end, owner, **kwargs):
    first = tuple(x + 0.1 * (y - x) for x, y in zip(start, target))
    return [Step(start, 0), Step(first, kick=target), Step(end, owner, **kwargs)]


def chances(a, b):
    world = next(worlds([Step((0, 0))], [Step((0, 0))], (a, b)))
    target = torch.tensor([[2.0, 0.0]] * 2)
    return arrival_chance(world.ball_pos, target, world.opp_pose[..., :2], world.opp_active,
                          torch.full((2,), 2.0), CONFIG).tolist()


def comparisons():
    start = (0, 0)
    forward = [Step((x, 0), 0) for x in (0, 0.5, 1, 1.5)]
    circle = [Step(xy, 0) for xy in (start, (0.25, 0.25), (0, 0.5), (-0.25, 0.25), start)]
    yield "Carry upfield / circle", *scores(forward, circle)

    block = ((0.6, 0), (1.0, 0.15), (1.5, -0.1))
    backward = pass_path(start, (-0.35, 0), (-0.35, 0), 1)
    into_block = pass_path(start, (2, 0), (0.6, 0), 2)
    yield "Back pass / three defenders", *scores(backward, into_block, (block, block))

    keep = pass_path((0, 1.6), (0.4, 1.6), (0.4, 1.6), 1)
    out = pass_path((0, 1.6), (0.4, 2.0), (0.5, 2.1), -1)
    for name, defenders in (("empty", ()), ("crowded", block)):
        yield f"Keep in / out ({name})", *scores(keep, out, (defenders, defenders))

    gap = ((0.75, 0.65), (0.75, -0.65))
    breakthrough = pass_path(start, (1.8, 0), (1.8, 0), 1)
    pingpong = [Step(start, 0)]
    for _ in range(3):
        pingpong.extend([Step((0, 0.09), kick=(0, 0.5)), Step((0, 0.5), 1),
                         Step((0, 0.2)), Step(start, 0)])
    yield "Break defence / ping-pong", *scores(breakthrough, pingpong, (gap, gap))

    yield "Lane past one / past two (p)", *chances(((0.5, 0.25),), ((0.5, 0.25), (1, 0.25)))
    yield "Five wide / one on line (p)", *chances(tuple((0.3 * i, 1.5) for i in range(5)), ((0.6, 0),))

    corner = (-2.7, 1.7)
    carry = [Step(corner, 0, yaw=pi), Step(corner, 0), Step((-2.2, 1.7), 0), Step((-1.7, 1.5), 0)]
    toward_own = pass_path(corner, (-3, 0), (-3.05, 0), -1, goal=-1)
    corner_out = pass_path(corner, (-3, 1.7), (-3.05, 1.7), -1)
    for path in (toward_own, corner_out):
        path[0].yaw = pi
    yield "Turn and carry / own goal", *scores(carry, toward_own)
    yield "Turn and carry / corner out", *scores(carry, corner_out)


def main():
    rows = list(comparisons())
    print(f"{'Pair':32} {'A':>8} {'B':>8}  Expected  Result")
    for pair, a, b in rows:
        print(f"{pair:32} {a:8.3f} {b:8.3f}  A > B     {'PASS' if a > b else 'FAIL'}")
    if any(a <= b for _, a, b in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
