from dataclasses import dataclass, fields, replace
from math import pi

import torch
from torch import Tensor


def rotate_pose(pose):
    yaw = torch.remainder(pose[..., 2], 2 * pi) - pi
    return torch.cat((-pose[..., :2], yaw[..., None]), dim=-1)


def last_owner(team, robot, previous, reset):
    if previous is None:
        return team, robot
    update = (team >= 0) | reset
    return (
        torch.where(update, team, previous.last_owner_team),
        torch.where(update, robot, previous.last_owner_robot),
    )


@dataclass
class World:
    dt: float
    t: Tensor
    ball_pos: Tensor
    ball_vel: Tensor
    own_pose: Tensor
    own_vel: Tensor
    opp_pose: Tensor
    opp_vel: Tensor
    own_active: Tensor
    opp_active: Tensor
    owner_team: Tensor
    owner_robot: Tensor
    last_owner_team: Tensor
    last_owner_robot: Tensor
    goal: Tensor
    ball_in_field: Tensor
    field_length: Tensor
    field_width: Tensor
    goal_width: Tensor
    prev: "World | None" = None
    kicked: Tensor | None = None
    kick_target: Tensor | None = None
    kick_origin: Tensor | None = None
    kick_opponents: Tensor | None = None
    timeout: Tensor | None = None

    def mirrored(self):
        return replace(
            self,
            ball_pos=-self.ball_pos,
            ball_vel=-self.ball_vel,
            kick_target=-self.kick_target if self.kick_target is not None else None,
            kick_origin=-self.kick_origin if self.kick_origin is not None else None,
            kick_opponents=-self.kick_opponents if self.kick_opponents is not None else None,
            own_pose=rotate_pose(self.opp_pose),
            opp_pose=rotate_pose(self.own_pose),
            own_vel=-self.opp_vel,
            opp_vel=-self.own_vel,
            own_active=self.opp_active,
            opp_active=self.own_active,
            owner_team=torch.where(self.owner_team < 0, -1, 1 - self.owner_team),
            last_owner_team=torch.where(self.last_owner_team < 0, -1, 1 - self.last_owner_team),
            goal=-self.goal,
            prev=self.prev.mirrored() if self.prev else None,
        )

    def select(self, ids):
        values = {f.name: value[ids] for f in fields(self)
                  if isinstance(value := getattr(self, f.name), Tensor)}
        return World(self.dt, **values, prev=self.prev.select(ids) if self.prev else None)
