from dataclasses import dataclass

import torch
from torch import Tensor

from .signals import passing_lane


@dataclass
class Command:
    target: Tensor
    facing: Tensor  # desired yaw in the team's frame
    max_speed: Tensor  # m/s
    kick_target: Tensor | None = None
    kick_strength: float = 1.0
    kick_request: bool | Tensor = False  # Simulator starts kicks on rising edges with positive strength.


def still(world, index):
    pose = world.own_pose[:, index]
    return Command(pose[:, :2], pose[:, 2], torch.zeros_like(world.t))


def passive_defender(world, index, depth=-0.65, speed=0.20):
    """Shuffle across a defensive line while watching the ball."""
    cmd = chase(world, index, speed)
    cmd.target = torch.stack((depth * world.field_length / 2, world.ball_pos[:, 1] * 0.6), dim=1)
    return cmd


def go_to(world, index, target, speed):
    delta = target - world.own_pose[:, index, :2]
    speed = torch.as_tensor(speed, device=world.t.device).expand_as(world.t)
    return Command(target, torch.atan2(delta[:, 1], delta[:, 0]), speed)


def chase(world, index, speed):
    return go_to(world, index, world.ball_pos, speed)


def wander(world, index, seed, period=3.0, speed=0.25, notice_radius=0.45):
    # Integer hash of (episode seed, waypoint, axis). No per-step RNG.
    step = (world.t / period).floor().long()
    key = step + torch.as_tensor(seed, device=step.device).long()
    coords = []
    for axis in (0, 1):
        h = (key * 2 + axis) * 2654435761
        h = ((h ^ (h >> 16)) * 2246822519) & 0xffffffff
        coords.append(((h ^ (h >> 13)) / 2**32) - 0.5)
    waypoint = torch.stack((coords[0] * world.field_length, coords[1] * world.field_width), 1)
    near = (world.own_pose[:, index, :2] - world.ball_pos).norm(dim=1) < notice_radius
    return go_to(world, index, torch.where(near[:, None], world.ball_pos, waypoint), speed)


def kick_pulse(world):
    # The simulator latches an attempt. Release between requests so it can re-arm.
    return (world.t / world.dt).round().long() % 8 == 0


def attacker(world, index, speed, shoot_distance, start_after=0.0):
    goal = torch.stack((world.field_length / 2, torch.zeros_like(world.t)), dim=1)
    to_goal = goal - world.ball_pos
    distance = to_goal.norm(dim=1)
    # Aim through the ball to keep moving on contact.
    target = world.ball_pos + 0.4 * to_goal / distance[:, None].clamp_min(0.01)
    cmd = go_to(world, index, target, speed)
    ready = world.t >= start_after
    cmd.max_speed = torch.where(ready, cmd.max_speed, 0.0)
    cmd.kick_target = goal
    cmd.kick_request = ready & (distance <= shoot_distance) & kick_pulse(world)
    return cmd


def carrier(world, index, speed, heading, pass_after, min_lane=0.0):
    heading = torch.as_tensor(heading, device=world.t.device).expand_as(world.t)
    direction = torch.stack((heading.cos(), heading.sin()), dim=1)
    cmd = go_to(world, index, world.ball_pos + 0.45 * direction, speed)
    received = (world.last_owner_team == 0) & (world.last_owner_robot == 0)
    cmd.max_speed = torch.where(received, 0.0, cmd.max_speed)
    cmd.kick_target = world.own_pose[:, 0, :2]
    in_reach = (world.ball_pos - world.own_pose[:, index, :2]).norm(dim=1) < 0.35
    cmd.kick_request = ~received & (world.t >= pass_after) & (passing_lane(world) >= min_lane) & in_reach & kick_pulse(world)
    return cmd


def command_actions(command, world, index, limits):
    pose = world.own_pose[:, index]
    delta = command.target - pose[:, :2]
    velocity = delta / delta.norm(dim=1, keepdim=True).clamp_min(1.0)
    velocity = velocity * command.max_speed[:, None]
    yaw = pose[:, 2]
    vx, vy = velocity.unbind(1)
    forward = yaw.cos() * vx + yaw.sin() * vy
    lateral = -yaw.sin() * vx + yaw.cos() * vy
    actions = pose.new_zeros((len(yaw), 7))
    actions[:, 0] = forward / torch.where(forward >= 0, limits[0][0], -limits[0][1])
    actions[:, 1] = lateral / limits[1][0]
    error = command.facing - yaw
    actions[:, 2] = torch.atan2(error.sin(), error.cos()) / limits[2][0]
    if command.kick_target is not None:
        actions[:, 3] = command.kick_request
        size = torch.stack((world.field_length, world.field_width), 1)
        actions[:, 4:6] = -2 * command.kick_target / size
        actions[:, 6] = command.kick_strength
    return actions.clamp_(-1.0, 1.0)
