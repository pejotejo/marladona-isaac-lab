import gymnasium as gym
import torch
from isaaclab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab_marl.tasks.soccer.soccer_fast_sac_env_cfg import SoccerFastSACEnvCfg
from rsl_marl.algorithms.fast_sac.fast_sac_env import FastSACEnv

from ..signals import EVENTS
from ..spawn import sample_spawn
from ..world import World, last_owner, rotate_pose
from .control import Controllers


def snapshot(env, previous=None):
    data, ball = env.env_data, env.ball
    # Simulator awards blue a goal at negative x. Rotate the physical field by pi.
    pose = rotate_pose(env.agents.base_pose_w)
    vel = -env.agents.base_lin_vel_w.reshape(*pose.shape[:-1], 2)
    owner = ball.owning_team.clone()
    robot = torch.where(owner >= 0, ball.owning_player, -1)
    if previous is None:
        previous = env.init_pos_manager.terminal
    team_last, robot_last = last_owner(owner, robot, previous, env.episode_length_buf == 0)
    return World(
        env.step_dt,
        env.episode_length_buf * env.step_dt,
        -ball.base_pos_w,
        -ball.base_lin_vel_w,
        pose[:, 0],
        vel[:, 0],
        pose[:, 1],
        vel[:, 1],
        env.init_pos_manager.active[:, 0].clone(),
        env.init_pos_manager.active[:, 1].clone(),
        owner,
        robot,
        team_last,
        robot_last,
        ball.goal_status.clone(),
        ball.ball_inside_field.clone(),
        data.field_length.clone(),
        torch.full_like(data.field_length, data.field_width),
        data.goal_width.clone(),
    )


class MatchScenarios:
    def __init__(self, env, policy, stages, controllers):
        self.env = env
        self.policy = policy
        self.stages = stages
        self.scenarios = list(dict.fromkeys(s for stage in stages for s in stage.scenarios))
        self.stage = 0
        self.previous = None
        self.terminal = None
        self.last_step = -1
        self.names = ("duration", *EVENTS)
        self.ids = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.controllers = controllers
        self.memory = {}  # Reward state: per-match tensors, zeroed at reset.
        self.weights = []
        for stage in stages:
            self.weights.append(
                torch.tensor(
                    [stage.scenarios.get(s, 0.0) for s in self.scenarios],
                    dtype=torch.float,
                    device=env.device,
                )
            )
        self.duration = torch.tensor([s.duration_s for s in self.scenarios], device=env.device)
        self.end_on = {
            key: torch.tensor([key in s.end_on for s in self.scenarios], device=env.device)
            for key in EVENTS
        }
        shape = env.agents.base_pose_w
        self.blue_default_pos = torch.zeros_like(shape[:, 0])
        self.red_default_pos = torch.zeros_like(shape[:, 1])
        self.ball_default_pos = torch.zeros_like(env.ball.base_pos_w)
        self.velocity = self.ball_default_pos.new_zeros((env.num_envs, 6))
        self.active = torch.ones_like(env.env_data.active)
        self.kicked = torch.zeros_like(self.ids, dtype=torch.bool)
        self.kick_target = torch.zeros_like(self.ball_default_pos)
        self.kick_origin = torch.zeros_like(self.ball_default_pos)
        self.kick_opponents = torch.zeros_like(shape[:, 1, :, :2])
        self.motion = env.action_manager.get_term("motion")
        self.motion.on_kick = self.record_kick
        self.trace = {}

    def record_kick(self, env_ids, agent_ids, targets):
        learner = agent_ids == 0
        ids = env_ids[learner]
        data = self.env.env_data
        length = data.field_length[ids]
        self.kicked[ids] = True
        size = torch.stack((length, torch.full_like(length, data.field_width)), 1)
        self.kick_target[ids] = -targets[learner] * size / 2
        self.kick_origin[ids] = -self.env.ball.base_pos_w[ids]
        self.kick_opponents[ids] = -self.env.agents.base_pose_w[ids, 1, :, :2]

    def re_sample_init_pos(self, env_ids):
        if not len(env_ids):
            return
        for value in self.memory.values():
            value[env_ids] = 0
        selection = torch.multinomial(self.weights[self.stage], len(env_ids), replacement=True)
        self.ids[env_ids] = selection
        data = self.env.env_data
        for j, scenario in enumerate(self.scenarios):
            ids = env_ids[selection == j]
            if not len(ids):
                continue
            length = data.field_length[ids]
            self.controllers.sample(ids, scenario)
            size = torch.stack((length, torch.full_like(length, data.field_width)), 1)
            ball, poses, active, velocity = sample_spawn(scenario, size, data.num_agents_per_team)
            self.ball_default_pos[ids] = -2 * ball / size
            poses[..., :2] *= -2 / size[:, None, None, :]
            # Agents.reset adds pi to every yaw, exactly the required rotation.
            self.blue_default_pos[ids], self.red_default_pos[ids] = poses.unbind(1)
            self.velocity[ids, :2] = -velocity
            self.active[ids] = active

    def capture(self):
        env = self.env
        if self.last_step != env.common_step_counter:
            world = snapshot(env, self.previous)
            world.prev = self.previous
            world.goal = torch.where(world.goal == world.prev.goal, 0, world.goal)
            self.terminal = world
            self.last_step = env.common_step_counter
            world.kicked = self.kicked.clone()
            world.kick_target = self.kick_target.clone()
            world.kick_origin = self.kick_origin.clone()
            world.kick_opponents = self.kick_opponents.clone()
            self.timeout = world.timeout = world.t + 1e-6 >= self.duration[self.ids]
            self.terms, self.diagnostics = self.policy.reward(world, self.memory)
            learner_owns = (world.owner_team == 0) & (world.owner_robot == 0)
            self.trace = {  # The learner's turn this step, for replays.
                "turn_requested": self.motion.requested_turn[:, 0].clone(),
                "turn_applied": self.motion.applied_turn[:, 0].clone(),
                "kick_control": self.motion.kick_controlled[:, 0].clone(),
                "kick_request": self.motion.kick_requested[:, 0].clone(),
                "strike": world.kicked,
                "touch": learner_owns & ~((world.prev.owner_team == 0) & (world.prev.owner_robot == 0)),
            }
            self.reason = torch.zeros_like(self.ids)
            for i, (name, fn) in enumerate(EVENTS.items(), 1):
                hit = self.end_on[name][self.ids] & fn(world)
                self.reason = torch.where(hit & (self.reason == 0), i, self.reason)
        return self


def reset_velocity(env, env_ids):
    matches = env.init_pos_manager
    env.ball.asset.write_root_com_velocity_to_sim_index(
        root_velocity=matches.velocity[env_ids], env_ids=env_ids
    )


def reward_term(env, name):
    values = env.init_pos_manager.capture().terms[name]
    result = values.new_zeros((env.num_envs, env.env_data.num_agents_per_env))
    # Isaac Lab integrates rates by dt. Policy terms are already per transition.
    result[:, 0] = values / env.step_dt
    return result.flatten()


def scenario_done(env):
    return env.init_pos_manager.capture().reason != 0


def scenario_timeout(env):
    return env.init_pos_manager.capture().timeout


FIELD_MARGIN = 0.25  # Robot centres may walk this far past the painted lines, no further.


class ScenarioEnv(FastSACEnv):
    def __init__(self, policy, stages, count, seed, device, checkpoints=None, partners=(), evaluated=None):
        cfg = SoccerFastSACEnvCfg(team_size=policy.team_size)
        cfg.seed = seed
        cfg.scene.num_envs = count
        cfg.sim.device = device
        cfg.soccer_game.level_settings = [list(policy.field_level)]
        terrain = cfg.scene.terrain.terrain_generator
        terrain.num_rows = 1
        terrain.sub_terrains["soccer_field"].level_settings = cfg.soccer_game.level_settings
        terrain.curriculum = False
        cfg.curriculum.terrain_levels = None
        cfg.defer_ball_border_reset = True
        cfg.soccer_game.agents.field_margin = FIELD_MARGIN
        cfg.events.scenario_spawn = EventTermCfg(func=reset_velocity, mode="reset")
        cfg.rewards = {
            name: RewardTermCfg(func=reward_term, weight=1.0, params={"name": name})
            for name in policy.reward.weights
        }
        cfg.terminations = {
            "event": TerminationTermCfg(func=scenario_done),
            "duration": TerminationTermCfg(func=scenario_timeout, time_out=True),
        }
        raw = gym.make("Isaac-Soccer-FastSAC-v0", cfg=cfg)
        controllers = Controllers(self, seed, checkpoints, partners, evaluated)
        super().__init__(raw, other_actions=controllers)
        self.matches = MatchScenarios(self.unwrapped, policy, stages, controllers)
        self.unwrapped.init_pos_manager = self.matches

    def step(self, actions):
        self.matches.kicked.zero_()
        self.matches.previous = snapshot(self.unwrapped)
        return super().step(actions)
