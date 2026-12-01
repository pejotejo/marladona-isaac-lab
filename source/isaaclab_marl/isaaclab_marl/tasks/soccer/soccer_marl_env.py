# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Modifications copyright (c) 2025 Zichong Li, ETH Zurich

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np
import torch
from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv
from isaaclab.managers import CommandManager, CurriculumManager, TerminationManager

from isaaclab_marl.assets.agents import Agents
from isaaclab_marl.assets.env_data import EnvData
from isaaclab_marl.assets.soccer_ball import SoccerBall
from isaaclab_marl.managers.init_pos_manager import InitPosManager
from isaaclab_marl.managers.ma_action_manager import MultiAgentActionManager
from isaaclab_marl.managers.ma_observation_manager import MultiAgentObservationManager
from isaaclab_marl.managers.ma_reward_manager import MultiAgentRewardManager

if TYPE_CHECKING:
    from .soccer_marl_env_cfg import SoccerMARLEnvCfg


class SoccerMARLEnv(ManagerBasedRLEnv):
    cfg: SoccerMARLEnvCfg
    agents: Agents
    ball: SoccerBall

    """Configuration for the environment."""

    def __init__(self, cfg: SoccerMARLEnvCfg, render_mode: str | None = None, **kwargs):
        """Initialize the environment.

        Args:
            cfg: The configuration for the environment.
            render_mode: The render mode for the environment. Defaults to None, which
                is similar to ``"human"``.
        """
        # initialize the base class to setup the scene.
        super().__init__(cfg=cfg)
        # store the render mode
        self.render_mode = render_mode

        # initialize data and constants
        # -- counter for curriculum
        self.common_step_counter = 0
        # -- init buffers
        self.episode_length_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        # -- set the framerate of the gym video recorder wrapper so that the playback speed of the produced video matches the simulation
        self.metadata["render_fps"] = 1 / self.step_dt

        print("[INFO]: Completed setting up the environment...")

    """
    Properties.
    """

    @property
    def max_episode_length_s(self) -> float:
        """Maximum episode length in seconds."""
        return self.cfg.episode_length_s

    @property
    def max_episode_length(self) -> int:
        """Maximum episode length in environment steps."""
        return math.ceil(self.max_episode_length_s / self.step_dt)

    """
    Operations - Setup.
    """

    def load_managers(self):
        # note: this order is important since observation manager needs to know the command and action managers
        # and the reward manager needs to know the termination manager
        # -- command manager
        self.env_data = EnvData(self.cfg.soccer_game, self.num_envs, self.device)
        self.env_data.set_field_curriculum_level(self.scene.terrain.terrain_levels)
        self.env_data.set_env_origin(self.scene.env_origins)
        self.env_data.reset()
        self.agents = Agents(
            self.cfg.soccer_game,
            self.env_data,
            self.num_envs,
            self.device,
            self.scene["agents"],
        )
        self.ball = SoccerBall(
            self.cfg.soccer_game,
            self.env_data,
            self.num_envs,
            self.device,
            self.scene["ball"],
        )
        self.init_pos_manager = InitPosManager(
            self.num_envs,
            self.cfg.soccer_game.num_agents_per_team,
            device=self.device,
            cfg=self.cfg.soccer_game.spawn,
        )

        self.command_manager: CommandManager = CommandManager(self.cfg.commands, self)
        print("[INFO] Command Manager: ", self.command_manager)

        # call the parent class to load the managers for observationsi and actions.
        super().load_managers()

        # prepare the managers
        # -- termination manager
        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        print("[INFO] Termination Manager: ", self.termination_manager)
        # -- reward manager
        self.reward_manager = MultiAgentRewardManager(self.cfg.rewards, self)
        print("[INFO] Reward Manager: ", self.reward_manager)
        # -- observation manager
        self.observation_manager = MultiAgentObservationManager(
            self.cfg.observations, self
        )
        print("[INFO] Observation Manager: ", self.observation_manager)
        # -- curriculum manager
        self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
        print("[INFO] Curriculum Manager: ", self.curriculum_manager)
        # -- action manager
        self.action_manager = MultiAgentActionManager(self.cfg.actions, self)
        print("[INFO] Action Manager: ", self.action_manager)

        # setup the action and observation spaces for Gym
        self._configure_gym_env_spaces()

        # perform events at the start of the simulation
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

    """
    Operations - MDP
    """

    def step(self, action: torch.Tensor):
        """Execute one time-step of the environment's dynamics and reset terminated environments.

        Unlike the :class:`ManagerBasedEnv.step` class, the function performs the following operations:

        1. Process the actions.
        2. Perform physics stepping.
        3. Perform rendering if gui is enabled.
        4. Update the environment counters and compute the rewards and terminations.
        5. Reset the environments that terminated.
        6. Compute the observations.
        7. Return the observations, rewards, resets and extras.

        Args:
            action: The actions to apply on the environment. Shape is (num_envs, action_dim).

        Returns:
            A tuple containing the observations, rewards, resets (terminated and truncated) and extras.
        """
        capture_final = self.cfg.return_final_observations
        final_observations = None

        # process actions
        self.action_manager.process_action(action.to(self.device))

        self.recorder_manager.record_pre_step()

        # check if we need to do rendering within the physics loop
        # note: checked here once to avoid multiple checks within the loop
        is_rendering = self.sim.is_rendering

        # Scenario rewards sample crossings at the control-step boundary.
        if self.cfg.defer_ball_border_reset:
            self.ball.check_ball_location()
        # perform physics stepping
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            # self.scene["ball"].data.root_state_w[...,2] = 1.0
            # set actions into buffers
            self.agents.step()
            if self.cfg.defer_ball_border_reset:
                self.ball.refresh_state()
            else:
                self.ball.step()
            self.ball.compute_ball2agent_states(self.agents.base_pose_w)
            if not capture_final:
                self.env_data.step(self.ball.get_goal_status())

            self.agents.compute_ego_ball_state(self.ball.base_pos_w)
            self.action_manager.apply_action()
            # set actions into simulator
            self.scene.write_data_to_sim()
            # simulate
            self.sim.step(render=False)
            # render between steps only if the GUI or an RTX sensor needs it
            # note: we assume the render interval to be the shortest accepted rendering interval.
            #    If a camera needs rendering at a faster frequency, this will lead to unexpected behavior.
            if (
                self._sim_step_counter % self.cfg.sim.render_interval == 0
                and is_rendering
            ):
                self.sim.render()
            # update buffers at sim dt
            self.scene.update(dt=self.physics_dt)
            if capture_final:
                self.ball.refresh_state()
                self.ball.update_location_flags()
                self.env_data.step(self.ball.get_goal_status())

        if capture_final:
            self._refresh_cached_state()
            self.env_data.goal_status.copy_(self.ball.get_goal_status())

        # post-step:
        # -- update env counters (used for curriculum generation)
        self.episode_length_buf += 1  # step in current episode (per env)
        self.common_step_counter += 1  # total step (common for all envs)
        # -- check terminations
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.env_data.expand_to_env(
            self.termination_manager.terminated, flatten_type="env"
        )
        self.reset_time_outs = self.env_data.expand_to_env(
            self.termination_manager.time_outs, flatten_type="env"
        )

        if capture_final:
            self.reset_terminated = self.reset_terminated.clone()
            self.reset_time_outs = self.reset_time_outs.clone()

        # -- reward computation
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)

        if len(self.recorder_manager.active_terms) > 0:
            # update observations for recording if needed
            self.obs_buf = self.observation_manager.compute()
            self.recorder_manager.record_post_step()

        # -- reset envs that terminated/timed-out and log the episode information
        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)

        if capture_final and len(reset_env_ids) > 0:
            final_observations = self.observation_manager.snapshot_groups(
                (
                    "policy",
                    "neighbor",
                    "critic",
                    "neighbor_critic",
                )
            )

        if len(reset_env_ids) > 0:
            # trigger recorder terms for pre-reset calls
            self.recorder_manager.record_pre_reset(reset_env_ids)

            self._reset_idx(reset_env_ids)
            # update articulation kinematics
            if not capture_final:
                self.scene.write_data_to_sim()
                self.sim.forward()

            # if sensors are added to the scene, make sure we render to reflect changes in reset
            if self.has_rtx_sensors:
                for _ in range(self.cfg.num_rerenders_on_reset):
                    self.sim.render()

            # trigger recorder terms for post-reset calls
            self.recorder_manager.record_post_reset(reset_env_ids)

        # -- update command
        self.command_manager.compute(dt=self.step_dt)
        # -- step interval events
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        # -- compute observations
        # note: done after reset to get the correct observations for reset envs
        for recorder in self.video_recorders:
            recorder.step()
        self.obs_buf = self.observation_manager.compute(update_history=True)

        extras = self.extras
        if capture_final:
            extras = dict(self.extras)
            extras["final_observations"] = final_observations

        # return observations, rewards, resets and extras
        return (
            self.obs_buf,
            self.reward_buf,
            self.reset_terminated,
            self.reset_time_outs,
            extras,
        )

    """
    Helper functions.
    """

    def _configure_gym_env_spaces(self):
        """Configure the action and observation spaces for the Gym environment."""
        # observation space (unbounded since we don't impose any limits)
        self.single_observation_space = gym.spaces.Dict()
        for (
            group_name,
            group_term_names,
        ) in self.observation_manager.active_terms.items():
            # extract quantities about the group
            has_concatenated_obs = self.observation_manager.group_obs_concatenate[
                group_name
            ]
            group_dim = self.observation_manager.group_obs_dim[group_name]
            # check if group is concatenated or not
            # if not concatenated, then we need to add each term separately as a dictionary
            if has_concatenated_obs:
                self.single_observation_space[group_name] = gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=group_dim
                )
            else:
                self.single_observation_space[group_name] = gym.spaces.Dict(
                    {
                        term_name: gym.spaces.Box(
                            low=-np.inf, high=np.inf, shape=term_dim
                        )
                        for term_name, term_dim in zip(group_term_names, group_dim)
                    }
                )
        # action space (unbounded since we don't impose any limits)
        action_dim = sum(self.action_manager.action_term_dim)
        self.single_action_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(action_dim,)
        )

        # batch the spaces for vectorized environments
        self.observation_space = gym.vector.utils.batch_space(
            self.single_observation_space, self.num_envs
        )
        self.action_space = gym.vector.utils.batch_space(
            self.single_action_space, self.num_envs
        )

    def _reset_idx(self, env_ids: Sequence[int]):
        """Reset environments based on specified indices.

        Args:
            env_ids: List of environment ids which must be reset
        """
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[
                slice(None) if env_ids is None else env_ids
            ]
        # update the curriculum for environments that need a reset
        training_env_ids = self.env_data.combine_index(
            env_ids, self.env_data.is_training_env
        )
        self.curriculum_manager.compute(env_ids=training_env_ids)
        # self.env_data.reset(env_ids=env_ids)
        # reset the init positions of the agents
        self.init_pos_manager.re_sample_init_pos(env_ids=training_env_ids)
        self.env_data.reset(env_ids=env_ids)
        self.agents.set_agents_default_pos(
            self.init_pos_manager.blue_default_pos,
            self.init_pos_manager.red_default_pos,
        )
        self.ball.set_ball_default_pos(self.init_pos_manager.ball_default_pos)
        self.agents.reset(env_ids)
        self.ball.reset(env_ids)
        # reset the internal buffers of the scene elements
        self.scene.reset(env_ids)
        # apply events such as randomizations for environments that need a reset
        if "reset" in self.event_manager.available_modes:
            env_step_count = self._sim_step_counter // self.cfg.decimation
            self.event_manager.apply(
                mode="reset", env_ids=env_ids, global_env_step_count=env_step_count
            )

        # iterate over all managers and reset them
        # this returns a dictionary of information which is stored in the extras
        # note: This is order-sensitive! Certain things need be reset before others.
        self.extras["log"] = dict()
        # -- observation manager
        if self.cfg.return_final_observations:
            info = self.observation_manager.reset_for_matches(env_ids)
        else:
            info = self.observation_manager.reset(env_ids)
        # -- action manager
        self.extras["log"].update(info)
        info = self.action_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- rewards manager
        info = self.reward_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- curriculum manager
        info = self.curriculum_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- command manager
        info = self.command_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- event manager
        info = self.event_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- termination manager
        info = self.termination_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- recorder manager
        info = self.recorder_manager.reset(env_ids)
        self.extras["log"].update(info)

        self.extras["score"] = self.env_data.score.clone()
        # reset the episode length buffer
        self.episode_length_buf[env_ids] = 0

        if self.cfg.return_final_observations:
            self.scene.write_data_to_sim()
            self.sim.forward()
            self._refresh_cached_state()

    def _refresh_cached_state(self):
        self.agents.refresh_state()
        self.ball.refresh_state()
        self.ball.update_location_flags()
        self.ball.compute_ball2agent_states(self.agents.base_pose_w)
        self.agents.compute_ego_ball_state(self.ball.base_pos_w)
