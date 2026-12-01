from isaaclab.utils import configclass

from .soccer_marl_env_cfg import SoccerMARLEnvCfg


@configclass
class SoccerFastSACEnvCfg(SoccerMARLEnvCfg):
    return_final_observations: bool = True

    team_size: int = 3

    def __post_init__(self):
        size = self.team_size
        self.soccer_game.num_agents_per_team = size
        self.soccer_game.num_agents_range = [size, size]
        self.soccer_game.agent_id_control = [[1] + [3] * (size - 1), [3] * size]
        self.soccer_game.eval_env_ratio = 0.0
        self.scene.num_envs = 16
        super().__post_init__()


@configclass
class SoccerFastSACEnvPlayCfg(SoccerFastSACEnvCfg):
    def __post_init__(self):
        self.scene.terrain.terrain_generator.num_cols = 1
        self.soccer_game.level_settings = [[3, 3]]
        self.soccer_game.create_field_visuals = True

        super().__post_init__()

        self.scene.num_envs = 1
