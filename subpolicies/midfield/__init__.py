from soccer_eval.scenario import PolicySpec

from subpolicies.common import fast_sac

from .rewards import METRICS, REWARDS
from .scenarios import EVAL, TRAIN

POLICY = PolicySpec(
    name="midfield", algorithm=fast_sac(iterations=30000), rewards=REWARDS, metrics=METRICS,
    train=TRAIN, eval=EVAL, team_size=5,
)
