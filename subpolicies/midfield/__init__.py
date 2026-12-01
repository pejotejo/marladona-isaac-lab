from soccer_eval.scenario import PolicySpec

from subpolicies.common import fast_sac

from .rewards import REWARDS
from .scenarios import EVAL, TRAIN

POLICY = PolicySpec(name="midfield", algorithm=fast_sac(), rewards=REWARDS, train=TRAIN, eval=EVAL)
