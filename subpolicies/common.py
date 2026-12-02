from soccer_eval.scenario import FastSAC


def fast_sac(iterations=20000):
    # FastSAC defaults (batch 8192, 8 updates per step, torch.compile) except the budget.
    return FastSAC({"num_learning_iterations": iterations})
