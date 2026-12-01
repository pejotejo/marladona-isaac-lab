from isaaclab.app import AppLauncher


def run(policy, args):
    # Always headless: watch results in the rerun replay, not in Isaac Sim.
    launcher = AppLauncher(device=args.device, headless=True, visualizer=[])
    try:
        if args.command == "train":
            from .train import train

            train(policy, args)
        else:
            from .evaluate import evaluate

            evaluate(policy, args)
    finally:
        launcher.app.close()
