from isaaclab.app import AppLauncher


def run(policy, args):
    launcher = AppLauncher(
        device=args.device, headless=args.headless, visualizer=[] if args.headless else ["kit"]
    )
    try:
        if args.command == "train":
            from .train import train

            train(policy, args)
        else:
            from .evaluate import evaluate

            evaluate(policy, args)
    finally:
        launcher.app.close()
