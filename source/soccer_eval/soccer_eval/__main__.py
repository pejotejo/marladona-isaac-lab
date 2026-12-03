import argparse
import json
from pathlib import Path

from .record import markdown


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["view", "report"])
    parser.add_argument("dirs", type=Path, nargs="+", help="evaluation, run or any parent directories")
    args = parser.parse_args(argv)
    if args.command == "view":
        from .viewer import show

        show(args.dirs)
    else:
        from .viewer import expand

        dirs = expand(args.dirs)
        print(markdown({str(d): json.loads((d / "summary.json").read_text()) for d in dirs}), end="")


if __name__ == "__main__":
    main()
