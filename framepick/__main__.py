import argparse
import sys

from .metrics import METRICS
from .select import Criteria, pick, save


def main(argv=None):
    p = argparse.ArgumentParser(prog="framepick", description="Select sharp frames from a video.")
    p.add_argument("video")
    p.add_argument("--out", default="picked")
    p.add_argument("--metric", choices=sorted(METRICS), default="smoothed_laplacian")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--min-sharpness", type=float, default=0.0)
    p.add_argument("--brightness", type=float, nargs=2, default=(0, 255), metavar=("LOW", "HIGH"))
    p.add_argument("--max-motion", type=float)
    p.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    p.add_argument("--min-gap", type=float, default=0.5)
    p.add_argument("--step", type=int, default=1)
    a = p.parse_args(argv)
    try:
        criteria = Criteria(a.metric, a.min_sharpness, tuple(a.brightness), a.max_motion,
                            tuple(a.roi) if a.roi else None, a.top, a.min_gap, a.step)
        chosen = pick(a.video, criteria)
        save(a.video, chosen, a.out)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"saved {len(chosen)} frames to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
