"""Stream a video, filter frames, and keep the sharpest ones spread over time."""
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import cv2

from .metrics import sharpness


@dataclass(frozen=True)
class Criteria:
    metric: str = "smoothed_laplacian"
    min_sharpness: float = 0.0
    brightness: tuple[float, float] = (0.0, 255.0)
    max_motion: float | None = None
    roi: tuple[int, int, int, int] | None = None  # x, y, width, height
    top: int = 10
    min_gap: float = 0.5  # seconds between chosen frames
    step: int = 1

    def __post_init__(self):
        if self.top < 1 or self.step < 1 or self.min_gap < 0:
            raise ValueError("top and step must be >= 1 and min_gap >= 0")
        if self.roi and (min(self.roi[:2]) < 0 or min(self.roi[2:]) < 3):
            raise ValueError("roi needs x, y >= 0 and width, height >= 3")


@dataclass(frozen=True)
class Frame:
    index: int
    seconds: float
    sharpness: float
    brightness: float
    motion: float


def _frames(video, step=1):
    """Yield (index, fps, image). Only every `step`-th frame is decoded to an image."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    index = 0
    try:
        while cap.grab():
            if index % step == 0:
                ok, image = cap.retrieve()
                if ok:
                    yield index, fps, image
            index += 1
    finally:
        cap.release()


def spread(candidates, top, min_gap):
    """Greedy non-maximum suppression in time: sharpest first, none closer than min_gap."""
    chosen = []
    for frame in sorted(candidates, key=lambda f: (-f.sharpness, f.index)):
        if all(abs(frame.seconds - other.seconds) >= min_gap for other in chosen):
            chosen.append(frame)
            if len(chosen) == top:
                break
    return chosen


def pick(video, criteria=None):
    """Return chosen frames, sharpest first. Holds only per-frame numbers in memory."""
    criteria = criteria or Criteria()
    candidates, previous = [], None
    for index, fps, image in _frames(video, criteria.step):
        if criteria.roi:
            x, y, w, h = criteria.roi
            image = image[y:y + h, x:x + w]
            if image.shape[0] < 3 or image.shape[1] < 3:
                raise ValueError("roi is outside the frame")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        motion = 0.0 if previous is None else float(cv2.absdiff(gray, previous).mean())
        previous = gray
        light = float(gray.mean())
        low, high = criteria.brightness
        if not low <= light <= high:
            continue
        if criteria.max_motion is not None and motion > criteria.max_motion:
            continue
        score = sharpness(gray, criteria.metric)
        if score >= criteria.min_sharpness:
            candidates.append(Frame(index, index / fps, score, light, motion))
    return spread(candidates, criteria.top, criteria.min_gap)


def save(video, chosen, out):
    """Write chosen frames as PNG files and a report.csv."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    wanted = {f.index for f in chosen}
    for index, _, image in _frames(video):
        if index in wanted:
            cv2.imwrite(str(out / f"frame_{index:06d}.png"), image)
            wanted.remove(index)
        if not wanted:
            break
    with open(out / "report.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, [f.name for f in fields(Frame)])
        writer.writeheader()
        writer.writerows(asdict(f) for f in chosen)
