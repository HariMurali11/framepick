from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ScoredFrame:
    frame_idx: int
    timestamp_s: float
    sharpness: float
    brightness: float
    frame: np.ndarray


def run_concurrent_pipeline(
    video_path: str,
    scorer: Callable[[np.ndarray], float],
    step: int = 5,
    top_k: int = 5,
    min_gap_s: float = 1.0,
    max_workers: int = 4,
    queue_size: int = 32,
) -> list[ScoredFrame]:
    """Score frames in parallel with bounded memory, then apply temporal NMS.

    At most `queue_size` decoded frames are held while scoring. Only the numbers are
    kept, and the selected frames are decoded again at the end.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def score(idx: int, frame: np.ndarray) -> tuple[int, float, float]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return idx, float(scorer(gray)), float(np.mean(gray))

    scores: list[tuple[int, float, float]] = []
    pending: deque = deque()
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            idx = 0
            while cap.grab():
                if idx % step == 0:
                    ok, frame = cap.retrieve()
                    if ok:
                        pending.append(pool.submit(score, idx, frame))
                        if len(pending) >= queue_size:
                            scores.append(pending.popleft().result())
                idx += 1
            scores.extend(f.result() for f in pending)
    finally:
        cap.release()

    selected: list[tuple[int, float, float]] = []
    for cand in sorted(scores, key=lambda r: (-r[1], r[0])):
        if all(abs(cand[0] - s[0]) / fps >= min_gap_s for s in selected):
            selected.append(cand)
            if len(selected) >= top_k:
                break

    wanted = {s[0]: s for s in selected}
    out: list[ScoredFrame] = []
    cap = cv2.VideoCapture(video_path)
    try:
        idx = 0
        while wanted and cap.grab():
            if idx in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    _, sharp, bright = wanted.pop(idx)
                    out.append(ScoredFrame(idx, idx / fps, sharp, bright, frame))
            idx += 1
    finally:
        cap.release()
    return out
