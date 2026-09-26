from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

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
    """Bounded producer-consumer video frame selector with temporal NMS."""
    frame_queue: queue.Queue[tuple[int, float, np.ndarray] | None] = queue.Queue(maxsize=queue_size)
    results: list[ScoredFrame] = []
    results_lock = threading.Lock()

    def producer() -> None:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            frame_queue.put(None)
            raise RuntimeError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        idx = 0
        try:
            while True:
                ok = cap.grab()
                if not ok:
                    break
                if idx % step == 0:
                    ok, frame = cap.retrieve()
                    if ok:
                        frame_queue.put((idx, idx / fps, frame))
                idx += 1
        finally:
            cap.release()
            frame_queue.put(None)

    def score_one(item: tuple[int, float, np.ndarray]) -> None:
        idx, ts, frame = item
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharp = float(scorer(gray))
        bright = float(np.mean(gray))
        with results_lock:
            results.append(ScoredFrame(idx, ts, sharp, bright, frame))

    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures: list[Any] = []
        while True:
            item = frame_queue.get()
            if item is None:
                break
            futures.append(pool.submit(score_one, item))
        for fut in futures:
            fut.result()

    prod_thread.join()

    results.sort(key=lambda r: r.sharpness, reverse=True)
    selected: list[ScoredFrame] = []
    for cand in results:
        if all(abs(cand.timestamp_s - s.timestamp_s) >= min_gap_s for s in selected):
            selected.append(cand)
            if len(selected) >= top_k:
                break

    return sorted(selected, key=lambda r: r.timestamp_s)