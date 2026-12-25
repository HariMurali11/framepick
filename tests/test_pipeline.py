from pathlib import Path

import cv2
import numpy as np
import pytest

from framepick.pipeline import run_concurrent_pipeline


def test_concurrent_pipeline_selects_sharpest_with_nms(tmp_path: Path) -> None:
    video_path = str(tmp_path / "synthetic.avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(video_path, fourcc, 10.0, (64, 64))

    for i in range(30):
        frame = np.full((64, 64, 3), 120, dtype=np.uint8)
        if i in (5, 20):
            # High-frequency checkerboard pattern -> high Laplacian variance
            frame[::2, ::2] = 255
            frame[1::2, 1::2] = 0
        writer.write(frame)
    writer.release()

    def laplacian_var(gray: np.ndarray) -> float:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    picked = run_concurrent_pipeline(
        video_path=video_path,
        scorer=laplacian_var,
        step=1,
        top_k=2,
        min_gap_s=1.0,
        max_workers=2,
    )
    assert len(picked) == 2
    assert [p.frame_idx for p in picked] == [5, 20]


def test_missing_video_raises() -> None:
    with pytest.raises(ValueError):
        run_concurrent_pipeline("missing.mp4", lambda gray: 0.0)
