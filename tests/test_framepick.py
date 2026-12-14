import cv2
import numpy as np
import pytest

from framepick import METRICS, Criteria, Frame, pick, save
from framepick.__main__ import main
from framepick.select import spread


def grid():
    image = np.zeros((120, 160, 3), np.uint8)
    image[::8, :] = 255
    image[:, ::8] = 255
    return image


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    for i in range(30):
        writer.write(grid() if i == 17 else cv2.GaussianBlur(grid(), (15, 15), 5))
    writer.release()
    return path


@pytest.mark.parametrize("name", METRICS)
def test_every_measure_prefers_sharp(name):
    gray = cv2.cvtColor(grid(), cv2.COLOR_BGR2GRAY)
    assert METRICS[name](gray) > METRICS[name](cv2.GaussianBlur(gray, (0, 0), 3))


def test_picks_and_saves_the_sharp_frame(video, tmp_path):
    chosen = pick(video, Criteria(top=1))
    assert [f.index for f in chosen] == [17]
    save(video, chosen, tmp_path / "out")
    assert (tmp_path / "out" / "frame_000017.png").exists()
    assert (tmp_path / "out" / "report.csv").read_text().count("\n") == 2


def test_spread_respects_the_time_gap():
    frames = [Frame(i, i / 10, 100 - i, 0, 0) for i in range(50)]
    times = sorted(f.seconds for f in spread(frames, 4, 1.0))
    assert len(times) == 4
    assert all(b - a >= 1.0 for a, b in zip(times, times[1:], strict=False))


def test_filters_and_bad_input(video):
    assert pick(video, Criteria(brightness=(250, 255))) == []
    with pytest.raises(ValueError):
        Criteria(top=0)
    with pytest.raises(ValueError):
        pick(video, Criteria(roi=(500, 500, 10, 10)))
    assert main(["missing.mp4"]) == 2
