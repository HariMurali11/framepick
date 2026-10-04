# FramePick

Pick the frames worth looking at from a video of a production line.

The obvious way to score focus, variance of the Laplacian, also rewards sensor noise. In the benchmark below it picks a sharp frame only **48%** of the time once noise varies between frames. Smoothing first raises that to **92%**, so that is the default.

## Quick start

    pip install -e .
    framepick line.mp4 --top 5 --roi 100 50 400 300 --max-motion 8 --out picked

Writes PNG frames and `report.csv` (time, sharpness, brightness, motion).

## How it works

1. Stream the video and decode only every `--step`-th frame.
2. Crop to the region of interest, then drop frames that are too dark, too bright or moving too much.
3. Score focus with the chosen measure.
4. Keep the sharpest frames at least `--min-gap` seconds apart (non-maximum suppression in time).

## Results

For each of 12 photos, 120 synthetic clips of 12 frames get known amounts of blur, noise and exposure change. A hit means the pick was one of the two least blurred frames (chance is 17%). "rank" is the Spearman correlation between score and true sharpness.

| measure | defocus, low noise | defocus, varying noise | motion blur, varying noise | ms per 1080p frame |
|---|---|---|---|---|
| `laplacian` | 100% (rank 0.73) | 48% (rank 0.20) | 48% (rank 0.20) | 7.0 |
| `smoothed_laplacian` | 100% (rank 0.99) | 92% (rank 0.77) | 92% (rank 0.75) | 9.0 |
| `tenengrad` | 100% (rank 0.99) | 92% (rank 0.78) | 92% (rank 0.75) | 10.8 |
| `brenner` | 100% (rank 0.98) | 85% (rank 0.63) | 86% (rank 0.60) | 7.4 |

![benchmark](results/benchmark.png)

Speed depends on the machine. Reproduce with `python -m benchmarks.run`.

## Limitations

- Blur and noise are synthetic. Real line footage has compression, glare and moving backgrounds that this does not measure.
- Scores are only comparable within similar scenes. Set `--roi` to the part you care about.
- "Characteristics" are limited to sharpness, brightness, motion and region. There is no object or defect detection.

## Development

    pip install -e '.[dev]'
    ruff check .
    pytest

## License

MIT

## Concurrent Processing Pipeline (`v0.2`)

- **`run_concurrent_pipeline` (`framepick.pipeline`)**: Decouples video decoding (dedicated producer thread with `cap.grab()` frame skipping) from OpenCV focus scoring (`ThreadPoolExecutor` workers releasing the GIL), bounded by a fixed-size queue to cap memory usage on long streams.