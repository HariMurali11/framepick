"""Which focus measure finds the sharpest frame? Ground truth comes from synthetic blur."""
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from scipy.stats import spearmanr
from skimage import data

from framepick.metrics import METRICS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).parent.parent / "results"
IMAGES = ["camera", "coins", "page", "brick", "grass", "gravel", "moon", "text",
          "coffee", "chelsea", "rocket", "astronaut"]
CONDITIONS = {"defocus, low noise": ("defocus", (1, 2)),
              "defocus, varying noise": ("defocus", (1, 12)),
              "motion blur, varying noise": ("motion", (1, 12))}
FRAMES, TRIALS = 12, 10


def load(name):
    image = getattr(data, name)()
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image


def degrade(image, kind, amount, noise, gain, rng, angle):
    if kind == "defocus":
        out = cv2.GaussianBlur(image, (0, 0), 0.3 + amount)
    else:
        size = 1 + 2 * int(round(amount * 3))
        kernel = np.zeros((size, size), np.float32)
        kernel[size // 2] = 1
        turn = cv2.getRotationMatrix2D((size // 2, size // 2), angle, 1)
        kernel = cv2.warpAffine(kernel, turn, (size, size))
        out = cv2.filter2D(image, -1, kernel / kernel.sum())
    out = out.astype(np.float32) * gain + rng.normal(0, noise, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def evaluate(kind, noise_range, seed=0):
    rng = np.random.default_rng(seed)
    hits = {m: [] for m in METRICS}
    ranks = {m: [] for m in METRICS}
    for name in IMAGES:
        image = load(name)
        for _ in range(TRIALS):
            amounts = rng.permutation(np.linspace(0, 3, FRAMES))
            angle = rng.uniform(0, 180)
            clip = [degrade(image, kind, a, rng.uniform(*noise_range),
                            rng.uniform(0.9, 1.1), rng, angle) for a in amounts]
            for metric, measure in METRICS.items():
                scores = [measure(f) for f in clip]
                # a hit means the pick is one of the two least blurred frames
                hits[metric].append(amounts[int(np.argmax(scores))] <= np.sort(amounts)[1])
                ranks[metric].append(spearmanr(scores, -amounts).statistic)
    return {m: (float(np.mean(hits[m])), float(np.mean(ranks[m]))) for m in METRICS}


def speed(size=(1080, 1920), repeats=20):
    image = np.random.default_rng(0).integers(0, 256, size, np.uint8)
    out = {}
    for metric, measure in METRICS.items():
        start = time.perf_counter()
        for _ in range(repeats):
            measure(image)
        out[metric] = (time.perf_counter() - start) / repeats * 1000
    return out


def main():
    OUT.mkdir(exist_ok=True)
    results = {name: evaluate(*spec) for name, spec in CONDITIONS.items()}
    ms = speed()
    lines = ["| measure | " + " | ".join(results) + " | ms per 1080p frame |",
             "|---" * (len(results) + 2) + "|"]
    for m in METRICS:
        cells = [f"{results[c][m][0]:.0%} (rank {results[c][m][1]:.2f})" for c in results]
        lines.append(f"| `{m}` | " + " | ".join(cells) + f" | {ms[m]:.1f} |")
    (OUT / "benchmark.md").write_text("\n".join(lines) + "\n")

    x = np.arange(len(results))
    plt.figure(figsize=(8, 4))
    for i, m in enumerate(METRICS):
        plt.bar(x + (i - 1.5) * 0.2, [results[c][m][0] for c in results], 0.2, label=m)
    plt.xticks(x, [c.replace(", ", "\n") for c in results])
    plt.ylabel("picked one of the 2 sharpest of 12")
    plt.ylim(0, 1.05)
    plt.legend(fontsize=8, ncols=2)
    plt.tight_layout()
    plt.savefig(OUT / "benchmark.png", dpi=150)
    print((OUT / "benchmark.md").read_text())


if __name__ == "__main__":
    main()
