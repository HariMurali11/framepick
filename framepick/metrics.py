"""Focus measures. Every function takes a 2-D uint8 image; higher means sharper."""
import cv2
import numpy as np


def laplacian(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def smoothed_laplacian(gray):
    """Laplacian variance after a small Gaussian blur, to suppress sensor noise."""
    return laplacian(cv2.GaussianBlur(gray, (0, 0), 1.0))


def tenengrad(gray):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    return float(np.mean(gx * gx + gy * gy))


def brenner(gray):
    g = gray.astype(np.float64)
    return float(np.mean((g[:, 2:] - g[:, :-2]) ** 2) + np.mean((g[2:] - g[:-2]) ** 2))


METRICS = {
    "laplacian": laplacian,
    "smoothed_laplacian": smoothed_laplacian,
    "tenengrad": tenengrad,
    "brenner": brenner,
}


def sharpness(gray, metric="smoothed_laplacian"):
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {sorted(METRICS)}")
    return METRICS[metric](gray)
