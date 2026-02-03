import numpy as np
import scipy.ndimage as nd


def to_float01(img: np.ndarray) -> np.ndarray:
    """Ensure image is float in [0,1]."""
    if img.dtype.kind in ("u", "i"):
        img = img.astype(np.float32)
        maxv = np.iinfo(img.dtype).max
        img = img / maxv
    else:
        img = img.astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0
    return np.clip(img, 0.0, 1.0)


def energy_sobel(img: np.ndarray) -> np.ndarray:
    """
    Energy map (H x W) using Sobel magnitude on grayscale.
    """
    img = to_float01(img)
    gray = np.dot(img[..., :3], [0.299, 0.587, 0.114]).astype(np.float32)
    gx = nd.sobel(gray, axis=1)
    gy = nd.sobel(gray, axis=0)
    return np.abs(gx) + np.abs(gy)


def dp_min_cost(energy: np.ndarray) -> np.ndarray:
    """
    Dynamic programming table of cumulative minimum energy.
    """
    H, W = energy.shape
    dp = energy.astype(np.float32).copy()

    for i in range(1, H):
        left = np.r_[dp[i - 1, 0], dp[i - 1, :-1]]
        up = dp[i - 1]
        right = np.r_[dp[i - 1, 1:], dp[i - 1, -1]]
        dp[i] += np.minimum(np.minimum(left, up), right)

    return dp


def backtrack_seam(dp: np.ndarray) -> list[tuple[int, int]]:
    """
    Backtrack from bottom row to top to get seam coordinates.
    Returns list of (i,j) from top->bottom.
    """
    H, W = dp.shape
    seam = []
    j = int(np.argmin(dp[H - 1]))
    seam.append((H - 1, j))

    for i in range(H - 1, 0, -1):
        j_prev = seam[-1][1]
        candidates = [j_prev]
        if j_prev > 0:
            candidates.append(j_prev - 1)
        if j_prev < W - 1:
            candidates.append(j_prev + 1)

        j = min(candidates, key=lambda jj: dp[i - 1, jj])
        seam.append((i - 1, int(j)))

    seam.reverse()
    return seam


def remove_seam(img: np.ndarray, seam: list[tuple[int, int]]) -> np.ndarray:
    """
    Remove one vertical seam from image.
    img: H x W x 3
    seam: list of (i,j) for each row
    returns: H x (W-1) x 3
    """
    H, W, C = img.shape
    out = np.zeros((H, W - 1, C), dtype=img.dtype)

    for i, (_, j) in enumerate(seam):
        out[i, :, :] = np.delete(img[i, :, :], j, axis=0)

    return out


def draw_seam(img: np.ndarray, seam: list[tuple[int, int]], color=(1.0, 0.0, 0.0)) -> np.ndarray:
    """
    Overlay seam on a copy of the image.
    """
    vis = img.copy()
    for i, j in seam:
        vis[i, j, :] = color
    return vis


def seam_carve_width(img: np.ndarray, remove_n: int, progress_cb=None):
    """
    Remove N vertical seams.
    Returns:
      carved_img, first_seam_vis, last_energy (for optional display)
    """
    img = to_float01(img)
    work = img.copy()

    first_seam_vis = None
    last_energy = None

    for k in range(remove_n):
        energy = energy_sobel(work)
        dp = dp_min_cost(energy)
        seam = backtrack_seam(dp)

        if k == 0:
            first_seam_vis = draw_seam(work, seam)

        work = remove_seam(work, seam)
        last_energy = energy

        if progress_cb is not None:
            progress_cb(k + 1, remove_n)

    return work, first_seam_vis, last_energy
