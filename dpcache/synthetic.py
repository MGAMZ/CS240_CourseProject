import numpy as np


def make_calibration_set(T: int, dim: int = 8, n_samples: int = 8, seed: int = 0) -> np.ndarray:
    """生成平滑的合成去噪特征轨迹。

    Args
    ----
    T: int
        完整去噪步数。
    dim: int
        特征维度。
    n_samples: int
        校准样本数。
    seed: int
        随机种子。

    Returns
    -------
    np.ndarray
        形状为 (n_samples, T+1, dim) 的特征。
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, T + 1)
    features = np.empty((n_samples, T + 1, dim), dtype=float)
    for sample in range(n_samples):
        phase = rng.uniform(0.0, 2.0 * np.pi, size=dim)
        freq = rng.uniform(0.5, 2.0, size=dim)
        decay = rng.uniform(0.5, 2.0, size=dim)
        amp = rng.uniform(0.5, 1.5, size=dim)
        wave = np.sin(2.0 * np.pi * freq[None, :] * t[:, None] + phase[None, :])
        features[sample] = amp[None, :] * np.exp(-decay[None, :] * t[:, None]) * wave
        features[sample] += 0.02 * rng.normal(size=(T + 1, dim))
    return features
