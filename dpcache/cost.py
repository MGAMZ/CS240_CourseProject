from collections.abc import Callable

import numpy as np


def linear_predictor(h_i: np.ndarray, h_j: np.ndarray, i: int, j: int, tau: int) -> np.ndarray:
    """用两个缓存特征做线性外推。

    Args
    ----
    h_i: np.ndarray
        较早时间步的特征。
    h_j: np.ndarray
        较晚时间步的特征。
    i: int
        较早时间步。
    j: int
        较晚时间步。
    tau: int
        待预测时间步。
    """
    alpha = (tau - j) / (i - j)
    return h_j + alpha * (h_i - h_j)


def build_cost_tensor(features: np.ndarray, predictor: Callable) -> np.ndarray:
    """由校准特征构造路径相关代价张量。

    Args
    ----
    features: np.ndarray
        形状为 (n_samples, T+1, dim) 的校准特征。
    predictor: callable
        预测器，签名为 predictor(h_i, h_j, i, j, tau)。

    Returns
    -------
    np.ndarray
        形状为 (T+1, T+1, T+1) 的代价张量。
    """
    n_samples, n_steps, _ = features.shape
    T = n_steps - 1
    cost = np.full((T + 1, T + 1, T + 1), np.inf, dtype=float)
    for i in range(T + 1):
        for j in range(i):
            errors = np.zeros(j, dtype=float)
            for tau in range(j):
                total = 0.0
                for sample in range(n_samples):
                    pred = predictor(features[sample, i], features[sample, j], i, j, tau)
                    total += float(np.abs(features[sample, tau] - pred).sum())
                errors[tau] = total / n_samples
            acc = 0.0
            for k in range(j - 1, -1, -1):
                acc += errors[k]
                cost[i, j, k] = acc
    return cost
