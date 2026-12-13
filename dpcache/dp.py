from dataclasses import dataclass

import numpy as np


@dataclass
class Schedule:
    """关键步调度与总代价。"""

    steps: list[int]
    cost: float


def validate_parameters(T: int, K: int, M: int) -> None:
    """检查 T、K、M 的取值。"""
    if not 0 < K < T:
        raise ValueError("K 必须满足 0 < K < T")
    if not 2 <= M < K:
        raise ValueError("M 必须满足 2 <= M < K")


def _check_cost_shape(cost: np.ndarray, T: int) -> None:
    """检查代价张量的形状。"""
    if cost.shape != (T + 1, T + 1, T + 1):
        raise ValueError("代价张量的形状必须是 (T+1, T+1, T+1)")


def _prefix_cost(cost: np.ndarray, T: int, M: int) -> float:
    """计算固定前缀的常数代价。"""
    total = 0.0
    # 前 M 个关键步固定，前 M-2 项代价与选择无关。
    for m in range(2, M):
        total += float(cost[T - m + 2, T - m + 1, T - m])
    return total


def schedule_cost(cost: np.ndarray, steps: list[int]) -> float:
    """计算调度在完整目标函数下的总代价。

    Args
    ----
    cost: np.ndarray
        代价张量。
    steps: list[int]
        关键步序列。
    """
    total = 0.0
    K = len(steps)
    for m in range(2, K + 1):
        i = steps[m - 2]
        j = steps[m - 1]
        k = steps[m] if m < K else 0
        total += float(cost[i, j, k])
    return total


def select_key_steps_paper(cost: np.ndarray, T: int, K: int, M: int) -> Schedule:
    """按论文 Algorithm 1 选择关键步。

    Args
    ----
    cost: np.ndarray
        代价张量，形状为 (T+1, T+1, T+1)。
    T: int
        完整去噪步数。
    K: int
        关键步数。
    M: int
        固定的前导步数。
    """
    validate_parameters(T, K, M)
    _check_cost_shape(cost, T)
    inf = float("inf")
    D = [[inf] * (T + 1) for _ in range(K + 2)]
    P = [[None] * (T + 1) for _ in range(K + 2)]
    for m in range(1, M + 1):
        k = T - m + 1
        D[m][k] = 0.0
        P[m][k] = k + 1
    for m in range(M + 1, K + 2):
        for k in range(T - m + 1, -1, -1):
            best = inf
            best_j = None
            for j in range(k + 1, T + 1):
                if D[m - 1][j] == inf:
                    continue
                i = P[m - 1][j]
                if i is None or i <= j:
                    continue
                value = D[m - 1][j] + float(cost[i, j, k])
                if value < best:
                    best = value
                    best_j = j
            D[m][k] = best
            P[m][k] = best_j
    if D[K + 1][0] == inf:
        raise ValueError("没有可行的调度")
    steps = [0] * K
    next_step = 0
    for m in range(K, 0, -1):
        step = P[m + 1][next_step]
        if step is None:
            raise ValueError("没有可行的调度")
        steps[m - 1] = step
        next_step = step
    return Schedule(steps=steps, cost=schedule_cost(cost, steps))


def select_key_steps_exact(cost: np.ndarray, T: int, K: int, M: int) -> Schedule:
    """用状态 m,i,j 求全局最优关键步。

    Args
    ----
    cost: np.ndarray
        代价张量，形状为 (T+1, T+1, T+1)。
    T: int
        完整去噪步数。
    K: int
        关键步数。
    M: int
        固定的前导步数。
    """
    validate_parameters(T, K, M)
    _check_cost_shape(cost, T)
    inf = float("inf")
    start = (T - M + 2, T - M + 1)
    D = {start: _prefix_cost(cost, T, M)}
    parents = [None] * (K + 2)
    for m in range(M, K):
        next_D = {}
        next_parent = {}
        lower_k = K - m
        for (i, j), partial in D.items():
            for k in range(lower_k, j):
                value = partial + float(cost[i, j, k])
                key = (j, k)
                if key not in next_D or value < next_D[key]:
                    next_D[key] = value
                    next_parent[key] = i
        if not next_D:
            raise ValueError("没有可行的调度")
        D = next_D
        parents[m + 1] = next_parent
    best = inf
    best_state = None
    for (i, j), partial in D.items():
        value = partial + float(cost[i, j, 0])
        if value < best:
            best = value
            best_state = (i, j)
    if best_state is None:
        raise ValueError("没有可行的调度")
    steps = [T - m + 1 for m in range(1, M + 1)] + [0] * (K - M)
    i, j = best_state
    steps[K - 1] = j
    steps[K - 2] = i
    for m in range(K, M, -1):
        previous = parents[m][(i, j)]
        steps[m - 3] = previous
        i, j = previous, i
    return Schedule(steps=steps, cost=schedule_cost(cost, steps))
