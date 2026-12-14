from itertools import combinations
from math import inf

import numpy as np

from .dp import Schedule, _check_cost_shape, schedule_cost, validate_parameters


def uniform_schedule(cost: np.ndarray, T: int, K: int, M: int) -> Schedule:
    """在固定前缀之后按等间隔选择关键步。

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
    steps = [T - m + 1 for m in range(1, M + 1)]
    start = steps[-1]
    remaining = K - M
    segments = remaining + 1
    for r in range(1, remaining + 1):
        steps.append(start - int(round(r * start / segments)))
    return Schedule(steps=steps, cost=schedule_cost(cost, steps))


def greedy_schedule(cost: np.ndarray, T: int, K: int, M: int) -> Schedule:
    """每一步选择当前代价最小的下一关键步。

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
    steps = [T - m + 1 for m in range(1, M + 1)]
    i, j = steps[M - 2], steps[M - 1]
    for m in range(M, K):
        lower_k = K - m
        best_k = None
        best_value = inf
        for k in range(lower_k, j):
            value = float(cost[i, j, k])
            if value < best_value:
                best_value = value
                best_k = k
        if best_k is None:
            raise ValueError("没有可行的调度")
        steps.append(best_k)
        i, j = j, best_k
    return Schedule(steps=steps, cost=schedule_cost(cost, steps))


def brute_force_schedule(cost: np.ndarray, T: int, K: int, M: int) -> Schedule:
    """枚举全部合法调度并返回最优者。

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
    fixed = [T - m + 1 for m in range(1, M + 1)]
    best_steps = None
    best_value = inf
    for combo in combinations(range(1, fixed[-1]), K - M):
        steps = fixed + list(reversed(combo))
        value = schedule_cost(cost, steps)
        if value < best_value:
            best_value = value
            best_steps = steps
    if best_steps is None:
        raise ValueError("没有可行的调度")
    return Schedule(steps=best_steps, cost=best_value)
