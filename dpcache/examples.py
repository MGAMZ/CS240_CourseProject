import numpy as np


def blank_cost(T: int, fill: float = 1000.0) -> np.ndarray:
    """构造只含有限候选值的代价张量。"""
    cost = np.full((T + 1, T + 1, T + 1), np.inf)
    for i in range(T + 1):
        for j in range(i):
            for k in range(j):
                cost[i, j, k] = fill
    return cost


def readme_example_cost() -> tuple[np.ndarray, int, int, int]:
    """构造 README 手算例子的代价张量。"""
    T, K, M = 6, 4, 2
    cost = blank_cost(T)
    cost[6, 5, 4] = 1.0
    cost[5, 4, 3] = 0.0
    cost[5, 4, 2] = 4.0
    cost[4, 2, 1] = 0.0
    cost[4, 2, 0] = 3.0
    cost[6, 5, 3] = 2.0
    cost[5, 3, 2] = 1.0
    cost[3, 2, 1] = 0.0
    cost[3, 2, 0] = 1.0
    return cost, T, K, M


def counterexample_cost() -> tuple[np.ndarray, int, int, int]:
    """构造论文压缩状态的反例代价张量。"""
    T, K, M = 6, 4, 2
    cost = blank_cost(T)
    cost[6, 5, 4] = 0.0
    cost[6, 5, 3] = 0.0
    cost[5, 4, 3] = 0.0
    cost[5, 4, 2] = 0.0
    cost[5, 3, 2] = 1.0
    cost[4, 2, 1] = 50.0
    cost[4, 2, 0] = 100.0
    cost[3, 2, 1] = 0.0
    cost[3, 2, 0] = 0.0
    return cost, T, K, M
