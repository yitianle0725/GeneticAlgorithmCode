import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


def first_front(objectives):
    return NonDominatedSorting().do(objectives, only_non_dominated_front=True)


def tournament_pairs(objectives, offspring_count, rng):
    fronts = NonDominatedSorting().do(objectives)
    ranks = np.empty(len(objectives), dtype=int)
    for rank, front in enumerate(fronts):
        ranks[front] = rank
    contests = rng.integers(len(ranks), size=((offspring_count + 1) // 2, 2, 2))
    # 参赛索引随机抽取，等级相等时取第一个，因而同等级不引入方向偏好。
    winner = np.argmin(ranks[contests], axis=2, keepdims=True)
    return np.take_along_axis(contests, winner, axis=2).squeeze(axis=2)
