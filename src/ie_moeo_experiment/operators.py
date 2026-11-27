from itertools import product
import random

import numpy as np
from pymoo.core.population import Population
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM

from .selection import tournament_pairs


def expand_founder(founder, size, radius, rng):
    offsets = rng.uniform(-radius, radius, size=(size, len(founder)))
    return np.clip(founder + offsets, -1, 1)


def variation_operators(config, dimension):
    probability = config.mutation_probability_per_variable
    if probability is None:
        probability = 1 / dimension
    return (
        SBX(prob=config.crossover_probability, prob_var=0.5, eta=config.crossover_eta),
        PM(prob=1.0, prob_var=probability, eta=config.mutation_eta),
    )


def breed_island(problem, decisions, objectives, size, crossover, mutation, rng):
    pairs = tournament_pairs(objectives, size, rng)
    children = crossover.do(problem, Population.new("X", decisions), parents=pairs, random_state=rng)
    return mutation.do(problem, children[:size], random_state=rng).get("X")


def combination_sources(founder_count, dimension, limit, rng):
    if founder_count ** dimension <= limit:
        return np.array(list(product(range(founder_count), repeat=dimension)), dtype=int)

    # 抽样来源索引，避免构造高维笛卡尔积。保留原代表对应的对角组合。
    sources = [(i,) * dimension for i in range(founder_count)]
    chosen = set(sources)
    sampler = random.Random(int(rng.integers(2**63)))
    while len(sources) < limit:
        source = tuple(sampler.randrange(founder_count) for _ in range(dimension))
        if source not in chosen:
            chosen.add(source)
            sources.append(source)
    return np.asarray(sources)
