from dataclasses import dataclass

import numpy as np
from pymoo.core.problem import Problem

from .config import TeacherConfig
from .operators import breed_island, combination_sources, expand_founder, variation_operators
from .selection import first_front


@dataclass
class OptimizationResult:
    decisions: np.ndarray
    objectives: np.ndarray
    evaluations: int
    termination_reason: str


def island_sizes(total, count):
    size, remainder = divmod(total, count)
    return [size + (index < remainder) for index in range(count)]


def optimize_teacher(problem, config: TeacherConfig, seed: int, observe=None, *, keep_founder=False):
    """Run isolated founder cycles, then recombine their final representatives once."""
    if problem.has_constraints() or problem.xl is None or problem.xu is None:
        raise ValueError("导师流程版当前只支持有限盒约束的连续问题")
    lower, upper = np.asarray(problem.xl), np.asarray(problem.xu)
    if not np.isfinite([lower, upper]).all() or np.any(upper <= lower):
        raise ValueError("决策变量上下界必须有限且严格递增")
    config.validate(problem.n_var, keep_founder=keep_founder)
    rng = np.random.default_rng(seed)
    encoded_problem = Problem(n_var=problem.n_var, n_obj=problem.n_obj, xl=-1., xu=1.)
    crossover, mutation = variation_operators(config, problem.n_var)
    evaluations = 0

    def decode(encoded):
        return lower + (encoded + 1) * (upper - lower) / 2

    def evaluate(encoded):
        nonlocal evaluations
        if evaluations + len(encoded) > config.max_evaluations:
            raise RuntimeError("目标评价将超过总 FE 上限")
        values = problem.evaluate(decode(encoded), return_values_of=["F"])
        evaluations += len(encoded)
        if not np.isfinite(values).all():
            raise RuntimeError("目标评价出现非有限值")
        return values

    founder_count = config.founder_count
    reused_founders = founder_count if keep_founder else 0
    candidate_count = config.combination_count(problem.n_var)
    # P个原代表已评价，组合中最多只有其余来源需要新评价。
    combination_reserve = candidate_count - founder_count
    local_limit = config.max_evaluations - combination_reserve
    founders = rng.uniform(-1., 1., size=(founder_count, problem.n_var))
    founder_objectives = evaluate(founders)
    if observe is not None:
        observe("initialization", {"fe": evaluations, "founders": founder_count,
                                    "combination_reserve": combination_reserve},
                decode(founders), founder_objectives)

    round_number = 0
    while config.local_rounds is None or round_number < config.local_rounds:
        available = local_limit - evaluations
        parent_count = min(config.population_size, (available + reused_founders) // 2)
        if parent_count < 2 * founder_count:
            break
        expansion_count = parent_count - reused_founders
        offspring_count = min(config.population_size, available - expansion_count)
        parent_sizes = island_sizes(parent_count, founder_count)
        offspring_sizes = island_sizes(offspring_count, founder_count)
        round_number += 1
        for index, (parent_size, child_size) in enumerate(zip(parent_sizes, offspring_sizes)):
            if observe is not None:
                observe("island_start", {"round": round_number, "island": index + 1,
                                         "fe": evaluations, "parents": parent_size,
                                         "offspring": child_size}, None, None)
            new_parent_count = parent_size - int(keep_founder)
            parents = expand_founder(founders[index], new_parent_count, config.expansion_radius, rng)
            parent_values = evaluate(parents)
            if keep_founder:
                parents = np.vstack((founders[index], parents))
                parent_values = np.vstack((founder_objectives[index], parent_values))
            children = breed_island(encoded_problem, parents, parent_values, child_size,
                                    crossover, mutation, rng)
            values = evaluate(children)
            candidates = children
            if keep_founder:
                candidates = np.vstack((parents, children))
                values = np.vstack((parent_values, values))
            selected = rng.choice(first_front(values))
            founders[index], founder_objectives[index] = candidates[selected], values[selected]
        if observe is not None:
            details = {"round": round_number, "fe": evaluations,
                       "expansion_evaluations": expansion_count, "offspring_evaluations": offspring_count,
                       "founders": founder_count, "partial": parent_count < config.population_size}
            if keep_founder:
                details.update(reused_founders=reused_founders, selection_candidates=parent_count + offspring_count)
            observe("local_round", details, decode(founders), founder_objectives)

    if observe is not None:
        observe("combination_start", {"round": round_number, "fe": evaluations}, None, None)
    sources = combination_sources(founder_count, problem.n_var, candidate_count, rng)
    combined = founders[sources, np.arange(problem.n_var)]
    unique_indices = np.unique(combined, axis=0, return_index=True)[1]
    candidates = combined[np.sort(unique_indices)]
    feasible = np.all((candidates >= -1) & (candidates <= 1), axis=1)
    candidates = candidates[feasible]
    if not len(candidates):
        raise RuntimeError("最终组合没有可行候选")
    evaluated = {tuple(point): values for point, values in zip(founders, founder_objectives)}
    new_indices = [index for index, point in enumerate(candidates) if tuple(point) not in evaluated]
    if new_indices:
        new_points = candidates[new_indices]
        evaluated.update(zip(map(tuple, new_points), evaluate(new_points)))
    values = np.asarray([evaluated[tuple(point)] for point in candidates])
    selected = first_front(values)
    decisions, objectives = decode(candidates[selected]), values[selected]
    if observe is not None:
        observe("combination", {"round": round_number, "fe": evaluations,
                                "source_combinations": len(sources),
                                "unique_candidates": len(unique_indices),
                                "feasible_candidates": len(candidates),
                                "combination_evaluations": len(new_indices),
                                "reused_representatives": len(candidates) - len(new_indices),
                                "remaining_evaluations": config.max_evaluations - evaluations},
                decisions, objectives)
    reason = "local_round_limit" if config.local_rounds is not None else "evaluation_budget"
    return OptimizationResult(decisions, objectives, evaluations, reason)
