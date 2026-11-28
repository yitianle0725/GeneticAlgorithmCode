from dataclasses import dataclass


@dataclass(frozen=True)
class TeacherConfig:
    population_size: int = 120
    founder_count: int = 6
    max_evaluations: int = 2400
    local_rounds: int | None = None
    expansion_radius: float = 1 / 6
    crossover_probability: float = 1.0
    crossover_eta: float = 30.0
    mutation_probability_per_variable: float | None = None
    mutation_eta: float = 20.0
    max_combination_candidates: int = 216

    def combination_count(self, decision_count: int) -> int:
        return min(self.founder_count ** decision_count, self.max_combination_candidates)

    def validate(self, decision_count: int, *, keep_founder: bool = False) -> None:
        if self.founder_count < 2 or self.population_size < 2 * self.founder_count:
            raise ValueError("需要至少两个起源者，每岛至少两个个体")
        if self.max_combination_candidates < self.founder_count:
            raise ValueError("组合上限必须容纳所有原代表")
        reserve = self.combination_count(decision_count) - self.founder_count
        round_cost = 2 * self.population_size - (self.founder_count if keep_founder else 0)
        if self.max_evaluations < self.founder_count + round_cost + reserve:
            raise ValueError("评价预算必须容纳初始化、一轮完整局部搜索及预留组合")
        if self.local_rounds is not None and self.local_rounds < 1:
            raise ValueError("local_rounds 必须大于零")
        if self.local_rounds is not None and (
            self.founder_count + round_cost * self.local_rounds + reserve
            > self.max_evaluations
        ):
            raise ValueError("预算不足以执行指定的完整局部轮数和最终组合")
        if not 0 < self.expansion_radius <= 2:
            raise ValueError("expansion_radius 必须在 (0,2] 内")
        if not 0 <= self.crossover_probability <= 1:
            raise ValueError("crossover_probability 必须在 [0,1] 内")
        if self.mutation_probability_per_variable is not None and not (
            0 <= self.mutation_probability_per_variable <= 1
        ):
            raise ValueError("逐变量变异概率必须在 [0,1] 内")
        if not (1 <= self.crossover_eta < float("inf") and 1 <= self.mutation_eta < float("inf")):
            raise ValueError("交叉和变异分布指数必须为有限数且不小于1")
