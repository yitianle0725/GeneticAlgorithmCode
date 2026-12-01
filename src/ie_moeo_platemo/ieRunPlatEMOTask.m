function result = ieRunPlatEMOTask(task, registry, scratch, platemo)
    oldPath = path;
    restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
    solver = registry.(task.algorithm);
    if ~isempty(solver.folder), addpath(solver.folder); end
    rng(1, 'twister');
    [problem, reference] = iePlatEMOProblem(task, scratch, platemo);
    rng(task.seed, 'twister');
    start = tic;
    reason = 'native_stop';
    roundHistory = table();
    combination = struct();
    switch task.algorithm
        case 'mo_ring_pso_scd'
            assert(mod(task.budget, task.population) == 0, 'Ring PSO requires a whole population budget');
            iterations = task.budget / task.population - 1;
            [decisions, objectives] = MO_Ring_PSO_SCD(@(x) problem.CalObj(x), problem.lower, ...
                problem.upper, problem.M, task.population, iterations);
            assert(problem.actual_fe == task.budget, 'Ring PSO FE accounting mismatch');
        case 'mmoea_dc'
            adapter = IELegacyGlobal(problem);
            try
                MMOEAC(adapter);
            catch failure
                reason = budgetStop(failure);
            end
            population = adapter.population;
            decisions = population.decs;
            objectives = population.objs;
        otherwise
            parameters = {};
            if strcmp(solver.entry, 'IEMOEO')
                cfg = task.settings;
                proM = 1;
                if ~isempty(cfg.mutationProbabilityPerVariable)
                    validateattributes(cfg.mutationProbabilityPerVariable, {'numeric'}, {'scalar','>=',0,'<=',1});
                    proM = cfg.mutationProbabilityPerVariable * problem.D;
                end
                parameters = {'parameter', {task.algorithm, cfg.founderCount, cfg.expansionRadius, ...
                    cfg.maxCombinationCandidates, cfg.localRounds, cfg.crossoverProbability, cfg.crossoverEta, ...
                    proM, cfg.mutationEta}};
                if strcmp(task.algorithm,'teacher_v23_multi')
                    parameters{2} = [parameters{2}, {false,cfg.representativesPerIsland,cfg.founderArchive,task.seed}];
                end
            end
            algorithm = feval(solver.entry, parameters{:}, 'save', 1, 'outputFcn', @(~, ~) []);
            try
                algorithm.Solve(problem);
            catch failure
                reason = budgetStop(failure);
            end
            assert(~isempty(algorithm.result), 'Algorithm returned no complete population');
            population = algorithm.result{end,2};
            if ismember(task.algorithm, {'nsga2','nsga3','rvea','age_moea_ii'})
                population = population.best;
            end
            decisions = population.decs;
            objectives = population.objs;
            if isa(algorithm, 'IEMOEO')
                roundHistory = algorithm.roundHistory;
                combination = algorithm.combination;
            end
    end
    elapsed = toc(start);
    actualFE = problem.actual_fe;
    assert(actualFE <= task.budget && actualFE > 0, 'Run returned an invalid FE count');
    assert(~isempty(decisions) && all(isfinite([decisions,objectives]), 'all'), 'Run returned no valid solutions');
    if actualFE == task.budget, reason = 'evaluation_budget'; end
    result = struct('task', task, 'decisions', decisions, 'objectives', objectives, ...
        'actual_fe', actualFE, 'actual_population', problem.N, 'runtime_seconds', elapsed, ...
        'termination', reason, 'round_history', roundHistory, 'combination', combination, ...
        'metrics', iePlatEMOMetrics(decisions, objectives, reference, task));
end

function reason = budgetStop(failure)
    if ~strcmp(failure.identifier, 'IECEC:Budget'), rethrow(failure); end
    reason = 'next_native_operation_exceeds_budget';
end
