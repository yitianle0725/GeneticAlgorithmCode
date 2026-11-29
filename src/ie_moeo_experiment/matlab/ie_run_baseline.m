function ie_run_baseline
    request = load('request.mat');
    % SciPy writes integer arguments as int64. PlatEMO uses MATLAB doubles for sizes.
    request.seed = double(request.seed);
    request.population = double(request.population);
    request.budget = double(request.budget);
    request.objectives = double(request.objectives);
    fprintf('algorithm=%s objective=%s budget=%d seed=%d\n', ...
        request.algorithm, request.objective, request.budget, request.seed);
    rng(request.seed, 'twister');
    addpath(request.algorithm_dir);
    objective = str2func(request.objective);
    progress_interval = max(1, floor(request.budget / 20));
    if strcmp(request.algorithm, 'mo_ring_pso_scd')
        actual_fe = 0;
        iterations = request.budget / request.population - 1;
        [X, F] = MO_Ring_PSO_SCD(@ring_objective, request.lower, request.upper, ...
            request.objectives, request.population, iterations);
        assert(actual_fe == request.budget, 'Ring PSO returned unexpected FE');
        termination = 'evaluation_budget';
    else
        addpath(fullfile(request.platemo_dir, 'Problems'));
        addpath(fullfile(request.platemo_dir, 'Algorithms'));
        addpath(fullfile(request.platemo_dir, 'Algorithms', 'Utility functions'));
        problem = IECEC2020Problem(request, objective);
        termination = 'evaluation_budget';
        if strcmp(request.algorithm, 'mmoea_dc')
            algorithm = IELegacyGlobal(problem);
            try
                MMOEAC(algorithm);
            catch error
                termination = handle_budget_error(error);
            end
            population = algorithm.population;
        else
            algorithm = feval(request.entry, 'save', 1, 'outputFcn', @(~, ~) []);
            try
                algorithm.Solve(problem);
            catch error
                termination = handle_budget_error(error);
            end
            assert(~isempty(algorithm.result), 'Algorithm returned no complete population');
            population = algorithm.result{end, 2};
        end
        assert(~isempty(population), 'Algorithm returned an empty population');
        X = population.decs;
        F = population.objs;
        actual_fe = problem.actual_fe;
        if actual_fe < request.budget && strcmp(termination, 'evaluation_budget')
            termination = 'native_stop_under_budget';
        end
    end
    fprintf('actual_fe=%d/%d solutions=%d termination=%s\n', ...
        actual_fe, request.budget, size(X, 1), termination);
    save('result.mat', 'X', 'F', 'actual_fe', 'termination', '-v7');

    function values = ring_objective(x)
        assert(actual_fe < request.budget, 'Ring PSO exceeded objective budget');
        values = objective(x);
        actual_fe = actual_fe + 1;
        if actual_fe == request.budget
            fprintf('ring_fe=%d/%d stage=finalizing\n', actual_fe, request.budget);
        elseif mod(actual_fe, progress_interval) == 0
            fprintf('ring_fe=%d/%d stage=evolution\n', actual_fe, request.budget);
        end
    end
end

function termination = handle_budget_error(error)
    if ~strcmp(error.identifier, 'IECEC:Budget')
        rethrow(error);
    end
    fprintf('%s\n', error.message);
    termination = 'next_native_operation_exceeds_budget';
end
