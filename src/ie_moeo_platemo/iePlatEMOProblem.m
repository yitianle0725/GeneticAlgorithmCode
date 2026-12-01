function [problem, reference] = iePlatEMOProblem(task, cecRoot, platemo)
    reference = struct('ps', [], 'pf', [], 'hv', 1.1 * ones(1, task.objectives));
    if strcmp(task.suite, 'cec2020')
        cases = ieCecCases;
        row = cases(strcmp(cases(:,1), task.problem), :);
        functions = fullfile(cecRoot, 'MM_testfunctions', 'functions');
        datasets = fullfile(cecRoot, 'MM_testfunctions', 'Reference_PSPF_data');
        addpath(functions);
        source = matchFile(functions, [task.problem, '.m']);
        data = load(matchFile(datasets, [task.problem, '_Reference_PSPF_data.mat']), 'PS', 'PF');
        [~, objectiveName] = fileparts(source);
        request = struct('population', task.population, 'budget', task.budget, ...
            'objectives', task.objectives, 'lower', row{2}, 'upper', row{3});
        problem = IECEC2020Problem(request, str2func(objectiveName));
        reference = struct('ps', data.PS, 'pf', data.PF, 'hv', row{4});
    elseif strcmp(task.suite, 'toy')
        base = struct('lower', -ones(1,3), 'upper', ones(1,3), 'CalObj', @toyObjectives);
        problem = IEPlatEMOBudget(base, task.population, 2, task.budget);
        reference.ps = [linspace(0, 1, 1000)', zeros(1000,2)];
        reference.pf = toyObjectives(reference.ps);
    else
        family = upper(task.problem(1:end-1));
        addpath(fullfile(platemo, 'Problems', 'Multi-objective optimization', family));
        parameters = {};
        if strcmp(family, 'WFG')
            k = 2 * (task.objectives - 1);
            dimension = k + 20;
            parameters = {'parameter', {k}};
        else
            tail = 10;
            if strcmp(task.problem, 'dtlz1'), tail = 5; end
            if strcmp(task.problem, 'dtlz7'), tail = 20; end
            dimension = task.objectives - 1 + tail;
        end
        base = feval(upper(task.problem), 'M', task.objectives, 'D', dimension, parameters{:});
        problem = IEPlatEMOBudget(base, task.population, task.objectives, task.budget);
        reference.pf = base.GetOptimum(1000);
    end
    assert(size(reference.pf, 2) == task.objectives && all(isfinite(reference.pf), 'all'), ...
        'Problem %s has invalid reference objectives', task.problem);
end

function path = matchFile(folder, name)
    files = dir(folder);
    index = strcmpi({files.name}, name);
    if nnz(index) ~= 1
        error('IEPlatEMO:CECFiles', 'Cannot find a unique %s in %s', name, folder);
    end
    path = fullfile(folder, files(index).name);
end

function values = toyObjectives(decisions)
    offset = sum(decisions(:, 2:end).^2, 2);
    values = [decisions(:, 1).^2 + offset, (decisions(:, 1) - 1).^2 + offset];
end
