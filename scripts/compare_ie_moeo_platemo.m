function comparison = compare_ie_moeo_platemo(batch, referenceBatch)
% Compare v2.2 with saved PlatEMO results using matched seeds and settings.
    arguments
        batch (1,1) string
        referenceBatch (1,1) string = "platemo_cec_9alg_formal"
    end
    repo = fileparts(fileparts(mfilename('fullpath')));
    root = fullfile(repo, 'results', 'ie_moeo_platemo');
    [current, destination] = readManifest(root, batch);
    reference = readManifest(root, referenceBatch);
    current = current(strcmp({current.algorithm}, 'teacher_v22_archive'));
    assert(~isempty(current), 'Batch %s has no IEMOEO_v2.2 tasks', batch);

    metrics = ["igdx", "igd_plus", "igdf", "inverse_psp", "inverse_hv"];
    focus = ["mmf14", "mmf14_a", "mmf13", "mmf13_l", "mmf15", "mmf15_a", "mmf15_l", "mmf15_a_l", "mmf2", "mmf4"];
    problems = unique([focus, string({current.problem})], 'stable');
    algorithms = unique(string({reference.algorithm}), 'stable');
    rows = cell(0, 15);
    for problem = problems
        newProblem = current(strcmp({current.problem}, problem));
        oldProblem = reference(strcmp({reference.problem}, problem));
        configurations = unique([[newProblem.objectives]', [newProblem.population]', [newProblem.budget]'], 'rows');
        for configuration = configurations'
            objectives = configuration(1);
            population = configuration(2);
            budget = configuration(3);
            target = matchConfiguration(newProblem, objectives, population, budget);
            historical = matchConfiguration(oldProblem, objectives, population, budget);
            [newValues, newSaved] = readMetrics(root, target, metrics);
            for algorithm = algorithms
                baseline = historical(strcmp({historical.algorithm}, algorithm));
                [matched, indices] = ismember([target.seed], [baseline.seed]);
                for index = find(matched)
                    other = baseline(indices(index));
                    matches = strcmp(target(index).suite, other.suite);
                    if algorithm == "teacher_v2_late_radius"
                        matches = matches && isequaln(target(index).settings, other.settings);
                    end
                    matched(index) = matches;
                end
                [oldValues, oldSaved] = readMetrics(root, baseline(indices(matched)), metrics);
                pairedNew = newValues(matched, :);
                pairedSaved = newSaved(matched) & oldSaved;
                label = algorithm;
                if algorithm == "teacher_v2_late_radius", label = "IEMOEO_v2.1"; end
                for indicator = 1:numel(metrics)
                    valid = pairedSaved & isfinite(pairedNew(:, indicator)) & isfinite(oldValues(:, indicator));
                    a = pairedNew(valid, indicator);
                    b = oldValues(valid, indicator);
                    delta = a - b;
                    rows(end+1, :) = {problem, objectives, population, budget, label, metrics(indicator), ...
                        numel(target), nnz(matched), nnz(pairedSaved), nnz(valid), mean(a), mean(b), ...
                        mean(delta), nnz(delta < 0), nnz(delta > 0)}; %#ok<AGROW>
                end
            end
        end
    end
    comparison = cell2table(rows, 'VariableNames', ...
        {'problem','objectives','population','budget','baseline','metric','target_seeds', ...
         'matched_seeds','saved_pairs','finite_pairs','v22_mean','baseline_mean','v22_minus_baseline','wins','losses'});
    assert(~isempty(comparison) && any(comparison.saved_pairs > 0), 'No saved pairs across the two manifests');
    output = fullfile(destination, 'comparison.csv');
    writetable(comparison, output);
    selection = ismember(comparison.problem, ["mmf14","mmf14_a"]) & ...
        ismember(comparison.metric, ["igdx","igd_plus"]) & comparison.baseline == "IEMOEO_v2.1";
    disp(comparison(selection, {'problem','metric','saved_pairs','finite_pairs','v22_mean','baseline_mean','wins','losses'}));
    fprintf('Saved paired comparison: %s\n', output);
end

function [tasks, directory] = readManifest(root, batch)
    assert(~isempty(regexp(batch, '^[a-zA-Z0-9][a-zA-Z0-9_-]*$', 'once')), 'Invalid batch name');
    directory = fullfile(root, 'batches', batch);
    file = fullfile(directory, 'manifest.mat');
    assert(isfile(file), 'Missing experiment manifest: %s', file);
    saved = load(file, 'tasks');
    tasks = saved.tasks;
end

function matching = matchConfiguration(tasks, objectives, population, budget)
    matching = tasks([tasks.objectives] == objectives & [tasks.population] == population & [tasks.budget] == budget);
end

function [values, available] = readMetrics(root, tasks, metrics)
    values = nan(numel(tasks), numel(metrics));
    available = false(numel(tasks), 1);
    for index = 1:numel(tasks)
        task = tasks(index);
        file = fullfile(root, 'runs', task.algorithm, task.id + ".mat");
        if ~isfile(file), continue; end
        stored = load(file, 'result');
        assert(strcmp(stored.result.task.id, task.id), 'Stored result does not match its manifest: %s', file);
        available(index) = true;
        for metric = 1:numel(metrics)
            values(index, metric) = stored.result.metrics.(metrics(metric));
        end
    end
end
