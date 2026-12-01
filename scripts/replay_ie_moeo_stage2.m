function summary = replay_ie_moeo_stage2(batch)
% Compare two output rules on the saved v2.2 founders and identical candidates.
    arguments
        batch (1,1) string = "platemo_cec_v22_formal"
    end
    assert(~isempty(regexp(batch, '^[a-zA-Z0-9][a-zA-Z0-9_-]*$', 'once')), 'Invalid batch name');
    repo = fileparts(fileparts(mfilename('fullpath')));
    root = fullfile(repo, 'results', 'ie_moeo_platemo');
    directory = fullfile(root, 'batches', batch);
    manifest = load(fullfile(directory, 'manifest.mat'), 'tasks');
    tasks = manifest.tasks(strcmp({manifest.tasks.algorithm}, 'teacher_v22_archive') & ...
        ismember({manifest.tasks.problem}, {'mmf14_a', 'mmf13_l'}));
    assert(numel(tasks) == 42, 'Expected the 42 formal v2.2 runs for MMF14_a and MMF13_l');

    cec = fullfile(repo, 'data', 'cec2020');
    platemo = fullfile(cec, 'platemo', 'PlatEMO');
    previousPath = path;
    restorePath = onCleanup(@() path(previousPath)); %#ok<NASGU>
    addpath(fullfile(repo, 'src', 'ie_moeo_platemo'), fullfile(repo, 'src', 'ie_moeo_experiment', 'matlab'), ...
        fullfile(platemo, 'Problems'), fullfile(platemo, 'Algorithms', 'Utility functions'), fullfile(platemo, 'Metrics'));
    archive = fullfile(cec, 'CEC2020 MMO test problems.zip');
    bytes = java.nio.file.Files.readAllBytes(java.io.File(archive).toPath());
    hash = java.security.MessageDigest.getInstance('SHA-256').digest(bytes);
    digest = lower(reshape(dec2hex(typecast(hash,'uint8'),2).',1,[]));
    archiveDirectory = iePlatEMOCECArchive(archive, fullfile(cec,'cache'), digest);

    names = {'problem','seed','budget','phase1_fe','stage2_fe','candidate_count','output_count','branch_1','branch_2', ...
        'branch1_igdx_global','branch1_igdx_local','branch2_igdx_global','branch2_igdx_local', ...
        'worst_branch_igdx_global','worst_branch_igdx_local','igd_plus_global','igd_plus_local'};
    rows = cell(numel(tasks), numel(names));
    neighborCount = 10;
    for caseName = ["mmf14_a","mmf13_l"]
        indices = find(strcmp({tasks.problem}, caseName));
        assert(isequal(sort([tasks(indices).seed]), 1001:1021), 'Unexpected formal seeds for %s', caseName);
        [problem, reference] = iePlatEMOProblem(tasks(indices(1)), archiveDirectory, platemo);
        [references, branchNames] = referenceBranches(caseName, reference.ps);
        for index = indices
            task = tasks(index);
            file = fullfile(root, 'runs', task.algorithm, task.id + ".mat");
            stored = load(file, 'result');
            result = stored.result;
            assert(strcmp(result.task.id, task.id), 'Saved run does not match its manifest: %s', file);
            [X, F, stage2FE] = replayCandidates(problem, result.combination);
            phase1FE = result.round_history.fe(end);
            assert(phase1FE + stage2FE == result.actual_fe && result.actual_fe <= task.budget, ...
                'The replay must use the original evaluation budget');

            globalFront = find(NDSort(F, 1) == 1);
            [match, order] = ismember(result.decisions, X(globalFront, :), 'rows');
            assert(numel(globalFront) == size(result.decisions, 1) && all(match) && ...
                max(abs(result.objectives - F(globalFront(order), :)), [], 'all') < 1e-10, ...
                'Replay must reproduce the saved global front');
            normalizedX = (X - problem.lower) ./ (problem.upper - problem.lower);
            localFront = selectLocalFront(normalizedX, F, neighborCount, numel(globalFront));
            control = scores(X(globalFront,:), F(globalFront,:), references, reference.pf);
            alternative = scores(X(localFront,:), F(localFront,:), references, reference.pf);
            assert(abs(control(4) - result.metrics.igd_plus) < 1e-10, 'Replay IGD+ differs from the saved metric');
            rows(index,:) = {caseName,task.seed,task.budget,phase1FE,stage2FE,size(X,1),numel(globalFront), ...
                branchNames(1),branchNames(2),control(1),alternative(1),control(2),alternative(2), ...
                control(3),alternative(3),control(4),alternative(4)};
        end
    end
    pairs = cell2table(rows, 'VariableNames', names);
    summary = summarizePairs(pairs);
    output = fullfile(directory, 'stage2_branch_replay');
    if ~isfolder(output), mkdir(output); end
    writetable(pairs, fullfile(output, 'pairs.csv'));
    writetable(summary, fullfile(output, 'summary.csv'));
    disp(summary);
    fprintf('Verified and compared %d saved runs. Report: %s\n', height(pairs), output);
end

function [X, F, evaluations] = replayCandidates(problem, combination)
    founders = combination.founder_decisions;
    assert(size(founders, 2) == 3 && combination.source_combinations == size(founders, 1)^3, ...
        'Replay requires exhaustive combinations of three coordinates');
    % The original enumerator varies the last coordinate fastest.
    [x3,x2,x1] = ndgrid(founders(:,3), founders(:,2), founders(:,1));
    X = unique([x1(:),x2(:),x3(:)], 'rows', 'stable');
    [known, index] = ismember(X, founders, 'rows');
    evaluations = nnz(~known);
    assert(size(X, 1) == combination.unique_candidates && evaluations == combination.combination_evaluations, ...
        'Candidate count or evaluation count differs from the saved run');
    before = problem.actual_fe;
    F = zeros(size(X, 1), problem.M);
    F(known,:) = combination.founder_objectives(index(known),:);
    if any(~known), F(~known,:) = problem.CalObj(X(~known,:)); end
    assert(problem.actual_fe - before == evaluations, 'Unexpected number of candidate evaluations');
end

function selected = selectLocalFront(X, F, neighborCount, targetCount)
    distances = pdist2(X, X);
    distances(1:size(X,1)+1:end) = inf;
    [~, nearest] = mink(distances, min(neighborCount, size(X,1)-1), 2);
    eligible = true(size(X,1),1);
    for index = 1:size(X,1)
        nearby = F(nearest(index,:),:);
        eligible(index) = ~any(all(nearby <= F(index,:),2) & any(nearby < F(index,:),2));
    end
    assert(nnz(eligible) >= targetCount, 'Local front must contain all global-front candidates');
    % Start near the candidate ideal, then retain the most distant decision each time.
    ideal = min(F, [], 1);
    normalizedF = (F - ideal) ./ max(max(F, [], 1) - ideal, eps);
    quality = sum(normalizedF.^2, 2);
    quality(~eligible) = inf;
    [~, first] = min(quality);
    selected = zeros(1, targetCount);
    selected(1) = first;
    gap = inf(size(eligible));
    eligible(first) = false;
    for slot = 2:targetCount
        gap = min(gap, distances(:,selected(slot-1)));
        gap(~eligible) = -inf;
        [~, selected(slot)] = max(gap);
        eligible(selected(slot)) = false;
    end
end

function [branches, names] = referenceBranches(problem, ps)
    % Reference labels are used only for scoring, after selection.
    if problem == "mmf14_a"
        first = ps(:,3) - 0.5*sin(pi*ps(:,2)) < 0.25;
        names = ["global_1","global_2"];
    else
        first = ps(:,2) + sqrt(ps(:,3)) < 1;
        names = ["global","local"];
    end
    assert(any(first) && any(~first), 'Missing a reference decision branch');
    branches = {ps(first,:), ps(~first,:)};
end

function values = scores(X, F, branches, pf)
    first = mean(pdist2(X, branches{1}, 'euclidean', 'Smallest', 1));
    second = mean(pdist2(X, branches{2}, 'euclidean', 'Smallest', 1));
    values = [first, second, max(first,second), IGDp(SOLUTION(X,F,zeros(size(X,1),1)), pf)];
end

function summary = summarizePairs(pairs)
    metricKeys = ["branch1_igdx","branch2_igdx","worst_branch_igdx","igd_plus"];
    rows = cell(8, 8);
    row = 0;
    for name = ["mmf14_a","mmf13_l"]
        group = pairs(pairs.problem == name, :);
        displayNames = [group.branch_1(1) + "_igdx",group.branch_2(1) + "_igdx",metricKeys(3:4)];
        for index = 1:numel(metricKeys)
            control = group.(metricKeys(index) + "_global");
            alternative = group.(metricKeys(index) + "_local");
            delta = alternative - control;
            row = row + 1;
            rows(row,:) = {name,displayNames(index),height(group),mean(control),mean(alternative), ...
                mean(delta),nnz(delta < -1e-12),nnz(delta > 1e-12)};
        end
    end
    summary = cell2table(rows, 'VariableNames', {'problem','metric','paired_seeds','global_mean','local_mean', ...
        'local_minus_global','local_wins','local_losses'});
end
