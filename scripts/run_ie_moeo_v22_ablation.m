function summary = run_ie_moeo_v22_ablation(batch, referenceBatch)
% Test one mechanism at a time on the same v2.2 search trajectories.
    arguments
        batch (1,1) string = "platemo_cec_v22_formal"
        referenceBatch (1,1) string = "platemo_cec_9alg_formal"
    end
    repo = fileparts(fileparts(mfilename('fullpath')));
    root = fullfile(repo,'results','ie_moeo_platemo');
    assert(all(~cellfun(@isempty,regexp(cellstr([batch,referenceBatch]),'^[a-zA-Z0-9][a-zA-Z0-9_-]*$','once'))), ...
        'Invalid batch name');
    plan = load(fullfile(root,'batches',batch,'manifest.mat'),'tasks');
    historical = load(fullfile(root,'batches',referenceBatch,'manifest.mat'),'tasks');
    problems = ["mmf14_a","mmf13_l"];
    tasks = plan.tasks(strcmp({plan.tasks.algorithm},'teacher_v22_archive') & ismember({plan.tasks.problem},problems));
    assert(numel(tasks)==42, 'Expected 42 formal v2.2 runs for MMF14_a and MMF13_l');

    cec = fullfile(repo,'data','cec2020');
    platemo = fullfile(cec,'platemo','PlatEMO');
    previousPath = path;
    restorePath = onCleanup(@() path(previousPath)); %#ok<NASGU>
    addpath(fullfile(repo,'src','ie_moeo_platemo'),fullfile(repo,'src','ie_moeo_experiment','matlab'), ...
        fullfile(platemo,'Problems'),fullfile(platemo,'Algorithms'), ...
        fullfile(platemo,'Algorithms','Utility functions'),fullfile(platemo,'Metrics'));
    archive = fullfile(cec,'CEC2020 MMO test problems.zip');
    bytes = java.nio.file.Files.readAllBytes(java.io.File(archive).toPath());
    hash = java.security.MessageDigest.getInstance('SHA-256').digest(bytes);
    digest = lower(reshape(dec2hex(typecast(hash,'uint8'),2).',1,[]));
    cecRoot = iePlatEMOCECArchive(archive,fullfile(cec,'cache'),digest);

    mechanisms = ["v22","multi_representatives","block_inheritance","local_quota","coordinates_matched"];
    baselines = ["rvea","hrea","trimoeatar"];
    labels = [mechanisms,baselines];
    rows = cell(numel(tasks)*numel(labels),19);
    row = 0;
    completed = 0;
    for name = problems
        group = tasks(strcmp({tasks.problem},name));
        assert(isequal(sort([group.seed]),1001:1021),'Unexpected formal seeds for %s',name);
        for task = group
            started = tic;
            saved = loadResult(root,task);
            [problem,reference] = iePlatEMOProblem(task,cecRoot,platemo);
            branches = referenceBranches(name,reference.ps);
            trace = traceOriginal(problem,task,saved);
            phase1FE = saved.round_history.fe(end);
            stage2Limit = saved.combination.combination_evaluations;
            boundWidth = problem.upper - problem.lower;
            stream = RandStream('mt19937ar','Seed',task.seed);

            founderX = trace.founder_decisions;
            founderF = trace.founder_objectives;
            [donorX,donorF] = islandRepresentatives(trace,boundWidth);
            [multiX,multiF,multiFE] = evaluateCombinations(problem, ...
                combinations(donorX,[1,2,3]),donorX,donorF,stage2Limit,stream);
            [blockX,blockF,blockFE] = evaluateCombinations(problem, ...
                combinations(founderX,[1,2,2]),founderX,founderF,stage2Limit,stream);
            [matchedX,matchedF,matchedFE] = evaluateCombinations(problem, ...
                trace.candidate_decisions,founderX,founderF,blockFE,stream);
            assert(multiFE == stage2Limit && matchedFE == blockFE,'Comparison evaluation counts differ');
            local = localQuota((trace.candidate_decisions-problem.lower)./boundWidth,trace.candidate_objectives);
            candidateX = {trace.candidate_decisions,multiX,blockX,trace.candidate_decisions,matchedX};
            candidateF = {trace.candidate_objectives,multiF,blockF,trace.candidate_objectives,matchedF};
            donorCounts = [size(founderX,1),size(donorX,1),repmat(size(founderX,1),1,3)];
            evaluations = [stage2Limit,multiFE,blockFE,stage2Limit,matchedFE];
            for method = 1:numel(mechanisms)
                X = candidateX{method};
                F = candidateF{method};
                selected = NDSort(F,1)==1;
                if mechanisms(method)=="local_quota"
                    assert(numel(local)==nnz(selected),'Local quota changed the output size');
                    selected = local;
                end
                assert(phase1FE + evaluations(method) <= task.budget,'Outcome exceeds the evaluation budget');
                pre = scoreSet(X,F,branches,reference.pf);
                post = scoreSet(X(selected,:),F(selected,:),branches,reference.pf);
                row = row+1;
                rows(row,:) = {name,task.seed,mechanisms(method),task.budget,phase1FE,evaluations(method), ...
                    phase1FE+evaluations(method),donorCounts(method),size(X,1),size(X(selected,:),1), ...
                    pre(1),pre(2),pre(3),pre(4),post(1),post(2),post(3),post(4),post(5)};
            end
            for algorithm = baselines
                match = strcmp({historical.tasks.algorithm},algorithm) & strcmp({historical.tasks.problem},name) & ...
                    strcmp({historical.tasks.suite},task.suite) & [historical.tasks.seed]==task.seed & ...
                    [historical.tasks.objectives]==task.objectives & [historical.tasks.population]==task.population & ...
                    [historical.tasks.budget]==task.budget;
                assert(nnz(match)==1,'Expected one matched task for %s on %s seed %d',algorithm,name,task.seed);
                result = loadResult(root,historical.tasks(match));
                post = scoreSet(result.decisions,result.objectives,branches,reference.pf);
                row = row+1;
                rows(row,:) = {name,task.seed,algorithm,task.budget,nan,nan,result.actual_fe,nan,nan,size(result.decisions,1), ...
                    nan,nan,nan,nan,post(1),post(2),post(3),post(4),post(5)};
            end
            completed = completed+1;
            fprintf('[%d/%d][%.2fs][completed] %s seed=%d stage2 FE=%d/%d/%d/%d\n', ...
                completed,numel(tasks),toc(started),name,task.seed,evaluations(1:4));
        end
    end
    runs = cell2table(rows,'VariableNames',{'problem','seed','method','budget','stage1_fe','stage2_fe','actual_fe', ...
        'donors','candidates','solutions','candidate_igdx','candidate_igd_plus','candidate_branch1_igdx', ...
        'candidate_branch2_igdx','igdx','igd_plus','branch1_igdx','branch2_igdx','worst_branch_igdx'});
    summary = groupsummary(runs,{'problem','method'},{'mean','std'}, ...
        {'actual_fe','stage2_fe','donors','solutions','candidate_igdx','candidate_igd_plus','candidate_branch1_igdx', ...
        'candidate_branch2_igdx','igdx','igd_plus','branch1_igdx','branch2_igdx','worst_branch_igdx'});
    comparisons = comparePairs(runs,problems,mechanisms(2:4),["v22",baselines]);
    output = fullfile(root,'batches',batch,'stage2_mechanism_ablation');
    if ~isfolder(output), mkdir(output); end
    writetable(runs,fullfile(output,'runs.csv'));
    writetable(summary,fullfile(output,'summary.csv'));
    writetable(comparisons,fullfile(output,'comparisons.csv'));
    disp(summary(:,{'problem','method','mean_stage2_fe','mean_solutions','mean_igdx','mean_igd_plus'}));
    fprintf('Saved paired ablation: %s\n',output);
end

function result = loadResult(root,task)
    file = fullfile(root,'runs',task.algorithm,task.id + ".mat");
    stored = load(file,'result');
    result = stored.result;
    assert(strcmp(result.task.id,task.id),'Stored result does not match its manifest: %s',file);
end

function trace = traceOriginal(problem,task,saved)
    cfg = task.settings;
    proM = 1;
    if ~isempty(cfg.mutationProbabilityPerVariable), proM = cfg.mutationProbabilityPerVariable*problem.D; end
    parameters = {task.algorithm,cfg.founderCount,cfg.expansionRadius,cfg.maxCombinationCandidates,cfg.localRounds, ...
        cfg.crossoverProbability,cfg.crossoverEta,proM,cfg.mutationEta,true};
    rng(task.seed,'twister');
    algorithm = IEMOEO('parameter',parameters,'save',1,'outputFcn',@(~,~) []);
    algorithm.Solve(problem);
    trace = algorithm.combination;
    population = algorithm.result{end,2};
    assert(isequal(algorithm.roundHistory,saved.round_history) && ...
        isequal(trace.founder_decisions,saved.combination.founder_decisions) && ...
        isequal(trace.founder_objectives,saved.combination.founder_objectives) && ...
        isequal(population.decs,saved.decisions) && isequal(population.objs,saved.objectives) && ...
        problem.actual_fe==saved.actual_fe,'Cannot reproduce the saved v2.2 run for %s seed %d',task.problem,task.seed);
end

function [X,F] = islandRepresentatives(trace,width)
    X = trace.founder_decisions;
    F = trace.founder_objectives;
    for island = 1:numel(trace.island_decisions)
        [points,index] = unique(trace.island_decisions{island},'rows','stable');
        objectives = trace.island_objectives{island}(index,:);
        available = (NDSort(objectives,1)==1)' & any(points~=X(island,:),2);
        anchor = X(island,:);
        gap = inf(size(available));
        for extra = 1:min(2,nnz(available))
            gap = min(gap,vecnorm((points-anchor)./width,2,2));
            gap(~available) = -inf;
            [~,selected] = max(gap);
            anchor = points(selected,:);
            X(end+1,:) = anchor; %#ok<AGROW>
            F(end+1,:) = objectives(selected,:); %#ok<AGROW>
            available(selected) = false;
        end
    end
    [X,index] = unique(X,'rows','stable');
    F = F(index,:);
end

function X = combinations(donors,blocks)
    count = size(donors,1);
    groups = max(blocks);
    ordinal = (0:count^groups-1)';
    X = zeros(numel(ordinal),size(donors,2));
    for dimension = 1:size(donors,2)
        source = mod(floor(ordinal/count^(groups-blocks(dimension))),count)+1;
        X(:,dimension) = donors(source,dimension);
    end
    X = unique(X,'rows','stable');
end

function [X,F,count] = evaluateCombinations(problem,X,donorX,donorF,limit,stream)
    [known,indices] = ismember(X,donorX,'rows');
    novel = find(~known);
    if numel(novel)>limit
        novel = novel(randperm(stream,numel(novel),limit));
    end
    count = numel(novel);
    % A fresh CEC adapter for this arm isolates its objective-evaluation counter.
    request = struct('population',problem.N,'budget',problem.maxFE,'objectives',problem.M, ...
        'lower',problem.lower,'upper',problem.upper);
    evaluation = IECEC2020Problem(request,problem.parameter{3});
    F = donorF(indices(known),:);
    if count>0, F = [F; evaluation.CalObj(X(novel,:))]; end
    X = X([find(known);novel],:);
    assert(evaluation.actual_fe==count,'Combination evaluation counter mismatch');
end

function chosen = localQuota(X,F)
    globalFront = NDSort(F,1)==1;
    chosen = find(globalFront);
    % Keep at least one global solution and protect one minimum per objective.
    [~,extremes] = min(F(chosen,:),[],1);
    protected = chosen(extremes);
    quota = min(max(1,floor(0.15*numel(chosen))),numel(chosen)-numel(unique(protected)));
    if quota==0, return; end
    distances = pdist2(X,X);
    distances(1:size(X,1)+1:end) = inf;
    [~,neighbors] = mink(distances,min(10,size(X,1)-1),2);
    eligible = find(~globalFront);
    local = false(size(eligible));
    for index = 1:numel(eligible)
        row = eligible(index);
        near = F(neighbors(row,:),:);
        local(index) = ~any(all(near<=F(row,:),2) & any(near<F(row,:),2));
    end
    eligible = eligible(local);
    quota = min(quota,numel(eligible));
    objectiveScale = max(max(F,[],1)-min(F,[],1),eps);
    for slot = 1:quota
        crowding = pdist2(F(chosen,:)./objectiveScale,F(chosen,:)./objectiveScale);
        crowding(1:numel(chosen)+1:end) = inf;
        nearest = min(crowding,[],2);
        nearest(ismember(chosen,protected)) = inf;
        [~,remove] = min(nearest);
        chosen(remove) = [];
    end
    for slot = 1:quota
        [~,pick] = max(min(distances(eligible,chosen),[],2));
        chosen(end+1) = eligible(pick); %#ok<AGROW>
        eligible(pick) = [];
    end
end

function branches = referenceBranches(problem,ps)
    if problem=="mmf14_a"
        first = ps(:,3)-0.5*sin(pi*ps(:,2)) < 0.25;
    else
        first = ps(:,2)+sqrt(ps(:,3)) < 1;
    end
    assert(any(first) && any(~first),'Expected two reference branches');
    branches = {ps(first,:),ps(~first,:)};
end

function values = scoreSet(X,F,branches,pf)
    first = pdist2(X,branches{1},'euclidean','Smallest',1);
    second = pdist2(X,branches{2},'euclidean','Smallest',1);
    igd = IGDp(SOLUTION(X,F,zeros(size(X,1),1)),pf);
    values = [mean([first,second]),igd,mean(first),mean(second),max(mean(first),mean(second))];
end

function comparisons = comparePairs(runs,problems,methods,references)
    metrics = ["igdx","igd_plus","branch1_igdx","branch2_igdx","worst_branch_igdx"];
    rows = cell(numel(problems)*(numel(methods)*numel(references)+1)*numel(metrics),11);
    row = 0;
    for problem = problems
        for method = methods
            baselines = references;
            if method=="block_inheritance", baselines(end+1) = "coordinates_matched"; end
            target = sortrows(runs(runs.problem==problem & runs.method==method,:),'seed');
            for baseline = baselines
                old = sortrows(runs(runs.problem==problem & runs.method==baseline,:),'seed');
                assert(isequal(target.seed,old.seed),'Seed pairing failed');
                for metric = metrics
                    delta = target.(metric)-old.(metric);
                    row = row+1;
                    rows(row,:) = {problem,method,baseline,metric,height(target),mean(target.(metric)), ...
                        mean(old.(metric)),mean(delta),mean(target.(metric))/mean(old.(metric)), ...
                        nnz(delta< -1e-12),nnz(delta>1e-12)};
                end
            end
        end
    end
    comparisons = cell2table(rows,'VariableNames',{'problem','method','baseline','metric','paired_seeds', ...
        'method_mean','baseline_mean','mean_delta','mean_ratio','wins','losses'});
end
