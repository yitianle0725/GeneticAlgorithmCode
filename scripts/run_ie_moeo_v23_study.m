function summary = run_ie_moeo_v23_study(referenceBatch, workers)
% Paired v2.3 component ablations and representative-count sensitivity on CEC2020.
    arguments
        referenceBatch (1,1) string = "platemo_cec_v22_formal"
        workers (1,1) double {mustBeInteger,mustBePositive} = 4
    end
    assert(~isempty(regexp(referenceBatch,'^[a-zA-Z0-9][a-zA-Z0-9_-]*$','once')),'Invalid batch name');
    repo = fileparts(fileparts(mfilename('fullpath')));
    root = fullfile(repo,'results','ie_moeo_platemo');
    saved = load(fullfile(root,'batches',referenceBatch,'manifest.mat'),'tasks');
    tasks = saved.tasks(strcmp({saved.tasks.algorithm},'teacher_v22_archive') & strcmp({saved.tasks.suite},'cec2020'));
    assert(numel(tasks)==504,'Expected 24 CEC2020 problems and 21 v2.2 seeds each');

    cec = fullfile(repo,'data','cec2020');
    platemo = fullfile(cec,'platemo','PlatEMO');
    core = fullfile(repo,'src','ie_moeo_platemo');
    paths = {core,fullfile(repo,'src','ie_moeo_experiment','matlab'),fullfile(platemo,'Problems'), ...
        fullfile(platemo,'Algorithms'),fullfile(platemo,'Algorithms','Utility functions'),fullfile(platemo,'Metrics')};
    previousPath = path;
    restorePath = onCleanup(@() path(previousPath)); %#ok<NASGU>
    addpath(paths{:});
    cases = ieCecCases;
    problems = string(cases(:,1));
    for problem = problems(:,1)'
        selected = tasks(strcmp({tasks.problem},problem));
        assert(isequal(sort([selected.seed]),1001:1021),'Unexpected formal seeds for %s',problem);
    end
    archive = fullfile(cec,'CEC2020 MMO test problems.zip');
    cecRoot = iePlatEMOCECArchive(archive,fullfile(cec,'cache'),fileDigest(archive));
    output = fullfile(root,'batches','platemo_cec_v23_study');
    if ~isfolder(output), mkdir(output); end
    lock = java.io.RandomAccessFile(fullfile(output,'.writer.lock'),'rw');
    releaseLock = onCleanup(@() lock.close()); %#ok<NASGU>
    channel = lock.getChannel();
    token = channel.tryLock();
    assert(~isempty(token),'The v2.3 study is already running');
    sources = {mfilename('fullpath')+".m",fullfile(core,'IEMOEO.m'), ...
        fullfile(core,'ieIEMOEOCombineRepresentatives.m'),fullfile(core,'iePlatEMOMetrics.m')};
    fingerprint = strjoin(string(cellfun(@fileDigest,sources,'UniformOutput',false)),"") + version;
    hashed = java.security.MessageDigest.getInstance('SHA-256').digest(int8(char(fingerprint)));
    cache = fullfile(output,'paired_runs',hexDigest(hashed));
    if ~isfolder(cache), mkdir(cache); end

    rows = cell(1,numel(tasks));
    finished = 0;
    if workers==1
        for index = 1:numel(tasks)
            [rows{index},progress] = runPair(tasks(index),root,cache,cecRoot,platemo,paths);
            showProgress(progress);
        end
    else
        pool = gcp('nocreate');
        if isempty(pool)
            pool = parpool('Processes',workers);
            releasePool = onCleanup(@() delete(pool)); %#ok<NASGU>
        end
        assert(~isa(pool,'parallel.ThreadPool'),'Use a process-based MATLAB pool');
        queue = parallel.pool.DataQueue;
        afterEach(queue,@showProgress);
        parfor (index = 1:numel(tasks), workers)
            [outcome,progress] = runPair(tasks(index),root,cache,cecRoot,platemo,paths);
            rows{index} = outcome;
            send(queue,progress);
        end
    end
    runs = cell2table(vertcat(rows{:}),'VariableNames',{'problem','objectives','decision_variables','seed','arm', ...
        'archive','representatives_per_island','budget','stage1_fe','stage2_fe','actual_fe','rounds','archive_reuses', ...
        'representatives','solutions','igdx','igdf','igd_plus','inverse_psp','inverse_hv'});
    metrics = ["igdx","igdf","igd_plus","inverse_psp","inverse_hv"];
    summary = groupsummary(runs,{'problem','arm'},{'mean','std'}, ...
        [metrics,"actual_fe","stage1_fe","stage2_fe","rounds","archive_reuses","representatives","solutions"]);
    validPSP = groupsummary(runs,{'problem','arm'},@(x) nnz(isfinite(x)),'inverse_psp');
    assert(isequal(summary(:,{'problem','arm'}),validPSP(:,{'problem','arm'})),'Summary groups do not match');
    summary.finite_inverse_psp = validPSP{:,end};
    paired = compareArms(runs,metrics);
    writetable(runs,fullfile(output,'runs.csv'));
    writetable(summary,fullfile(output,'summary.csv'));
    writetable(paired,fullfile(output,'paired_comparisons.csv'));
    disp(summary(ismember(summary.problem,["mmf14_a","mmf13_l"]), ...
        {'problem','arm','mean_igdx','mean_igdf','mean_igd_plus','mean_inverse_psp','mean_inverse_hv'}));
    fprintf('Saved %d paired tasks and %d arm outcomes to %s\n',numel(tasks),height(runs),output);

    function showProgress(progress)
        finished = finished+1;
        fprintf('[%d/%d][%.2fs][%s] %s seed=%d\n',finished,numel(tasks),progress.seconds, ...
            progress.status,progress.problem,progress.seed);
    end
end

function [rows,progress] = runPair(task,root,cache,cecRoot,platemo,paths)
    started = tic;
    file = fullfile(cache,task.id+".mat");
    status = 'reused';
    if isfile(file)
        checkpoint = load(file,'rows');
        rows = checkpoint.rows;
    else
        addpath(paths{:});
        stored = load(fullfile(root,'runs',task.algorithm,task.id+".mat"),'result');
        old = stored.result;
        assert(strcmp(old.task.id,task.id),'Stored v2.2 result does not match the manifest');
        [problem,reference] = iePlatEMOProblem(task,cecRoot,platemo);
        limit = old.combination.combination_evaluations;
        [base,originalHistory,state] = solve(task,problem,true,true,limit);
        assert(isequal(originalHistory,old.round_history) && ...
            isequal(state.founder_decisions,old.combination.founder_decisions) && ...
            isequal(state.founder_objectives,old.combination.founder_objectives),'The archived search trajectory changed');
        assert(state.combination_evaluations==limit,'v2.3 uses a different second-stage evaluation count');
        rows = cell(6,20);
        rows(1,:) = resultRow(task,problem.D,"v23_r3",true,3,originalHistory,state,numel(base), ...
            iePlatEMOMetrics(base.decs,base.objs,reference,task));
        rows(2,:) = resultRow(task,problem.D,"no_multi_r1",true,1,old.round_history,old.combination, ...
            size(old.decisions,1),old.metrics);

        [withoutArchive,alternateHistory,alternateState] = solve(task,iePlatEMOProblem(task,cecRoot,platemo),false,false,limit);
        assert(all(alternateHistory.reused_archive==0) && alternateState.combination_evaluations==limit, ...
            'The no-archive arm did not respect the common stage-two budget');
        rows(3,:) = resultRow(task,problem.D,"no_archive_r3",false,3,alternateHistory,alternateState,numel(withoutArchive), ...
            iePlatEMOMetrics(withoutArchive.decs,withoutArchive.objs,reference,task));

        for count = [2,4,5]
            evaluator = iePlatEMOProblem(task,cecRoot,platemo);
            stream = RandStream('mt19937ar','Seed',task.seed);
            [front,combined] = ieIEMOEOCombineRepresentatives(evaluator,state,count,limit,stream);
            assert(evaluator.actual_fe==limit,'Sensitivity arm used a different evaluation count');
            rows(3+find([2,4,5]==count),:) = resultRow(task,problem.D,"r"+count,true,count,originalHistory, ...
                combined,numel(front),iePlatEMOMetrics(front.decs,front.objs,reference,task));
        end
        temporary = [tempname(cache),'.mat'];
        save(temporary,'rows');
        movefile(temporary,file,'f');
        status = 'completed';
    end
    progress = struct('seconds',toc(started),'status',status,'problem',task.problem,'seed',task.seed);
end

function [population, history, state] = solve(task,problem,archive,record,limit)
    cfg = task.settings;
    proM = 1;
    if ~isempty(cfg.mutationProbabilityPerVariable), proM = cfg.mutationProbabilityPerVariable*problem.D; end
    parameters = {'IEMOEO_v2.3',cfg.founderCount,cfg.expansionRadius,cfg.maxCombinationCandidates,cfg.localRounds, ...
        cfg.crossoverProbability,cfg.crossoverEta,proM,cfg.mutationEta,record,3,archive,task.seed,limit};
    rng(task.seed,'twister');
    algorithm = IEMOEO('parameter',parameters,'save',1,'outputFcn',@(~,~) []);
    algorithm.Solve(problem);
    population = algorithm.result{end,2};
    history = algorithm.roundHistory;
    state = algorithm.combination;
    assert(problem.actual_fe == history.fe(end)+state.combination_evaluations,'Recorded FE mismatch');
end

function row = resultRow(task,dimensions,arm,archive,count,history,state,solutions,metrics)
    total = history.fe(end)+state.combination_evaluations;
    assert(total<=task.budget,'Evaluation budget exceeded');
    row = {string(task.problem),task.objectives,dimensions,task.seed,arm,archive,count,task.budget,history.fe(end), ...
        state.combination_evaluations,total,height(history),sum(history.reused_archive),state.reused_representatives,solutions, ...
        metrics.igdx,metrics.igdf,metrics.igd_plus,metrics.inverse_psp,metrics.inverse_hv};
end

function paired = compareArms(runs,metrics)
    problems = unique(runs.problem,'stable')';
    alternatives = ["no_multi_r1","no_archive_r3","r2","r4","r5"];
    rows = cell(numel(problems)*numel(alternatives)*numel(metrics),10);
    index = 0;
    for problem = problems
        base = sortrows(runs(runs.problem==problem & runs.arm=="v23_r3",:),'seed');
        for arm = alternatives
            other = sortrows(runs(runs.problem==problem & runs.arm==arm,:),'seed');
            assert(isequal(base.seed,other.seed),'Seed pairing differs');
            for metric = metrics
                valid = isfinite(base.(metric)) & isfinite(other.(metric));
                a = base.(metric)(valid);
                b = other.(metric)(valid);
                gap = b-a;
                index = index+1;
                rows(index,:) = {problem,arm,metric,nnz(valid),mean(a),mean(b),mean(gap), ...
                    nnz(gap< -1e-12),nnz(abs(gap)<=1e-12),nnz(gap>1e-12)};
            end
        end
    end
    paired = cell2table(rows,'VariableNames',{'problem','arm','metric','finite_pairs','v23_r3_mean','arm_mean', ...
        'arm_minus_v23','arm_wins','ties','arm_losses'});
end

function hex = fileDigest(file)
    bytes = java.nio.file.Files.readAllBytes(java.io.File(char(file)).toPath());
    hex = hexDigest(java.security.MessageDigest.getInstance('SHA-256').digest(bytes));
end

function hex = hexDigest(bytes)
    hex = lower(reshape(dec2hex(typecast(bytes,'uint8'),2).',1,[]));
end
