function summary = run_ie_moeo_platemo(options)
% Run and resume a batch entirely in MATLAB/PlatEMO.
    arguments
        options.suite (1,1) string {mustBeMember(options.suite, ["toy","standard","cec2020"])} = "standard"
        options.preset (1,1) string {mustBeMember(options.preset, ["smoke","pilot","formal"])} = "smoke"
        options.batch (1,1) string = "smoke"
        options.algorithms string = strings(1,0)
        options.problems string = strings(1,0)
        options.objectives double = []
        options.seeds double = []
        options.population (1,1) double = nan
        options.budget (1,1) double = nan
        options.founderCount (1,1) double = 6
        options.representativesPerIsland (1,1) double {mustBeInteger,mustBePositive} = 3
        options.founderArchive (1,1) logical = true
        options.expansionRadius (1,1) double = 1/6
        options.maxCombinationCandidates (1,1) double = 216
        options.localRounds (1,1) double = inf
        options.crossoverProbability (1,1) double = 1
        options.crossoverEta (1,1) double = 30
        options.mutationProbabilityPerVariable double = []
        options.mutationEta (1,1) double = 20
        options.cecProtocol (1,1) string {mustBeMember(options.cecProtocol, ["official","rhea"])} = "rhea"
        options.workers (1,1) double {mustBeInteger, mustBePositive} = 1
        options.dryRun (1,1) logical = false
    end
    repo = fileparts(fileparts(mfilename('fullpath')));
    cecSources = fullfile(repo, 'data', 'cec2020');
    platemo = fullfile(cecSources, 'platemo', 'PlatEMO');
    core = fullfile(repo, 'src', 'ie_moeo_platemo');
    adapters = fullfile(repo, 'src', 'ie_moeo_experiment', 'matlab');
    paths = {core, adapters, fullfile(platemo,'Problems'), fullfile(platemo,'Algorithms'), ...
        fullfile(platemo,'Algorithms','Utility functions'), fullfile(platemo,'Metrics')};
    addpath(paths{:});
    assert(~isempty(regexp(options.batch, '^[a-zA-Z0-9][a-zA-Z0-9_-]*$', 'once')), 'Invalid batch name');
    tasks = makePlan(options);
    stagingRoot = fullfile(cecSources, 'cache', 'staged');
    if ~isfolder(stagingRoot), mkdir(stagingRoot); end
    scratch = tempname(stagingRoot);
    mkdir(scratch);
    cleanup = onCleanup(@() rmdir(scratch,'s')); %#ok<NASGU>
    archive = fullfile(cecSources, 'CEC2020 MMO test problems.zip');
    multiSource = fullfile(core,'ieIEMOEOCombineRepresentatives.m');
    sharedCore = listFiles(core);
    sharedCore(strcmp(sharedCore,multiSource)) = [];
    sourceFiles = [sharedCore; {mfilename('fullpath') + ".m"}; ...
        listFiles(fullfile(platemo,'Algorithms','Utility functions')); ...
        {fullfile(platemo,'Algorithms','ALGORITHM.m'); fullfile(platemo,'Problems','PROBLEM.m'); ...
         fullfile(platemo,'Problems','SOLUTION.m'); fullfile(platemo,'Metrics','HV.m'); fullfile(platemo,'Metrics','IGDp.m')}];
    problemHashes = struct();
    cecRoot = '';
    if options.suite == "cec2020"
        assert(isfile(archive), 'Missing official CEC2020 archive %s', archive);
        cecRoot = iePlatEMOCECArchive(archive, fileparts(stagingRoot), fileHash(archive));
        sourceFiles = [sourceFiles; {archive; fullfile(adapters,'IECEC2020Problem.m'); fullfile(adapters,'IELegacyGlobal.m')}];
    elseif options.suite == "standard"
        for problem = unique(string({tasks.problem}))
            pathToProblem = fullfile(platemo,'Problems','Multi-objective optimization', ...
                upper(extractBefore(problem,strlength(problem))), upper(problem) + ".m");
            problemHashes.(problem) = hashFiles({pathToProblem});
        end
    end
    names = unique(string({tasks.algorithm}), 'stable');
    registry = iePlatEMOAlgorithms(platemo, cecSources, scratch, names, cecRoot);
    if isfield(registry, 'hrea')
        registry.hrea = stageHREA(registry.hrea, scratch);
    end
    common = hashFiles(sourceFiles);
    if any(names == "teacher_v22_archive")
        archiveCommon = hashFiles(sourceFiles, false);
    end
    if any(names == "teacher_v23_multi")
        multiCommon = hashFiles([sourceFiles; {multiSource}], false, false);
    end
    for name = names
        solver = registry.(name);
        solver.hash = '';
        if ~isempty(solver.folder)
            if name == "mo_ring_pso_scd"
                solver.hash = hashFiles({fullfile(solver.folder, 'MO_Ring_PSO_SCD.m')});
            else
                solver.hash = hashFiles(listFiles(solver.folder));
            end
        end
        registry.(name) = solver;
    end
    for index = 1:numel(tasks)
        solver = registry.(tasks(index).algorithm);
        taskSource = common;
        if strcmp(tasks(index).algorithm, 'teacher_v22_archive')
            taskSource = archiveCommon;
        elseif strcmp(tasks(index).algorithm, 'teacher_v23_multi')
            taskSource = multiCommon;
        end
        problemHash = "";
        if isfield(problemHashes, tasks(index).problem)
            problemHash = problemHashes.(tasks(index).problem);
        end
        tasks(index).id = hashText(jsonencode(tasks(index)) + "|" + taskSource + "|" + problemHash + ...
            "|" + solver.hash + "|" + version);
    end
    fprintf('PlatEMO batch %s | %d tasks\n', options.batch, numel(tasks));
    summary = table();
    if options.dryRun
        preview = struct2table(tasks(1:min(end,8)));
        preview.algorithm = algorithmLabel(preview.algorithm);
        disp(preview);
        return;
    end
    root = fullfile(repo, 'results', 'ie_moeo_platemo');
    directory = fullfile(root, 'batches', options.batch);
    if ~isfolder(directory), mkdir(directory); end
    lock = java.io.RandomAccessFile(fullfile(directory,'.writer.lock'), 'rw');
    channel = lock.getChannel();
    token = channel.tryLock();
    assert(~isempty(token), 'Batch %s is already running', options.batch);
    releaseLock = onCleanup(@() lock.close()); %#ok<NASGU>
    manifest = fullfile(directory,'manifest.mat');
    if isfile(manifest)
        previous = load(manifest,'tasks');
        assert(isequal(previous.tasks, tasks), 'Batch configuration differs. Choose a new batch name.');
    else
        save(manifest,'tasks');
    end
    [results, failures] = runTasks(tasks, root, registry, cecRoot, platemo, paths, options.workers);
    results = results(~cellfun(@isempty,results));
    if ~isempty(results)
        summary = vertcat(results{:});
        writetable(summary,fullfile(directory,'runs.csv'));
    end
    writelines(failures, fullfile(directory,'failures.txt'));
    assert(isempty(failures), '%d tasks failed. See %s', numel(failures), directory);
    summaryByProblem = groupsummary(summary, {'algorithm','problem','objectives'}, {'mean','std'}, ...
        {'igdx','igdf','igd_plus','inverse_psp','inverse_hv','actual_fe','runtime_seconds'});
    writetable(summaryByProblem,fullfile(directory,'summary.csv'));
end

function solver = stageHREA(solver, scratch)
    files = {'EnvironmentalSelection.m', 'ArchiveUpdate.m'};
    originals = ["b1b0e5d347ad6a685f5f30d00998a906f51255afdeb4e3f47efe6184f98e14b4", ...
                 "0dac2b542691e51424fd861da819890ec08913d445b9d088608b3b61153877c0"];
    for index = 1:numel(files)
        if fileHash(fullfile(solver.folder, files{index})) ~= originals(index)
            fprintf('HREA: using the installed source for this PlatEMO revision\n');
            return;
        end
    end
    scriptFolder = fileparts(mfilename('fullpath'));
    fastFolder = fullfile(scriptFolder, 'private', 'hrea');
    destination = fullfile(scratch, 'hrea');
    copyfile(solver.folder, destination);
    for index = 1:numel(files)
        copyfile(fullfile(fastFolder, files{index}), fullfile(destination, files{index}), 'f');
    end
    solver.folder = destination;
    solver.variant = 'cached_neighbors';
    fprintf('HREA: matrix-based selection and cached archive neighbors enabled\n');
end

function [rows, failures] = runTasks(tasks, root, registry, cecRoot, platemo, paths, workers)
    count = numel(tasks);
    rows = cell(count,1);
    errors = strings(count,1);
    cached = arrayfun(@(task) isfile(runFile(root, task)), tasks);
    pending = find(~cached);
    processed = 0;
    fprintf('Reused on disk: %d | Pending: %d | Requested workers: %d\n', nnz(cached), numel(pending), workers);
    for index = find(cached)
        store(index, executeTask(tasks(index), root, registry, cecRoot, platemo, paths));
    end
    active = min(workers, numel(pending));
    if active <= 1
        for index = pending
            store(index, executeTask(tasks(index), root, registry, cecRoot, platemo, paths));
        end
    else
        assert(exist('parpool','file') == 2 && license('test','Distrib_Computing_Toolbox'), ...
            'workers > 1 requires Parallel Computing Toolbox. Set workers=1 for a sequential run.');
        pool = gcp('nocreate');
        if isempty(pool)
            pool = parpool('Processes', active);
            releasePool = onCleanup(@() delete(pool)); %#ok<NASGU>
        else
            assert(~isa(pool,'parallel.ThreadPool'), 'Use a process-based MATLAB pool for these experiments.');
            active = min(active, pool.NumWorkers);
        end
        futures = parallel.FevalFuture.empty;
        slots = pending(1:active);
        next = active + 1;
        try
            for slot = 1:active
                futures(slot) = submit(slots(slot));
            end
            while ~isempty(futures)
                [slot, outcome] = fetchNext(futures);
                store(slots(slot), outcome);
                if next <= numel(pending)
                    slots(slot) = pending(next);
                    futures(slot) = submit(slots(slot));
                    next = next + 1;
                else
                    futures(slot) = [];
                    slots(slot) = [];
                end
            end
        catch failure
            cancel(futures);
            rethrow(failure);
        end
    end
    failures = errors(errors ~= "");

    function future = submit(index)
        future = parfeval(pool, @executeTask, 1, tasks(index), root, registry, cecRoot, platemo, paths);
    end

    function store(index, outcome)
        task = tasks(index);
        label = algorithmLabel(task.algorithm);
        processed = processed + 1;
        if isempty(outcome.error)
            result = outcome.result;
            rows{index} = resultRow(result, outcome.status);
            fprintf('[%d/%d][%.2fs][%s] %s %s M=%d seed=%d FE=%d/%d\n', processed, count, ...
                result.runtime_seconds, outcome.status, label, task.problem, task.objectives, task.seed, ...
                result.actual_fe, task.budget);
        else
            message = sprintf('%s %s M=%d seed=%d: %s', label, task.problem, task.objectives, ...
                task.seed, outcome.error);
            errors(index) = string(message);
            fprintf(2,'[%d/%d][failed] %s\n',processed,count,message);
        end
    end
end

function outcome = executeTask(task, root, registry, cecRoot, platemo, paths)
    outcome = struct('status', 'reused', 'result', [], 'error', '');
    target = runFile(root, task);
    try
        if isfile(target)
            stored = load(target,'result');
            outcome.result = stored.result;
            return;
        end
        addpath(paths{:});
        result = ieRunPlatEMOTask(task, registry, cecRoot, platemo);
        solver = registry.(task.algorithm);
        if isfield(solver, 'variant'), result.solver_variant = solver.variant; end
        output = fileparts(target);
        if ~isfolder(output), mkdir(output); end
        temporary = [tempname(output), '.mat'];
        save(temporary, 'result');
        movefile(temporary, target, 'f');
        outcome.result = result;
        outcome.status = 'completed';
    catch failure
        if strcmp(failure.identifier, 'IEPlatEMO:CECFiles'), rethrow(failure); end
        outcome.error = getReport(failure, 'extended', 'hyperlinks', 'off');
    end
end

function target = runFile(root, task)
    target = fullfile(root, 'runs', task.algorithm, task.id + ".mat");
end

function tasks = makePlan(options)
    cec = ieCecCases;
    standard = ["dtlz" + (1:7), "wfg" + (1:9)];
    switch options.suite
        case 'cec2020'
            known = string(cec(:,1))';
            problems = ["mmf1","mmf14"];
            algorithms = ["teacher_v2_late_radius","nsga2","mo_ring_pso_scd","trimoeatar","cpdea","dneal","mmoea_dc","hrea"];
        case 'standard'
            known = standard;
            problems = ["dtlz2","wfg4"];
            algorithms = ["teacher_v2_late_radius","nsga2","nsga3","rvea","age_moea_ii"];
        otherwise
            known = "toy"; problems = known; algorithms = "teacher_v2_late_radius";
    end
    seeds = 1; objectives = 3; generations = 20;
    if options.preset == "pilot", seeds = 1:5; objectives = [3,4,5]; generations = 200; end
    if options.preset == "formal", seeds = 1001:1021; objectives = [3,4,5]; generations = 400; problems = known; end
    if ~isempty(options.algorithms), algorithms = options.algorithms(:)'; end
    % Retain the existing task key and result directory when resuming a batch.
    algorithms(strcmpi(algorithms, "IEMOEO_v2.1")) = "teacher_v2_late_radius";
    algorithms(strcmpi(algorithms, "IEMOEO_v2.2")) = "teacher_v22_archive";
    algorithms(strcmpi(algorithms, "IEMOEO_v2.3")) = "teacher_v23_multi";
    algorithms = unique(algorithms, 'stable');
    if ~isempty(options.problems), problems = unique(options.problems(:)', 'stable'); end
    if ~isempty(options.seeds), seeds = unique(options.seeds(:)', 'stable'); end
    if ~isempty(options.objectives)
        assert(options.suite == "standard", 'Objective counts come from the toy and CEC2020 definitions');
        objectives = unique(options.objectives(:)', 'stable');
    end
    validateattributes(seeds, {'numeric'}, {'integer','nonnegative','<',2^32});
    validateattributes(objectives, {'numeric'}, {'integer','>=',2});
    assert(all(ismember(problems,known)), 'Unknown problem in selected suite');
    nativeCEC = ["mo_ring_pso_scd","trimoeatar","cpdea","dneal","mmoea_dc","cea_les","hrea","rhea"];
    assert(options.suite == "cec2020" || ~any(ismember(algorithms,nativeCEC)), 'Selected method requires CEC2020');
    tasks = struct('suite',{},'algorithm',{},'problem',{},'objectives',{},'seed',{},'population',{}, ...
        'budget',{},'settings',{},'id',{});
    teacherSettings = struct('founderCount',options.founderCount,'expansionRadius',options.expansionRadius, ...
        'maxCombinationCandidates',options.maxCombinationCandidates,'localRounds',options.localRounds, ...
        'crossoverProbability',options.crossoverProbability,'crossoverEta',options.crossoverEta, ...
        'mutationProbabilityPerVariable',options.mutationProbabilityPerVariable,'mutationEta',options.mutationEta);
    for name = problems
        counts = objectives;
        population = 120;
        budget = nan;
        if options.suite == "cec2020"
            row = cec(strcmp(cec(:,1),name),:);
            counts = numel(row{4});
            population = (200 + 200 * (options.cecProtocol == "rhea")) * row{5};
            budget = 10000 * row{5};
        elseif options.suite == "toy"
            counts = 2;
        end
        if ~isnan(options.population), population = options.population; end
        if isnan(budget), budget = population * generations; end
        if ~isnan(options.budget), budget = options.budget; end
        validateattributes(population, {'numeric'}, {'integer','>=',2,'even'});
        validateattributes(budget, {'numeric'}, {'integer','>=',population});
        for nObj = counts
            for algorithm = algorithms
                settings = struct();
                if startsWith(algorithm,"teacher_")
                    settings = teacherSettings;
                end
                if algorithm=="teacher_v23_multi"
                    settings.representativesPerIsland = options.representativesPerIsland;
                    settings.founderArchive = options.founderArchive;
                end
                for seed = seeds
                    tasks(end+1) = struct('suite',char(options.suite),'algorithm',char(algorithm), ...
                        'problem',char(name),'objectives',nObj,'seed',seed,'population',population, ...
                        'budget',budget,'settings',settings,'id',""); %#ok<AGROW>
                end
            end
        end
    end
end

function files = listFiles(folder)
    entries = dir(fullfile(folder, '*.m'));
    files = arrayfun(@(entry) fullfile(entry.folder,entry.name),entries,'UniformOutput',false);
end

function digest = hashFiles(files, compatible, preserveArchive)
    if nargin < 2, compatible = true; end
    if nargin < 3, preserveArchive = true; end
    hashes = strings(numel(files),1);
    for index = 1:numel(files)
        hashes(index) = fileHash(files{index});
        if compatible
            hashes(index) = iePlatEMOCachedSourceHash(hashes(index));
        elseif preserveArchive
            hashes(index) = iePlatEMOCachedSourceHash(hashes(index), true);
        end
    end
    digest = hashText(strjoin(hashes, '|'));
end

function digest = fileHash(filename)
    handle = fopen(filename, 'rb');
    assert(handle > 0, 'Cannot open %s', filename);
    closeFile = onCleanup(@() fclose(handle)); %#ok<NASGU>
    digest = hashBytes(fread(handle, inf, '*uint8'));
end

function digest = hashText(value)
    digest = hashBytes(unicode2native(char(value),'UTF-8'));
end

function digest = hashBytes(bytes)
    hasher = java.security.MessageDigest.getInstance('SHA-256');
    hasher.update(typecast(bytes(:),'int8'));
    digest = string(lower(reshape(dec2hex(typecast(hasher.digest(),'uint8'),2).',1,[])));
end

function row = resultRow(result, status)
    task = result.task;
    metrics = result.metrics;
    variant = "original";
    if isfield(result,'solver_variant'), variant = string(result.solver_variant); end
    row = table(algorithmLabel(task.algorithm),string(task.problem),task.objectives,task.seed,task.population, ...
        result.actual_population,task.budget,result.actual_fe,result.runtime_seconds, ...
        string(result.termination),numel(result.objectives(:,1)), ...
        metrics.igdx,metrics.igdf,metrics.igd_plus,metrics.inverse_psp,metrics.inverse_hv,string(status),variant, ...
        'VariableNames', {'algorithm','problem','objectives','seed','population','actual_population', ...
        'budget','actual_fe','runtime_seconds','termination','solutions','igdx','igdf','igd_plus','inverse_psp','inverse_hv', ...
        'execution','solver_variant'});
end

function label = algorithmLabel(name)
    label = string(name);
    label(label == "teacher_v2_late_radius") = "IEMOEO_v2.1";
    label(label == "teacher_v22_archive") = "IEMOEO_v2.2";
    label(label == "teacher_v23_multi") = "IEMOEO_v2.3";
end
