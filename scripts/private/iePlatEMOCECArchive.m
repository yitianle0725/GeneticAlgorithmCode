function cecRoot = iePlatEMOCECArchive(archive, cacheRoot, digest)
% Keep the official files outside system TEMP for the entire batch.
    archiveCache = fullfile(cacheRoot, 'archives');
    if ~isfolder(archiveCache), mkdir(archiveCache); end
    cecRoot = fullfile(archiveCache, char(digest));
    lockFile = java.io.RandomAccessFile([cecRoot,'.lock'], 'rw');
    releaseLock = onCleanup(@() lockFile.close()); %#ok<NASGU>
    channel = lockFile.getChannel();
    channel.lock();

    missing = validateFiles(cecRoot);
    if ~isempty(missing)
        fprintf('Preparing persistent CEC2020 archive %s\n', cecRoot);
        if ~isfolder(cecRoot), mkdir(cecRoot); end
        unzip(archive, cecRoot);
        missing = validateFiles(cecRoot);
        if ~isempty(missing)
            error('IEPlatEMO:CECFiles', 'Invalid CEC2020 archive: %s', strjoin(missing, ', '));
        end
    end
    fprintf('CEC2020 preflight: 24 objectives and PS/PF files validated (%s)\n', cecRoot);
end

function missing = validateFiles(cecRoot)
    functions = fullfile(cecRoot, 'MM_testfunctions', 'functions');
    references = fullfile(cecRoot, 'MM_testfunctions', 'Reference_PSPF_data');
    objectiveFiles = dir(fullfile(functions, '*.m'));
    referenceFiles = dir(fullfile(references, '*.mat'));
    missing = {};
    cases = ieCecCases;
    for index = 1:size(cases, 1)
        problem = cases{index, 1};
        objective = strcmpi({objectiveFiles.name}, [problem,'.m']);
        if nnz(objective) ~= 1 || objectiveFiles(objective).bytes == 0
            missing{end+1} = [problem,'.m']; %#ok<AGROW>
        end
        referenceName = [problem,'_Reference_PSPF_data.mat'];
        reference = strcmpi({referenceFiles.name}, referenceName);
        if nnz(reference) ~= 1 || ~validReference(fullfile(references, referenceFiles(reference).name), ...
                numel(cases{index,2}), numel(cases{index,4}))
            missing{end+1} = referenceName; %#ok<AGROW>
        end
    end
end

function valid = validReference(filename, decisionCount, objectiveCount)
    try
        variables = whos('-file', filename);
        ps = variables(strcmp({variables.name}, 'PS'));
        pf = variables(strcmp({variables.name}, 'PF'));
        valid = isscalar(ps) && isscalar(pf) && ps.size(1) > 0 && pf.size(1) > 0 ...
            && ps.size(2) == decisionCount && pf.size(2) == objectiveCount;
    catch
        valid = false;
    end
end
