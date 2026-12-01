function registry = iePlatEMOAlgorithms(platemo, cecSources, scratch, names, cecRoot)
    algorithms = fullfile(platemo, 'Algorithms', 'Multi-objective optimization');
    registry = struct();
    for name = names
        entry = '';
        folder = '';
        switch name
            case {'teacher_v1','teacher_v2','teacher_v2_late_radius','teacher_v22_archive','teacher_v23_multi'}
                entry = 'IEMOEO';
            case 'nsga2'
                entry = 'NSGAII'; folder = fullfile(algorithms, 'NSGA-II');
            case 'nsga3'
                entry = 'NSGAIII'; folder = fullfile(algorithms, 'NSGA-III');
            case 'rvea'
                entry = 'RVEA'; folder = fullfile(algorithms, 'RVEA');
            case 'age_moea_ii'
                entry = 'AGEMOEAII'; folder = fullfile(algorithms, 'AGE-MOEA-II');
            case 'mo_ring_pso_scd'
                entry = 'MO_Ring_PSO_SCD'; folder = fullfile(cecRoot, 'An example to use these MMO test problems');
            case 'trimoeatar'
                entry = 'TriMOEATAR'; folder = fullfile(algorithms, 'TriMOEA-TA&R');
            case 'hrea'
                entry = 'HREA'; folder = fullfile(algorithms, 'HREA');
            case 'cpdea'
                entry = 'CPDEA'; folder = fullfile(cecSources, 'cpdea', 'CPDEA');
            case 'dneal'
                entry = 'DNEAL'; folder = fullfile(cecSources, 'dneal', 'DNEAL');
            case 'mmoea_dc'
                entry = 'MMOEAC'; folder = fullfile(cecSources, 'mmoea_dc', 'Algorithm');
            case 'cea_les'
                entry = 'CEA_LES'; folder = fullfile(cecSources, 'cea_les');
            case 'rhea'
                entry = 'RHEA'; folder = fullfile(cecSources, 'rhea');
        end
        assert(~isempty(entry), 'Unknown algorithm %s', name);
        if ~isempty(folder)
            assert(isfile(fullfile(folder, [entry,'.m'])), 'Missing %s in %s', entry, folder);
        end
        if ismember(name, ["cpdea","dneal","mmoea_dc","trimoeatar"])
            destination = fullfile(scratch, char(name));
            copyfile(folder, destination);
            folder = destination;
            patchCompatibility(fullfile(folder, [entry,'.m']), name);
        end
        registry.(name) = struct('entry', entry, 'folder', folder);
    end
end

function patchCompatibility(file, name)
    source = fileread(file);
    switch name
        case 'cpdea'
            source = replaceExpected(source, '= OperatorGAhalf(', '= OperatorGAhalf(Problem,', 2);
        case 'dneal'
            source = replaceExpected(source, '= OperatorGA(', '= OperatorGA(Problem,', 1);
        case 'mmoea_dc'
            if ~isfile(fullfile(fileparts(file), 'Environmental_Selection_C.m'))
                source = replaceExpected(source, 'Environmental_Selection_C(Union,Global.N,delta,gen)', ...
                    'Environmental_Selection(Union,Global.N,delta)', 1);
            end
        case 'trimoeatar'
            source = replaceExpected(source, 'if Problem.FE >= Problem.maxFE && sum(Xic) > 0', ...
                'if Problem.actual_fe + 2*Problem.N > Problem.maxFE && any(Xic)', 1);
            code = strjoin({ ...
                'remaining = Problem.maxFE - Problem.actual_fe;', ...
                '                    if size(FS,1) > remaining', ...
                '                        FS = FS(randperm(size(FS,1), remaining), :);', ...
                '                    end', ...
                '                    if ~isempty(FS), AD = Problem.Evaluation(FS); end', ...
                '                    Algorithm.NotTerminated(AD);', ...
                '                    break;'}, newline);
            source = replaceExpected(source, 'AD = Problem.Evaluation(FS);', code, 1);
    end
    handle = fopen(file, 'w', 'n', 'UTF-8');
    assert(handle > 0, 'Cannot write the staged algorithm %s', file);
    closeFile = onCleanup(@() fclose(handle)); %#ok<NASGU>
    fprintf(handle, '%s', source);
end

function source = replaceExpected(source, old, new, expected)
    assert(count(source, old) == expected, 'Author source differs at %s', old);
    source = strrep(source, old, new);
end
