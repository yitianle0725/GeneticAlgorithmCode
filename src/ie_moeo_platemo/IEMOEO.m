classdef IEMOEO < ALGORITHM
% <multi/many> <real>
% Independent evolution and multi-objective extremum combination
% variant    --- IEMOEO_v2.1          --- Founder survival and radius schedule
% founders   --- 6                    --- Number of independent islands
% radius     --- 0.166666666666667    --- Initial radius in [-1,1] coordinates
% candidates --- 216                  --- Cap on coordinate-source combinations
% rounds     --- inf                  --- Optional cap on local rounds
% proC       --- 1                    --- Crossover probability
% disC       --- 30                   --- Crossover distribution index
% proM       --- 1                    --- Expected mutated variables per child
% disM       --- 20                   --- Mutation distribution index

    properties(SetAccess = private)
        roundHistory = table();
        combination = struct();
    end

    methods
        function main(Algorithm, Problem)
            [variant, founderCount, initialRadius, candidateCap, roundCap, proC, disC, proM, disM, recordStudy, ...
                representativesPerIsland, founderArchive, combinationSeed, studyLimit] = ...
                Algorithm.ParameterSet('IEMOEO_v2.1', 6, 1/6, 216, inf, 1, 30, 1, 20, false, 3, true, [], []);
            if strcmpi(variant, 'IEMOEO_v2.1')
                variant = 'teacher_v2_late_radius';
            end
            if strcmpi(variant, 'IEMOEO_v2.2')
                variant = 'teacher_v22_archive';
            end
            if strcmpi(variant, 'IEMOEO_v2.3')
                variant = 'teacher_v23_multi';
            end
            variant = validatestring(variant, {'teacher_v1','teacher_v2','teacher_v2_late_radius','teacher_v22_archive','teacher_v23_multi'});
            validateattributes(founderCount, {'numeric'}, {'scalar', 'integer', '>=', 2});
            validateattributes(candidateCap, {'numeric'}, {'scalar', 'integer', '>=', founderCount});
            validateattributes(initialRadius, {'numeric'}, {'scalar', 'positive', '<=', 2});
            validateattributes(proC, {'numeric'}, {'scalar', '>=', 0, '<=', 1});
            validateattributes(proM, {'numeric'}, {'scalar', '>=', 0, '<=', Problem.D});
            validateattributes(disC, {'numeric'}, {'scalar', 'finite', '>=', 1});
            validateattributes(disM, {'numeric'}, {'scalar', 'finite', '>=', 1});
            validateattributes(representativesPerIsland, {'numeric'}, {'scalar','integer','>=',1});
            if ~isequal(roundCap, inf)
                validateattributes(roundCap, {'numeric'}, {'scalar', 'integer', 'positive'});
            end
            assert(all(Problem.encoding == 1) && all(isfinite([Problem.lower, Problem.upper])) ...
                && all(Problem.lower < Problem.upper), 'IEMOEO requires continuous variables and finite bounds');

            keepFounder = ~strcmp(variant, 'teacher_v1');
            isMultiVersion = strcmp(variant, 'teacher_v23_multi');
            useArchive = strcmp(variant, 'teacher_v22_archive') || (isMultiVersion && founderArchive);
            balancedRounds = useArchive || isMultiVersion;
            useMulti = isMultiVersion && representativesPerIsland>1;
            collectFronts = recordStudy || useMulti;
            shrinkRadius = balancedRounds || strcmp(variant, 'teacher_v2_late_radius');
            reused = founderCount * keepFounder;
            candidateCount = min(founderCount^Problem.D, candidateCap);
            localLimit = Problem.maxFE - (candidateCount - founderCount);
            roundCost = 2 * Problem.N - reused;
            assert(Problem.N >= 2 * founderCount && localLimit >= founderCount + roundCost, ...
                'FE budget must cover initialization, a complete isolated round and the final combination');
            fullRounds = floor((localLimit - founderCount) / roundCost);
            spare = mod(localLimit - founderCount, roundCost);
            if isfinite(roundCap)
                assert(balancedRounds || roundCap <= fullRounds, 'FE budget cannot cover the requested local rounds');
                fullRounds = min(roundCap, fullRounds);
                spare = 0;
            elseif spare < 4 * founderCount - reused
                spare = 0;
            end
            localFE = fullRounds * roundCost + spare;
            lastRoundCost = roundCost;
            if spare > 0
                lastRoundCost = spare;
            end
            lastRoundStart = localFE - lastRoundCost;
            baselineRounds = fullRounds + (spare > 0);
            % Use the v2.1 FE checkpoints for the radius, including when the archive saves evaluations.
            roundLimit = baselineRounds;
            if balancedRounds, roundLimit = roundCap; end
            archiveCapacity = floor(splitIslands(Problem.N, founderCount) / 2);
            archives = repmat({SOLUTION.empty(1, 0)}, 1, founderCount);
            pastFounders = archives;
            if collectFronts, islandFronts = archives; end
            history = zeros(baselineRounds, 6 + balancedRounds);
            variation = {proC, disC, proM, disM};
            founders = Problem.Initialization(founderCount);
            checkBoxConstraints(founders);
            roundNumber = 0;
            while roundNumber < roundLimit
                feBefore = Problem.FE;
                available = localLimit - feBefore;
                archiveSizes = zeros(1, founderCount);
                if balancedRounds
                    if available < 3 * founderCount, break; end
                    for island = 1:founderCount
                        pastFounders{island} = archives{island};
                        if ~isempty(archives{island})
                            matches = all(archives{island}.decs == founders(island).dec, 2);
                            pastFounders{island} = archives{island}(~matches);
                        end
                    end
                    [parentSizes, archiveSizes] = planArchiveRound(Problem.N, available, cellfun(@numel, pastFounders));
                    offspringSizes = parentSizes;
                else
                    parentCount = min(Problem.N, floor((available + reused) / 2));
                    offspringCount = min(Problem.N, available - (parentCount - reused));
                    parentSizes = splitIslands(parentCount, founderCount);
                    offspringSizes = splitIslands(offspringCount, founderCount);
                end
                roundNumber = roundNumber + 1;
                radius = initialRadius;
                usedFE = feBefore - founderCount;
                if shrinkRadius && usedFE > .7 * localFE
                    progress = min(1, (usedFE - .7 * localFE) / max(lastRoundStart - .7 * localFE, eps));
                    radius = initialRadius * (1 - .75 * progress);
                end
                for island = 1:founderCount
                    prior = pastFounders{island};
                    archivedParents = prior(end - archiveSizes(island) + 1:end);
                    parents = expandIsland(Problem, founders(island), parentSizes(island), radius, keepFounder, archivedParents);
                    if useArchive
                        queue = [prior, founders(island)];
                        archives{island} = queue(max(1, end - archiveCapacity(island) + 1):end);
                    end
                    children = breedIsland(Problem, parents, offspringSizes(island), variation);
                    checkBoxConstraints(children);
                    pool = children;
                    if keepFounder
                        pool = [parents, children];
                    end
                    front = find(NDSort(pool.objs, 1) == 1);
                    founders(island) = pool(front(randi(numel(front))));
                    if collectFronts
                        islandFronts{island} = [islandFronts{island}, pool(front)]; %#ok<AGROW>
                    end
                end
                expansionCount = sum(parentSizes) - reused - sum(archiveSizes);
                history(roundNumber, 1:6) = [roundNumber, Problem.FE, radius, expansionCount, sum(offspringSizes), reused];
                if balancedRounds, history(roundNumber, 7) = sum(archiveSizes); end
            end
            names = {'round', 'fe', 'expansion_radius', 'expansion_evaluations', 'offspring_evaluations', 'reused_founders'};
            if balancedRounds
                assert(~isfinite(roundCap) || roundNumber == roundCap, 'FE budget cannot cover the requested local rounds');
                names{end+1} = 'reused_archive';
            end
            Algorithm.roundHistory = array2table(history(1:roundNumber, :), 'VariableNames', names);
            state = struct();
            if balancedRounds || collectFronts
                state.founder_decisions = founders.decs;
                state.founder_objectives = founders.objs;
            end
            if collectFronts
                state.island_decisions = cellfun(@(points) points.decs, islandFronts, 'UniformOutput', false);
                state.island_objectives = cellfun(@(points) points.objs, islandFronts, 'UniformOutput', false);
            end
            if useMulti
                limit = combinationLimit(state.founder_decisions,candidateCount,Problem.maxFE-Problem.FE);
                if ~isempty(studyLimit), limit = min(studyLimit,Problem.maxFE-Problem.FE); end
                stream = RandStream.getGlobalStream;
                if ~isempty(combinationSeed), stream = RandStream('mt19937ar','Seed',combinationSeed); end
                [population,Algorithm.combination] = ieIEMOEOCombineRepresentatives(Problem,state,representativesPerIsland,limit,stream);
            else
                [population,Algorithm.combination] = combineFounders(Problem,founders,candidateCount,recordStudy);
            end
            if isfield(state,'founder_decisions')
                Algorithm.combination.founder_decisions = state.founder_decisions;
                Algorithm.combination.founder_objectives = state.founder_objectives;
            end
            if recordStudy
                Algorithm.combination.island_decisions = state.island_decisions;
                Algorithm.combination.island_objectives = state.island_objectives;
            end
            Algorithm.NotTerminated(population);
        end
    end
end

function limit = combinationLimit(founders,candidateCount,remaining)
    uniqueFounders = size(unique(founders,'rows'),1);
    if size(founders,1)^size(founders,2)==candidateCount
        counts = arrayfun(@(d) numel(unique(founders(:,d))),1:size(founders,2));
        candidateCount = prod(counts);
    end
    limit = min(remaining,candidateCount-uniqueFounders);
end

function sizes = splitIslands(total, islandCount)
    sizes = floor(total / islandCount) + ((1:islandCount) <= mod(total, islandCount));
end

function [sizes, archived] = planArchiveRound(population, available, archiveCounts)
    islandCount = numel(archiveCounts);
    low = 2 * islandCount;
    high = population;
    [fits, sizes, archived] = roundFits(high);
    if fits, return; end
    while low < high
        total = ceil((low + high) / 2);
        if roundFits(total)
            low = total;
        else
            high = total - 1;
        end
    end
    [~, sizes, archived] = roundFits(low);

    function [fits, sizes, archived] = roundFits(total)
        sizes = splitIslands(total, islandCount);
        % One slot for the current founder and at least one fresh perturbation.
        archived = min(archiveCounts, min(floor(sizes / 2), sizes - 2));
        fits = 2 * total - islandCount - sum(archived) <= available;
    end
end

function parents = expandIsland(problem, founder, sizeOfIsland, radius, keepFounder, archivedParents)
    width = (problem.upper - problem.lower) / 2;
    offsets = (2 * rand(sizeOfIsland - keepFounder - numel(archivedParents), problem.D) - 1) .* (radius * width);
    expanded = min(max(founder.dec + offsets, problem.lower), problem.upper);
    parents = problem.Evaluation(expanded);
    checkBoxConstraints(parents);
    if keepFounder
        parents = [founder, parents];
    end
    if ~isempty(archivedParents)
        parents = [parents, archivedParents];
    end
end

function children = breedIsland(problem, parents, count, variation)
    ranks = NDSort(parents.objs, inf);
    contestants = randi(numel(parents), 2, 2 * ceil(count / 2));
    winners = contestants(1, :);
    better = ranks(contestants(2, :)) < ranks(winners);
    winners(better) = contestants(2, better);
    decisions = parents.decs;
    offspring = OperatorGA(problem, decisions(winners, :), variation);
    children = problem.Evaluation(offspring(1:count, :));
end

function [front, stats] = combineFounders(problem, founders, candidateCount, recordStudy)
    count = numel(founders);
    sources = zeros(candidateCount, problem.D);
    if count^problem.D == candidateCount
        ordinal = (0:candidateCount - 1)';
        for dimension = 1:problem.D
            sources(:, dimension) = mod(floor(ordinal / count^(problem.D - dimension)), count) + 1;
        end
    else
        sources(1:count, :) = repmat((1:count)', 1, problem.D);
        filled = count;
        while filled < candidateCount
            source = randi(count, 1, problem.D);
            if ~ismember(source, sources(1:filled, :), 'rows')
                filled = filled + 1;
                sources(filled, :) = source;
            end
        end
    end
    coordinates = founders.decs;
    decisions = zeros(candidateCount, problem.D);
    for dimension = 1:problem.D
        decisions(:, dimension) = coordinates(sources(:, dimension), dimension);
    end
    decisions = unique(decisions, 'rows', 'stable');
    [known, previous] = ismember(decisions, coordinates, 'rows');
    assert(problem.FE + nnz(~known) <= problem.maxFE, 'Coordinate combination would exceed the FE budget');
    population = founders(previous(known));
    if any(~known)
        novel = problem.Evaluation(decisions(~known, :));
        checkBoxConstraints(novel);
        population = [population, novel];
    end
    [~, candidateOrder] = sort([find(known); find(~known)]);
    population = population(candidateOrder);
    front = population(NDSort(population.objs, 1) == 1);
    stats = struct('source_combinations', candidateCount, 'unique_candidates', size(decisions, 1), ...
        'combination_evaluations', nnz(~known), 'reused_representatives', nnz(known), 'passes', 1, ...
        'fe', problem.FE, 'remaining_evaluations', problem.maxFE - problem.FE);
    if recordStudy
        stats.candidate_decisions = population.decs;
        stats.candidate_objectives = population.objs;
    end
end

function checkBoxConstraints(population)
    assert(all(isfinite(population.objs), 'all'), 'IEMOEO received a nonfinite objective value');
    assert(~any(population.cons ~= 0, 'all'), 'IEMOEO requires an unconstrained problem');
end
