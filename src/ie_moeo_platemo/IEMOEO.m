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
            [variant, founderCount, initialRadius, candidateCap, roundCap, proC, disC, proM, disM] = ...
                Algorithm.ParameterSet('IEMOEO_v2.1', 6, 1/6, 216, inf, 1, 30, 1, 20);
            if strcmpi(variant, 'IEMOEO_v2.1')
                variant = 'teacher_v2_late_radius';
            end
            variant = validatestring(variant, {'teacher_v1', 'teacher_v2', 'teacher_v2_late_radius'});
            validateattributes(founderCount, {'numeric'}, {'scalar', 'integer', '>=', 2});
            validateattributes(candidateCap, {'numeric'}, {'scalar', 'integer', '>=', founderCount});
            validateattributes(initialRadius, {'numeric'}, {'scalar', 'positive', '<=', 2});
            validateattributes(proC, {'numeric'}, {'scalar', '>=', 0, '<=', 1});
            validateattributes(proM, {'numeric'}, {'scalar', '>=', 0, '<=', Problem.D});
            validateattributes(disC, {'numeric'}, {'scalar', 'finite', '>=', 1});
            validateattributes(disM, {'numeric'}, {'scalar', 'finite', '>=', 1});
            if ~isequal(roundCap, inf)
                validateattributes(roundCap, {'numeric'}, {'scalar', 'integer', 'positive'});
            end
            assert(all(Problem.encoding == 1) && all(isfinite([Problem.lower, Problem.upper])) ...
                && all(Problem.lower < Problem.upper), 'IEMOEO requires continuous variables and finite bounds');

            keepFounder = ~strcmp(variant, 'teacher_v1');
            shrinkRadius = strcmp(variant, 'teacher_v2_late_radius');
            reused = founderCount * keepFounder;
            candidateCount = min(founderCount^Problem.D, candidateCap);
            localLimit = Problem.maxFE - (candidateCount - founderCount);
            roundCost = 2 * Problem.N - reused;
            assert(Problem.N >= 2 * founderCount && localLimit >= founderCount + roundCost, ...
                'FE budget must cover initialization, a complete isolated round and the final combination');
            fullRounds = floor((localLimit - founderCount) / roundCost);
            spare = mod(localLimit - founderCount, roundCost);
            if isfinite(roundCap)
                assert(roundCap <= fullRounds, 'FE budget cannot cover the requested local rounds');
                fullRounds = roundCap;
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
            count = fullRounds + (spare > 0);
            history = zeros(count, 6);
            variation = {proC, disC, proM, disM};
            founders = Problem.Initialization(founderCount);
            checkBoxConstraints(founders);
            for roundNumber = 1:count
                feBefore = Problem.FE;
                available = localLimit - feBefore;
                parentCount = min(Problem.N, floor((available + reused) / 2));
                expansionCount = parentCount - reused;
                offspringCount = min(Problem.N, available - expansionCount);
                parentSizes = splitIslands(parentCount, founderCount);
                offspringSizes = splitIslands(offspringCount, founderCount);
                radius = initialRadius;
                usedFE = feBefore - founderCount;
                if shrinkRadius && usedFE > .7 * localFE
                    progress = min(1, (usedFE - .7 * localFE) / (lastRoundStart - .7 * localFE));
                    radius = initialRadius * (1 - .75 * progress);
                end
                for island = 1:founderCount
                    parents = expandIsland(Problem, founders(island), parentSizes(island), radius, keepFounder);
                    children = breedIsland(Problem, parents, offspringSizes(island), variation);
                    checkBoxConstraints(children);
                    pool = children;
                    if keepFounder
                        pool = [parents, children];
                    end
                    front = find(NDSort(pool.objs, 1) == 1);
                    founders(island) = pool(front(randi(numel(front))));
                end
                history(roundNumber, :) = [roundNumber, Problem.FE, radius, expansionCount, offspringCount, reused];
            end
            Algorithm.roundHistory = array2table(history, 'VariableNames', ...
                {'round', 'fe', 'expansion_radius', 'expansion_evaluations', 'offspring_evaluations', 'reused_founders'});
            [population, Algorithm.combination] = combineFounders(Problem, founders, candidateCount);
            Algorithm.NotTerminated(population);
        end
    end
end

function sizes = splitIslands(total, islandCount)
    sizes = floor(total / islandCount) + ((1:islandCount) <= mod(total, islandCount));
end

function parents = expandIsland(problem, founder, sizeOfIsland, radius, keepFounder)
    width = (problem.upper - problem.lower) / 2;
    offsets = (2 * rand(sizeOfIsland - keepFounder, problem.D) - 1) .* (radius * width);
    expanded = min(max(founder.dec + offsets, problem.lower), problem.upper);
    parents = problem.Evaluation(expanded);
    checkBoxConstraints(parents);
    if keepFounder
        parents = [founder, parents];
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

function [front, stats] = combineFounders(problem, founders, candidateCount)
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
end

function checkBoxConstraints(population)
    assert(all(isfinite(population.objs), 'all'), 'IEMOEO received a nonfinite objective value');
    assert(~any(population.cons ~= 0, 'all'), 'IEMOEO requires an unconstrained problem');
end
