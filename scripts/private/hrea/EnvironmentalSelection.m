function [Population, CrowdDis] = EnvironmentalSelection(Population, N)
% Optimized form of Wenhua Li's HREA environmental selection in PlatEMO.
% Copyright (c) 2026 BIMK Group. PlatEMO is available for research use.
% Acknowledge Ye Tian, Ran Cheng, Xingyi Zhang and Yaochu Jin, PlatEMO:
% A MATLAB platform for evolutionary multi-objective optimization,
% IEEE Computational Intelligence Magazine, 2017, 12(4): 73-87.

    decisions = Population.decs;
    objectives = Population.objs;
    distance = pdist2(decisions, decisions);
    radius = 0.2 * prod(max(decisions) - min(decisions)).^(1 ./ size(decisions, 2));
    nearby = distance < radius;
    n = length(Population);
    worseCount = zeros(n, 1);
    for i = 1:n-1
        neighbors = i + find(nearby(i, i+1:n));
        if isempty(neighbors)
            continue;
        end
        firstNoWorse = all(~(objectives(i,:) > objectives(neighbors,:)), 2);
        secondNoWorse = ~firstNoWorse & all(~(objectives(i,:) < objectives(neighbors,:)), 2);
        % Identical objectives take the first branch in the original pair loop.
        dominated = neighbors(firstNoWorse);
        worseCount(dominated) = worseCount(dominated) + 1;
        worseCount(i) = worseCount(i) + nnz(secondNoWorse);
    end
    localConvergence = worseCount ./ sum(nearby, 2);
    crowding = sum(mink(distance, 3, 1), 1);
    [~, order] = sortrows([localConvergence, -crowding']);
    Population = Population(order(1:min(N, n)));
    CrowdDis = Crowding(Population.decs);
end
