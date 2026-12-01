function [Population,CrowdDis] = ArchiveUpdate(Population,N,eps,st)
% Optimized form of Wenhua Li's HREA archive update in PlatEMO.
% Copyright (c) 2026 BIMK Group. PlatEMO is available for research use.
% Acknowledge Ye Tian, Ran Cheng, Xingyi Zhang and Yaochu Jin, PlatEMO:
% A MATLAB platform for evolutionary multi-objective optimization,
% IEEE Computational Intelligence Magazine, 2017, 12(4): 73-87.

    n = length(Population);
    if eps ~= 1 && st < 0.5
        eps = 2*(1-eps)/(2*st+1)+2*eps-1;
    end

    [FrontNo,~] = NDSort(Population.objs,n);
    next = FrontNo == 1;
    first_pf = Population(next);
    new_pop = first_pf;
    remain_pop = Population(~next);

    decisions = Population.decs;
    V = 0.2*prod(max(decisions)-min(decisions)).^(1./size(decisions,2));
    while ~isempty(remain_pop)
        dist = min(pdist2(new_pop.decs,remain_pop.decs));
        remain_pop(dist < V) = [];
        if isempty(remain_pop)
            break;
        end

        [FrontNo,~] = NDSort(remain_pop.objs,length(remain_pop));
        pick_pop = remain_pop(FrontNo == 1);
        [nF,~] = NDSort([pick_pop.objs .* (1-eps); first_pf.objs],length(pick_pop)+length(first_pf));
        nF = nF(1:length(pick_pop));
        if max(nF) > 1
            new_pop = [new_pop pick_pop(nF == 1)];
            break;
        else
            new_pop = [new_pop pick_pop];
            remain_pop = remain_pop(FrontNo ~= 1);
        end
    end
    Population = new_pop;

    if length(Population) > N
        awd_index = [];
        [FrontNo,MaxFNo] = NDSort(Population.objs,length(Population));
        n_sub_pop = ceil(N/MaxFNo);
        sel_pop = [];
        tmp_pop = [];
        for i = 1:MaxFNo
            pop = Population(FrontNo == i);
            if length(pop) < n_sub_pop
                sel_pop = [sel_pop pop];
                awd_index = [awd_index (n_sub_pop-length(pop)).*ones(1,length(pop))];
            else
                tmp_pop = [tmp_pop pop];
            end
        end
        capacity = N - length(sel_pop);
        if length(tmp_pop) > capacity
            tmp_pop = trimNeighbors(tmp_pop, capacity);
        end
        awd_index = [awd_index zeros(1,length(tmp_pop))] + 1;
        Population = [sel_pop tmp_pop];
        CrowdDis = Crowding(Population.decs);
        CrowdDis = CrowdDis .* awd_index';
    else
        CrowdDis = Crowding(Population.decs);
    end
end

function population = trimNeighbors(population, capacity)
    % Preserve the original behavior for archives below the three-neighbor cutoff.
    if capacity < 3
        while length(population) > capacity
            distances = sort(pdist2(population.decs,population.decs));
            [~, removed] = min(sum(distances(1:3,:),1));
            population(removed) = [];
        end
        return;
    end

    decisions = population.decs;
    [distances, neighbors] = sort(pdist2(decisions, decisions), 1);
    n = length(population);
    active = true(1,n);
    ranks = repmat((1:3)', 1, n);
    closest = neighbors(1:3,:);
    crowding = sum(distances(1:3,:), 1);
    for step = 1:n-capacity
        % min keeps the original population order when scores tie.
        [~, removed] = min(crowding);
        active(removed) = false;
        crowding(removed) = inf;
        affected = find(active & any(closest == removed, 1));
        for index = affected
            current = ranks(:,index);
            next = current(end) + 1;
            while ~active(neighbors(next,index))
                next = next + 1;
            end
            current(closest(:,index) == removed) = [];
            ranks(:,index) = [current; next];
            closest(:,index) = neighbors(ranks(:,index),index);
            crowding(index) = sum(distances(ranks(:,index),index), 1);
        end
    end
    population = population(active);
end
