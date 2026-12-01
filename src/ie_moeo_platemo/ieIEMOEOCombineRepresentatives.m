function [front, stats] = ieIEMOEOCombineRepresentatives(problem, state, perIsland, limit, stream)
% Keep the final founder and add distant historical first-front members per island.
    X = state.founder_decisions;
    F = state.founder_objectives;
    width = problem.upper - problem.lower;
    for island = 1:numel(state.island_decisions)
        [points,index] = unique(state.island_decisions{island}, 'rows', 'stable');
        objectives = state.island_objectives{island}(index,:);
        available = (NDSort(objectives,1)==1)' & any(points~=X(island,:),2);
        anchor = X(island,:);
        gap = inf(size(available));
        for extra = 1:min(perIsland-1,nnz(available))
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
    [candidates, sourceCount] = sampleCombinations(X, limit, stream);
    assert(problem.FE + size(candidates,1) <= problem.maxFE,'Combination budget exceeded');
    novel = SOLUTION.empty(1,0);
    if ~isempty(candidates), novel = problem.Evaluation(candidates); end
    assert(isempty(novel) || all(isfinite(novel.objs),'all'),'Received a nonfinite objective value');
    pool = [SOLUTION(X,F,zeros(size(X,1),1)), novel];
    front = pool(NDSort(pool.objs,1)==1);
    stats = struct('source_combinations',sourceCount,'unique_candidates',numel(pool), ...
        'combination_evaluations',numel(novel),'reused_representatives',size(X,1),'passes',1, ...
        'fe',problem.FE,'remaining_evaluations',problem.maxFE-problem.FE);
end

function [novel, sourceCount] = sampleCombinations(X, limit, stream)
    count = size(X,1);
    dimensions = size(X,2);
    sourceCount = count^dimensions;
    if sourceCount <= 100000
        ordinal = (0:sourceCount-1)';
        grid = zeros(sourceCount,dimensions);
        for dimension = 1:dimensions
            source = mod(floor(ordinal/count^(dimensions-dimension)),count)+1;
            grid(:,dimension) = X(source,dimension);
        end
        grid = unique(grid,'rows','stable');
        novel = grid(~ismember(grid,X,'rows'),:);
        if size(novel,1)>limit
            novel = novel(randperm(stream,size(novel,1),limit),:);
        end
        return;
    end
    % Sample distinct coordinate values in large spaces without materializing the grid.
    values = arrayfun(@(dimension) unique(X(:,dimension)),1:dimensions,'UniformOutput',false);
    cardinality = cellfun(@numel,values);
    limit = min(limit,prod(cardinality)-count);
    novel = zeros(0,dimensions);
    while size(novel,1)<limit
        draw = zeros(max(32,2*(limit-size(novel,1))),dimensions);
        for dimension = 1:dimensions
            draw(:,dimension) = values{dimension}(randi(stream,cardinality(dimension),size(draw,1),1));
        end
        draw = draw(~ismember(draw,[X;novel],'rows'),:);
        novel = [novel; unique(draw,'rows','stable')]; %#ok<AGROW>
    end
    novel = novel(1:limit,:);
end
