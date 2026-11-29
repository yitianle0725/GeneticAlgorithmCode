function metrics = iePlatEMOMetrics(decisions, objectives, reference, task)
    pf = reference.pf;
    if ~strcmp(task.suite, 'cec2020')
        low = min(pf, [], 1);
        scale = max(max(pf, [], 1) - low, 1e-12);
        objectives = (objectives - low) ./ scale;
        pf = (pf - low) ./ scale;
    end
    metrics = struct('igdx', nan, 'igdf', mean(pdist2(objectives, pf, 'euclidean', 'Smallest', 1)), ...
        'igd_plus', nan, 'inverse_psp', nan, 'inverse_hv', nan);
    % A dominated point cannot improve IGD+, but can improve IGDF and IGDX.
    solutions = SOLUTION(decisions, objectives, zeros(size(decisions,1),1));
    metrics.igd_plus = IGDp(solutions, pf);
    if ~isempty(reference.ps)
        metrics.igdx = mean(pdist2(decisions, reference.ps, 'euclidean', 'Smallest', 1));
        if strcmp(task.suite, 'cec2020')
            lo = min(reference.ps, [], 1);
            hi = max(reference.ps, [], 1);
            active = hi > lo;
            if ismember(task.problem, {'mmf10','mmf11','mmf12','mmf14','mmf15'})
                active(end) = false;
            end
            overlap = min(hi, max(decisions, [], 1)) - max(lo, min(decisions, [], 1));
            ratios = ones(size(lo));
            ratios(active) = max(0, min(1, overlap(active) ./ (hi(active) - lo(active))));
            metrics.coverage_rate = prod(ratios)^(1/length(ratios));
            if metrics.coverage_rate > 0
                metrics.inverse_psp = metrics.igdx / metrics.coverage_rate;
            end
        end
    end
    eligible = objectives(all(objectives < reference.hv, 2), :);
    if ~isempty(eligible)
        origin = min([zeros(1,task.objectives); eligible], [], 1);
        width = reference.hv - origin;
        scaled = (eligible - origin) ./ width;
        scaledPopulation = SOLUTION(zeros(size(eligible,1),1), scaled, zeros(size(eligible,1),1));
        rng(1, 'twister');
        volume = HV(scaledPopulation, ones(1,task.objectives) / 1.1) * prod(width);
        if volume > 0
            metrics.inverse_hv = 1 / volume;
        end
    end
end
