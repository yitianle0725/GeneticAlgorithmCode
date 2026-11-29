classdef IECEC2020Problem < PROBLEM
    properties (SetAccess = private)
        actual_fe = 0;
    end

    methods
        function obj = IECEC2020Problem(request, objective)
            obj@PROBLEM('N', request.population, 'M', request.objectives, ...
                'D', numel(request.lower), 'maxFE', request.budget, ...
                'parameter', {request.lower, request.upper, objective});
        end

        function Setting(obj)
            obj.lower = obj.parameter{1};
            obj.upper = obj.parameter{2};
            obj.encoding = ones(1, obj.D);
        end

        function values = CalObj(obj, decisions)
            % Some methods also evaluate probes directly through CalObj.
            count = size(decisions, 1);
            if obj.actual_fe + count > obj.maxFE
                error('IECEC:Budget', 'Next native operation requires %d FE with %d remaining.', ...
                    count, obj.maxFE - obj.actual_fe);
            end
            values = zeros(count, obj.M);
            objective = obj.parameter{3};
            for row = 1:count
                values(row, :) = objective(decisions(row, :));
                obj.actual_fe = obj.actual_fe + 1;
            end
        end
    end
end
