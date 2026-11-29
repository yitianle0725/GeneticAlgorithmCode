classdef IEPlatEMOBudget < PROBLEM
    properties(SetAccess = private)
        actual_fe = 0;
    end

    methods
        function obj = IEPlatEMOBudget(base, population, objectives, budget)
            obj@PROBLEM('N', population, 'M', objectives, 'D', numel(base.lower), ...
                'maxFE', budget, 'parameter', {base});
        end

        function Setting(obj)
            base = obj.parameter{1};
            obj.lower = base.lower;
            obj.upper = base.upper;
            obj.encoding = ones(1, obj.D);
        end

        function values = CalObj(obj, decisions)
            count = size(decisions, 1);
            if obj.actual_fe + count > obj.maxFE
                error('IECEC:Budget', 'Next native operation requires %d FE with %d remaining.', ...
                    count, obj.maxFE - obj.actual_fe);
            end
            base = obj.parameter{1};
            values = base.CalObj(decisions);
            obj.actual_fe = obj.actual_fe + count;
        end
    end
end
