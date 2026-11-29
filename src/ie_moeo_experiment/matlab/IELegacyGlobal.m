classdef IELegacyGlobal < handle
    properties (SetAccess = private)
        problem;
        N;
        population;
    end

    methods
        function obj = IELegacyGlobal(problem)
            obj.problem = problem;
            obj.N = problem.N;
        end

        function population = Initialization(obj)
            population = obj.problem.Initialization();
        end

        function more = NotTermination(obj, population)
            obj.population = population;
            more = obj.problem.actual_fe < obj.problem.maxFE;
        end

        function offspring = Variation(obj, parents)
            offspring = OperatorGA(obj.problem, parents);
        end
    end
end
