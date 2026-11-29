function cases = ieCecCases
% Bounds, hypervolume reference points and target PS counts from CEC2020.
    cases = {
        'mmf1',     [1,-1],    [3,1],     [1.1,1.1],    2;
        'mmf2',     [0,0],     [1,2],     [1.1,1.1],    2;
        'mmf4',     [-1,0],    [1,2],     [1.1,1.1],    2;
        'mmf5',     [1,-1],    [3,3],     [1.1,1.1],    2;
        'mmf7',     [1,-1],    [3,1],     [1.1,1.1],    2;
        'mmf8',     [-pi,0],   [pi,9],    [1.1,1.1],    2;
        'mmf10',    [.1,.1],   [1.1,1.1], [1.21,13.2],  1;
        'mmf11',    [.1,.1],   [1.1,1.1], [1.21,15.4],  1;
        'mmf12',    [0,0],     [1,1],     [1.54,1.1],   1;
        'mmf13',    .1*ones(1,3), 1.1*ones(1,3), [1.54,15.4], 1;
        'mmf14',    zeros(1,3), ones(1,3), 2.2*ones(1,3), 2;
        'mmf15',    zeros(1,3), ones(1,3), 2.5*ones(1,3), 1;
        'mmf1_e',   [1,-20],   [3,20],    [1.1,1.1],    2;
        'mmf14_a',  zeros(1,3), ones(1,3), 2.2*ones(1,3), 2;
        'mmf15_a',  zeros(1,3), ones(1,3), 2.5*ones(1,3), 1;
    };
    for name = ["mmf10", "mmf11", "mmf12", "mmf13", "mmf15", "mmf15_a"]
        row = cases(strcmp(cases(:,1), name), :);
        cases(end+1,:) = {char(name + "_l"), row{2:4}, 2};
    end
    for index = 1:3
        cases(end+1,:) = {sprintf('mmf16_l%d', index), zeros(1,3), ones(1,3), 2.5*ones(1,3), 3 + (index == 3)};
    end
end
