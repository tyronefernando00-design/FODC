%FODC_DEMO  Two examples for FODC (standard-form minimum-order functional observer).
%
% Before running: FODC_Solver (FODC_Solver.exe on Windows) must be in ../bin,
% or set  setenv('FODC_SOLVER','/full/path/to/FODC_Solver').
% Developers without the executable can use the Python source instead:
%   R = FODC(A,B,C,L,'SolverScript','/path/to/solver_src/fodc_engine.py','Python','python3');

%% Example 1: 5-state chain, one output, estimate z = x3 (a few seconds)
A = [0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0; 0 0 0 0 1; -1 -2 -3 -2 -1];
B = [0; 0; 0; 0; 1];
C = [1 0 0 0 0];
L = [0 0 1 0 0];
R1 = FODC(A,B,C,L,'Interactive',false);

% Custom poles (never changed by the program); exact fractions via sym:
R1c = FODC(R1,'Poles',[-1+1i, -1-1i, -2, -3]);

%% Example 2: n = 20, p = 2, r = 2 (about 1-2 minutes; q_min = 14)
A = [0 0 2 2 -2 2 2 -1 -2 -1 -2 1 2 -2 -2 -1 -1 1 -2 2; -2 2 0 2 -1 2 1 0 2 -2 -1 -2 0 1 2 -1 1 1 1 -2; 1 0 0 2 1 0 -1 0 1 -1 -1 -1 1 -1 1 -1 -2 0 0 0; -2 -1 2 -1 -1 -2 -2 -2 1 0 2 1 1 0 0 2 0 1 -2 -1; 0 1 0 2 -1 0 -2 1 -2 1 1 1 0 1 1 0 1 0 -1 2; 1 0 1 0 0 1 -1 2 1 0 -1 -1 1 1 -2 -1 -2 -1 -2 -1; 2 0 -1 1 1 1 0 2 1 -2 -2 -2 -2 -1 1 2 0 0 2 -1; 0 1 -1 -1 1 -1 0 -1 0 -1 0 -1 -2 -2 2 2 -1 2 0 2; -2 0 2 -2 2 0 0 0 -2 -2 -1 -2 0 1 1 0 0 1 1 1; -2 -2 0 2 1 2 -2 -2 -2 -1 -2 2 0 -2 -1 1 -2 -1 -2 -2; -1 -1 -2 -1 -1 1 2 0 2 -1 2 2 0 -2 0 -2 -2 0 2 1; 0 -1 -1 0 -1 -2 -2 1 -2 -1 -2 2 -1 -1 1 -2 2 1 -1 -1; -1 2 -1 1 0 -1 -2 -1 1 -2 -1 2 0 1 -1 2 -1 -1 0 2; -2 2 -2 -2 2 0 2 1 -2 -2 -2 -2 0 1 1 -2 2 -1 -1 -2; 2 -1 1 0 1 1 2 1 -2 0 2 -1 -2 -2 -2 1 -2 -2 2 -1; 2 0 2 -1 2 0 1 2 0 2 -2 -2 -1 0 -2 0 -2 2 0 -1; -2 -2 -1 1 0 -1 2 -1 0 0 0 2 2 1 0 2 0 -2 -2 1; -2 -1 -2 1 -1 -2 -2 -2 0 0 -2 -1 -2 2 -1 -1 1 2 -2 2; 1 1 -1 -2 1 2 2 1 1 1 -2 2 2 -2 2 -1 -1 2 1 -1; -1 1 1 -1 -2 -2 0 -2 0 -1 1 1 1 2 -1 1 0 0 2 1];
B = [-2; 2; -1; 0; 0; -2; 1; 2; -1; -1; 0; 2; 0; 2; -2; 1; 0; -2; -2; -1];
C = [1 1 -1 -1 1 1 2 -1 -2 -1 0 0 0 -1 1 2 0 1 1 2; 0 2 2 0 2 0 2 2 1 2 0 -1 -2 1 2 2 -1 -1 1 -1];
L = [1 0 0 2 -1 1 1 0 1 1 2 0 1 -1 -2 2 1 0 1 -2; -1 -2 -1 1 1 1 1 -1 -2 0 2 2 -2 1 -2 1 1 0 0 2];
R2 = FODC(A,B,C,L);          % interactive: offers to enter different poles
