%FODC_TUTORIAL  A guided tour of FODC (Functional Observer Design Calculator) V1.0
%
% Run section by section (Ctrl+Enter / Cmd+Enter), or open it as a Live Script:
% right-click FODC_tutorial.m in the Current Folder browser > Open as Live Script.
%
% System:    xdot = A x + B u,   y = C x,   z = L x   (z: the functionals to estimate)
% Observer:  wdot = N w + J y + H u,   zhat = [I_r 0] (w + E y)
%
% FODC certifies the minimum observer order q_min in exact arithmetic, designs an
% exact observer of that order and checks it. No toolboxes are needed.

%% 1. The example from arXiv:2609.33615 (https://arxiv.org/abs/2609.33615): n = 8 states, p = 2 outputs, r = 2 functionals
A = [-14   3  -4   5  -1  -1   1   0
      -3   5   3  -2  -6   0   8   0
      22 -17   1  -9   8   3 -11   0
       9 -11  -2  -6   7   1  -5   0
      21  -2  12 -14  -6   3   2   0
       0   1  -1   0   0  -5   3   0
      10  -9   1  -3   5   1 -10   0
       0   0   0   0   0   0   0  -1];
B = [1 0; 0 1; 0 0; 0 0; 0 0; 0 0; 0 0; 0 1];      % B = [e1, e2 + e8]
C = [ 2  -3  0 0  2 0  -4 0
     -1 -10 -3 2  5 0 -10 0];
L = [-2 3 1 0 -2 0 1 0
     -7 8 3 0 -6 0 2 0];

R = FODC(A,B,C,L,'Interactive',false);

% FODC prints the certificate and the observer. The key results:
fprintf('Certified minimum order q_min = %d\n', R.minimumOrder);
% Here q_min = q0 = 4 > r = 2: the order-q0 observer of arXiv:2609.33615 is minimal.
% (In generic random systems this happens essentially only when q0 = r; this
% example has special structure.)

%% 2. Check the observer by simulation
% The estimate zhat should converge to z = L x from any starting values.
O = R.default;                      % the observer FODC designed
q = R.minimumOrder;  r = size(L,1);
u = @(t) [sin(t); cos(2*t)];        % any input
f = @(t,s) [A*s(1:8) + B*u(t);                       % plant
            O.N*s(9:end) + O.J*(C*s(1:8)) + O.H*u(t)];% observer
s0 = [randn(8,1); zeros(q,1)];      % unknown plant state, observer starts at zero
[t,s] = ode45(f,[0 8],s0);
z    = (L*s(:,1:8)')';
zhat = ([eye(r) zeros(r,q-r)]*(s(:,9:end)' + O.E*C*s(:,1:8)'))';
figure; plot(t,z,'-',t,zhat,'--'); grid on
xlabel('t'); legend('z_1','z_2','zhat_1','zhat_2');
title(sprintf('Functional observer of order %d: zhat converges to z',q));

%% 3. Choose your own poles
% Poles you give are never changed. FODC reuses the certificate and designs the
% observer exactly at your poles (complex pairs and exact fractions allowed).
R2 = FODC(R,'Poles',[-2+1i, -2-1i, -3, -4]);
disp(R2.custom.poles.')

%% 4. Single output: q_min = n0 - 1, the reduced-order Luenberger observer
% With one output, the minimum-order functional observer is always the
% reduced-order Luenberger observer of the observable subsystem (order n0 - 1).
A1 = [0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0; 0 0 0 0 1; -1 -2 -3 -2 -1];
B1 = [0; 0; 0; 0; 1];
C1 = [1 0 0 0 0];
L1 = [0 0 1 0 0];
R1 = FODC(A1,B1,C1,L1,'Interactive',false);
fprintf('q_min = %d  (n = %d, p = 1)\n', R1.minimumOrder, size(A1,1));
if isfield(R1,'luenbergerNote'); disp(R1.luenbergerNote); end

%% 5. When no observer exists
% An observer of some order exists exactly when z = L x is functionally
% observable. Here x2 never affects the output, and z = x2, so none exists:
try
    FODC([-1 0; 0 -2],[1; 1],[1 0],[0 1],'Interactive',false);
catch err
    disp(err.message)
end

%% 6. Numbers are used exactly
% Entries are used exactly as you typed them (0.1 is 1/10). Only entries that
% need more than 8 significant digits, such as rand() output, are rounded to 4
% decimal places, and FODC says so. 'RoundDigits',[] keeps every entry exact;
% sym() input gives exact fractions, e.g. sym(1)/3.
%
% More: USER_GUIDE.md, FODC_demo.m, and the papers listed in README.md.
