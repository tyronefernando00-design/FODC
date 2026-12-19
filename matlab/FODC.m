function results = FODC(varargin)
%FODC  Functional Observer Design Calculator (FODC) V2.0
%   Certified minimum-order functional observers, computed exactly.
%
%   RESULTS = FODC(A,B,C,L)
%   RESULTS = FODC(A,B,C,L,'Interactive',false)
%   RESULTS = FODC(A,B,C,L,'OptimizeDefaultPoles',false)
%   RESULTS2 = FODC(RESULTS,'Poles',[-1+1i,-1-1i,-2,-3])
%
% System:   xdot = A x + B u,   y = C x,   z = L x  (the functional to estimate)
% Observer (standard form):
%           wdot = N w + J y + H u,      zhat = [I_r 0] (w + E y)
% w + E*y estimates Lcal*x; its first r rows estimate z = L*x.
% E is q x p, and its rows r+1..q are zero.
%
% FODC writes a JSON request, runs the standalone executable FODC Solver
% (FODC_Solver, a frozen Python program; Python is NOT needed on this
% computer) and reads the JSON reply.  The solver:
%   1. certifies the minimum observer order q_min (exact arithmetic) and runs
%      an independent audit of that certificate;
%   2. designs an exact observer of order q_min in standard form;
%   3. unless 'OptimizeDefaultPoles' is false, SELECTS this run's default
%      poles (least change from -1,-2,...,-q, slowest pole |Re| >= MinPoleDecay)
%      so that max|N|,|J|,|H|,|E| < CoefficientLimit and the float64 checks
%      pass.  Those poles are shown as this run's default poles.
% You may then enter different poles.  Poles YOU enter are never changed:
% the observer is designed exactly at them (the certificate is reused).
%
% Matrix entries are used EXACTLY, as the shortest decimal that reproduces
% each MATLAB number (0.1 is used as 1/10).  By default only entries that need
% more than 8 significant digits (rand() output, long computed values such as
% 1/2.37) are rounded to 4 decimal places, because 16-17 digit values make exact
% arithmetic extremely slow; FODC prints a message when this changes any entry.
% Results are displayed to 4 decimal places; exact values are kept in the files.
% For exact fractions use sym(), e.g. sym(1)/3; sym input is not rounded unless
% 'RoundDigits' is given explicitly.
%
% Options (name/value):
%   'Interactive'          true   ask whether to enter different poles
%   'OptimizeDefaultPoles' true   let the solver select the run's default poles
%   'MinPoleDecay'         '1/8'  slowest allowed pole |Re| when selecting poles
%   'CoefficientLimit'     2000   target (not a requirement) used when optimizing
%                                 the observer parameters and default poles
%   'MaxFloat64Error'      1e-6   float64 transfer/impulse screen tolerance
%   'PoleSearchBudget'     auto   time limit (s) for the pole selection, a safety
%                                 net: the search is limited by counts (automatic:
%                                 1800 s up to n = 25, +120 s per extra state)
%   'HardTimeout'          auto   seconds; the solver stops cleanly after this
%                                 (automatic: 2 h up to n = 25, +15 min per
%                                 extra state, e.g. about 5.75 h for n = 40)
%   'Verbose'              true   show the solver's progress while it runs
%   'WorkDirectory'        ''     folder for request, reports and certificate
%                                 (default: a new temporary folder)
%   'Executable'           ''     path to FODC_Solver (default: see below)
%   'SolverScript'         ''     development: run the solver source
%                                 (solver_src/fodc_engine.py) with Python
%   'Python'               'python3'  interpreter used with 'SolverScript'
%   'RoundDigits'          auto   not given: entries are exact, except entries
%                                 needing more than 8 significant digits, which
%                                 are rounded to 4 decimal places.  k: round
%                                 EVERY numeric entry to k decimal places.
%                                 []: keep every entry exactly as given (16-17
%                                 digit entries make exact arithmetic slow).
%                                 The observer is exact for the system actually
%                                 used (results.A, .B, .C, .L).
%                                 sym inputs are only rounded if RoundDigits is
%                                 given explicitly.
%
% The solver is looked for in this order: 'Executable'; the environment
% variable FODC_SOLVER; <folder of FODC.m>/../bin/; <folder of FODC.m>/bin/.
% (The pre-release names FODC_ENGINE and FODC_Engine are also accepted.)
% If none is found (FODC installed from MATLAB Add-Ons or File Exchange),
% FODC offers to run FODC_install, which downloads the solver once.
%
% FODC('version') prints the version, licence and how to cite FODC.
%
% FODC V2.0.  Copyright (c) 2026 Tyrone Fernando.  BSD 3-Clause licence:
% see LICENSE.txt.  If you use FODC in published work, please cite
%   T. Fernando, "A Minimum-Order Functional Observer Beyond the Darouach and
%   Luenberger Constructions", arXiv:2609.33615, 2026, and
%   T. Fernando, "Complete Characterization of Minimum-Order Functional
%   Observers from Darouach to Luenberger", arXiv:2609.37992, 2026,
%   and the software: T. Fernando, "FODC: Functional Observer Design
%   Calculator", version 1.0, 2026, doi:10.5281/zenodo.24741679.
%
% RESULTS fields: N, J, H, E, P, Lcal, poles (double), minimumOrder,
% functionallyObservable, status, default (observer struct with exact
% rational strings in .exact), custom (after a custom-pole run),
% workDirectory, baselineJson.  If z = L x is not functionally observable,
% FODC reports this as its result (no error): functionallyObservable = false,
% status = 'NOT_FUNCTIONALLY_OBSERVABLE', minimumOrder = [], no observer.

    fodcVersion = 'V2.0';
    if nargin == 1 && (ischar(varargin{1}) || isstring(varargin{1})) && ...
            any(strcmpi(char(varargin{1}),{'version','-version','--version'}))
        results = fodcVersion;
        fprintf('FODC %s - Functional Observer Design Calculator\n',fodcVersion);
        fprintf('Certified minimum-order functional observers, computed exactly\n');
        fprintf('Copyright (c) 2026 Tyrone Fernando. BSD 3-Clause licence (LICENSE.txt).\n');
        fprintf('Please cite: T. Fernando, arXiv:2609.33615 and arXiv:2609.37992;\n');
        fprintf('software: doi:10.5281/zenodo.24741679.\n');
        return
    end
    if nargin < 1
        error('FODC:Usage','Call FODC(A,B,C,L) or FODC(previousResults,''Poles'',poles).');
    end
    protocol = 'FODC-MATLAB-1.0';
    isRedesign = isstruct(varargin{1}) && isfield(varargin{1},'fodcProtocol');
    if isRedesign
        previous = varargin{1};
        opts = parseOptions(varargin(2:end),true);
        if isfield(previous,'functionallyObservable') && ~previous.functionallyObservable
            error('FODC:NotFunctionallyObservable', ...
                'This system is not functionally observable: no observer exists, so there is nothing to redesign.');
        end
        if ~isfield(previous,'baselineJson') || ~isfield(previous,'system')
            error('FODC:InvalidBaseline','Results lack the saved system or certificate.');
        end
        if isempty(opts.Poles)
            error('FODC:MissingPoles','Custom redesign requires the ''Poles'' parameter.');
        end
        q = previous.minimumOrder;
        if numel(opts.Poles) ~= q
            error('FODC:PoleCount','The observer order is %d: enter exactly %d poles.',q,q);
        end
        work = previous.workDirectory;
        request = struct('protocol',protocol,'mode','custom','system',previous.system, ...
            'work_directory',work,'baseline_json',previous.baselineJson, ...
            'poles',{encodePoles(opts.Poles)},'options',engineOptions(opts));
        results = previous;
    else
        if nargin < 4
            error('FODC:Usage','Provide A, B, C and L.');
        end
        opts = parseOptions(varargin(5:end),false);
        A=varargin{1}; B=varargin{2}; C=varargin{3}; L=varargin{4};
        checkShapes(A,B,C,L);
        rounding = struct('digits',[],'entriesChanged',0,'maxChange',0,'zeroed',0);
        anySym = isa(A,'sym') || isa(B,'sym') || isa(C,'sym') || isa(L,'sym');
        % Default (no 'RoundDigits' given): entries are used EXACTLY, except entries that need
        % more than 8 significant digits (rand(), long computed values), which are rounded to 4
        % decimal places.  'RoundDigits',k rounds every numeric entry; 'RoundDigits',[] never rounds.
        autoMode = ~opts.RoundExplicit;
        doRound = ~isempty(opts.RoundDigits) && (opts.RoundExplicit || ~anySym);
        if doRound
            d = opts.RoundDigits;
            [A,cA,mA,zA] = roundMatrix(A,d,autoMode); [B,cB,mB,zB] = roundMatrix(B,d,autoMode);
            [C,cC,mC,zC] = roundMatrix(C,d,autoMode); [L,cL,mL,zL] = roundMatrix(L,d,autoMode);
            rounding = struct('digits',d,'entriesChanged',cA+cB+cC+cL, ...
                              'maxChange',max([mA mB mC mL]),'zeroed',zA+zB+zC+zL, ...
                              'onlyLongEntries',autoMode);
            if rounding.entriesChanged > 0 && autoMode
                fprintf(['\nFODC: %d entries of A, B, C, L need more than 8 significant digits and were ' ...
                         'ROUNDED to %d decimal places\n' ...
                         '      (largest change %.3g); all other entries are used exactly as given.\n' ...
                         '      The observer is designed exactly for this system (results.A, .B, .C, .L).\n' ...
                         '      Use ''RoundDigits'',[] to keep every entry exactly as given.\n'], ...
                        rounding.entriesChanged,d,rounding.maxChange);
            elseif rounding.entriesChanged > 0
                fprintf(['\nFODC: A, B, C, L ROUNDED to %d decimal places (RoundDigits = %d).\n' ...
                         '      %d entries changed; largest change %.3g.\n' ...
                         '      The observer is designed exactly for the ROUNDED system ' ...
                         '(results.A, .B, .C, .L).\n' ...
                         '      Use ''RoundDigits'',[] to keep the entries exactly as given.\n'], ...
                        d,d,rounding.entriesChanged,rounding.maxChange);
            end
            if rounding.zeroed > 0
                warning('FODC:RoundedToZero', ...
                    ['%d nonzero entries became 0 after rounding to %d decimal places. This can ' ...
                     'change the structure of the system (ranks, observability, q_min). ' ...
                     'Rescale the model, or use a larger ''RoundDigits'' (or [] for no rounding).'], ...
                    rounding.zeroed,d);
            end
        end
        record = struct('A',encodeMatrix(A,'A'),'B',encodeMatrix(B,'B'), ...
                        'C',encodeMatrix(C,'C'),'L',encodeMatrix(L,'L'));
        if isempty(opts.WorkDirectory)
            work = tempname;
        else
            work = char(opts.WorkDirectory);
        end
        if ~exist(work,'dir'); mkdir(work); end
        request = struct('protocol',protocol,'mode','initial','system',record, ...
            'work_directory',work,'options',engineOptions(opts));
        results = struct('fodcProtocol',protocol,'system',record,'workDirectory',work, ...
                         'rounding',rounding,'A',A,'B',B,'C',C,'L',L);
    end

    command = engineCommand(opts);
    requestFile  = fullfile(work,'matlab_request.json');
    responseFile = fullfile(work,'matlab_response.json');
    writeFile(requestFile,jsonencode(request));
    if exist(responseFile,'file'); delete(responseFile); end
    if ispc
        % cmd.exe quote handling differs between MATLAB releases. Run in the work folder with
        % plain file names, so the command contains one quoted path (the solver) and nothing
        % else that needs quotes; cmd.exe treats that form the same in every release.
        here = pwd;
        cd(work);
        restore = onCleanup(@()cd(here));
        command = sprintf('%s --request matlab_request.json --response matlab_response.json',command);
    else
        command = sprintf('%s --request "%s" --response "%s"',command,requestFile,responseFile);
    end
    fprintf('\nFODC %s - Functional Observer Design Calculator\n',fodcVersion);
    fprintf('Please cite arXiv:2609.33615 and arXiv:2609.37992 (see FODC(''version'')).\n');
    fprintf('Running FODC Solver (work folder %s)\n',work);
    if opts.Verbose
        [code,output] = system(command,'-echo');
    else
        [code,output] = system(command);
    end
    if ispc; clear restore; end
    if ~exist(responseFile,'file')
        error('FODC:SolverFailed','FODC Solver wrote no reply (exit code %d):\n%s',code,output);
    end
    reply = jsondecode(fileread(responseFile));
    if ~strcmp(reply.status,'OK') && ~isRedesign && isfield(reply,'code') ...
            && strcmp(char(reply.code),'NOT_FUNCTIONALLY_OBSERVABLE')
        % A valid answer, not a failure: no observer of any order can estimate z = L x.
        results.functionallyObservable = false;
        results.status = 'NOT_FUNCTIONALLY_OBSERVABLE';
        results.minimumOrder = [];
        results.message = char(reply.message);
        fprintf('\nResult: NOT FUNCTIONALLY OBSERVABLE\n');
        fprintf(['z = L x cannot be estimated from y = C x (with u known): no functional observer\n' ...
                 'of any order exists for this (A, C, L). Changing B or the poles does not help;\n' ...
                 'only more measurements (C) or a different functional (L) can.\n']);
        fprintf('Reports: %s\n',work);
        return
    end
    if ~strcmp(reply.status,'OK')
        error('FODC:SolverStopped','FODC %s: %s',char(reply.code),char(reply.message));
    end

    limit = opts.CoefficientLimit;
    if isRedesign
        results.custom = unpackObserver(reply.custom_observer);
        results.customRequestedPoles = numericPoles(reply.requested_poles_numeric);
        results.customRun = reply;
        fprintf('\n=== OBSERVER AT YOUR POLES (not changed by the program) ===\n');
        displayObserver(results.custom,limit);
        results = latestMatrices(results,results.custom);
        return
    end

    results.baselineJson = reply.baseline_json;
    results.default = unpackObserver(reply.default_observer);
    results.nominalPoles = numericPoles(reply.nominal_poles_numeric);
    results.defaultRun = reply;
    results.minimumOrder = reply.minimum.q;
    results.functionallyObservable = true;
    results.status = char(reply.minimum.status);
    results = latestMatrices(results,results.default);

    minStatus = char(reply.minimum.status);
    if strcmp(minStatus,'PROVED_MINIMUM')
        proofText = 'exact certificates';
        if isfield(reply.minimum,'proof')
            switch char(reply.minimum.proof)
                case 'MINIMUM_ORDER_FORMULA_EXACT'; proofText = 'the exact minimum-order formula';
                case 'CHAIN_DECISION_EXACT';      proofText = 'exact certificates (incl. chain decision)';
                case 'CHAIN_DECISION_RANDOMIZED'; proofText = 'chain decision (partly randomized certificate)';
            end
        end
        fprintf('\nMinimum observer order: q_min = %d   (proved minimum; lower orders excluded by %s)\n', ...
            results.minimumOrder,proofText);
    else
        fprintf('\nObserver order found: q = %d   (%s: smaller orders not all excluded, so q_min <= %d)\n', ...
            results.minimumOrder,minStatus,results.minimumOrder);
    end
    if isfield(reply,'lower_bound') && isstruct(reply.lower_bound) && isfield(reply.lower_bound,'q_LB')
        lb = reply.lower_bound;
        fprintf('Proved lower bound: q_LB = n0 - p - sum_k min(rho0-1, rho_k) = %d', lb.q_LB);
        if strcmp(minStatus,'PROVED_MINIMUM') && results.minimumOrder == lb.q_LB
            fprintf('   (attained)\n');
        else
            fprintf('\n');
        end
        results.lowerBound = lb;
    end
    if isfield(reply,'luenberger_note') && ~isempty(reply.luenberger_note)
        fprintf('%s\n', char(reply.luenberger_note));
        results.luenbergerNote = char(reply.luenberger_note);
    end
    if isfield(reply,'independent_audit') && isstruct(reply.independent_audit)
        fprintf('Independent audit of the minimum-order certificate: %s\n',char(reply.independent_audit.status));
        if strcmp(char(reply.independent_audit.status),'PASS_PROBABILISTIC')
            fprintf(['  (exact except for some lower orders proved by a randomized test, which the audit\n' ...
                     '   re-ran independently; error at most 2^-207 per partition - see the User Guide)\n']);
        end
    end
    fprintf('Nominal poles:              %s\n',poleText(results.nominalPoles));
    fprintf('Default poles for this run: %s\n',poleText(results.poles));
    if reply.poles_changed
        fprintf('  (selected by the program to obtain good observer coefficients)\n');
    else
        fprintf('  (the nominal poles already give good observer coefficients)\n');
    end
    fprintf('\n=== DEFAULT OBSERVER (standard form) ===\n');
    displayObserver(results.default,limit);
    fprintf('Reports: %s\n',work);

    if ~opts.Interactive
        return
    end
    q = results.minimumOrder;
    while true
        answer = strtrim(input('\nWould you like to specify different observer poles? (Y/N): ','s'));
        if isempty(answer) || any(strcmpi(answer,{'N','NO'}))
            return
        elseif any(strcmpi(answer,{'Y','YES'}))
            break
        end
        fprintf('Please enter Y or N.\n');
    end
    fprintf('\nEnter exactly %d poles with negative real parts, as a MATLAB vector.\n',q);
    fprintf('Complex poles must appear in conjugate pairs, e.g. [-1+1i, -1-1i, -2, ...].\n');
    fprintf('For exact fractions use sym, e.g. sym([-1 -3/2 -2]). Press Enter to keep the default.\n');
    while true
        try
            userPoles = input('Poles: ');
            if isempty(userPoles)
                return
            end
            if numel(userPoles) ~= q
                fprintf('The observer order is %d: enter exactly %d poles.\n',q,q);
                continue
            end
            pass = {'Interactive',false,'CoefficientLimit',opts.CoefficientLimit, ...
                    'MaxFloat64Error',opts.MaxFloat64Error,'HardTimeout',opts.HardTimeout, ...
                    'Verbose',opts.Verbose,'Executable',opts.Executable, ...
                    'SolverScript',opts.SolverScript,'Python',opts.Python};
            results = FODC(results,'Poles',userPoles,pass{:});
            return
        catch err
            fprintf('Pole specification / design error: %s\n',err.message);
            fprintf('Try again, or press Enter to keep the default observer.\n');
        end
    end
end

% -------------------------------------------------------------------------
function opts = parseOptions(options,isRedesign)
    p = inputParser;
    p.FunctionName = 'FODC';
    addParameter(p,'Poles',[],@(v)isnumeric(v) || isa(v,'sym'));
    addParameter(p,'Interactive',true,@(v)islogical(v) && isscalar(v));
    addParameter(p,'OptimizeDefaultPoles',true,@(v)islogical(v) && isscalar(v));
    addParameter(p,'PoleObjective','least-change',@(v)any(strcmp(char(v),{'least-change','minimize'})));
    addParameter(p,'MinPoleDecay','1/8',@(v)ischar(v) || isstring(v) || isnumeric(v));
    addParameter(p,'CoefficientLimit',2000,@(v)isnumeric(v) && isscalar(v) && v>0);
    addParameter(p,'MaxFloat64Error',1e-6,@(v)isnumeric(v) && isscalar(v) && v>0);
    addParameter(p,'PoleSearchBudget',[],@(v)isempty(v) || (isnumeric(v) && isscalar(v) && v>0));
    addParameter(p,'HardTimeout',[],@(v)isempty(v) || (isnumeric(v) && isscalar(v) && v>=10));
    addParameter(p,'Verbose',true,@(v)islogical(v) && isscalar(v));
    addParameter(p,'WorkDirectory','',@(v)ischar(v) || isstring(v));
    addParameter(p,'Executable','',@(v)ischar(v) || isstring(v));
    addParameter(p,'SolverScript','',@(v)ischar(v) || isstring(v));
    addParameter(p,'EngineScript','',@(v)ischar(v) || isstring(v));   % pre-release name
    addParameter(p,'Python','python3',@(v)ischar(v) || isstring(v));
    addParameter(p,'RoundDigits',4,@(v)isempty(v) || (isnumeric(v) && isscalar(v) && v>=0 && v<=15 && v==fix(v)));
    parse(p,options{:});
    opts = p.Results;
    if isempty(opts.SolverScript); opts.SolverScript = opts.EngineScript; end
    opts.RoundExplicit = ~any(strcmp(p.UsingDefaults,'RoundDigits'));
    if ~isRedesign && ~isempty(opts.Poles)
        error('FODC:PolesFirstRun','Run FODC(A,B,C,L) first to determine q_min, then choose poles.');
    end
end

function options = engineOptions(o)
    options = struct('optimize_default_poles',logical(o.OptimizeDefaultPoles), ...
        'pole_objective',char(o.PoleObjective), ...
        'min_pole_decay',valueString(o.MinPoleDecay), ...
        'coefficient_limit',double(o.CoefficientLimit), ...
        'max_float64_error',double(o.MaxFloat64Error), ...
        'pole_search_budget',emptyOrDouble(o.PoleSearchBudget), ...
        'hard_timeout',emptyOrDouble(o.HardTimeout), ...
        'audit_certificates',true);
end

function [M,changed,maxChange,zeroed] = roundMatrix(M,d,onlyLong)
    % onlyLong: round only numeric entries needing more than 8 significant digits.
    if nargin < 3; onlyLong = false; end
    if isa(M,'sym')
        R = round(M*10^d)/sym(10)^d;
        diffs = abs(double(R - M));
        zeroed = nnz(double(M) ~= 0 & double(R) == 0);
    else
        X = double(M);
        R = round(X,d);
        if onlyLong
            keep = true(size(X));
            for k = 1:numel(X)
                keep(k) = significantDigits(X(k)) <= 8;
            end
            R(keep) = X(keep);
        end
        diffs = abs(R - X);
        zeroed = nnz(X ~= 0 & R == 0);
    end
    changed = nnz(diffs > 0);
    maxChange = max([0; diffs(:)]);
    M = R;
end

function v = emptyOrDouble(x)
    % [] means "automatic": the solver scales the limit with the system size n
    if isempty(x); v = []; else; v = double(x); end
end

function checkShapes(A,B,C,L)
    n = size(A,1);
    if size(A,2)~=n; error('FODC:Shape','A must be square.'); end
    if size(B,1)~=n; error('FODC:Shape','B must have %d rows.',n); end
    if size(C,2)~=n; error('FODC:Shape','C must have %d columns.',n); end
    if size(L,2)~=n; error('FODC:Shape','L must have %d columns.',n); end
end

function rec = encodeMatrix(M,name)
    if ~ismatrix(M) || isempty(M)
        error('FODC:MatrixShape','%s must be a nonempty two-dimensional matrix.',name);
    end
    if ~(isnumeric(M) || islogical(M) || isa(M,'sym'))
        error('FODC:MatrixType','%s must be numeric or symbolic (sym).',name);
    end
    rows = cell(size(M,1),1);
    for i = 1:size(M,1)
        line = cell(1,size(M,2));
        for j = 1:size(M,2)
            if isa(M,'sym')
                line{j} = char(M(i,j));
            else
                v = double(M(i,j));
                if ~isreal(v) || ~isfinite(v)
                    error('FODC:MatrixEntry','%s(%d,%d) must be finite and real.',name,i,j);
                end
                line{j} = shortestDecimal(v);
            end
        end
        rows{i} = line;
    end
    rec = struct('shape',[size(M,1),size(M,2)],'rows',{rows});
end

function k = significantDigits(v)
    % Number of significant digits in the shortest decimal that reproduces v exactly.
    s = lower(shortestDecimal(v));
    s = regexprep(s,'e.*$','');          % drop exponent
    s = regexprep(s,'[-+.]','');         % drop sign and point
    s = regexprep(s,'^0+','');           % leading zeros are not significant
    if isempty(s); k = 0; else; k = numel(s); end
end

function s = shortestDecimal(v)
    % Shortest decimal string that reads back as exactly the same double.
    for d = 1:17
        s = sprintf('%.*g',d,v);
        if str2double(s) == v
            return
        end
    end
    s = sprintf('%.17g',v);
end

function poles = encodePoles(vec)
    vec = vec(:).';
    poles = cell(1,numel(vec));
    for k = 1:numel(vec)
        if isa(vec,'sym')
            v = vec(k);
            re = char(real(v));
            im = imag(v);
            if isAlways(im==0)
                poles{k} = re;
            else
                imstr = char(im);
                if ~startsWith(imstr,'-'); imstr = ['+' imstr]; end
                poles{k} = ['(' re ')' imstr '*i'];
            end
        else
            v = double(vec(k));
            if ~isfinite(real(v)) || ~isfinite(imag(v))
                error('FODC:InvalidPole','Poles must be finite.');
            end
            re = shortestDecimal(real(v));
            if imag(v) == 0
                poles{k} = re;
            elseif imag(v) > 0
                poles{k} = [re '+' shortestDecimal(imag(v)) 'i'];
            else
                poles{k} = [re shortestDecimal(imag(v)) 'i'];
            end
        end
    end
end

function txt = valueString(v)
    if ischar(v) || isstring(v)
        txt = char(v);
    else
        txt = shortestDecimal(double(v));
    end
end

function command = engineCommand(opts)
    if ~isempty(opts.SolverScript)
        script = char(opts.SolverScript);
        if ~exist(script,'file')
            error('FODC:SolverMissing','Solver script not found: %s',script);
        end
        command = sprintf('"%s" "%s"',char(opts.Python),script);
        return
    end
    exe = char(opts.Executable);
    if isempty(exe); exe = getenv('FODC_SOLVER'); end
    if isempty(exe); exe = getenv('FODC_ENGINE'); end          % pre-release name
    if isempty(exe)
        here = fileparts(mfilename('fullpath'));
        if ispc; ext = '.exe'; else; ext = ''; end
        candidates = {fullfile(here,'..','bin',['FODC_Solver' ext]), fullfile(here,'bin',['FODC_Solver' ext]), ...
                      fullfile(here,'..','bin',['FODC_Engine' ext]), fullfile(here,'bin',['FODC_Engine' ext])};
        for k = 1:numel(candidates)
            if exist(candidates{k},'file'); exe = candidates{k}; break; end
        end
        if isempty(exe)
            % Installed from MATLAB Add-Ons or File Exchange: the solver is downloaded separately.
            exe = offerInstall(candidates{2});
        end
    end
    if ~exist(exe,'file')
        error('FODC:SolverMissing', ...
            ['FODC Solver not found: %s\nRun FODC_install to download it, put FODC_Solver in ' ...
             '../bin next to FODC.m, set the environment variable FODC_SOLVER, or pass ''Executable''.'],exe);
    end
    if contains(exe,'"')
        error('FODC:Path','The executable path must not contain a double quote.');
    end
    command = sprintf('"%s"',exe);
end

function exe = offerInstall(defaultExe)
    exe = defaultExe;
    if exist('FODC_install','file') ~= 2; return; end
    fprintf(['\nFODC Solver, the exact solver that FODC uses, is not installed yet.\n' ...
             'FODC_install can download it from GitHub for this computer (70-110 MB, once).\n']);
    inBatch = false;
    try; inBatch = batchStartupOptionUsed; catch; end      % matlab -batch: no keyboard to answer
    if inBatch
        fprintf('Run FODC_install, then run FODC again.\n');
        return
    end
    answer = input('Download and install FODC Solver now? (Y/N): ','s');
    if strncmpi(strtrim(answer),'y',1)
        exe = FODC_install();
    else
        fprintf('Run FODC_install when you are ready, then run FODC again.\n');
    end
end

function writeFile(filename,contents)
    [fid,msg] = fopen(filename,'w');
    if fid < 0
        error('FODC:FileWrite','Unable to write %s: %s',filename,msg);
    end
    cleaner = onCleanup(@()fclose(fid));
    fprintf(fid,'%s',contents);
end

function z = numericPoles(pairs)
    if isempty(pairs); z = []; return; end
    if iscell(pairs); pairs = cell2mat(cellfun(@(c)c(:).',pairs,'UniformOutput',false)); end
    if isvector(pairs) && numel(pairs)==2; pairs = pairs(:).'; end
    z = (pairs(:,1) + 1i*pairs(:,2)).';
end

function o = unpackObserver(raw)
    o = struct('form',raw.form,'equations',raw.equations,'source',raw.source, ...
               'accepted',logical(raw.accepted),'poles',numericPoles(raw.poles_numeric), ...
               'exactPoles',{raw.poles},'checks',raw.exact_checks,'exact',raw.matrices, ...
               'maxAbs',raw.max_abs,'maxAbsNJHE',raw.max_abs_NJHE, ...
               'markovFloor',raw.markov_floor_max_abs, ...
               'float64TransferError',raw.float64_transfer_rel_error, ...
               'float64ImpulseError',raw.float64_impulse_rel_error, ...
               'order',raw.order,'r',raw.r);
    if isfield(raw,'notes'); o.notes = raw.notes; else; o.notes = ''; end
    keys = {'N','J','H','E','P','Lcal'};
    for i = 1:numel(keys)
        k = keys{i};
        if isfield(raw.double_matrices,k) && ~isempty(raw.double_matrices.(k))
            o.(k) = raw.double_matrices.(k);
        else
            o.(k) = [];   % not representable in double; exact value in o.exact.(k)
        end
    end
end

function out = latestMatrices(out,observer)
    keys = {'N','J','H','E','P','Lcal'};
    for i = 1:numel(keys)
        out.(keys{i}) = observer.(keys{i});
    end
    out.poles = observer.poles;
end

function displayObserver(o,~)
    fprintf('Order q = %d,  r = %d\n',o.order,o.r);
    fprintf('Poles: %s\n',poleText(o.poles));
    fprintf('Observer:  wdot = N*w + J*y + H*u,   zhat = [I_r 0]*(w + E*y)\n');
    fprintf('Design:    %s\n',char(o.source));
    fprintf('Values:    computed exactly (rational strings, in .exact); shown below rounded\n');
    names = {'N','J','H','E'};
    for i = 1:numel(names)
        k = names{i};
        fprintf('\n%s =\n',k);
        if isempty(o.(k))
            fprintf('  (not representable in double; exact rational values in .exact.%s)\n',k);
        else
            disp(o.(k));
        end
    end
    if ~isempty(o.Lcal) || (isstruct(o.exact) && isfield(o.exact,'Lcal'))
        fprintf('\nLcal =   (augmented functional: first r rows = L; w + E*y estimates Lcal*x)\n');
        if isempty(o.Lcal)
            fprintf('  (not representable in double; exact rational values in .exact.Lcal)\n');
        else
            disp(o.Lcal);
        end
    end
    if ~isempty(o.float64TransferError)
        fprintf('float64 check: transfer error %.2g, impulse error %.2g\n', ...
            o.float64TransferError,o.float64ImpulseError);
    end
    if isstruct(o.checks)
        f = fieldnames(o.checks); s = {};
        for i = 1:numel(f)
            v = o.checks.(f{i});
            if islogical(v) && isscalar(v)
                s{end+1} = sprintf('%s %s',f{i},passfail(v)); %#ok<AGROW>
            end
        end
        fprintf('Exact checks: %s\n',strjoin(s,', '));
    end
    if ~o.accepted
        fprintf('NOTE: %s\n',char(o.notes));
    end
    fprintf('Exact values: results.*.exact (rational strings).  The float64 check is a diagnostic\n');
    fprintf('of the rounded values, not a proof of robustness in finite precision.\n');
end

function t = poleText(z)
    parts = cell(1,numel(z));
    for k = 1:numel(z)
        if imag(z(k)) == 0
            parts{k} = sprintf('%.6g',real(z(k)));
        else
            parts{k} = sprintf('%.6g%+.6gi',real(z(k)),imag(z(k)));
        end
    end
    t = ['[ ' strjoin(parts,', ') ' ]'];
end

function s = passfail(v)
    if v; s = 'PASS'; else; s = 'FAIL'; end
end
