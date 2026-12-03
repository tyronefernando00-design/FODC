function FODC_setup()
%FODC_SETUP  Put FODC on the MATLAB path (run once after unzipping FODC).
%
%   Open the matlab folder of the FODC download, double-click FODC_setup.m and
%   press Run (or type FODC_setup in that folder). No path needs to be typed:
%   FODC_setup finds its own folder and
%     1. adds it to the MATLAB path and saves the path for future sessions;
%     2. removes other copies of FODC from the path, so that this one is used;
%     3. on macOS, removes the download block from the FODC folder;
%     4. checks that FODC Solver is present and prints the FODC version.
%
%   Not needed if FODC was installed from MATLAB Add-Ons or File Exchange.

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
fprintf('\nSetting up FODC from %s\n', here);

% 2. Other copies of FODC on the path (for example an older version).
others = which('FODC', '-all');
if ischar(others); others = {others}; end
for k = 1:numel(others)
    d = fileparts(others{k});
    if ~strcmpi(d, here) && ~isempty(strfind(path, d)) %#ok<STREMP>
        rmpath(d);
        fprintf('  Removed another copy of FODC from the path: %s\n', d);
    end
end

% 1. Add this folder and save the path.
addpath(here);
saved = false;
try
    saved = (savepath == 0);
catch
end
if saved
    fprintf('  Added to the MATLAB path and saved for future sessions.\n');
else
    % MATLAB's own path file cannot be written (common on Windows, where MATLAB is
    % installed in Program Files). Use startup.m in the user's MATLAB folder instead,
    % which MATLAB runs at every start and which needs no administrator rights.
    startupFile = '';
    try
        u = userpath;
        u = strtok(u, pathsep);
        if ~isempty(u) && exist(u, 'dir')
            startupFile = fullfile(u, 'startup.m');
        end
    catch
    end
    entry = sprintf('addpath(''%s'')   %% FODC (added by FODC_setup)', strrep(here, '''', ''''''));
    done = false;
    if ~isempty(startupFile)
        try
            old = '';
            if exist(startupFile, 'file'); old = fileread(startupFile); end
            if isempty(strfind(old, entry)) %#ok<STREMP>
                % keep the user's lines; drop lines added by an earlier FODC_setup
                % (for example for a folder that has since been moved)
                keep = regexp(old, '\r?\n', 'split');
                if ~isempty(keep) && isempty(keep{end}); keep(end) = []; end
                keep = keep(cellfun(@isempty, strfind(keep, '% FODC (added by FODC_setup)')));
                fid = fopen(startupFile, 'w');
                if fid > 0
                    for k = 1:numel(keep)
                        fprintf(fid, '%s\n', keep{k});
                    end
                    fprintf(fid, '%s\n', entry);
                    fclose(fid);
                    done = true;
                end
            else
                done = true;
            end
        catch
        end
    end
    if done
        fprintf('  Added to the MATLAB path; kept for future sessions through %s\n', startupFile);
    else
        fprintf(['  Added to the MATLAB path for this session. MATLAB could not save the path\n' ...
                 '  (no write permission); run FODC_setup again in a new session, or add\n' ...
                 '  addpath(''%s'') to your startup.m.\n'], here);
    end
end

% 3. macOS: remove the quarantine flag that blocks downloaded programs.
if ismac
    system(sprintf('xattr -dr com.apple.quarantine "%s" 2>/dev/null', root));
end

% 4. FODC Solver.
if ispc; exe = 'FODC_Solver.exe'; else; exe = 'FODC_Solver'; end
solver = fullfile(root, 'bin', exe);
if exist(solver, 'file')
    fprintf('  FODC Solver found: %s\n', solver);
else
    fprintf(['  FODC Solver was not found in %s.\n' ...
             '  The first call of FODC offers to download it (FODC_install).\n'], fullfile(root, 'bin'));
end

fprintf('\n');
FODC('version');
fprintf('\nFODC is ready. Try FODC_demo, or see FODC_tutorial.\n\n');
end
