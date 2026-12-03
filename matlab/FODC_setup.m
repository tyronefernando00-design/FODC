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
    fprintf(['  Added to the MATLAB path for this session. MATLAB could not save the path\n' ...
             '  (no write permission); run FODC_setup again in a new session, or add\n' ...
             '  addpath(''%s'') to your startup.m.\n'], here);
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
