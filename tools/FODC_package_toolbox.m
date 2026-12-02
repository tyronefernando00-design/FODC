function FODC_package_toolbox(outFolder)
%FODC_PACKAGE_TOOLBOX  Build FODC.mltbx, the MATLAB toolbox for File Exchange and Add-Ons.
%
%   FODC_package_toolbox               % writes FODC_V1.0.1.mltbx in the current folder
%   FODC_package_toolbox(outFolder)
%
% Run from a clone of the FODC repository (needs MATLAB R2023a or later).
% The toolbox contains the MATLAB files in matlab/ but not FODC Solver:
% FODC_install downloads the solver for the user's computer from the GitHub
% release, which keeps the toolbox small and works on all platforms.
%
% Attach FODC_V1.0.1.mltbx to the GitHub release BEFORE File Exchange picks up
% the release; otherwise File Exchange serves the source code instead.

if nargin < 1; outFolder = pwd; end
root = fileparts(fileparts(mfilename('fullpath')));
src  = fullfile(root,'matlab');
stage = fullfile(tempname,'FODC'); mkdir(stage);
files = {'FODC.m','FODC_install.m','FODC_demo.m','FODC_tutorial.m','FODC_acceptance_tests.m'};
for k = 1:numel(files)
    copyfile(fullfile(src,files{k}),stage);
end
copyfile(fullfile(root,'LICENSE.txt'),stage);
copyfile(fullfile(root,'README.md'),stage);

% A fixed identifier, so that later versions update the same toolbox.
opts = matlab.addons.toolbox.ToolboxOptions(stage,'a3d1f6c2-9b47-4e58-8f0e-5c2b7d91e4a6');
opts.ToolboxName      = 'FODC';
opts.ToolboxVersion   = '1.0.1';
opts.AuthorName       = 'Tyrone Fernando';
opts.AuthorEmail      = 'tyrone.fernando@uwa.edu.au';
opts.AuthorCompany    = 'The University of Western Australia';
opts.Summary          = 'Functional Observer Design Calculator: certified minimum-order functional observers, computed exactly.';
opts.Description      = ['For a system (A, C, L), FODC decides whether z = Lx is functionally observable, ' ...
                         'certifies the minimum observer order exactly, and designs an observer of that order ' ...
                         'with poles you choose. The first run downloads FODC Solver for your computer ' ...
                         '(macOS on Apple silicon, Windows x64, Linux x64); run FODC_install to do it in advance.'];
opts.ToolboxMatlabPath = {stage};
opts.MinimumMatlabRelease = 'R2019b';
opts.SupportedPlatforms.Win64        = true;
opts.SupportedPlatforms.Glnxa64      = true;
opts.SupportedPlatforms.Maci64       = true;
opts.SupportedPlatforms.MatlabOnline = false;
opts.OutputFile = fullfile(outFolder,'FODC_V1.0.1.mltbx');
matlab.addons.toolbox.packageToolbox(opts);
fprintf('Wrote %s\n',opts.OutputFile);
end
