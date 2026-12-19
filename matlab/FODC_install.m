function exe = FODC_install(varargin)
%FODC_INSTALL  Download FODC Solver for this computer (FODC V2.0).
%
% FODC needs FODC Solver, a standalone program. The full downloads from
% GitHub already contain it. If you installed FODC from MATLAB Add-Ons or
% File Exchange, run FODC_install once (FODC also offers to run it the
% first time it needs the solver):
%
%   FODC_install            % download and install FODC Solver
%   FODC_install('Force')   % download again, replacing the installed copy
%   FODC_install('File', zipPath)  % install from a package you have already
%                                  % downloaded (FODC_V2.0_<platform>.zip)
%
% FODC_install downloads the FODC V2.0 package for this computer from
% https://github.com/tyronefernando00-design/FODC/releases/tag/v2.0.0
% (about 70 MB for macOS and Windows, 110 MB for Linux), checks its SHA-256
% checksum, puts FODC Solver in the folder 'bin' next to this file, and runs
% the solver's self-test. Supported: macOS on Apple silicon, Windows x64,
% Linux x64. On other computers, build the solver from source (see the user
% guide, section 12).
%
% Returns the full path of the installed FODC_Solver.

% FODC V2.0.  Copyright (c) 2026 Tyrone Fernando.  BSD 3-Clause licence.

args  = cellfun(@char,varargin,'UniformOutput',false);
force = any(strcmpi(args,'Force'));
iFile = find(strcmpi(args,'File'),1);
localZip = '';
if ~isempty(iFile)
    if iFile == numel(args); error('FODC:Usage','Give the zip file after ''File''.'); end
    localZip = args{iFile+1}; force = true;
    if ~exist(localZip,'file'); error('FODC:Usage','File not found: %s',localZip); end
end
tag   = 'v2.0.0';
repo  = 'https://github.com/tyronefernando00-design/FODC';
% SHA-256 checksums of the V2.0.0 release packages (built 19 December 2026 from commit a08ec68).
sums  = struct( ...
    'macOS_arm64','1c51f51f89cf8ca8edbf5adb65ab1006b15c2a1d1abb9e5deca365c6f0159afc', ...
    'Windows_x64','9b6488adbd9246fa7ecb97d8b2487ca98b6f1aae81abb74ea694b22c8b0e1184', ...
    'Linux_x64',  '57cea73a095a5190e9246e670e3c52da32b987d8a345568822c3e28313b6ce70');

switch computer('arch')
    case 'maca64';  plat = 'macOS_arm64';
    case 'win64';   plat = 'Windows_x64';
    case 'glnxa64'; plat = 'Linux_x64';
    case 'maci64'
        % The Intel version of MATLAB may be running on an Apple silicon Mac (through Rosetta);
        % FODC Solver is a separate program and runs natively there.
        % The shell may print warnings first (e.g. about the current folder), so look for
        % a line that is exactly 1 rather than requiring the whole output to be 1.
        [st,r] = system('/usr/sbin/sysctl -n hw.optional.arm64 2>/dev/null');
        if st == 0 && any(strcmp(strtrim(strsplit(r,newline)),'1'))
            plat = 'macOS_arm64';
        else
            error('FODC:Platform', ['FODC Solver is not available for Intel Macs. ' ...
                  'Build it from source: see the user guide, section 12 (%s).'], repo);
        end
    otherwise
        error('FODC:Platform', ['FODC Solver is not available for this computer (%s). ' ...
              'Build it from source: see the user guide, section 12 (%s).'], computer('arch'), repo);
end
if ispc; ext = '.exe'; else; ext = ''; end
here   = fileparts(mfilename('fullpath'));
binDir = fullfile(here,'bin');
exe    = fullfile(binDir,['FODC_Solver' ext]);
if exist(exe,'file') && ~force
    fprintf('FODC Solver is already installed: %s\n(Use FODC_install(''Force'') to download it again.)\n',exe);
    return
end

top  = ['FODC_V2.0_' plat];
url  = sprintf('%s/releases/download/%s/%s.zip',repo,tag,top);
work = tempname; mkdir(work);
cleanup = onCleanup(@() removeIfThere(work));
zipFile = fullfile(work,[top '.zip']);

if ~isempty(localZip)
    fprintf('Installing FODC Solver from %s ...\n',localZip);
    copyfile(localZip,zipFile);
else
    fprintf('Downloading FODC Solver for %s from GitHub ...\n  %s\n',strrep(plat,'_',' '),url);
    try
        websave(zipFile,url,weboptions('Timeout',300));
    catch err
        error('FODC:Download', ['Could not download FODC Solver:\n  %s\nCheck your internet ' ...
              'connection, or download %s.zip from %s/releases and run\n' ...
              '  FODC_install(''File'',''/path/to/%s.zip'')'], err.message,top,repo,top);
    end
end

fprintf('Checking the download ...\n');
got = sha256(zipFile);
if ~strcmpi(got,sums.(plat))
    error('FODC:Checksum', ['The downloaded file does not match the published FODC V2.0 package ' ...
          '(SHA-256 %s). It has not been installed. Please try again.'], got);
end

fprintf('Unpacking ...\n');
out = fullfile(work,'x'); mkdir(out);
if ispc
    unzip(zipFile,out);
else
    % The system unzip keeps file permissions and the symbolic links the solver needs.
    [st,msg] = system(sprintf('unzip -q "%s" "%s/bin/*" -d "%s"',zipFile,top,out));
    if st ~= 0
        error('FODC:Unzip', ['Could not unpack the download with the system command unzip:\n%s\n' ...
              'On Linux, install unzip (for example: sudo apt install unzip) and run FODC_install again.'],msg);
    end
end
newBin = fullfile(out,top,'bin');
if ~exist(fullfile(newBin,['FODC_Solver' ext]),'file')
    error('FODC:Unzip','The download does not contain bin/FODC_Solver%s.',ext);
end

if exist(binDir,'dir'); rmdir(binDir,'s'); end
if ispc
    [ok,msg] = movefile(newBin,binDir);
else
    [st,msg] = system(sprintf('mv "%s" "%s"',newBin,binDir));   % keeps the symbolic links
    ok = (st == 0);
    if ~ok
        % Some folders cannot hold symbolic links (for example MATLAB Drive in MATLAB Online).
        % Copy the files the links point to instead.
        if exist(binDir,'dir'); rmdir(binDir,'s'); end
        [st,msg] = system(sprintf('cp -RL "%s" "%s"',newBin,binDir));
        ok = (st == 0);
    end
end
if ~ok; error('FODC:Install','Could not install FODC Solver in %s:\n%s',binDir,msg); end
if ismac
    system(sprintf('xattr -dr com.apple.quarantine "%s" 2>/dev/null',binDir));
end

fprintf('Running the solver''s self-test (the first start can take up to a minute) ...\n');
[st,msg] = system(sprintf('"%s" --self-test',exe));
if st ~= 0 || ~contains(msg,'SELF-TEST PASSED')
    error('FODC:SelfTest','FODC Solver was installed in %s but its self-test failed:\n%s',binDir,msg);
end
fprintf('FODC Solver installed and tested: %s\nYou can now run FODC, for example FODC_demo.\n',exe);
end

function h = sha256(file)
md  = java.security.MessageDigest.getInstance('SHA-256');
fid = fopen(file,'r'); c = onCleanup(@() fclose(fid));
while true
    buf = fread(fid,8*1024*1024,'*uint8');
    if isempty(buf); break; end
    md.update(buf);
end
d = typecast(md.digest(),'uint8');
h = lower(reshape(dec2hex(d,2).',1,[]));
end

function removeIfThere(d)
if exist(d,'dir'); try; rmdir(d,'s'); catch; end; end
end
