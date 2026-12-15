% Writes the MATLAB and Curve Fitting Toolbox versions and the CPU to matlab_info.txt (for the paper).
% Usage (in this folder):  matlab_info
here = fileparts(mfilename('fullpath'));
out = fullfile(here, 'matlab_info.txt');
fid = fopen(out, 'w');
fprintf(fid, 'MATLAB %s\n', version);
v = ver('curvefit');
fprintf(fid, 'Curve Fitting Toolbox %s %s\n', v.Version, v.Release);
[~, cpu] = system('powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).Name"');
fprintf(fid, 'CPU %s\n', strtrim(cpu));
fclose(fid);
type(out)
