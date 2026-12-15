function run_matlab(family)
% MATLAB driver (Curve Fitting Toolbox, spapi) for the random set.  In MATLAB, in this folder:
%   run_matlab('random')   reads ../problems_random.bin (python export_problems.py) and writes
%                          matlab_spapi_clamped_random.bin here; then python evaluate.py computes the errors.
% Clamped conditions (orders 1..m at both ends) are imposed by repeating the end sites m+1 times, with the values
% y, y', ..., y^(m) there (spapi: an r-fold site prescribes the derivatives of orders 0..r-1).  Natural and other
% non-consecutive orders cannot be expressed this way and are reported as unsupported (status 2).
% Result format (float64, little endian) per problem: status, seconds, nt, knots(nt), values at xq.
% Status: 0 ok, 1 error, 2 not supported (natural conditions), 3 computed but MATLAB warned (e.g. nearly singular).
here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..');
fid = fopen(fullfile(root, ['problems_' family '.bin']), 'r', 'ieee-le');
a = fread(fid, inf, 'double'); fclose(fid);
pos = 2; out = [];
name = 'matlab_spapi_clamped';
if strncmp(family, 'free', 4), name = 'matlab_spapi_free'; end
for ip = 1:a(1)
    h = a(pos:pos+5); pos = pos + 6;
    n = h(1); d = h(2); kind = h(3); nl = h(4); nr = h(5); nq = h(6);
    x = a(pos:pos+n-1)'; pos = pos + n;
    y = a(pos:pos+n-1)'; pos = pos + n;
    bc = reshape(a(pos:pos+2*(nl+nr)-1), 2, [])'; pos = pos + 2*(nl+nr);
    xq = a(pos:pos+nq-1)'; pos = pos + nq;
    status = 2; sec = 0; t = []; v = nan(1, nq);
    k = d + 1;                                         % order
    txt = ''; lastwarn('');
    try
        if kind == 2 && strcmp(name, 'matlab_spapi_free')
            tic; txt = evalc('sp = spapi(k, x, y);'); sec = toc;
            t = fnbrk(sp, 'knots'); v = fnval(sp, xq); status = 0;
        elseif kind == 1 && strcmp(name, 'matlab_spapi_clamped')
            m = (d - 1) / 2;
            lo = bc(1:nl, :); ro = bc(nl+1:end, :);
            if mod(d, 2) == 1 && isequal(lo(:, 1)', 1:m) && isequal(ro(:, 1)', 1:m)
                sites = [repmat(x(1), 1, m+1), x(2:end-1), repmat(x(end), 1, m+1)];
                vals = [y(1), lo(:, 2)', y(2:end-1), y(end), ro(:, 2)'];
                tic; txt = evalc('sp = spapi(augknt(x, k), sites, vals);'); sec = toc;   % knots at the data sites
                t = fnbrk(sp, 'knots'); v = fnval(sp, xq); status = 0;
            end
        end
    catch err
        status = 1; v = nan(1, nq); t = [];
        fprintf('problem %d: %s\n', ip, err.message);
    end
    if status == 0 && any(~isfinite(v)), status = 1; end
    if status == 0 && (contains(txt, 'Warning') || ~isempty(lastwarn)), status = 3; end   % computed, but MATLAB warned (e.g. RCOND)
    out = [out, status, sec, numel(t), t, v]; %#ok<AGROW>
end
fid = fopen(fullfile(here, [name '_' family '.bin']), 'w', 'ieee-le');
fwrite(fid, out, 'double'); fclose(fid);
fprintf('wrote %s_%s.bin\n', name, family);
end
