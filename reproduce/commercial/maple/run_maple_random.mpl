# Symbolic CurveFitting[Spline] (Digits := 17, more precise than double) on every STRIDE-th problem of the random set, natural and clamped
# (clamped through the general end-condition Matrix, see run_maple_clamped.mpl).  Reads problems_random.txt with
# ImportVector (fast).  Appends "index status seconds v_1 ... v_201" to maple_random_01.txt; the index is written
# before the spline is computed.  Started by the watchdog run_random_symbolic.ps1, which restarts it after the last index.
# A spline that needs more than TLIM seconds counts as failed (status 1).
Digits := 17:                     # unit roundoff 5e-17 < 1.1e-16 (double): no precision disadvantage for Maple
interface(warnlevel = 0):
dir := "C:/path/to/reproduce/commercial/maple/":   # this folder, with forward slashes and a trailing slash
STRIDE := 1:                      # 1 = all 8763 problems; 10 = every 10th
TLIM := 10:                       # time budget per spline: the exact rational spline takes at most 8.5 s
A := ImportVector(cat(dir, "problems_random.txt"), source = delimited, datatype = float[8]):
printf("read %d numbers\n", LinearAlgebra:-Dimension(A)):
fn := cat(dir, "maple_random_01.txt"):
start := 0:
read cat(dir, "start_sym.mpl"):               # written by run_random_symbolic.ps1: start := <first problem>:
printf("starting at problem %d\n", start):
fd := fopen(fn, APPEND): fprintf(fd, "\n"):
pos := 2:
for ip from 0 to round(A[1]) - 1 do
  n := round(A[pos]): d := round(A[pos+1]): kind := round(A[pos+2]): nl := round(A[pos+3]): nr := round(A[pos+4]):
  nq := round(A[pos+5]): pos := pos + 6:
  X := convert(A[pos .. pos+n-1], list): pos := pos + n:
  Y := convert(A[pos .. pos+n-1], list): pos := pos + n:
  BC := convert(A[pos .. pos+2*(nl+nr)-1], list): pos := pos + 2*(nl + nr):
  XQ := convert(A[pos .. pos+nq-1], list): pos := pos + nq:
  if ip >= start and irem(ip, STRIDE) = 0 and irem(d, 2) = 1 and (kind = 0 or kind = 1) then
    fprintf(fd, "%d", ip): fflush(fd):
    try
      if kind = 0 then
        e := 'natural':
      else
        e := Matrix(d - 1, 4*d + 1):
        for r from 1 to nl do e[r, 2*round(BC[2*r-1]) - 1] := 1: e[r, 4*d + 1] := BC[2*r]: end do:
        for r from nl + 1 to nl + nr do e[r, 2*d + 2*round(BC[2*r-1])] := 1: e[r, 4*d + 1] := BC[2*r]: end do:
      end if:
      t0 := time[real]():
      S := timelimit(TLIM, CurveFitting:-Spline(X, Y, v, degree = d, endpoints = e)):
      tt := time[real]() - t0:
      vals := [seq(evalf(eval(S, v = q)), q in XQ)]:
      st := `if`(andmap(type, vals, numeric), 0, 1):
    catch:
      st := 1: tt := 0.: vals := []:
    end try:
    fprintf(fd, " %d %.6e", st, tt):
    if st = 0 then for q in vals do fprintf(fd, " %.17e", q) end do end if:
    fprintf(fd, "\n"): fflush(fd):
  end if:
end do:
fclose(fd):
fd := fopen(cat(dir, "maple_random_done.txt"), WRITE): fprintf(fd, "done\n"): fclose(fd):
printf("finished maple_random_01.txt\n"):
