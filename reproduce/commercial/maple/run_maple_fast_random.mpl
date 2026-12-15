# Fast numeric mode (ArrayInterpolation, hardware floats) on the random set, natural problems only.
# Reads problems_random.txt (one number per line, the layout of problems_random.bin) with ImportVector.
# Appends to maple_fast_random_01.txt: for each problem first its index, then "status seconds v_1 ... v_201".
# ArrayInterpolation hangs on some problems and timelimit cannot stop it, so this script is started by the watchdog
# run_fast_random.ps1, which kills Maple when the output stops growing and restarts it after the hung problem
# (a line with only an index = hung, counted as failed).  The start index is read from start.mpl.
Digits := 15:
UseHardwareFloats := true:
interface(warnlevel = 0):
dir := "C:/path/to/reproduce/commercial/maple/":   # this folder, with forward slashes and a trailing slash
TLIM := 60:
A := ImportVector(cat(dir, "problems_random.txt"), source = delimited, datatype = float[8]):
printf("read %d numbers\n", LinearAlgebra:-Dimension(A)):
fn := cat(dir, "maple_fast_random_01.txt"):
START := 0:
read cat(dir, "start.mpl"):                    # written by run_fast_random.ps1: START := <first problem>:
printf("starting at problem %d\n", START):
fd := fopen(fn, APPEND):
fprintf(fd, "\n"):
pos := 2:
for ip from 0 to round(A[1]) - 1 do
  n := round(A[pos]): d := round(A[pos+1]): kind := round(A[pos+2]): nl := round(A[pos+3]): nr := round(A[pos+4]):
  nq := round(A[pos+5]): pos := pos + 6:
  X := A[pos .. pos+n-1]: pos := pos + n:
  Y := A[pos .. pos+n-1]: pos := pos + n:
  pos := pos + 2*(nl + nr):
  XQ := A[pos .. pos+nq-1]: pos := pos + nq:
  if ip >= START and kind = 0 and irem(d, 2) = 1 then
    fprintf(fd, "%d", ip): fflush(fd):
    try
      t0 := time[real]():
      V := timelimit(TLIM, CurveFitting:-ArrayInterpolation(X, Y, XQ, method = spline, degree = d, endpoints = 'natural')):
      tt := time[real]() - t0:
      V := convert(V, list):
      st := `if`(andmap(type, V, numeric), 0, 1):
    catch:
      st := 1: tt := 0.: V := []:
    end try:
    fprintf(fd, " %d %.6e", st, tt):
    if st = 0 then for q in V do fprintf(fd, " %.17e", q) end do end if:
    fprintf(fd, "\n"): fflush(fd):
  end if:
end do:
fclose(fd):
fd := fopen(cat(dir, "maple_fast_random_done.txt"), WRITE): fprintf(fd, "done\n"): fclose(fd):
printf("wrote maple_fast_random_01.txt\n"):
