#!/bin/sh
# All experiments of the paper except MATLAB and Maple (stored in commercial/), then all figures and tables.
# WORKERS processes for the parallel experiments (default 8).  "limits" takes about 64 h on 23 cores: skip it with
# SKIP_LIMITS=1.  runtime.py runs on one core and should run alone on an idle machine.
set -e
cd "$(dirname "$0")"
W=${WORKERS:-8}
python random_set.py "$W"
python variants.py even "$W"
[ -n "$SKIP_LIMITS" ] || python variants.py limits "$W"
python units.py
python runtime.py
python figures.py
