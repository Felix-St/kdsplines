# Reproducing the results of the paper

Each script in this folder runs one experiment and writes its raw results to `results/`. Then `figures.py` makes every
figure (`figures/`), every table (`tables/`) and every number quoted in the text (`report.txt`) from those results.
MATLAB and Maple are not run here. Their stored results are in `commercial/results_random.jsonl`, and
`commercial/` also holds the code that produced them, so they can be recomputed.

## Setup

```
pip install -r requirements.txt
make -C ../cpp libkdfast.so          # C backend of KD+IR, needed only by runtime.py
```

The scripts use the `kdsplines` package of this repository (`..`), so it does not need to be installed.
The paper used Python 3.10 with the versions in `requirements.txt`.

## Experiments

`./run_all.sh` runs everything in order (`WORKERS=20 SKIP_LIMITS=1 ./run_all.sh` to leave out the 64 h run).

| Script | Paper | Output | Time |
|---|---|---|---|
| `random_set.py [workers]` | random set: composition, ranking, accuracy, derivatives, MATLAB and Maple | `results/random_set.jsonl` | 8 min on 20 cores |
| `variants.py even [workers]` | even degree | `results/even.jsonl` | about 15 min on 20 cores |
| `variants.py limits [workers]` | very high degree d = 25…51 | `results/limits.jsonl` | about 64 h on 23 cores |
| `units.py` | public time series, quintic and cubic | `results/units_quintic.json`, `results/units_cubic.json` | minutes |
| `runtime.py` | computation time | `results/runtime.json` | about 1 h on one core |
| `figures.py [part ...]` | all figures, tables and quoted numbers | `figures/`, `tables/`, `report.txt` | about 1 min |

Run `random_set.py` first. `variants.py` reads it to find the problems of the random set. The other experiments do not depend on each other.

- **Problems.** `problems.py` generates problem `cid` of the random set: smooth data `cid = 0…4999`, rough data
  `cid = 100000…104999`. Problems whose reference spline exceeds the data by more than 10³ (explosive) are removed,
  which leaves 8763 problems.
- **Reference.** The reference spline is solved exactly in rational arithmetic (FLINT) and evaluated with certified
  interval arithmetic (`kdsplines.core.reference`). The inherent sensitivity comes from three random relative
  perturbations of the data of size u, seeded with the problem id.
- **Restarts.** `random_set.py` and `variants.py` append each finished problem to their output. After an interruption, rerun the same command and only the missing problems are computed.
- **Timing.** Run `runtime.py` on an otherwise idle machine, pinned to one core, for example `taskset -c 4 python runtime.py`.
  Times depend on the CPU. The paper used one performance core of an Intel Core Ultra 9 285K.
- **Downloads.** `units.py` downloads the five public series into `data/` on its first run.

`figures.py` takes the parts `abstract accuracy ranking randomset commercial even limits units runtime`. With no
arguments it runs all of them. A part whose results are missing is skipped. `report.txt` keeps one section per part,
so running a single part updates only that section.

## MATLAB and Maple (`commercial/`)

The MATLAB and Maple results are stored, so rerunning them is optional.

1. `python export_problems.py` writes the 8763 problems in the order of `random_set_ids.txt`:
   `problems_random.bin` for MATLAB and `maple/problems_random.txt` for Maple.
2. MATLAB R2024b with the Curve Fitting Toolbox: `matlab/run_matlab.m` runs `spapi` on the clamped problems and writes
   `matlab/matlab_spapi_clamped_random.bin`. MATLAB cannot express natural conditions with `spapi`.
3. Maple 2025.1:
   - `maple/run_maple_random.mpl` runs the symbolic `Spline` with 17 digits on all problems. The driver is `run_random_symbolic.ps1`.
   - `maple/run_maple_fast_random.mpl` runs the numeric `ArrayInterpolation` on the natural problems. The driver is `run_fast_random.ps1`.
   - Set `dir` in the `.mpl` files to this folder. The drivers restart Maple when a problem does not return within the budget.
4. `python evaluate.py [workers]` reads the raw outputs, computes the exact reference and writes `results_random.jsonl`
   with one line per problem and routine (`status`: 0 ok, 1 failed or no return, 3 MATLAB warned).
