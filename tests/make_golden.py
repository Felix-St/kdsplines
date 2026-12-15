"""Record the golden master (tests/golden/) from the current code, for test_golden.py.

    python tests/make_golden.py            # refuses to overwrite an existing recording
    python tests/make_golden.py --force    # re-record, e.g. after an intended change of results

Record before a cleanup and leave the recording alone until the cleanup is done: test_golden.py then shows every
change of behaviour.  Re-record only when a change of results is intended, and say so in the commit."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))    # record the source tree this script is part of
import golden_cases as gc                                          # noqa: E402

if gc.GOLDEN_NPZ.exists() and "--force" not in sys.argv:
    sys.exit(f"{gc.GOLDEN_NPZ} exists; use --force to overwrite it")
t0 = time.time()
inputs = gc.make_inputs()
arrays, errors = gc.compute(inputs)
note = " ".join(a for a in sys.argv[1:] if a != "--force")
gc.save(inputs, arrays, errors, note=note)
print(f"recorded {len(inputs) + len(arrays)} arrays and {len(errors)} expected exceptions in {time.time() - t0:.0f} s "
      f"-> {gc.GOLDEN_NPZ.relative_to(gc.ROOT)}, {gc.GOLDEN_JSON.name}")
print("fingerprint:", gc.fingerprint())
