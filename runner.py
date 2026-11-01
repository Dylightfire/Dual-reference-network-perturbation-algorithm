"""GSE164416 classification. Distance scripts are skipped; precomputed features are used."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SCRIPTS = [
    "original_data/data_process.py",
    "GGHF/data_preprocess.py",
    "GGHF/construct_hybrid_network.py",
    "ml/classify_igt.py",
]

SKIPPED = [
    "GGHF/calc_distance.py",
    "GGHF/clac_ref_distance.py",
    "features/robust_z.py",
]

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    print(f"{'=' * 20} demo start {'=' * 20}", flush=True)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("Skipping feature calculation; using features/data/refnull_robustz_features.csv:", flush=True)
    for script in SKIPPED:
        print(f"  - {script}", flush=True)
    print(flush=True)

    env = os.environ.copy()
    env.setdefault("LOKY_MAX_CPU_COUNT", "8")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")

    for script in SCRIPTS:
        print(f"Running → {script}", flush=True)
        result = subprocess.run(
            [sys.executable, str(BASE_DIR / script)],
            cwd=BASE_DIR,
            env=env,
        )
        if result.returncode != 0:
            print(f"{script} failed; stopping", flush=True)
            sys.exit(result.returncode)
    print(f"{'=' * 20} demo done {'=' * 20}", flush=True)


if __name__ == "__main__":
    main()
