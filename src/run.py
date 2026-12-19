"""Run from the directory containing the original CSVs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def execute(name, *args):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="4",
        VECLIB_MAXIMUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    print(f"Running {name}", flush=True)
    subprocess.run(
        [sys.executable, "-u", str(Path(__file__).with_name(name + ".py")), *args],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["train", "evaluate", "predict", "check"])
    a = p.parse_args()
    if a.action == "train":
        execute("trees")
        execute("neural", "--save")
    if a.action in ("train", "evaluate"):
        execute("evaluate")
    if a.action == "predict":
        execute("predict")
    execute("validate")
