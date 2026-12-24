# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# all steps of (re)training in one command: python pipeline.py
# data -> checks -> training -> quality gate -> champion -> demo examples

import subprocess
import sys

STEPS = [
    ["prepare_data.py"],
    ["-m", "src.validate"],
    ["train.py"],  # stops with an error if the new model is worse than the champion
    ["make_examples.py"],
]

if __name__ == "__main__":
    for step in STEPS:
        print("\n>>> python", *step, flush=True)
        code = subprocess.run([sys.executable, *step]).returncode
        if code != 0:
            print("pipeline stopped at", step, "- the old champion stays in production")
            sys.exit(code)
    print("\npipeline finished")
