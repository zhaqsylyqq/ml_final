# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# drift check of saved requests from the command line. run: python monitor.py
# exit code 1 = drift, so a scheduler can start retraining

import sys

from src.db import read_last_predictions
from src.drift import MIN_REQUESTS, PSI_LIMIT, check_drift

if __name__ == "__main__":
    new = read_last_predictions(1000)
    print("requests in the table:", len(new))
    if len(new) < MIN_REQUESTS:
        print(f"need at least {MIN_REQUESTS} requests for a fair check")
        sys.exit(0)
    result = check_drift(new)
    for col, value in result.items():
        print(f"{col}: PSI = {value:.3f}", "-> drift" if value > PSI_LIMIT else "-> ok")
    sys.exit(1 if max(result.values()) > PSI_LIMIT else 0)
