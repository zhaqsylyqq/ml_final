# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# runs INSIDE the cluster (in the web pod) and sends requests while we break things outside
# kubectl -n odometer exec -i deploy/web -- python - 60 4 < deploy/cluster_test.py

import json
import socket
import sys
import threading
import time
import urllib.request

seconds = int(sys.argv[1]) if len(sys.argv) > 1 else 60
users = int(sys.argv[2]) if len(sys.argv) > 2 else 2
stop = time.time() + seconds
times, errors = [], []


def user():
    body = json.dumps({"mileage": 90000}).encode()
    while time.time() < stop:
        start = time.time()
        try:
            r = urllib.request.Request("http://api:8000/analyze", body, {"Content-Type": "application/json"})
            answer = json.loads(urllib.request.urlopen(r, timeout=20).read())
            assert answer["risk"]["level"] == "HIGH"
            times.append(time.time() - start)
        except Exception as e:
            errors.append(str(e)[:80])
            time.sleep(0.2)


# the database must be closed for everybody except the API
try:
    socket.create_connection(("postgres", 5432), 3).close()
    print("database is open for the web pod: BAD")
except OSError:
    print("database is closed for the web pod: ok")

threads = [threading.Thread(target=user) for _ in range(users)]
for t in threads:
    t.start()
for t in threads:
    t.join()
times.sort()
print(f"requests {len(times)}, errors {len(errors)}, median {times[len(times) // 2] * 1000:.0f} ms, "
      f"p95 {times[int(len(times) * 0.95)] * 1000:.0f} ms", errors[:3])
