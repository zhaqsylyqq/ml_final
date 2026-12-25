# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# requests from the internet to our public address, while we turn off a server
# python deploy/public_test.py https://api.zhax.date 60

import json
import sys
import threading
import time
import urllib.request

url = sys.argv[1]
seconds = int(sys.argv[2]) if len(sys.argv) > 2 else 60
start = time.time()
results = []   # second, time of the answer, error


def one_request():
    body = json.dumps({"mileage": 90000}).encode()
    headers = {"Content-Type": "application/json", "User-Agent": "odometer-test"}
    t = time.time()
    try:
        r = urllib.request.Request(url + "/analyze", body, headers)
        answer = json.loads(urllib.request.urlopen(r, timeout=15).read())
        assert answer["risk"]["level"] == "HIGH"
        results.append((t - start, time.time() - t, None))
    except Exception as e:
        results.append((t - start, time.time() - t, str(e)[:60]))


# 5 requests every second, like many visitors
threads = []
while time.time() - start < seconds:
    t = threading.Thread(target=one_request)
    t.start()
    threads.append(t)
    time.sleep(0.2)
for t in threads:
    t.join()

good = sorted(r[1] for r in results if r[2] is None)
bad = sorted(r for r in results if r[2])
print(f"requests {len(results)}, errors {len(bad)}")
if good:
    print(f"median {good[len(good) // 2] * 1000:.0f} ms, p95 {good[int(len(good) * 0.95)] * 1000:.0f} ms")
if bad:
    print(f"errors from second {bad[0][0]:.0f} to {bad[-1][0]:.0f}, first: {bad[0][2]}")
