# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# download small photo previews (up to 5 per ad)

import os
from concurrent.futures import ThreadPoolExecutor

import requests

from src.scraper import HEADERS

PHOTO_DIR = "data/photos"
MAX_PHOTOS = 5

session = requests.Session()
session.headers.update(HEADERS)
adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8, max_retries=2)
session.mount("https://", adapter)


def photo_path(ad_id, i):
    return f"{PHOTO_DIR}/{ad_id}_{i}.jpg"


def download_one(task):
    url, path = task
    if os.path.exists(path):
        return True
    try:
        r = session.get(url, timeout=15)
    except requests.RequestException:
        return False
    if r.status_code != 200 or len(r.content) < 500:
        return False
    with open(path + ".tmp", "wb") as f:
        f.write(r.content)
    os.replace(path + ".tmp", path)
    return True


def download_photos(cards, threads=8):
    os.makedirs(PHOTO_DIR, exist_ok=True)
    tasks = []
    for c in cards:
        for i, url in enumerate(c["photos"][:MAX_PHOTOS]):
            tasks.append((url, photo_path(c["ad_id"], i)))
    ok = 0
    with ThreadPoolExecutor(threads) as pool:
        for i, good in enumerate(pool.map(download_one, tasks)):
            ok += good
            if (i + 1) % 2000 == 0:
                print(f"photos {i + 1}/{len(tasks)}, ok {ok}", flush=True)
    print("photos done:", ok, "of", len(tasks), flush=True)
