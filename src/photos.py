# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# download small photo previews (up to 8 per ad)

import os
import re
from concurrent.futures import ThreadPoolExecutor

import requests

from src.scraper import HEADERS

PHOTO_DIR = "data/photos"
MAX_PHOTOS = 8

session = requests.Session()
session.headers.update(HEADERS)
adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8, max_retries=2)
session.mount("https://", adapter)


def choose_photos(urls):
    # first photos are mostly exterior, interior is later. so take photos evenly from the whole gallery
    if len(urls) <= MAX_PHOTOS:
        return urls
    step = (len(urls) - 1) / (MAX_PHOTOS - 1)
    return [urls[round(i * step)] for i in range(MAX_PHOTOS)]


def photo_path(ad_id, url):
    number = re.search(r"/(\d+)-320x240", url).group(1)
    return f"{PHOTO_DIR}/{ad_id}_{number}.jpg"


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


def download_photos(photos, threads=8):
    # photos: ad_id -> list of urls
    os.makedirs(PHOTO_DIR, exist_ok=True)
    tasks = []
    for ad_id, urls in photos.items():
        for url in choose_photos(urls):
            tasks.append((url, photo_path(ad_id, url)))
    ok = 0
    with ThreadPoolExecutor(threads) as pool:
        for i, good in enumerate(pool.map(download_one, tasks)):
            ok += good
            if (i + 1) % 2000 == 0:
                print(f"photos {i + 1}/{len(tasks)}, ok {ok}", flush=True)
    print("photos done:", ok, "of", len(tasks), flush=True)
