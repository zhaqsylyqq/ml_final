# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# collect ads from kolesa.kz
#   python collect.py --pilot        2 pages, 30 ads, save raw html
#   python collect.py --lists        list pages -> data/cards.jsonl
#   python collect.py --ads          ad pages -> data/ads.jsonl (slow, can be stopped any time)
#   python collect.py --html FOLDER  list pages saved by hand from the browser -> data/cards.jsonl
#   python collect.py --photos       small photos -> data/photos
#   python collect.py --clip         photos -> data/image_features.csv + data/image_embeddings.npz
#   python collect.py --build        jsonl -> data/listings.csv + database
# every step can be restarted, it skips what is already saved

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.scraper import BASE, MODELS, Blocked, Fetcher, parse_ad, parse_list

CARDS = "data/cards.jsonl"
ADS = "data/ads.jsonl"
PAGES_DONE = "data/pages_done.jsonl"


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def list_url(slug, page):
    url = f"{BASE}/cars/avtomobili-s-probegom/{slug}/"
    if page > 1:
        url += f"?page={page}"
    return url


def collect_lists(fetcher, max_pages, threads):
    done = {(d["slug"], d["page"]) for d in read_jsonl(PAGES_DONE)}
    seen = {a["ad_id"] for a in read_jsonl(CARDS)}
    # page 1 of all models, then page 2 ... so we have all models even if we stop early
    tasks = [(s, p) for p in range(1, max_pages + 1) for s in MODELS if (s, p) not in done]
    finished = {d["slug"] for d in read_jsonl(PAGES_DONE) if d["n"] == 0}

    def work(task):
        slug, page = task
        if slug in finished:
            return
        html = fetcher.get(list_url(slug, page))
        if html is None:
            return
        ads = parse_list(html, MODELS[slug])
        new = []
        for a in ads:
            if a["ad_id"] not in seen:
                seen.add(a["ad_id"])
                new.append(a)
        append_jsonl(CARDS, new)
        append_jsonl(PAGES_DONE, [{"slug": slug, "page": page, "n": len(ads)}])
        if len(ads) == 0:
            finished.add(slug)
        print(f"{time.strftime('%H:%M:%S')} {slug} page {page}: {len(ads)} ads, {len(new)} new, total {len(seen)}", flush=True)

    with ThreadPoolExecutor(threads) as pool:
        for r in pool.map(work, tasks):
            pass


def read_saved_pages(folder):
    # pages that we opened and saved by hand (Ctrl+S, "HTML only")
    from src.service import find_model
    seen = {a["ad_id"] for a in read_jsonl(CARDS)}
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith((".html", ".htm")):
            continue
        with open(os.path.join(folder, name), encoding="utf-8", errors="ignore") as f:
            ads = parse_list(f.read(), None)
        new = []
        for a in ads:
            a["model"] = find_model(a["title"])
            if a["model"] and a["ad_id"] not in seen:
                seen.add(a["ad_id"])
                new.append(a)
        append_jsonl(CARDS, new)
        print(f"{name}: {len(ads)} ads, {len(new)} new, total {len(seen)}")


def collect_ads(fetcher, limit, threads):
    done = {a["ad_id"] for a in read_jsonl(ADS)}
    ids = [c["ad_id"] for c in read_jsonl(CARDS) if c["ad_id"] not in done]
    random.Random(42).shuffle(ids)  # random order = every model gets some full pages
    ids = ids[:limit]
    count = 0
    start = time.time()

    def work(ad_id):
        html = fetcher.get(f"{BASE}/a/show/{ad_id}")
        if html is None:
            return None
        return parse_ad(html)

    with ThreadPoolExecutor(threads) as pool:
        for ad in pool.map(work, ids):
            if ad is None:
                continue
            append_jsonl(ADS, [ad])
            count += 1
            if count % 50 == 0:
                print(f"{time.strftime('%H:%M:%S')} ads {count}/{len(ids)}, {count / (time.time() - start):.2f} per sec", flush=True)


def pilot(fetcher):
    os.makedirs("data/raw", exist_ok=True)
    cards = []
    for slug in ["toyota/camry", "vaz/lada-granta"]:
        html = fetcher.get(list_url(slug, 1))
        with open(f"data/raw/list_{slug.replace('/', '_')}.html", "w", encoding="utf-8") as f:
            f.write(html)
        cards += parse_list(html, MODELS[slug])[:15]
    ads = []
    for c in cards:
        html = fetcher.get(f"{BASE}/a/show/{c['ad_id']}")
        if html is None:
            continue
        with open(f"data/raw/{c['ad_id']}.html", "w", encoding="utf-8") as f:
            f.write(html)
        ads.append(parse_ad(html))
    df = pd.DataFrame(ads)
    print(df.drop(columns=["description", "photos"]).to_string())
    print("\nfilled %:")
    print((df.notna().mean() * 100).round(0).to_string())


def build():
    cards = pd.DataFrame(read_jsonl(CARDS)).drop_duplicates("ad_id").set_index("ad_id")
    cards["description"] = cards["card_text"]
    cards["has_page"] = 0
    page_cols = ["ad_id", "generation", "drive", "customs", "publish_date", "is_new", "year", "price", "city", "body",
                 "engine_l", "fuel", "mileage", "gearbox", "wheel", "color", "description"]
    pages = pd.DataFrame([a for a in read_jsonl(ADS) if a], columns=page_cols)
    pages = pages.drop_duplicates("ad_id").set_index("ad_id")
    pages = pages[pages.index.isin(cards.index)]
    # ad page has more details, so it wins. card is used where we have no page
    for col in ["generation", "drive", "customs", "publish_date", "is_new"]:
        cards[col] = None
    for col in ["generation", "drive", "customs", "publish_date", "is_new", "year", "price", "city",
                "body", "engine_l", "fuel", "mileage", "gearbox", "wheel", "color"]:
        good = pages[col].dropna()
        cards[col] = cards[col].astype(object)
        cards.loc[good.index, col] = good
    full_text = pages["description"][pages["description"].str.len() > 0]
    cards.loc[full_text.index, "description"] = full_text
    cards.loc[pages.index, "has_page"] = 1
    cards["n_photos"] = cards["photos"].str.len()
    df = cards.reset_index()
    cols = ["ad_id", "model", "title", "generation", "year", "price", "city", "body", "engine_l", "fuel",
            "mileage", "gearbox", "drive", "wheel", "color", "customs", "is_new", "publish_date",
            "description", "n_photos", "has_page"]
    df = df[cols]
    df.to_csv("data/listings.csv", index=False)
    from src.db import listings, save_table
    save_table(df, listings)
    print("saved", len(df), "ads,", int(df["has_page"].sum()), "with full page")
    print(df["model"].value_counts().to_string())


def all_photos():
    # ad page has the full gallery, card has only first 5 photos
    photos = {c["ad_id"]: c["photos"] for c in read_jsonl(CARDS)}
    for ad in read_jsonl(ADS):
        if ad and ad["ad_id"] in photos and len(ad["photos"]) > 0:
            photos[ad["ad_id"]] = ad["photos"]
    return photos


def clip_step():
    import numpy as np
    from src.clip_features import ClipModel, aggregate, load_image
    from src.photos import choose_photos, photo_path

    clip = ClipModel()
    tasks = []
    for ad_id, urls in all_photos().items():
        for url in choose_photos(urls):
            if os.path.exists(photo_path(ad_id, url)):
                tasks.append((ad_id, url))
    print("photos for clip:", len(tasks), flush=True)

    def load(task):
        try:
            return task, clip.prep(load_image(photo_path(*task)))
        except Exception:
            return task, None  # broken file

    keys, vecs, types, wear_in, wear_out = [], [], [], [], []
    batch = 256
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(tasks), batch):
            good = [(t, im) for t, im in pool.map(load, tasks[start:start + batch]) if im is not None]
            if not good:
                continue
            v = clip.encode([im for _, im in good])
            a, b, c = clip.scores(v)
            keys += [t for t, _ in good]
            vecs.append(v.cpu().numpy())
            types.append(a)
            wear_in.append(b)
            wear_out.append(c)
            if (start // batch) % 20 == 0:
                print(f"clip {start}/{len(tasks)}", flush=True)
    vecs, types = np.concatenate(vecs), np.concatenate(types)
    wear_in, wear_out = np.concatenate(wear_in), np.concatenate(wear_out)

    # one row per photo, we need it to choose example photos for slides
    ids = np.array([k[0] for k in keys])
    photo_df = pd.DataFrame({"ad_id": ids, "photo": [photo_path(*k) for k in keys],
                             "type": [clip.type_names[i] for i in types.argmax(1)],
                             "type_prob": types.max(1).round(3), "wear_in": wear_in.round(4), "wear_out": wear_out.round(4)})
    photo_df.to_csv("data/photo_scores.csv", index=False)

    rows, embs, ad_ids = [], [], []
    for ad_id, idx in photo_df.groupby("ad_id").groups.items():
        idx = np.asarray(idx)
        row, emb = aggregate(vecs[idx], types[idx], wear_in[idx], wear_out[idx], clip.type_names)
        rows.append({"ad_id": ad_id, **row})
        embs.append(emb)
        ad_ids.append(ad_id)
    df = pd.DataFrame(rows).round(4)
    df.to_csv("data/image_features.csv", index=False)
    np.savez_compressed("data/image_embeddings.npz", ad_id=np.array(ad_ids), emb=np.array(embs))
    from src.db import image_features, save_table
    save_table(df, image_features)
    print("saved photo features for", len(df), "ads")
    print(photo_df["type"].value_counts().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--lists", action="store_true")
    parser.add_argument("--ads", action="store_true")
    parser.add_argument("--html")
    parser.add_argument("--photos", action="store_true")
    parser.add_argument("--clip", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--pages", type=int, default=28)
    parser.add_argument("--limit", type=int, default=9000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    fetcher = Fetcher(args.delay)
    try:
        if args.pilot:
            pilot(fetcher)
        if args.lists:
            collect_lists(fetcher, args.pages, args.threads)
        if args.ads:
            collect_ads(fetcher, args.limit, args.threads)
    except Blocked as e:
        print("site blocks us, stop here and use what we have:", e)
    if args.html:
        read_saved_pages(args.html)
    if args.photos:
        from src.photos import download_photos
        download_photos(all_photos())
    if args.clip:
        clip_step()
    if args.build:
        build()
