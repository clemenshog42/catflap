"""Downloads openly licensed photos of cats (default: with prey; --queries for others, e.g. clean negatives) from Openverse (api.openverse.org) for the prey classifier.

Openverse indexes Creative Commons / public domain images (Flickr, Wikimedia Commons, ...). Licences without
derivatives (ND) are skipped, because training uses crops of the images. Every kept image is listed in
metadata.csv with licence, creator and source page (attribution). Duplicates across queries are skipped.

  python src/tools/scrape_openverse.py --out C:/BachelorThesis/datasets/web_prey
"""
import argparse
import csv
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request

API = "https://api.openverse.org/v1/images/"
UA = {"User-Agent": "catflap-research-client/1.0"}
QUERIES = [
    "cat with mouse", "cat mouse in mouth", "cat caught mouse", "cat with dead mouse", "cat brought mouse",
    "cat with bird", "cat caught bird", "cat bird in mouth", "cat with prey", "cat hunting prey",
    "cat with rat", "cat caught rat", "cat with vole", "cat with shrew", "cat with lizard", "cat caught lizard",
    "cat with rabbit", "cat kill mouse", "kitten with mouse", "Katze mit Maus", "Katze Beute",
]


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        return json.load(r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--queries", default=None, help="';'-separated search terms (default: the prey terms)")
    p.add_argument("--pages", type=int, default=6, help="pages of 20 per query (anonymous API limit is low)")
    a = p.parse_args()
    img_dir = os.path.join(a.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    meta_path = os.path.join(a.out, "metadata.csv")
    seen_ids, seen_hash = set(), set()
    if os.path.exists(meta_path):
        for row in csv.DictReader(open(meta_path, encoding="utf-8")):
            seen_ids.add(row["id"])
            seen_hash.add(row["sha1"])
    fields = ["file", "id", "sha1", "query", "title", "creator", "license", "license_version", "license_url",
              "provider", "source_page", "width", "height"]
    new_file = not os.path.exists(meta_path)
    with open(meta_path, "a", newline="", encoding="utf-8") as mf:
        w = csv.DictWriter(mf, fieldnames=fields)
        if new_file:
            w.writeheader()
        for q in (a.queries.split(";") if a.queries else QUERIES):
            kept = 0
            for page in range(1, a.pages + 1):
                params = urllib.parse.urlencode({"q": q, "page": page, "page_size": 20, "mature": "false"})
                try:
                    d = get_json(f"{API}?{params}")
                except Exception as e:  # rate limit or end of results
                    print(f"  {q!r} page {page}: {e}")
                    time.sleep(5)
                    break
                for r in d.get("results", []):
                    if r["id"] in seen_ids or "nd" in r.get("license", ""):
                        continue
                    seen_ids.add(r["id"])
                    try:
                        with urllib.request.urlopen(urllib.request.Request(r["url"], headers=UA), timeout=30) as resp:
                            data = resp.read()
                    except Exception:
                        continue
                    sha1 = hashlib.sha1(data).hexdigest()
                    if sha1 in seen_hash or len(data) < 5000:
                        continue
                    seen_hash.add(sha1)
                    ext = os.path.splitext(urllib.parse.urlparse(r["url"]).path)[1].lower()
                    ext = ext if ext in (".jpg", ".jpeg", ".png") else ".jpg"
                    fn = f"{r['id']}{ext}"
                    with open(os.path.join(img_dir, fn), "wb") as f:
                        f.write(data)
                    w.writerow({"file": fn, "id": r["id"], "sha1": sha1, "query": q, "title": r.get("title"),
                                "creator": r.get("creator"), "license": r.get("license"),
                                "license_version": r.get("license_version"), "license_url": r.get("license_url"),
                                "provider": r.get("provider"), "source_page": r.get("foreign_landing_url"),
                                "width": r.get("width"), "height": r.get("height")})
                    kept += 1
                mf.flush()
                if page >= d.get("page_count", 0):
                    break
                time.sleep(1.0)  # be polite to the API
            print(f"{q!r}: {kept} new images")


if __name__ == "__main__":
    main()
