#!/usr/bin/env python3
"""NEXA SEARCH daily backup: saare index pages GitHub repo me save karo.

Static pages index.jsonl me pehle se hain. Live (Redis) pages server ke
/backup/live-pages endpoint se page-by-page aate hain. Dono ko mila kar
backup/all-pages.jsonl banta hai, sirf live wale backup/live-pages.jsonl
me, aur ginati backup/manifest.json me. Koi secret nahi chahiye: endpoint
sirf public title/url/snippet deta hai, aur GitHub Actions apne token se
commit karta hai.
"""
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone

BASE = os.environ.get(
    "NEXA_BACKUP_BASE", "https://nexa-search-zeta.vercel.app").rstrip("/")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "backup")


def fetch_json(url, tries=4):
    import shutil
    import subprocess
    last = None
    for i in range(tries):
        try:
            if shutil.which("curl"):
                out = subprocess.run(
                    ["curl", "-fsSL", "--max-time", "60",
                     "-A", "nexa-backup/1.0", url],
                    capture_output=True, timeout=70, check=True)
                return json.loads(out.stdout.decode("utf-8"))
            req = urllib.request.Request(
                url, headers={"User-Agent": "nexa-backup/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # cold start par server jag sakta hai
            last = e
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"fetch failed {url}: {last}")


def fetch_live_pages():
    pages = []
    offset = 0
    total = None
    while True:
        data = fetch_json(
            f"{BASE}/backup/live-pages?offset={offset}&limit=500")
        if total is None:
            total = int(data["total"])
        chunk = data.get("pages") or []
        pages.extend(chunk)
        nxt = data.get("next_offset")
        if nxt is None:
            break
        offset = int(nxt)
    # Backup ke dauraan naye page jud sakte hain; duplicate hatao.
    by_url = {}
    for p in pages:
        url = str(p.get("url", "")).strip()
        if url:
            by_url[url] = {
                "title": str(p.get("title", ""))[:200],
                "url": url,
                "snippet": str(p.get("snippet", ""))[:500],
            }
    return [by_url[u] for u in sorted(by_url)], total


def read_static():
    path = os.path.join(HERE, "index.jsonl")
    by_url = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            url = str(d.get("url", "")).strip()
            if not url or url in by_url:
                continue
            by_url[url] = {
                "title": str(d.get("title", ""))[:200],
                "url": url,
                "snippet": str(d.get("text", ""))[:500],
            }
    return by_url


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main():
    health = fetch_json(f"{BASE}/health")
    live, live_total_reported = fetch_live_pages()
    static = read_static()

    merged = dict(static)
    for p in live:
        merged.setdefault(p["url"], p)
    all_pages = [merged[u] for u in sorted(merged)]

    if not live:
        print("ERROR: live pages 0 aaye, purana backup nahi chhua",
              file=sys.stderr)
        return 1
    if len(all_pages) < int(health.get("indexed_pages", 0)) - 500:
        print("ERROR: backup ginati health se bahut kam hai, "
              "purana backup nahi chhua", file=sys.stderr)
        return 1

    os.makedirs(OUT_DIR, exist_ok=True)
    write_jsonl(os.path.join(OUT_DIR, "live-pages.jsonl"), live)
    write_jsonl(os.path.join(OUT_DIR, "all-pages.jsonl"), all_pages)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "static_pages": len(static),
        "live_pages": len(live),
        "live_total_reported_by_server": live_total_reported,
        "total_unique_pages": len(all_pages),
        "health_indexed_pages": health.get("indexed_pages"),
        "health_live_pages": health.get("live_pages"),
        "redis_ok": health.get("redis_ok"),
        "files": ["backup/all-pages.jsonl", "backup/live-pages.jsonl",
                  "index.jsonl"],
        "note": "all-pages = static index.jsonl + live Redis pages, "
                "URL se dedupe. Restore: live-pages ko /ingest se "
                "wapas bhejo ya index.jsonl me mila do.",
    }
    with open(os.path.join(OUT_DIR, "manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(manifest, ensure_ascii=False))
    # Tayyar index cache bhi fresh kar do, taaki cold start par
    # pehli search jaldi khule. Fail ho to backup phir bhi sahi
    # hai: server purane cache ko sha mismatch par ignore karke
    # khud tez build kar lega.
    try:
        import build_index_cache
        build_index_cache.main()
    except Exception as e:
        print(f"index cache nahi bana ({e}), backup theek hai",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
