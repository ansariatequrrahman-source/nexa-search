#!/usr/bin/env python3
"""sitemap_spider.py — Deep Sitemap + Page Metadata Crawler (Python).

User ke piece ka Python version: nested <sitemapindex>/<urlset> parse,
page ka asli <title> + meta description, duplicate filter, batch me
/ingest. Real sitemap URLs (robots.txt se), real ingest endpoint,
India sabse zyada hissa, robots.txt respect, rate limit, dedupe
(static index me jo hai wo dobara nahi), pirated/betting/modded block.

Usage: python3 sitemap_spider.py [--max 100] [--dry-run]
"""
import argparse
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse
from urllib.robotparser import RobotFileParser

INGEST_URL = "https://nexa-search-zeta.vercel.app/ingest"
UA = "NexaSpider/1.0 (+https://nexa-search-zeta.vercel.app)"
HERE = os.path.dirname(os.path.abspath(__file__))

# weight = run ka hissa; India named countries me sabse bada.
SITEMAPS = [
    ("https://indianexpress.com/news-sitemap.xml", "india", 3),
    ("https://www.hindustantimes.com/sitemap/today.xml", "india", 3),
    ("https://www.thehindu.com/sitemap/update/all.xml", "india", 2),
    ("https://www.jagran.com/news-sitemap.xml", "india", 2),
    ("https://www.dawn.com/feeds/sitemap", "pakistan", 2),
    ("https://www.arabnews.com/news-sitemap.xml", "saudi", 2),
    ("https://www.bbc.com/sitemap.xml", "world", 2),
    ("https://techcrunch.com/news-sitemap.xml", "world", 1),
    ("https://www.theverge.com/sitemaps/google_news", "world", 1),
]

BLOCK = re.compile(
    r"torrent|pirat|betting|casino|1xbet|dream11|fantasy.*(money|win)"
    r"|mod[- ]?apk|cracked|hack[- ]?apk", re.I)
TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term",
            "utm_content", "ref", "fbclid"}


def normalize_url(raw: str):
    try:
        u = urlparse(raw.strip().replace("&amp;", "&"))
        if u.scheme not in ("http", "https") or not u.netloc:
            return None
        host = u.netloc.lower()
        if host.startswith("www."):
            host = host[4:]
        qs = urlencode([(k, v) for k, v in parse_qsl(u.query)
                        if k not in TRACKING])
        return urlunparse((u.scheme, host, u.path.rstrip("/"),
                           "", qs, ""))
    except Exception:
        return None


def key_of(url: str) -> str:
    return (normalize_url(url) or url).lower()


def load_existing() -> set:
    existing = set()
    try:
        with open(os.path.join(HERE, "index.jsonl"),
                  encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        existing.add(key_of(json.loads(line)["url"]))
                    except Exception:
                        pass
    except OSError:
        pass
    return existing


_robots: dict = {}


def robots_allow(url: str) -> bool:
    u = urlparse(url)
    origin = f"{u.scheme}://{u.netloc}"
    if origin not in _robots:
        rp = RobotFileParser()
        try:
            req = urllib.request.Request(
                origin + "/robots.txt", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=6) as r:
                rp.parse(r.read().decode("utf-8", "ignore")
                         .splitlines())
        except Exception:
            rp = None
        _robots[origin] = rp
    rp = _robots[origin]
    return True if rp is None else rp.can_fetch(UA, url)


def fetch(url: str, timeout: int = 8) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if r.status != 200:
            return ""
        return r.read().decode("utf-8", "ignore")


def extract_sitemap_urls(sitemap_url: str, cap: int, depth: int = 0,
                         out=None) -> list:
    if out is None:
        out = []
    if depth > 2 or len(out) >= cap:
        return out
    try:
        xml = fetch(sitemap_url)
    except Exception:
        return out
    locs = [m.strip() for m in
            re.findall(r"<loc[^>]*>([\s\S]*?)</loc>", xml, re.I)]
    if "<sitemapindex" in xml:
        for child in locs[:5]:
            if len(out) >= cap:
                break
            extract_sitemap_urls(child, cap, depth + 1, out)
        return out
    for loc in locs:
        if len(out) >= cap:
            break
        clean = normalize_url(loc)
        if clean:
            out.append(clean)
    return out


def scrape_meta(url: str):
    try:
        if BLOCK.search(url) or not robots_allow(url):
            return None
        req = urllib.request.Request(
            url, headers={"User-Agent":
                          "Mozilla/5.0 (compatible; NexaBot/1.0)"})
        with urllib.request.urlopen(req, timeout=6) as r:
            if r.status != 200 or "text/html" not in \
                    (r.headers.get("Content-Type") or ""):
                return None
            html = r.read(120_000).decode("utf-8", "ignore")
        m = re.search(r"<title[^>]*>([\s\S]*?)</title>", html, re.I)
        title = re.sub(r"\s+", " ",
                       re.sub(r"<[^>]*>", "", m.group(1))).strip() \
            if m else ""
        m = (re.search(r'<meta[^>]+name=["\']description["\'][^>]+'
                       r'content=["\']([^"\']+)["\']', html, re.I)
             or re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+'
                          r'name=["\']description["\']', html, re.I))
        desc = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
        if len(title) < 6 or re.search(
                r"404|not found|access denied|just a moment|captcha",
                title, re.I) or BLOCK.search(title):
            return None
        return {"title": title[:140], "url": url,
                "snippet": desc[:220]}
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    existing = load_existing()
    total_weight = sum(w for _, _, w in SITEMAPS)
    candidates, seen, skipped_dup, refused = [], set(), 0, 0
    for sm_url, country, weight in SITEMAPS:
        cap = max(5, round(args.max * weight / total_weight))
        urls = extract_sitemap_urls(sm_url, cap * 3)
        taken = 0
        for url in urls:
            if taken >= cap:
                break
            if BLOCK.search(url):
                refused += 1
                continue
            k = key_of(url)
            if k in existing or k in seen:
                skipped_dup += 1
                continue
            seen.add(k)
            candidates.append(url)
            taken += 1
        print(f"{country}: {taken} candidate ({sm_url})")
        time.sleep(0.3)  # rate limit

    print(f"Discovered {len(candidates)} new candidate URLs, "
          f"skipped dup {skipped_dup}, refused {refused}")
    scraped = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for r in pool.map(scrape_meta, candidates):
            if r:
                scraped.append(r)
    print(f"Scraped {len(scraped)} pages with title/description")

    if args.dry_run:
        print("dry-run: ingest nahi bheja")
        return
    added = 0
    for i in range(0, len(scraped), 25):
        body = json.dumps({"items": scraped[i:i + 25]}).encode()
        req = urllib.request.Request(
            INGEST_URL, data=body,
            headers={"Content-Type": "application/json",
                     "User-Agent": UA}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                resp = json.loads(r.read().decode())
            added += int(resp.get("added", 0))
            print(f"batch {i // 25 + 1}: added {resp.get('added')}, "
                  f"total {resp.get('total')}")
        except Exception as e:
            print(f"batch {i // 25 + 1} fail: {e}")
        time.sleep(0.5)
    print(f"Ingested: {added} new pages "
          f"(scraped {len(scraped)}, skipped dup {skipped_dup}, "
          f"refused {refused})")


if __name__ == "__main__":
    main()
