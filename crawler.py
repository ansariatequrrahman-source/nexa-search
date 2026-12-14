"""
NEXA SEARCH crawler - websites scan karke apna index banao.

Istemaal:
    python crawler.py urls.txt
    python crawler.py            (urls.txt default)

urls.txt me har line par ek website ka address likho.
Har page ka title aur text nikaal kar index.jsonl me save hota hai.
Phir server chalao: uvicorn app:app --port 8000
"""
import json
import re
import sys
import urllib.request

UA = {"User-Agent": "NexaSearchBot/1.0 (+https://nexa.search)"}


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as res:
        raw = res.read(2_000_000)
        charset = res.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="ignore")


def extract(html: str) -> tuple[str, str]:
    title = ""
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    if m:
        title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(1))).strip()
    # Sirf asal content lo, menu/navigation ka kachra nahi
    main = re.search(r'(?is)<main[^>]*>(.*?)</main>', html)
    if not main:
        main = re.search(r'(?is)class="mw-parser-output"[^>]*>(.*)', html)
    body = main.group(1) if main else html
    body = re.sub(r"(?is)<(script|style|noscript|nav|header|footer)[^>]*>.*?</\1>", " ", body)
    text = re.sub(r"<[^>]+>", " ", body)
    text = (text.replace("&amp;", "&").replace("&lt;", "<")
            .replace("&gt;", ">").replace("&quot;", '"')
            .replace("&#39;", "'").replace("&nbsp;", " "))
    text = re.sub(r"\s+", " ", text).strip()
    return title, text[:3000]


def main() -> None:
    list_file = sys.argv[1] if len(sys.argv) > 1 else "urls.txt"
    with open(list_file, encoding="utf-8") as f:
        urls = [line.strip() for line in f
                if line.strip() and not line.startswith("#")]
    # Pehle se index me maujood URLs dobara nahi
    seen = set()
    try:
        with open("index.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    seen.add(json.loads(line)["url"])
    except FileNotFoundError:
        pass
    urls = [u for u in urls if u not in seen]
    print(f"{len(urls)} naye pages crawl honge")

    def work(url):
        title, text = extract(fetch(url))
        if not text:
            return None
        return {"title": title or url, "url": url, "text": text}

    done = 0
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with open("index.jsonl", "a", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(work, u): u for u in urls}
            for fut in as_completed(futures):
                try:
                    doc = fut.result()
                except Exception as e:
                    print(f"fail: {futures[fut]} ({e})")
                    continue
                if doc is None:
                    continue
                out.write(json.dumps(doc, ensure_ascii=False) + "\n")
                out.flush()
                done += 1
                if done % 50 == 0:
                    print(f"...{done} pages ho gaye")
    print(f"\nHo gaya: {done} pages index me add hue. "
          f"Ab chalao: uvicorn app:app --port 8000")


if __name__ == "__main__":
    main()
