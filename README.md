# NEXA SEARCH Backend — Level 3 (apna index)

Ye tumhare search engine ka dimagh hai: apna crawler, apna index,
apni ranking (BM25 + semantic embeddings).

## Chalana (laptop par)

```bash
pip install fastapi uvicorn rank-bm25 sentence-transformers numpy
python crawler.py
uvicorn app:app --host 0.0.0.0 --port 8000
```

Phir browser me kholo:
- http://localhost:8000/ — status (kitne pages index me hain)
- http://localhost:8000/search?q=pakistan+cricket — search results

Pehli baar semantic model (~90 MB) download hoga, phir cache se chalega.

## Index bada karna

`urls.txt` me websites add karo, `python crawler.py` chalao.
Jitni zyada websites, utna bada index, utne behtar results.
Yahi woh raasta hai jis se search engine big hota hai:
users -> searches -> ads se paisa -> bada server -> zyada crawling.

## Files

- `app.py` — FastAPI search server (BM25 60% + semantic 40%)
- `crawler.py` — websites scan karke index banata hai
- `urls.txt` — crawl karne wali websites ki list
- `index.jsonl` — tumhara index (crawler banata hai)
- `requirements.txt` — packages ki list

Index: 1888 pages (English/Urdu/Hindi/Arabic), live https://nexa-search-zeta.vercel.app

AI Answer live check 2026-12-15
