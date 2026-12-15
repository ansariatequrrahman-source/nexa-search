"""
NEXA SEARCH backend - Level 3: apna index, apni ranking.

FastAPI server jo do tareeqon se search karta hai:
1. BM25 (rank-bm25)      - lafz match karne wali ranking (Google ki bunyaad)
2. Semantic (embeddings) - matlab samajhne wali ranking (sentence-transformers)

Dono ke score mila kar final results bante hain.

Chalana:
    uvicorn app:app --host 0.0.0.0 --port 8000

Phir browser me: http://localhost:8000/search?q=pakistan+cricket
"""
import json
import os
import re
from datetime import date

import numpy as np
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from rank_bm25 import BM25Okapi

INDEX_FILE = os.path.join(os.path.dirname(__file__), "index.jsonl")
EMBED_MODEL = os.environ.get("NEXA_EMBED_MODEL", "all-MiniLM-L6-v2")

app = FastAPI(title="NEXA SEARCH API", version="1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"],
)

docs: list[dict] = []
bm25: BM25Okapi | None = None
embedder = None
doc_embeddings: np.ndarray | None = None


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\u0600-\u06ff\u0900-\u097f]+", text.lower())


def load_index() -> None:
    global docs, bm25, embedder, doc_embeddings
    docs = []
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    docs.append(json.loads(line))
    if not docs:
        print("index.jsonl khaali hai - pehle crawler chalao: python crawler.py")
        return
    corpus = [tokenize((d["title"] + " ") * 3 + d["text"]) for d in docs]
    bm25 = BM25Okapi(corpus)
    print(f"BM25 index ready: {len(docs)} pages")
    if os.environ.get("NEXA_SEMANTIC", "1") == "0":
        print("Semantic band (NEXA_SEMANTIC=0); sirf BM25 chalega")
        return
    try:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer(EMBED_MODEL)
        texts = [d["title"] + ". " + d["text"][:500] for d in docs]
        doc_embeddings = embedder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False)
        print(f"Semantic index ready: {doc_embeddings.shape}")
    except Exception as e:  # model download na ho to BM25 akela chalega
        print(f"Semantic off ({e}); sirf BM25 chalega")
        embedder = None
        doc_embeddings = None


@app.on_event("startup")
def startup() -> None:
    load_index()


@app.get("/")
def home():
    return {
        "name": "NEXA SEARCH API",
        "indexed_pages": len(docs),
        "semantic": embedder is not None,
        "try": "/search?q=pakistan+cricket",
    }


@app.get("/health")
def health():
    return {"ok": True, "indexed_pages": len(docs)}


@app.get("/search")
def search(q: str = Query(..., min_length=1), limit: int = 20):
    if not docs or bm25 is None:
        return {"query": q, "count": 0, "results": [],
                "note": "Index khaali hai, pehle crawler chalao"}
    tokens = tokenize(q)
    bm25_scores = np.array(bm25.get_scores(tokens), dtype=float)
    if bm25_scores.max() > 0:
        bm25_scores = bm25_scores / bm25_scores.max()

    semantic_scores = np.zeros(len(docs))
    if embedder is not None and doc_embeddings is not None:
        q_vec = embedder.encode([q], normalize_embeddings=True)[0]
        semantic_scores = doc_embeddings @ q_vec
        semantic_scores = np.clip(semantic_scores, 0, None)

    # BM25 60% + semantic 40%
    final = 0.6 * bm25_scores + 0.4 * semantic_scores

    # Site-name search (youtube, geo news) par asal site sab se upar
    qset = set(tokens)
    for i, d in enumerate(docs):
        if d.get("source") == "site" and qset and \
                qset <= set(tokenize(d["title"])):
            final[i] += 0.35

    # Recent news ko halka boost (date field wali entries, 14 din tak)
    today = date.today()
    for i, d in enumerate(docs):
        raw = d.get("date")
        if not raw or final[i] <= 0:
            continue
        try:
            age = (today - date.fromisoformat(raw)).days
        except Exception:
            continue
        if 0 <= age <= 14:
            final[i] += 0.05 * (1 - age / 14)
    order = np.argsort(final)[::-1][:limit]

    results = []
    for i in order:
        if final[i] <= 0:
            continue
        d = docs[int(i)]
        results.append({
            "title": d["title"],
            "url": d["url"],
            "snippet": re.sub(r"^From Wikipedia, the free encyclopedia\s*", "", d["text"])[:220].strip(),
            "score": round(float(final[i]), 4),
        })
    return {"query": q, "count": len(results), "results": results}


@app.get("/ai")
def ai_answer(q: str = Query(..., min_length=1)):
    """Asli AI jawab (Groq free tier). Key Vercel env GROQ_API_KEY me hai."""
    import urllib.request
    from fastapi.responses import JSONResponse

    key = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key and not gemini_key:
        return JSONResponse(
            {"error": "AI key abhi nahi lagi"}, status_code=503)
    top = search(q=q, limit=5)["results"]
    context = "\n\n".join(
        f"[{i + 1}] {r['title']} ({r['url']})\n{r['snippet']}"
        for i, r in enumerate(top))
    prompt = (
        "Tum NEXA SEARCH ke AI assistant ho. User ke sawal ka seedha, "
        "sahi aur chhota jawab do (3-5 lines). Jawab usi language me do "
        "jis me sawal hai (Hindi sawal to Hindi/Roman Hindi, English to "
        "English). Neeche diye sources ka istemaal karo, lekin apni "
        "maloomat bhi jod sakte ho. Jhooti maloomat mat do; pakka na ho "
        "to keh do.\n\nSawal: " + q + "\n\nSources:\n" + context)
    answer = None
    last_err = ""
    if key:
        body = json.dumps({
            "model": os.environ.get("GROQ_MODEL",
                                    "llama-3.3-70b-versatile"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.4,
            "max_tokens": 400,
        }).encode()
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions", data=body,
            headers={"Authorization": "Bearer " + key,
                     "Content-Type": "application/json",
                     "User-Agent": "NexaSearch/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=25) as res:
                data = json.loads(res.read().decode())
            answer = data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            last_err = str(e)[:120]
    if not answer and gemini_key:
        models = [os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
                  "gemini-flash-latest", "gemini-2.5-flash-lite",
                  "gemini-2.0-flash-lite", "gemini-1.5-flash"]
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.4,
                                 "maxOutputTokens": 400},
        }).encode()
        for model in dict.fromkeys(models):
            req = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/models/"
                + model + ":generateContent", data=body,
                headers={"x-goog-api-key": gemini_key,
                         "Content-Type": "application/json",
                         "User-Agent": "NexaSearch/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=25) as res:
                    data = json.loads(res.read().decode())
                answer = data["candidates"][0]["content"]["parts"][0][
                    "text"].strip()
                break
            except Exception as e:
                detail = ""
                try:
                    detail = e.read().decode()[:200]
                except Exception:
                    pass
                last_err = model + ": " + str(e)[:80] + " " + detail
    if not answer:
        return JSONResponse(
            {"error": "AI service jawab nahi de rahi: " + last_err},
            status_code=502)
    return {"query": q, "answer": answer,
            "sources": [{"title": r["title"], "url": r["url"]}
                        for r in top]}


@app.get("/ai-models")
def ai_models():
    import urllib.request
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return {"error": "key nahi"}
    req = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models",
        headers={"x-goog-api-key": key, "User-Agent": "NexaSearch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as res:
            data = json.loads(res.read().decode())
        return {"models": [m["name"] for m in data.get("models", [])
                           if "generateContent" in
                           m.get("supportedGenerationMethods", [])]}
    except Exception as e:
        detail = ""
        try:
            detail = e.read().decode()[:300]
        except Exception:
            pass
        return {"error": str(e)[:120], "detail": detail}
