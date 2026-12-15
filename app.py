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
    stop = {"kya", "hai", "hain", "kaise", "kon", "kaun", "kab",
            "kahan", "kyun", "mein", "ka", "ki", "ke", "ko", "se",
            "aur", "bhi", "nahi", "mera", "meri", "tum", "aap"}
    strong = [t for t in tokens if t not in stop]
    if strong:
        tokens = strong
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

    # Sawal ki language = results ki language.
    # Hindi wali English (Roman Hindi) sawal -> Roman Hindi title/snippet,
    # English sawal -> English title/snippet.
    roman_words = {"kaise", "kya", "hai", "hain", "kon", "kaun", "kab",
                   "kahan", "kyun", "mera", "meri", "mujhe", "tum",
                   "aap", "karna", "kare", "karo", "chahiye", "wala",
                   "wali", "mein", "batao", "dekhe", "dekhna", "bhai",
                   "aaj", "kal", "abhi", "bahut", "accha", "theek",
                   "ho", "gaya", "raha", "rahi", "bhi", "nahi", "aur"}
    roman_query = bool(set(tokenize(q)) & roman_words)
    results = []
    for i in order:
        if final[i] <= 0:
            continue
        d = docs[int(i)]
        title = d["title"]
        snippet = re.sub(r"^From Wikipedia, the free encyclopedia\s*", "",
                         d["text"].split(" Keywords:")[0])[:220].strip()
        if roman_query and " Keywords:" in d["text"]:
            roman = d["text"].split(" Keywords:", 1)[1].strip()
            # "Roman Title. Roman description..." format hai
            if ". " in roman:
                title, snippet = roman.split(". ", 1)
                if snippet.startswith(title + ". "):
                    snippet = snippet[len(title) + 2:]
                snippet = snippet[:220].strip()
        results.append({
            "title": title,
            "url": d["url"],
            "snippet": snippet,
            "score": round(float(final[i]), 4),
        })
    return {"query": q, "count": len(results), "results": results}


AI_CACHE: dict = {}


@app.get("/ai")
def ai_answer(q: str = Query(..., min_length=1), lang: str = "auto"):
    """Asli AI jawab (Groq free tier). Key Vercel env GROQ_API_KEY me hai."""
    import urllib.request
    from fastapi.responses import JSONResponse

    key = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key and not gemini_key:
        return JSONResponse(
            {"error": "AI key abhi nahi lagi"}, status_code=503)
    cache_key = q.strip().lower() + "|" + lang
    cached = AI_CACHE.get(cache_key)
    if cached:
        return cached
    top = search(q=q, limit=4)["results"]
    context = "\n\n".join(
        f"[{i + 1}] {r['title']}: {r['snippet'][:220]}"
        for i, r in enumerate(top))
    prompt = (
        "Tum NEXA SEARCH ke AI assistant ho. User ke sawal ka seedha, "
        "sahi aur chhota jawab do (3-5 lines). "
        + ("Reply in the SAME language and style as the question. "
           "English question -> answer only in English, no Hindi mix. "
           "Example: 'How are you' -> 'I am fine.' "
           "Roman Hindi question (Hindi written in English letters, "
           "like 'kaise ho', 'kya hai', 'kon hai') -> answer in Roman "
           "Hindi only. Devanagari Hindi question -> Devanagari Hindi. "
           "Arabic question -> Arabic. Urdu question -> Urdu. "
           "If the question is a single word or its language is "
           "unclear (like 'Hotstar' or 'flipkart'), answer in "
           + ("English only. " if lang == "en" else
              "Hindi (Devanagari) only. " if lang == "hi" else
              "Arabic only. " if lang == "ar" else
              "the same language as the sources. ")
           + "Ignore the language of the sources when choosing "
           "your answer language. ")
        + "Neeche diye sources ka istemaal karo, lekin apni "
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
        models = [os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                  "gemini-3.5-flash", "gemini-3.6-flash",
                  "gemini-flash-latest"]
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.4,
                                 "maxOutputTokens": 600},
        }).encode()
        for model in dict.fromkeys(models):
            req = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/models/"
                + model + ":generateContent", data=body,
                headers={"x-goog-api-key": gemini_key,
                         "Content-Type": "application/json",
                         "User-Agent": "NexaSearch/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=13) as res:
                    data = json.loads(res.read().decode())
                parts = data["candidates"][0]["content"]["parts"]
                answer = "".join(p.get("text", "") for p in parts).strip()
                # Adhoora/kata hua jawab (jaise sirf "India ka") qabool
                # mat karo; agle model se dobara koshish karo.
                if len(answer) >= 30:
                    break
                last_err += " | " + model + ": adhoora jawab"
                answer = None
            except Exception as e:
                detail = ""
                try:
                    detail = e.read().decode()[:200]
                except Exception:
                    pass
                last_err += " | " + model + ": " + detail[:160]
    if not answer:
        return JSONResponse(
            {"error": "AI service jawab nahi de rahi: " + last_err},
            status_code=502)
    result = {"query": q, "answer": answer,
              "sources": [{"title": r["title"], "url": r["url"]}
                          for r in top]}
    if len(AI_CACHE) > 500:
        AI_CACHE.clear()
    AI_CACHE[cache_key] = result
    return result



@app.get("/places")
def places(q: str = Query(..., min_length=1), lat: float = 0, lon: float = 0):
    """Paas ki jagah list: Photon + Nominatim free data, distance ke saath."""
    import urllib.request, urllib.parse, json as _json, math
    def dist(a,b,c,d):
        R=6371; x=math.radians(c-a); y=math.radians(d-b)
        h=math.sin(x/2)**2+math.cos(math.radians(a))*math.cos(math.radians(c))*math.sin(y/2)**2
        return 2*R*math.asin(math.sqrt(h))
    out=[]; seen=set()
    headers={"User-Agent":"NexaBrowser/6.8 (nexa search)"}
    # Photon
    try:
        url="https://photon.komoot.io/api/?"+urllib.parse.urlencode(
            {"q":q,"lat":lat,"lon":lon,"limit":30})
        req=urllib.request.Request(url,headers=headers)
        data=_json.loads(urllib.request.urlopen(req,timeout=12).read())
        for f in data.get("features",[]):
            pr=f.get("properties",{}); co=f.get("geometry",{}).get("coordinates",[])
            if len(co)<2 or not pr.get("name"): continue
            d=dist(lat,lon,co[1],co[0])
            if d>60: continue
            key=(pr["name"].lower(),round(co[1],3),round(co[0],3))
            if key in seen: continue
            seen.add(key)
            addr=", ".join([x for x in [pr.get("street"),pr.get("city"),pr.get("state")] if x])
            out.append({"name":pr["name"],"lat":co[1],"lon":co[0],
                        "address":addr,"distance_km":round(d,1),
                        "type":pr.get("osm_value","")})
    except Exception:
        pass
    # Nominatim viewbox
    try:
        vb=f"{lon-0.35},{lat+0.3},{lon+0.35},{lat-0.3}"
        url="https://nominatim.openstreetmap.org/search?"+urllib.parse.urlencode(
            {"format":"jsonv2","limit":20,"q":q,"viewbox":vb,"bounded":1,
             "addressdetails":1})
        req=urllib.request.Request(url,headers=headers)
        data=_json.loads(urllib.request.urlopen(req,timeout=12).read())
        for r in data:
            la,lo=float(r["lat"]),float(r["lon"]); d=dist(lat,lon,la,lo)
            name=r.get("name") or r.get("display_name","Place").split(",")[0]
            key=(name.lower(),round(la,3),round(lo,3))
            if key in seen or d>60: continue
            seen.add(key)
            out.append({"name":name,"lat":la,"lon":lo,
                        "address":r.get("display_name","")[:110],
                        "distance_km":round(d,1),"type":r.get("type","")})
    except Exception:
        pass
    out.sort(key=lambda x:x["distance_km"])
    return {"query":q,"count":len(out[:8]),"places":out[:8]}
