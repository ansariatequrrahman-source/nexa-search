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
import urllib.parse
from functools import lru_cache
from datetime import date

import numpy as np
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from rank_bm25 import BM25Okapi

# RapidFuzz (user code 2026-12-22): halki C library (~3MB wheel),
# typo correction ke liye. Na mile to purana edit-distance chalta
# hai, server kabhi iski wajah se band nahi hoga.
# sentence-transformers/torch (~800MB+) Vercel free par NAHI lagaya:
# requirements-full.txt me sirf local ke liye hai, production me
# light hashed vectors + RRF fusion wahi kaam halke me karta hai.
try:
    from rapidfuzz import process as _rf_process
    from rapidfuzz import fuzz as _rf_fuzz
    from rapidfuzz.distance import DamerauLevenshtein as _rf_dl
except Exception:
    _rf_process = None
    _rf_fuzz = None
    _rf_dl = None

INDEX_FILE = os.path.join(os.path.dirname(__file__), "index.jsonl")
EMBED_MODEL = os.environ.get("NEXA_EMBED_MODEL", "all-MiniLM-L6-v2")

app = FastAPI(title="NEXA SEARCH API", version="1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"],
)

docs: list[dict] = []
bm25: BM25Okapi | None = None
_postings: dict = {}          # term -> (doc idx array, score factor array)
_doc_title_tokens: list = []
_doc_title_first: list = []
_doc_host: list = []
_doc_path: list = []
_doc_hay: list = []
_doc_phrase_hay: list = []
_site_doc_idx: list = []
_host_to_idx: dict = {}
_dated_idx: list = []         # (doc idx, date ordinal)
_meta_ready_for = -1
_doc_title_lower: list = []
_doc_url_lower: list = []
_doc_is_site: list = []
_doc_is_guide: list = []
_doc_bad: list = []
_doc_stem: list = []
_site_token_idx: dict = {}    # title token -> [site doc idx]
_static_url_set: set = set()
_TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06ff\u0900-\u097f]+")
_WS_RE = re.compile(r"\s+")
embedder = None
doc_embeddings: np.ndarray | None = None


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@lru_cache(maxsize=65536)
def _host_path(url: str) -> tuple[str, str]:
    u = url.strip().lower()
    if u.startswith("https://"):
        u = u[8:]
    elif u.startswith("http://"):
        u = u[7:]
    host, _, path = u.partition("/")
    if host.startswith("www."):
        host = host[4:]
    return host, ("/" + path if path else "")


@lru_cache(maxsize=65536)
def _norm_url_key(url: str) -> str:
    host, path = _host_path(url)
    return host + path.rstrip("/")


# Ek website = ek result. www/open/music jaise subdomain, /in-en/
# jaise locale path aur ?nexa-guide jaise query wale ek hi site ke
# alag-alag address duplicate ginay jate the (Spotify 3 baar).
# Isliye final list me registrable domain par sirf pehla result.
_TWO_LEVEL_SUFFIXES = {
    "co.in", "com.in", "gov.in", "ac.in", "nic.in", "org.in",
    "bank.in",
    "net.in", "edu.in", "res.in", "co.uk", "org.uk", "gov.uk",
    "com.pk", "gov.pk", "edu.pk", "org.pk", "net.pk",
    "com.sa", "gov.sa", "edu.sa", "org.sa", "net.sa",
    "com.au", "co.jp", "com.br", "com.mx", "co.za", "com.sg",
    "com.hk", "com.tw", "co.kr", "com.bd", "com.np", "com.lk",
    "co.id", "com.my", "com.ph", "com.vn", "com.tr", "com.eg",
    "com.ng", "com.ar", "com.co", "com.pe", "com.ve", "co.nz",
}
# Jahan har subdomain alag website hai (blog/app hosting)
_HOSTING_SUFFIXES = {
    "blogspot.com", "wordpress.com", "github.io", "vercel.app",
    "netlify.app", "pages.dev", "firebaseapp.com", "web.app",
    "githubusercontent.com", "sites.google.com",
}
# Ek hi brand ke alag country domain bhi ek hi website
_BRAND_LABELS = {
    "amazon", "spotify", "ebay", "booking", "airbnb", "netflix",
    "facebook", "instagram", "whatsapp", "google", "youtube",
    "microsoft", "apple", "samsung", "aliexpress", "daraz",
    "uber", "twitter", "telegram", "linkedin", "pinterest",
    "tiktok", "snapchat", "reddit", "twitch", "discord",
}
_BRAND_ALIASES = {"x": "twitter"}


def _registrable_domain(host: str) -> str:
    # Ek hi definition (pehle do thi, doosri pehli ko override
    # karke github.io/blogspot/vercel jaise hosting suffix par
    # har user site ko ek hi website gin leti thi). Hosting +
    # jaane-maane two-level suffix pehle, phir aam ccTLD
    # heuristic (example.co.in / example.xyz.in) fallback.
    h = (host or "").lower().strip().split("/")[0].split(":")[0]
    if h.startswith("www."):
        h = h[4:]
    parts = [x for x in h.split(".") if x]
    if len(parts) <= 2:
        return ".".join(parts) or h
    suffix2 = ".".join(parts[-2:])
    if suffix2 in _TWO_LEVEL_SUFFIXES or suffix2 in _HOSTING_SUFFIXES:
        return ".".join(parts[-3:])
    if len(parts[-1]) == 2 and (len(parts[-2]) <= 3
                                or parts[-2] in ("bank", "firm")):
        return ".".join(parts[-3:])
    return suffix2


@lru_cache(maxsize=65536)
def _site_dedupe_key(url: str) -> str:
    host, path = _host_path(url)
    # Wikipedia ke alag article alag page hain; ek hi article
    # doosri bhasha me dobara na aaye isliye slug par dedupe.
    if host.endswith("wikipedia.org"):
        slug = urllib.parse.unquote(path.rstrip("/").rsplit("/", 1)[-1]).lower()
        return "wikipedia:" + slug
    # Store listing asal website se alag kaam ki hai
    if host in ("play.google.com", "apps.apple.com"):
        return host + path.rstrip("/")
    if host == "t.me":
        return "brand:telegram"
    if host == "sites.google.com":
        seg = path.strip("/").split("/")[0] if path.strip("/") else ""
        return host + "/" + seg
    domain = _registrable_domain(host)
    label = domain.split(".")[0]
    label = _BRAND_ALIASES.get(label, label)
    if label in _BRAND_LABELS:
        return "brand:" + label
    return domain


def _dedupe_one_per_site(results: list, limit: int = 0) -> list:
    """Final list me har website sirf ek baar (sabse upar wala
    result bachega, baaki duplicate hat jayenge). limit mile to
    utne milte hi ruk jao: aage ke hazaron candidate scan karna
    bekaar hai, pehle `limit` result bilkul wahi rehte hain."""
    seen, out = set(), []
    for r in results:
        key = _site_dedupe_key(r.get("url", ""))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
        if limit and len(out) >= limit:
            break
    return out


def _query_domain(q: str) -> tuple[str, str] | None:
    """'trello.com' / 'https://www.trello.com/' jaisi query pehchano."""
    u = q.strip().lower()
    u = re.sub(r"^https?://", "", u).rstrip("/")
    if " " in u or "." not in u:
        return None
    host, path = _host_path(u)
    if not re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)+", host):
        return None
    if not re.fullmatch(r"[a-z]{2,}", host.rsplit(".", 1)[1]):
        return None
    return host, path


def _build_fast_index(build_postings: bool = True) -> None:
    """Query-time scan ki jagah pehle se tayyar data: inverted index
    (sirf match wale docs par score) + doc metadata. Ranking bilkul
    wahi rehti hai, sirf tez ho jati hai. Step C (user code
    2026-12-20): postings startup par hi NumPy array ban jate hain,
    pehli query par conversion ka wait nahi."""
    global _postings, _doc_title_tokens, _doc_title_first, _doc_host
    global _doc_path, _doc_hay, _site_doc_idx, _host_to_idx
    global _doc_phrase_hay, _doc_title_lower, _doc_url_lower
    global _doc_is_site, _doc_is_guide, _doc_bad, _doc_stem
    global _site_token_idx, _static_url_set
    global _dated_idx, _meta_ready_for
    if build_postings:
        _postings = {}
    if build_postings and bm25 is not None and getattr(bm25, "doc_freqs", None):
        k1, b, avgdl = bm25.k1, bm25.b, bm25.avgdl
        k1p1 = k1 + 1
        idf = {t: v * k1p1 for t, v in bm25.idf.items() if v}
        raw: dict = {}
        raw_get = raw.get
        doc_len = bm25.doc_len
        for i, freqs in enumerate(bm25.doc_freqs):
            denom_base = k1 * (1 - b + b * doc_len[i] / avgdl)
            for term, tf in freqs.items():
                coef = idf.get(term)
                if coef is None:
                    continue
                factor = coef * tf / (tf + denom_base)
                ent = raw_get(term)
                if ent is None:
                    raw[term] = [[i], [factor]]
                else:
                    ent[0].append(i)
                    ent[1].append(factor)
        _postings = {
            term: (np.array(pair[0], dtype=np.int32),
                   np.array(pair[1], dtype=np.float32))
            for term, pair in raw.items()
        }
    _doc_title_tokens, _doc_title_first = [], []
    _doc_host, _doc_path, _doc_hay = [], [], []
    _doc_phrase_hay, _doc_title_lower, _doc_url_lower = [], [], []
    _doc_is_site, _doc_is_guide, _doc_bad, _doc_stem = [], [], [], []
    _site_doc_idx, _host_to_idx, _dated_idx = [], {}, []
    _site_token_idx = {}
    _static_url_set = set()
    tt_append = _doc_title_tokens.append
    tf_append = _doc_title_first.append
    host_append = _doc_host.append
    path_append = _doc_path.append
    hay_append = _doc_hay.append
    phrase_append = _doc_phrase_hay.append
    tl_append = _doc_title_lower.append
    ul_append = _doc_url_lower.append
    site_append = _doc_is_site.append
    guide_append = _doc_is_guide.append
    bad_append = _doc_bad.append
    stem_append = _doc_stem.append
    findall = _TOKEN_RE.findall
    for i, d in enumerate(docs):
        title = d["title"]
        url = d["url"]
        title_lower = title.lower()
        url_lower = url.lower()
        tt = findall(title_lower)
        tt_set = set(tt)
        tt_append(tt_set)
        tf_append(tt[0] if tt else "")
        host, path = _host_path(url)
        host_append(host)
        path_append(path)
        hay = title_lower + " " + url_lower
        hay_append(hay)
        phrase_append((title + " " + d["text"][:900]).lower())
        tl_append(title_lower)
        ul_append(url_lower)
        is_site = d.get("source") == "site"
        site_append(is_site)
        guide_append(d.get("source") == "NEXA Guide"
                     or "nexa-guide" in url)
        bad_append("torrent" in hay or "pirated" in hay
                   or "cracked" in hay or "nulled" in hay)
        stem_append(host.split(".")[0])
        _static_url_set.add(url)
        _host_to_idx.setdefault(host, []).append(i)
        if is_site:
            _site_doc_idx.append(i)
            for t in tt_set:
                _site_token_idx.setdefault(t, []).append(i)
        raw_date = d.get("date")
        if raw_date:
            try:
                _dated_idx.append(
                    (i, date.fromisoformat(raw_date).toordinal()))
            except Exception:
                pass
    global _vocab_sorted
    _vocab_sorted = sorted(_postings.keys())
    _meta_ready_for = len(docs)

_vocab_sorted: list = []


def _extend_fast_index(start: int) -> None:
    """Ingest se jude naye docs ka metadata jodo; poora index
    dobara banane ki zaroorat nahi (pehli search slow hoti thi)."""
    global _meta_ready_for
    findall = _TOKEN_RE.findall
    for i in range(start, len(docs)):
        d = docs[i]
        title, url = d["title"], d["url"]
        title_lower, url_lower = title.lower(), url.lower()
        tt = findall(title_lower)
        tt_set = set(tt)
        _doc_title_tokens.append(tt_set)
        _doc_title_first.append(tt[0] if tt else "")
        host, path = _host_path(url)
        _doc_host.append(host)
        _doc_path.append(path)
        hay = title_lower + " " + url_lower
        _doc_hay.append(hay)
        _doc_phrase_hay.append((title + " " + d["text"][:900]).lower())
        _doc_title_lower.append(title_lower)
        _doc_url_lower.append(url_lower)
        is_site = d.get("source") == "site"
        _doc_is_site.append(is_site)
        _doc_is_guide.append(d.get("source") == "NEXA Guide"
                             or "nexa-guide" in url)
        _doc_bad.append("torrent" in hay or "pirated" in hay
                        or "cracked" in hay or "nulled" in hay)
        _doc_stem.append(host.split(".")[0])
        _static_url_set.add(url)
        _host_to_idx.setdefault(host, []).append(i)
        if is_site:
            _site_doc_idx.append(i)
            for t in tt_set:
                _site_token_idx.setdefault(t, []).append(i)
        raw_date = d.get("date")
        if raw_date:
            try:
                _dated_idx.append(
                    (i, date.fromisoformat(raw_date).toordinal()))
            except Exception:
                pass
    _meta_ready_for = len(docs)

def _fast_bm25_scores(expanded_tokens):
    from collections import Counter
    import bisect
    scores = np.zeros(len(docs))
    for tok, cnt in Counter(expanded_tokens).items():
        p = _postings.get(tok)
        if p is not None:
            if type(p[0]) is list:  # pehli baar array banao, yaad rakho
                p = (np.array(p[0], dtype=np.int32),
                     np.array(p[1], dtype=np.float32))
                _postings[tok] = p
            np.add.at(scores, p[0], p[1] * cnt)
        elif len(tok) >= 3 and _vocab_sorted:
            # Partial word: "hosp" -> hospital/hospitals (aadha weight)
            lo = bisect.bisect_left(_vocab_sorted, tok)
            added = 0
            while lo < len(_vocab_sorted) and added < 12:
                term = _vocab_sorted[lo]
                if not term.startswith(tok):
                    break
                pp = _postings.get(term)
                if pp is not None:
                    if type(pp[0]) is list:
                        pp = (np.array(pp[0], dtype=np.int32),
                              np.array(pp[1], dtype=np.float32))
                        _postings[term] = pp
                    np.add.at(scores, pp[0], pp[1] * cnt * 0.6)
                    added += 1
                lo += 1
    return scores


# ---- Light semantic fallback: hashed char n-gram TF vectors ----
# Asli embedding model Vercel free par nahi chalta, isliye ye halka
# fallback hai: sirf top candidates par chhota boost, cold start par
# koi bada index nahi banta (doc vector pehli baar banta hai, cache
# me rehta hai). Python hash() har process me badal jata hai, isliye
# stable zlib.crc32 use hota hai taaki query/doc hamesha match karein.
_VEC_DIM = 256
_doc_vec_cache: dict = {}


_gram_bucket: dict = {}   # gram -> (bucket, sign), crc dobara nahi
_log1p_small = [float(np.log1p(i)) for i in range(64)]


def _char_vec(text: str):
    import zlib
    from collections import Counter
    t = " " + _WS_RE.sub(" ", text.lower())[:400] + " "
    grams = Counter()
    for n in (3, 4):
        for i in range(len(t) - n + 1):
            grams[t[i:i + n]] += 1
    vec = np.zeros(_VEC_DIM, dtype=np.float32)
    if len(_gram_bucket) > 200000:
        _gram_bucket.clear()
    for gram, cnt in grams.items():
        bs = _gram_bucket.get(gram)
        if bs is None:
            h = zlib.crc32(gram.encode("utf-8"))
            bs = (h % _VEC_DIM, 1.0 if h & 0x100 else -1.0)
            _gram_bucket[gram] = bs
        vec[bs[0]] += bs[1] * (_log1p_small[cnt] if cnt < 64
                               else float(np.log1p(cnt)))
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else vec


def _light_vector_boost(final, query: str, bm25_scores=None) -> None:
    """RRF fusion (user hybrid code 2026-12-22): BM25 ranking aur
    light char n-gram vector ranking ko Reciprocal Rank Fusion
    (1/(60+rank)) se jodo. Asli SentenceTransformer Vercel free
    par nahi chalta, isliye vector halka wala hai; RRF score-scale
    par nirbhar nahi karta, isliye dono ranking saaf judti hain.
    Boost purane 0.10*cos jitna hi rakha hai taaki ranking
    achanak na badle. Sirf top-120 candidates par."""
    if embedder is not None or not query.strip():
        return
    pos = np.nonzero(final > 0)[0]
    if len(pos) == 0:
        return
    if len(pos) > 120:
        pos = pos[np.argpartition(final[pos], -120)[-120:]]
    qvec = _char_vec(query)
    if not qvec.any():
        return
    if len(_doc_vec_cache) > 4000:
        _doc_vec_cache.clear()
    cos_map = {}
    for i in pos:
        i = int(i)
        vec = _doc_vec_cache.get(i)
        if vec is None:
            d = docs[i]
            vec = _char_vec((d["title"] + " ") * 2 + d["text"][:300])
            _doc_vec_cache[i] = vec
        cos_map[i] = float(vec @ qvec)
    _base = bm25_scores if bm25_scores is not None else final
    _rank_bm = {int(i): r for r, i in enumerate(
        sorted(pos, key=lambda i: -_base[int(i)]))}
    _rank_vec = {i: r for r, i in enumerate(
        sorted(cos_map, key=lambda i: -cos_map[i]))}
    _max_rrf = 2.0 / 60.0
    for i, cos in cos_map.items():
        if cos <= 0:
            continue
        rrf = (1.0 / (60 + _rank_bm[i])
               + 1.0 / (60 + _rank_vec[i]))
        final[i] += 0.10 * (rrf / _max_rrf) * min(cos * 2.0, 1.0)


# ---- Halka semantic model: Model2Vec potion-base-8M (MIT) ----
# User approval 2026-12-22 ("Han laga do"). Poora
# SentenceTransformer/torch ~800MB free Vercel par nahi chalta;
# ye static embedding model PCA128 + int8 me sirf ~3.7MB hai
# (build_semantic_model.py), runtime par sirf numpy chahiye.
# Query/doc ka matlab = WordPiece shabdon ke vector ka average.
# File na mile / load fail ho to purana light char-vector boost
# chalta hai, search kabhi iski wajah se band nahi hogi.
_SEMANTIC_FILE = os.path.join(os.path.dirname(__file__),
                              "semantic_model.npz")
_semantic_state: dict = {"tried": False, "loading": False,
                         "tok": None, "norms": None,
                         "vocab": None, "vid": None}
_semantic_doc_cache: dict = {}
_semantic_word_cache: dict = {}


def _load_semantic(block: bool = True) -> bool:
    """Model peeche thread me load hota hai taaki cold start ki
    pehli search slow na ho; tayyar na ho to light fallback
    chalta hai, agli search se semantic lag jata hai."""
    if _semantic_state["tok"] is not None:
        return True
    if _semantic_state["tried"]:
        return False
    if not block:
        if not _semantic_state["loading"]:
            _semantic_state["loading"] = True
            try:
                import threading as _sth
                _sth.Thread(target=_load_semantic, daemon=True).start()
            except Exception:
                _semantic_state["loading"] = False
        return False
    _semantic_state["tried"] = True
    try:
        if os.environ.get("NEXA_SEMANTIC_MODEL", "0") == "0" or os.environ.get("NEXA_SEMANTIC", "0") == "0":
            return False
        with np.load(_SEMANTIC_FILE) as z:
            quant = z["quant"]
            scale = z["scale"].astype(np.float32)
            vocab = str(z["vocab"]).split("\n")
        tok = quant.astype(np.float32) * scale[:, None]
        _semantic_state["tok"] = tok
        _semantic_state["norms"] = np.linalg.norm(tok, axis=1)
        _semantic_state["vocab"] = vocab
        _semantic_state["vid"] = {t: i for i, t in enumerate(vocab)}
        print(f"Semantic model ready: {tok.shape}")
        return True
    except Exception as e:
        print(f"Semantic model off ({e}); light vector chalega")
        return False


def _wp_ids(word: str) -> list:
    hit = _semantic_word_cache.get(word)
    if hit is not None:
        return hit
    vid = _semantic_state["vid"]
    ids: list = []
    if len(word) <= 24:
        start, pieces = 0, []
        while start < len(word):
            end, cur = len(word), None
            while start < end:
                sub = (word[start:end] if start == 0
                       else "##" + word[start:end])
                if sub in vid:
                    cur = vid[sub]
                    break
                end -= 1
            if cur is None:
                pieces = None
                break
            pieces.append(cur)
            start = end
        ids = pieces or []
    if len(_semantic_word_cache) > 60000:
        _semantic_word_cache.clear()
    _semantic_word_cache[word] = ids
    return ids


def _semantic_encode(text: str, query: bool = False):
    # Query me aam shabd (app/my/how) matlab ko bhatka dete hain:
    # "send money app" par app-store upar aa jata tha.
    _skip = {"app", "apps", "online", "free", "best", "website",
             "site", "my", "how", "why", "what", "when", "where",
             "does", "do", "can", "the", "a", "an", "to", "for",
             "me", "i", "is", "are", "wala", "wali", "hai", "hain",
             "ke", "ka", "ki", "liye", "mujhe", "karna", "karo"}
    ids: list = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if query and word in _skip:
            continue
        ids.extend(_wp_ids(word))
        if len(ids) >= 96:
            break
    if not ids:
        return None
    vec = _semantic_state["tok"][ids].mean(0)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else None


def _semantic_boost(final, query: str, bm25_scores=None) -> bool:
    """Asli matlab-ranking: (1) query se milte-julte shabd
    (synonym) wale doc candidate me lao, (2) top candidates ko
    BM25 + semantic RRF fusion se halka boost do. Ek shabd wali
    ya zyada-tar non-English query par nahi chalega — wahan
    category/BM25 pehle se sahi hai, model English ka hai."""
    if embedder is not None:
        return False
    words = re.findall(r"[a-z0-9]+", query.lower())
    if len(words) < 2:
        return False
    letters = [c for c in query if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.7:
        return False
    if not _load_semantic(block=False):
        return False
    qvec = _semantic_encode(query, query=True)
    if qvec is None:
        return False
    tok = _semantic_state["tok"]
    # (1) Synonym expansion: query ke matlab ke paas wale shabd
    try:
        sims = (tok @ qvec) / np.maximum(_semantic_state["norms"], 1e-9)
        qset = set(words)
        added = 0
        _generic = {"app", "apps", "get", "online", "free", "best",
                    "download", "website", "site", "india", "new",
                    "top", "good", "use", "using", "make", "made"}
        for vi in np.argsort(sims)[::-1][:60]:
            if added >= 6 or sims[vi] < 0.55:
                break
            term = _semantic_state["vocab"][int(vi)]
            if (term in qset or term in _generic or len(term) < 3
                    or not term.isalpha() or term not in _postings):
                continue
            p = _postings[term]
            if type(p[0]) is list:
                p = (np.array(p[0], dtype=np.int32),
                     np.array(p[1], dtype=np.float32))
                _postings[term] = p
            fac_max = float(np.max(p[1])) or 1.0
            np.add.at(final, p[0],
                      0.06 * float(sims[vi]) * (p[1] / fac_max))
            added += 1
    except Exception:
        pass
    # (2) Top candidates par RRF rerank boost
    pos = np.nonzero(final > 0)[0]
    if len(pos) == 0:
        return True
    if len(pos) > 200:
        pos = pos[np.argpartition(final[pos], -200)[-200:]]
    if len(_semantic_doc_cache) > 6000:
        _semantic_doc_cache.clear()
    cos_map = {}
    for i in pos:
        i = int(i)
        vec = _semantic_doc_cache.get(i)
        if vec is None:
            d = docs[i]
            vec = _semantic_encode((d["title"] + " ") * 2
                                   + d["text"][:300])
            _semantic_doc_cache[i] = vec
        if vec is not None:
            cos_map[i] = float(vec @ qvec)
    if not cos_map:
        return True
    _base = bm25_scores if bm25_scores is not None else final
    _rank_bm = {int(i): r for r, i in enumerate(
        sorted(cos_map, key=lambda i: -_base[int(i)]))}
    _rank_vec = {i: r for r, i in enumerate(
        sorted(cos_map, key=lambda i: -cos_map[i]))}
    _max_rrf = 2.0 / 60.0
    for i, cos in cos_map.items():
        strength = min(max((cos - 0.42) / 0.33, 0.0), 1.0)
        if strength <= 0:
            continue
        rrf = (1.0 / (60 + _rank_bm[i])
               + 1.0 / (60 + _rank_vec[i]))
        final[i] += 0.50 * (rrf / _max_rrf) * strength
    return True


_doc_card_cache: dict = {}


def _doc_card(i: int, roman_query: bool):
    """(title, snippet) — static doc ka card har search me dobara
    regex/split se na bane. Doc append-only hain, isliye idx par
    cache surakshit hai; natija bilkul wahi jo pehle banta tha."""
    key = (i, roman_query)
    hit = _doc_card_cache.get(key)
    if hit is not None:
        return hit
    d = docs[i]
    title = d["title"]
    snippet = re.sub(r"^From Wikipedia, the free encyclopedia\s*", "",
                     d["text"].split(" Keywords:")[0])[:220].strip()
    if roman_query and " Keywords:" in d["text"]:
        roman = d["text"].split(" Keywords:", 1)[1].strip()
        if ". " in roman:
            title, snippet = roman.split(". ", 1)
            if snippet.startswith(title + ". "):
                snippet = snippet[len(title) + 2:]
            snippet = snippet[:220].strip()
    if len(_doc_card_cache) > 30000:
        _doc_card_cache.clear()
    _doc_card_cache[key] = (title, snippet)
    return title, snippet


_index_loaded = {"done": False}
import threading as _load_threading
_load_lock = _load_threading.Lock()


def load_index() -> None:
    # api/index.py import par aur FastAPI startup par dono bulate
    # hain: doosri baar poora index dobara banana cold start ko
    # dugna kar deta tha. Ek baar load ho jaye to wahi rakho
    # (ingest se jude in-memory doc bhi bache rehte hain).
    if _index_loaded["done"] and docs and bm25 is not None:
        return
    with _load_lock:
        if _index_loaded["done"] and docs and bm25 is not None:
            return
        _load_index_once()
        _index_loaded["done"] = bool(docs)
    # Live pages + popular query peeche se garam karo, taaki pehli
    # asli search ko Upstash se 22k page laane ka intezaar na ho.
    try:
        _load_semantic(block=False)
        _maybe_prewarm_bg()
    except Exception:
        pass


class _Bm25Stats:
    """BM25Okapi ka halka roop: sirf wohi field jo app use karta
    hai (k1, b, avgdl, idf). Poora corpus/doc_freqs yaad rakhne
    ki zaroorat nahi, cold start halka rehta hai."""
    def __init__(self, idf, avgdl, k1=1.5, b=0.75):
        self.idf = idf
        self.avgdl = avgdl
        self.k1 = k1
        self.b = b
        self.doc_freqs = []
        self.doc_len = []


_INDEX_CACHE_FILE = os.path.join(
    os.path.dirname(__file__), "index_cache.pkl.gz")


def _index_file_sha() -> str:
    import hashlib
    h = hashlib.sha256()
    with open(INDEX_FILE, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _try_load_index_cache() -> bool:
    """Tayyar index cache (build_index_cache.py se banta hai):
    cold start par tokenize + BM25 + postings ka poora hisaab
    dobara karne ki jagah tayyar postings seedha load karo.
    Cache sirf tab jab index.jsonl ka sha bilkul match kare;
    warna False aur aam tez build chalega (ranking wahi)."""
    global docs, bm25, _postings, _vocab_sorted
    if not (os.path.exists(_INDEX_CACHE_FILE)
            and os.path.exists(INDEX_FILE)):
        return False
    try:
        import gzip
        import pickle
        with gzip.open(_INDEX_CACHE_FILE, "rb") as f:
            state = pickle.load(f)
        if state.get("version") != 1:
            return False
        if state.get("index_sha256") != _index_file_sha():
            print("Index cache purana hai, tez build chalega")
            return False
        docs = state["docs"]
        terms = state["terms"]
        idx, fac, off = state["idx"], state["fac"], state["off"]
        _postings = {
            terms[i]: (idx[off[i]:off[i + 1]],
                       fac[off[i]:off[i + 1]])
            for i in range(len(terms))
        }
        bm25 = _Bm25Stats(state["idf"], state["avgdl"])
        _build_fast_index(build_postings=False)
        _vocab_sorted = sorted(_postings.keys())
        print(f"BM25 index ready (cache): {len(docs)} pages")
        return True
    except Exception as e:
        print(f"Index cache load nahi hua ({e}); tez build chalega")
        docs = []
        bm25 = None
        _postings = {}
        return False


def _build_bm25_fast() -> None:
    """Ek hi pass me tokenize + freq + idf + postings (NumPy).
    Formula aur ranking rank-bm25 wali hi hai (idf epsilon
    correction samet), sirf hisaab vectorized hai taaki cache
    na mile tab bhi pehli search jaldi khule."""
    global bm25, _postings, _vocab_sorted
    import math
    from collections import Counter
    k1, b, epsilon = 1.5, 0.75, 0.25
    vocab: dict = {}
    df: list = []
    doc_len: list = []
    rows_t: list = []
    rows_d: list = []
    rows_f: list = []
    for i, d in enumerate(docs):
        toks = tokenize((d["title"] + " ") * 3 + d["text"])
        doc_len.append(len(toks))
        for term, tf in Counter(toks).items():
            tid = vocab.get(term)
            if tid is None:
                tid = len(vocab)
                vocab[term] = tid
                df.append(0)
            df[tid] += 1
            rows_t.append(tid)
            rows_d.append(i)
            rows_f.append(tf)
    n = len(docs)
    avgdl = (sum(doc_len) / n) if n else 0.0
    terms = [None] * len(vocab)
    for term, tid in vocab.items():
        terms[tid] = term
    dfa = np.array(df, dtype=np.float64)
    idf_arr = np.log(n - dfa + 0.5) - np.log(dfa + 0.5)
    if len(idf_arr):
        idf_arr = np.where(idf_arr < 0,
                           epsilon * float(idf_arr.mean()), idf_arr)
    idf = {terms[i]: float(idf_arr[i]) for i in range(len(terms))}
    bm25 = _Bm25Stats(idf, avgdl, k1, b)
    if rows_t:
        tid_arr = np.array(rows_t, dtype=np.int64)
        doc_arr = np.array(rows_d, dtype=np.int32)
        tf_arr = np.array(rows_f, dtype=np.float64)
        denom = k1 * (1 - b + b * np.array(doc_len, dtype=np.float64)
                      / max(avgdl, 1.0))
        fac = (idf_arr[tid_arr] * (k1 + 1) * tf_arr
               / (tf_arr + denom[doc_arr])).astype(np.float32)
        order = np.argsort(tid_arr, kind="stable")
        tid_s, doc_s, fac_s = tid_arr[order], doc_arr[order], fac[order]
        counts = np.bincount(tid_s, minlength=len(terms))
        off = np.zeros(len(terms) + 1, dtype=np.int64)
        off[1:] = np.cumsum(counts)
        _postings = {
            terms[i]: (doc_s[off[i]:off[i + 1]],
                       fac_s[off[i]:off[i + 1]])
            for i in range(len(terms)) if idf_arr[i]
        }
    else:
        _postings = {}
    _build_fast_index(build_postings=False)
    _vocab_sorted = sorted(_postings.keys())


# Band (404/410/526 confirm) page - live/Redis se bhi na dikhein, dobara add na hon.
_DEAD_URLS = {
    # 2026-12-26 user screenshot: dono domain band hain -
    # snapinsta.app Instagram LLC ko transfer (WIPO 2025),
    # saveinsta.app connect hi nahi hota. Logo bhi isiliye
    # letter wala aata tha. Working same-name site curated
    # downloader list me laga di (snapinsta.to/savesinsta.net).
    'https://saveinsta.app/',
    'https://saveinsta.app',
    'https://www.saveinsta.app/',
    'https://snapinsta.app/',
    'https://snapinsta.app',
    'https://www.snapinsta.app/',
    'https://adon-web.awakast.com/en/recruiter/',
    'https://adon-web.awakast.com/',
    'https://adon-web.awakast.com',
    'https://galactica.org/',
    'https://inshot.com/youcut',
    'https://www.avg.com/en-us/avg-cleaner',
    'https://www.hindustantimes.com/india-news/weather-bee-its-finally-winter-but-mostly-for-northern-india-101797614800902.html',
    'https://www.voicemod.net/voicemod-mobile',
    'https://altern.ai/ai/gpt-4o-mini',
    'https://app.baseten.co/apps/VqK2vYP/operator_views/pqvba2q',
    'https://archie.8base.com/',
    'https://audio-keyframe-generator.glitch.me/',
    'https://blog.premai.io/evaluation-of-llms-part-2/',
    'https://dittto.ai',
    'https://en.wikipedia.org/wiki/Ras_Al_Khair',
    'https://jxnl.github.io/instructor/',
    'https://laion-aesthetic.datasette.io/laion-aesthetic-6pls/images',
    'https://learn.microsoft.com/en-us/ai/playbook/technology-guidance/generative-ai/working-with-llms/eval-metrics',
    'https://listomatic.app',
    'https://perch.app/',
    'https://pollinations.ai/create/stablediffusion',
    'https://promptpal.net',
    'https://psopk.com/en/',
    'https://rentry.org/sdmodels',
    'https://sbi.co.in/web/customer-care/branch-locator',
    'https://trywilco.com/sierra',
    'https://txt.cohere.ai/generative-ai-part-1/',
    'https://valle-demo.github.io/',
    'https://vallex-demo.github.io/',
    'https://www.aldrees.com/en/',
    'https://www.chatbotui.com/',
    'https://www.clickable.so/',
    'https://www.ea.com/seed/news/cog2021-adversarial-rl-content-generation',
    'https://www.gocodeo.com/',
    'https://www.icicibank.com/branch-atm-locator',
    'https://www.kooapp.com/',
    'https://nsdl.co.in',
    'https://nsdl.co.in/',
    'https://www.nsdl.co.in',
    'https://www.nsdl.co.in/',
    'https://www.onlineservices.nsdl.com/paam/',
    'https://www.onlineservices.nsdl.com/paam/?nexa-guide=2',
    'https://www.onlineservices.nsdl.com/paam/endUserRegisterContact.html',
    'https://www.pubgmobile.com/en/home.shtml',
    'https://www.realme.com/in/app-market',
    'https://www.rysa.ai',
    'https://www.tamimimarkets.com/en/',
    'https://www.veritone.com/solutions/voice/',
    'https://www.vivo.com/in/support/appstore',
    'https://www.westernunion.com/sa/en/locations.html',
    'https://www.wired.co.uk/article/artificial-intelligence-language',
}

def _load_index_once() -> None:
    global docs, bm25, embedder, doc_embeddings
    docs = []
    embedder = None
    doc_embeddings = None
    _from_cache = _try_load_index_cache()
    if not _from_cache and os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        docs.append(json.loads(line))
                    except Exception:
                        pass
    if not docs:
        print("index.jsonl khaali hai - pehle crawler chalao: python crawler.py")
        return
    if not _from_cache:
        _build_bm25_fast()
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



# ---- Upstash Redis permanent live pages (optional, env se) ----
import time as _time
import urllib.request as _urlreq

_live_cache = {"at": 0.0, "pages": [], "ttl": 3600.0, "source": "none"}
_redis_state = {"last_error": "", "down_until": 0.0,
                "health_at": 0.0, "health_ok": False}
_backup_live_cache = {"pages": None}

def _redis_env():
    url = os.environ.get("UPSTASH_REDIS_REST_URL", "").strip()
    token = os.environ.get("UPSTASH_REDIS_REST_TOKEN", "").strip()
    # Agar poori .env paste ho gayi ho to andar se sahi hissa nikalo
    import re as _re
    m = _re.search(r'UPSTASH_REDIS_REST_URL="?([^"\s]+)', url)
    if m:
        url = m.group(1)
    m = _re.search(r'UPSTASH_REDIS_REST_TOKEN="?([^"\s]+)', token)
    if m:
        token = m.group(1)
    return (url.rstrip("/"), token.strip('"'))


# ---- Step A (user code 2026-12-20): Fast Upstash Pipeline Helper
# + Persistent Connection Pool. Har pipeline call par naya TLS
# handshake nahi: garam instance par connection reuse hota hai.
# Pool chhota (max 4) aur lock ke saath thread-safe hai; Vercel
# freeze ke baad purana connection mare to ek retry fresh par. ----
import http.client
import threading as _threading
from urllib.parse import urlparse

_redis_pool: list = []
_redis_pool_lock = _threading.Lock()

def _redis_pipeline(commands: list, timeout: float = 2.0,
                    force: bool = False):
    """Persistent TLS connection ke saath Upstash REST pipeline call (no handshake delay).
    Circuit breaker: quota/auth fail par kuch der Redis ko haath nahi
    lagate (free quota aur na ghate, search backup/static se chale).
    Asal HTTP error health me dikhta hai, secret kabhi nahi."""
    if not force and _time.time() < _redis_state["down_until"]:
        return None
    url_base, token = _redis_env()
    if not url_base or not token or not commands:
        return None
    parsed = urlparse(url_base)
    host = parsed.hostname
    if not host:
        return None
    body = json.dumps(commands, separators=(",", ":")).encode("utf-8")
    headers = {
        "Authorization": "Bearer " + token,
        "Content-Type": "application/json",
    }
    for _ in range(2):
        with _redis_pool_lock:
            conn = _redis_pool.pop() if _redis_pool else None
        if conn is not None and getattr(conn, "_nexa_host", host) != host:
            try:
                conn.close()
            except Exception:
                pass
            conn = None
        if conn is None:
            conn = http.client.HTTPSConnection(
                host, port=parsed.port, timeout=timeout)
            conn._nexa_host = host
        try:
            if conn.sock is not None:
                conn.sock.settimeout(timeout)
            conn.request("POST", "/pipeline", body=body, headers=headers)
            res = conn.getresponse()
            raw = res.read()
            if res.status != 200:
                conn.close()
                msg = raw.decode("utf-8", "replace")[:160]
                msg = re.sub(r"[A-Za-z0-9_\-]{32,}", "<hidden>", msg)
                _redis_state["last_error"] = (
                    f"HTTP {res.status}: {msg}").strip()
                hard = res.status in (401, 403, 429) or any(
                    w in msg.lower() for w in
                    ("limit", "quota", "unauthorized", "max daily"))
                _redis_state["down_until"] = (
                    _time.time() + (900 if hard else 120))
                return None
            with _redis_pool_lock:
                if len(_redis_pool) < 4:
                    _redis_pool.append(conn)
                else:
                    conn.close()
            data = json.loads(raw.decode("utf-8"))
            errs = [str(d.get("error"))[:140] for d in data
                    if isinstance(d, dict) and d.get("error")] \
                if isinstance(data, list) else []
            if errs:
                _redis_state["last_error"] = errs[0]
                if any(w in errs[0].lower() for w in
                       ("limit", "quota", "unauthorized",
                        "max daily")):
                    _redis_state["down_until"] = _time.time() + 900
            else:
                _redis_state["last_error"] = ""
                _redis_state["down_until"] = 0.0
            return data
        except Exception as e:
            _redis_state["last_error"] = (
                type(e).__name__ + ": " + str(e)[:120])
            try:
                conn.close()
            except Exception:
                pass
    _redis_state["down_until"] = _time.time() + 120
    return None


def _load_backup_live_pages() -> list:
    """Redis down ho to GitHub backup snapshot se live pages.
    User ke page khoye hue na dikhein; Redis wapas aate hi asli
    data iski jagah le lega."""
    if _backup_live_cache["pages"] is not None:
        return _backup_live_cache["pages"]
    pages = []
    path = os.path.join(os.path.dirname(__file__),
                        "backup", "live-pages.jsonl")
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    v = json.loads(line)
                except Exception:
                    continue
                if v.get("url") and v.get("title"):
                    pages.append({
                        "title": str(v["title"])[:200],
                        "url": str(v["url"]),
                        "snippet": str(v.get("snippet", ""))[:500]})
    except Exception:
        pages = []
    _backup_live_cache["pages"] = pages
    return pages


# ---- Trending + auto-learning query stats (user SQLite code) ----
# SQLite file Vercel par nahi bachegi (filesystem ephemeral hai),
# isliye wahi query_stats wala idea Redis sorted set
# "nexa_trending" me hai: query -> popularity count. Sirf query
# text ka count bachta hai; user/IP/device kuch save nahi hota.
# Redis quota khatm ho to count memory queue me rehta hai aur
# quota wapas aane par batch flush hota hai (har search par Redis
# command nahi, free quota bache). Seed popular queries
# _POPULAR_QUERIES me pehle se hain (instagram bio 98, stylish
# text 95, pubg stylish 90, free fire 89...).
_trending_cache = {"at": 0.0, "items": [], "scores": {}}
_trending_pending: dict = {}
_trending_local: dict = {}   # is instance par seekha hua count
_trending_flush_at = {"at": 0.0}
_LEARNED_MIN_SHOW = 3        # user MIN_POPULARITY=3 anti-spam:
# seekhi query kam se kam 3 baar ho tabhi dusro ko dikhe;
# seed/popular sujhav isse alag hain, unpar asar nahi
_LEARNED_POOL_MAX = 500      # Redis me sirf top-500 query bachein
_SENSITIVE_QUERY_WORDS = {
    "password", "passwd", "otp", "pin", "cvv", "aadhaar", "aadhar",
    "pan card number", "account number", "bank account", "ifsc",
    "credit card", "debit card", "secret", "token", "api key",
    "mera number", "my number", "phone number", "mobile number",
    "email id", "ghar ka address", "home address",
}

def _learnable_query(q: str) -> str:
    """Seekhne layak query saaf karke do, warna khaali string.
    User code wala filter (3-60 akshar) + privacy/gibberish guard."""
    qn = re.sub(r"\s+", " ", (q or "").strip().lower())
    if len(qn) < 3 or len(qn) > 60 or len(qn.split()) > 8:
        return ""
    if ("@" in qn or qn.startswith(("http://", "https://", "www."))
            or re.search(r"\d{6,}", qn)
            or re.search(r"(?:\d[ -]?){9,}\d", qn)
            or any(w in qn for w in _SENSITIVE_QUERY_WORDS)):
        return ""
    letters = sum(c.isalpha() for c in qn)
    if letters < 3 or letters / max(len(qn), 1) < 0.55:
        return ""
    # Gibberish: ek hi akshar baar-baar, ya bina vowel lambi string
    if re.search(r"(.)\1{4,}", qn):
        return ""
    compact = re.sub(r"[^a-z]", "", qn)
    if len(compact) >= 8 and not re.search(r"[aeiou]", compact):
        return ""
    if len(compact) >= 6 and any(
            compact in row for row in (
                "qwertyuiop", "asdfghjkl", "zxcvbnm",
                "poiuytrewq", "lkjhgfdsa", "mnbvcxz")):
        return ""
    if any(len(w) > 24 for w in qn.split()):
        return ""
    return qn

def _flush_learned(force=False):
    """Pending counts ek batch me Redis bhejo. Fail ho to queue
    wapas rakho (purana bug: fail par bhi clear ho jata tha)."""
    now = _time.time()
    if not force and now - _trending_flush_at["at"] < 60:
        return
    if _time.time() < _redis_state["down_until"]:
        return  # circuit breaker: quota par haath nahi
    # Pura pending ek hi pipeline me (max 200): 50-cap par bacha
    # hua queue agli search/minute tak atka rehta tha.
    batch = list(_trending_pending.items())
    if not batch:
        return
    _trending_flush_at["at"] = now
    try:
        resp = _redis_pipeline(
            [["ZINCRBY", "nexa_trending", n, item]
             for item, n in batch]
            + [["ZREMRANGEBYRANK", "nexa_trending", 0,
                -(_LEARNED_POOL_MAX + 1)]],
            timeout=2)
    except Exception:
        resp = None
    if isinstance(resp, list) and resp and not any(
            isinstance(d, dict) and d.get("error") for d in resp):
        for item, n in batch:
            left = _trending_pending.get(item, 0) - n
            if left > 0:
                _trending_pending[item] = left
            else:
                _trending_pending.pop(item, None)
        _trending_cache["at"] = 0.0  # agli baar taza scores
        _trending_cache["empty_at"] = 0.0

def learn_query(q: str):
    """User code learn_query: har search par popularity +1."""
    qn = _learnable_query(q)
    if not qn:
        return
    if len(_trending_local) < 1000 or qn in _trending_local:
        _trending_local[qn] = _trending_local.get(qn, 0) + 1
    if len(_trending_pending) < 200 or qn in _trending_pending:
        _trending_pending[qn] = _trending_pending.get(qn, 0) + 1
    # Seekhi query ke prefix wale suggest cache saaf, taaki
    # sujhav turant dikhe (30 min cache me na atke)
    try:
        for k in [k for k in _SUGGEST_CACHE
                  if qn.startswith(k) or k.startswith(qn[:3])]:
            _SUGGEST_CACHE.pop(k, None)
    except Exception:
        pass
    _flush_learned()

# Purana naam (route/prewarm) waisa hi chale
def track_trending(q: str):
    learn_query(q)

def _track_trending_bg(q: str):
    # Search slow na ho: background thread me count karo
    try:
        import threading as _th
        _th.Thread(target=learn_query, args=(q,),
                   daemon=True).start()
    except Exception:
        pass

def get_learned_queries(limit: int = 200) -> list:
    """[(query, popularity)] - Redis scores + is instance ka
    seekha count mila kar. Redis down ho to sirf local/seed kaam
    karega; permanent tabhi jab flush Redis tak pahunche."""
    now = _time.time()
    scores = {}
    if (now - _trending_cache["at"] < 300
            and _trending_cache["scores"]) or (
            now - _trending_cache.get("empty_at", 0.0) < 60
            and _trending_cache.get("empty_at")):
        # Khaali scores bhi 60s yaad rakho, warna har suggest par
        # Redis ZREVRANGE jaakar free quota khata tha.
        scores = dict(_trending_cache["scores"])
    else:
        url_base, token = _redis_env()
        if url_base and token:
            try:
                data = _redis_pipeline(
                    [["ZREVRANGE", "nexa_trending", 0,
                      _LEARNED_POOL_MAX - 1, "WITHSCORES"]],
                    timeout=2)
                flat = []
                if isinstance(data, list) and data:
                    flat = data[0].get("result") or []
                for i in range(0, len(flat) - 1, 2):
                    try:
                        scores[str(flat[i])] = float(flat[i + 1])
                    except Exception:
                        pass
            except Exception:
                scores = {}
        if not scores:
            _trending_cache["empty_at"] = now
        if scores:
            _trending_cache["at"] = now
            _trending_cache["scores"] = dict(scores)
            _trending_cache["items"] = [
                q for q, _ in sorted(scores.items(),
                                     key=lambda x: -x[1])[:20]]
    for qn, n in _trending_local.items():
        # Local count Redis score ke upar tabhi jodo jab wo abhi
        # flush nahi hua (pending me hai), warna dohra ginna hoga
        scores[qn] = scores.get(qn, 0) + min(
            n, _trending_pending.get(qn, 0) or
            (n if not _trending_cache["scores"] else 0))
    ranked = sorted(
        ((q, s) for q, s in scores.items() if _learnable_query(q)),
        key=lambda x: -x[1])
    return ranked[:limit]

def get_trending(limit: int = 10) -> list:
    items = [q for q, s in get_learned_queries(20)
             if s >= _LEARNED_MIN_SHOW]
    if not items:
        items = list(_POPULAR_SEARCHES[:20])
    return items[:limit]

# ---- Click learning (user Part 2) ----
# Sirf query + clicked URL ka count bachta hai; user/IP/id kuch nahi.
# 30 din baad key expire. Boost = min(clicks * 0.5, 10).
_click_boost_cache: dict = {}


def _is_private_flag(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")

def _strip_url_credentials(url: str) -> str:
    # Group C83: user:pass@host wala URL screen/click-learning/
    # cache me kabhi na jaye — password hamesha hatao.
    return re.sub(r"^(https?://)[^/@\s]+@", r"\1",
                  str(url or "").strip(), flags=re.I)

def _click_key(q: str) -> str:
    qn = re.sub(r"\s+", " ", (q or "").strip().lower())[:100]
    return "nexa_clicks:" + qn


def get_clicked_boosts(q: str) -> dict:
    """{url: boost} — zrevrange WITHSCORES, 60s memory cache."""
    qn = re.sub(r"\s+", " ", (q or "").strip().lower())
    if len(qn) < 2 or len(qn) > 100:
        return {}
    hit = _click_boost_cache.get(qn)
    # Khaali boost 5 minute yaad rakho (har nayi query par Upstash
    # round-trip search ko slow karta tha); asli boost 60s, aur
    # /click aate hi usi instance par cache saaf ho jata hai.
    if hit and _time.time() - hit[0] < (60 if hit[1] else 300):
        return hit[1]
    boosts = {}
    url_base, token = _redis_env()
    if url_base and token:
        try:
            data = _redis_pipeline(
                [["ZREVRANGE", _click_key(qn), 0, 19,
                  "WITHSCORES"]], timeout=1)
            flat = []
            if isinstance(data, list) and data:
                flat = data[0].get("result") or []
            for i in range(0, len(flat) - 1, 2):
                try:
                    score = float(flat[i + 1])
                except Exception:
                    continue
                boosts[str(flat[i])] = min(score * 0.5, 10)
        except Exception:
            boosts = {}
    if len(_click_boost_cache) >= 2000:
        _click_boost_cache.clear()
    _click_boost_cache[qn] = (_time.time(), boosts)
    return boosts


def _apply_click_boosts(results: list, q: str, boosts=None) -> bool:
    """Clicked URL ka score badhao, phir dobara sort. Curated
    recommend iske BAAD lagta hai, isliye curated top barkarar.
    boosts pehle se parallel fetch kiya hua ho to wahi use karo,
    warna yahin fetch karo (purana raasta)."""
    if boosts is None:
        boosts = get_clicked_boosts(q)
    if not boosts:
        return False
    by_norm = {}
    for u, b in boosts.items():
        by_norm[_norm_url_key(u)] = max(
            b, by_norm.get(_norm_url_key(u), 0))
    applied = False
    for r in results:
        b = boosts.get(r.get("url", "")) or by_norm.get(
            _norm_url_key(r.get("url", "")), 0)
        if b:
            r["score"] = round(float(r.get("score", 0)) + b, 4)
            applied = True
    if applied:
        results.sort(key=lambda r: (-r["score"], r["url"]))
    return applied


def _domain_diversity(results: list, q: str, max_per_host: int = 2,
                      top_n: int = 12) -> list:
    """Domain diversity cap: pehle top_n (12) results me ek host ke
    max 2, baaki uske baad original order me (delete nahi, sirf
    order). Exact domain query (trello.com) par wahi host exempt
    hai taaki asli site hamesha sabse upar rahe. Own-first order
    barkarar: ye sirf own results ke andar ki tarteeb hai."""
    qd = _query_domain(q)
    exempt = qd[0] if qd else None
    counts: dict = {}
    head, deferred = [], []
    for r in results:
        if len(head) >= top_n:
            deferred.append(r)
            continue
        host, _p = _host_path(r.get("url", ""))
        if host == exempt or counts.get(host, 0) < max_per_host:
            counts[host] = counts.get(host, 0) + 1
            head.append(r)
        else:
            deferred.append(r)
    return head + deferred


# ---- Official-site ranking (2026-12-22): do sach wali kamzori ----
# 1) "jio recharge plan" par Paytm pehle aata tha, official Jio
#    neeche. Operator ka naam + recharge/plan ho to usi operator
#    ki official site sabse upar, doosre operator aur generic
#    payment app neeche (delete nahi). Do operator compare ho
#    rahe hon ya payment app ka naam khud likha ho to haath nahi
#    lagate — user ka iraada wahi hai.
# 2) Sirf "cricket" (ya cricket score/live/news jaisi generic
#    query) par junk upar aata tha: nakli Cricbuzz domain
#    (cricbuzz.video, en-cricbuzz.com), BBC podcast episode,
#    Wikipedia ki team/stadium page. Asal cricket site (IPL,
#    Cricbuzz, ESPNcricinfo, CricTracker) upar pin, junk demote.
#    Khaas team/khiladi wali query ("india cricket team") par
#    ye nahi lagta. Own-index-first aur baaki ranking barkarar:
#    ye sirf own results ke andar ki tarteeb hai, click boost ke
#    baad aur curated recommend se pehle lagta hai.
_OPERATOR_OFFICIAL = {
    "jio": (("jio.com",), "Jio Recharge",
            "https://www.jio.com/selfcare/recharge/mobility/",
            "Jio official - recharge aur prepaid plans."),
    "airtel": (("airtel.in", "airtel.com"), "Airtel Recharge",
               "https://www.airtel.in/",
               "Airtel official - recharge aur prepaid plans."),
    "vi": (("myvi.in",), "Vi Recharge", "https://www.myvi.in/",
           "Vi official - recharge aur prepaid plans."),
    "vodafone": (("myvi.in",), "Vi Recharge", "https://www.myvi.in/",
                 "Vi official - recharge aur prepaid plans."),
    "bsnl": (("bsnl.co.in",), "BSNL Recharge",
             "https://www.bsnl.co.in/",
             "BSNL official - recharge aur prepaid plans."),
    "stc": (("stc.com.sa",), "STC", "https://www.stc.com.sa/",
            "STC official - recharge aur plans Saudi Arabia."),
    "mobily": (("mobily.com.sa",), "Mobily",
               "https://www.mobily.com.sa/",
               "Mobily official - recharge aur plans Saudi Arabia."),
    "zain": (("zain.com",), "Zain", "https://www.zain.com/",
             "Zain official - recharge aur plans."),
    "jazz": (("jazz.com.pk",), "Jazz", "https://www.jazz.com.pk/",
             "Jazz official - recharge aur plans Pakistan."),
    "zong": (("zong.com.pk",), "Zong", "https://www.zong.com.pk/",
             "Zong official - recharge aur plans Pakistan."),
    "telenor": (("telenor.com.pk", "telenor.com"), "Telenor",
                "https://www.telenor.com.pk/",
                "Telenor official - recharge aur plans."),
    "ufone": (("ufone.com",), "Ufone", "https://www.ufone.com/",
              "Ufone official - recharge aur plans Pakistan."),
    "etisalat": (("etisalat.ae", "etisalat.com"), "Etisalat",
                 "https://www.etisalat.ae/",
                 "Etisalat official - recharge aur plans."),
}
_RECHARGE_WORDS = {"recharge", "plan", "plans", "pack", "packs",
                   "prepaid", "postpaid", "validity", "sim", "bill"}
_PAYMENT_HOSTS = ("paytm.com", "phonepe.com", "freecharge.in",
                  "mobikwik.com")
_PAYMENT_WORDS = {"paytm", "phonepe", "freecharge", "mobikwik"}
_CRICKET_GENERIC = {"cricket", "score", "scores", "live", "match",
                    "news", "today", "aaj", "ipl", "ka", "ki", "ke",
                    "khabar", "update", "updates"}
_CRICKET_TRUSTED = [
    ("iplt20.com", "IPL Cricket", "https://www.iplt20.com/",
     "IPL Indian Premier League cricket - live score, schedule, "
     "points table, teams CSK MI RCB KKR."),
    ("cricbuzz.com", "Cricbuzz", "https://www.cricbuzz.com/",
     "Cricbuzz - cricket live score aur commentary."),
    ("espncricinfo.com", "ESPNcricinfo",
     "https://www.espncricinfo.com/",
     "ESPNcricinfo - cricket score khabar aur record."),
    ("crictracker.com", "CricTracker", "https://www.crictracker.com/",
     "CricTracker - cricket khabar aur score."),
]
_CRICKET_BOOST = {"icc-cricket.com": 0.35, "bcci.tv": 0.35,
                  "sportskeeda.com": 0.30, "crex.com": 0.30,
                  "pcb.com.pk": 0.25, "psl-t20.com": 0.25,
                  "cricinfo.com": 0.15}
_CRICKET_FAKE = (("cricbuzz", "cricbuzz.com"),
                 ("espncricinfo", "espncricinfo.com"),
                 ("crictracker", "crictracker.com"),
                 ("iplt20", "iplt20.com"))


def _host_is(host: str, domains) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def _apply_official_topic_ranking(results: list, brain: dict) -> list:
    """Operator-recharge par official site pehle; generic cricket
    par asal cricket site pehle, junk neeche. Baaki query par
    list bilkul waisi ki waisi."""
    tokens = set(brain.get("corrected_tokens") or [])
    if not tokens or not results:
        return results

    # --- 0) India ID query: Pakistan CNIC/NADRA beech me na aaye,
    # PAN par band nsdl.co.in ki jagah chalta Protean page upar ---
    _india_id = {"pan", "pancard", "nsdl", "protean", "aadhaar",
                 "aadhar", "uidai", "voter", "ration", "epic"}
    if tokens & _india_id and not tokens & {"pakistan", "cnic",
                                             "nadra", "pakistani"}:
        results = [r for r in results
                   if not _host_is(_host_path(r.get("url", ""))[0],
                                   ("nadra.gov.pk", "nsdl.co.in"))]
        if tokens & {"pan", "pancard", "nsdl", "protean"}:
            _pan_url = ("https://onlineservices.proteantech.in/paam/"
                        "endUserRegisterContact.html")
            results = [r for r in results
                       if _norm_url_key(r.get("url", ""))
                       != _norm_url_key(_pan_url)]
            _top = max([float(r.get("score", 0)) for r in results]
                       + [1.0])
            results.insert(0, {
                "title": "PAN Card Apply Online - Protean (NSDL)",
                "url": _pan_url,
                "snippet": ("PAN card apply, correction aur status - "
                            "Protean (purana NSDL) official page."),
                "score": round(_top + 0.05, 4), "own": True})
        return results

    # --- 1) Operator + recharge/plan: official site sabse upar ---
    named = [t for t in tokens if t in _OPERATOR_OFFICIAL]
    # vi + vodafone ek hi operator hai, compare nahi
    named_ops = {("vi" if t == "vodafone" else t) for t in named}
    if len(named_ops) == 1 and tokens & _RECHARGE_WORDS \
            and not tokens & _PAYMENT_WORDS:
        op = named[0]
        domains, title, url, snippet = _OPERATOR_OFFICIAL[op]
        other_domains = [d for name, (ds, _t, _u, _s)
                         in _OPERATOR_OFFICIAL.items()
                         if name not in named and name != op
                         for d in ds]
        best, best_rank = None, -99
        for r in results:
            host, path = _host_path(r.get("url", ""))
            if _host_is(host, domains):
                rank = float(r.get("score", 0))
                if "recharge" in path or "plan" in path:
                    rank += 2
                if "recharge" in r.get("title", "").lower() \
                        or "plan" in r.get("title", "").lower():
                    rank += 1
                if "nexa-guide" in r.get("url", ""):
                    rank -= 0.5
                if rank > best_rank:
                    best, best_rank = r, rank
            elif _host_is(host, other_domains):
                r["score"] = round(float(r.get("score", 0)) - 0.6, 4)
            elif _host_is(host, _PAYMENT_HOSTS):
                r["score"] = round(float(r.get("score", 0)) - 0.2, 4)
        rest = [r for r in results if r is not best]
        rest.sort(key=lambda r: (-float(r.get("score", 0)), r["url"]))
        if best is None:
            best = {"title": title, "url": url, "snippet": snippet,
                    "own": True}
        top = max([float(r.get("score", 0)) for r in rest]
                  + [float(best.get("score", 0))])
        best["score"] = round(top + 0.05, 4)
        return [best] + rest

    # --- 2) Generic cricket: asal site upar, junk neeche ---
    if "cricket" in tokens and tokens <= _CRICKET_GENERIC:
        trusted_domains = [d for d, _t, _u, _s in _CRICKET_TRUSTED]
        for r in results:
            host, path = _host_path(r.get("url", ""))
            score = float(r.get("score", 0))
            if _host_is(host, trusted_domains):
                pass  # pin neeche hota hai
            elif any(b in host and not _host_is(host, (d,))
                     for b, d in _CRICKET_FAKE):
                score -= 1.2  # nakli lookalike domain
            elif host in ("duckduckgo.com", "www.bing.com",
                          "bing.com"):
                score -= 1.0  # search-engine redirect page
            elif "/sounds/" in path:
                score -= 0.7  # podcast episode, score page nahi
            elif "wikipedia.org" in host and (
                    "(" in r.get("title", "")
                    or r.get("title", "").lower().endswith(
                        "cricket team")
                    or "stadium" in r.get("title", "").lower()):
                score -= 0.7  # team/stadium/person page
            elif "wikipedia.org" in host:
                score -= 0.15
            elif _host_is(host, tuple(_CRICKET_BOOST)):
                for d, b in _CRICKET_BOOST.items():
                    if _host_is(host, (d,)):
                        score += b
                        break
            elif not str(r.get("snippet", "")).strip():
                score -= 0.3  # khaali snippet wali anjaan site
            r["score"] = round(score, 4)
        pinned, used = [], set()
        for domain, title, url, snippet in _CRICKET_TRUSTED:
            cand = [r for r in results
                    if id(r) not in used
                    and _host_is(_host_path(r.get("url", ""))[0],
                                 (domain,))]
            if cand:
                entry = max(cand, key=lambda r: float(
                    r.get("score", 0)))
            else:
                entry = {"title": title, "url": url,
                         "snippet": snippet, "own": True,
                         "score": 0}
            used.add(id(entry))
            pinned.append(entry)
        rest = [r for r in results if id(r) not in used]
        rest.sort(key=lambda r: (-float(r.get("score", 0)), r["url"]))
        top = max([float(r.get("score", 0)) for r in rest]
                  + [float(r.get("score", 0)) for r in pinned])
        for i, entry in enumerate(pinned):
            entry["score"] = round(top + 0.04 - i * 0.01, 4)
        return pinned + rest

    return results


# ---- Exact-naam (entity) ranking, Chrome jaisa (2026-12-28) ----
# User: "bank of india search karo to jitni bhi website sirf
# bank of india ki, agar website na rahe dusre bank ki show ho"
# aur "spelling miss ho phir bhi sahi list aaye".
# Pehle phrase-boost substring par tha: "Central Bank of India",
# "Imperial Bank of India", "Reserve Bank of India" ke title me
# "bank of india" chhupa tha, isliye dusre bank upar aa jate the
# aur asal Bank of India ki official site 9ve number par thi.
# Ab tarteeb tier se hai:
#   0 = official site (host ka naam hi query hai: bankofindia.*)
#   1 = title bilkul wahi naam (Bank of India - Wikipedia)
#   2 = title usi naam se shuru / About Bank of India
#   3 = khabar/page usi ke baare me (title me poora naam)
#   4 = baaki sab (dusre bank bhi) purani tarteeb me neeche
# Naam ke aage ek aur naam jud kar bana lamba naam (Central/
# Reserve/State Bank of India) tier 3 nahi, tier 4 hai.
# Spelling galat ho to brain ka corrected_query hi naam hai
# (bank of inda -> bank of india), isliye wahi list aati hai.
# Sirf tab lagta hai jab asal exact naam wala result maujood ho;
# na ho to list bilkul waisi ki waisi (dusre bank dikhenge).
_ENTITY_STRIP = {"official", "website", "site", "online", "login",
                 "app", "near", "me", "branch", "branches",
                 "customer", "care", "contact", "number", "home",
                 "page"}
_ENTITY_GENERIC_PREFIX = {"about", "home", "online", "official",
                          "website", "login", "internet",
                          "personal", "the", "a", "an", "after",
                          "before", "news", "latest", "welcome",
                          "my", "our", "your"}


def _entity_phrase_tokens(q: str, brain: dict | None) -> list:
    src = ""
    if brain:
        src = brain.get("corrected_query") or ""
    toks = tokenize(src or q)
    # "bank of india login" / "official bank of india" me bhi
    # asal naam wahi hai; kinare ke aam shabd hatao.
    strip = _ENTITY_STRIP
    while len(toks) > 2 and toks[0] in strip:
        toks = toks[1:]
    while len(toks) > 2 and toks[-1] in strip:
        toks = toks[:-1]
    return toks


# ---- Band ho chuki official site -> nayi official site ----
# 2026-12-28 user: "centralbankofindia.co.in logo kyun nhi
# aata website khul nhi rahi", phir unionbankofindia.co.in.
# Jad: RBI ke .bank.in migration ke baad purane .co.in domain
# band/block hain (server se connection disconnect/timeout,
# Google/DDG favicon 404) — index me purana address tha isliye
# card khulta nahi tha aur logo letter badge aata tha. Nayi
# official site .bank.in hai; purana result wahi bhej do.
_MOVED_OFFICIAL = {
    "centralbankofindia.co.in": (
        "Central Bank of India",
        "https://www.centralbankofindia.bank.in/",
        "Central Bank of India official website - account, "
        "loan, card aur net banking."),
    "unionbankofindia.co.in": (
        "Union Bank of India",
        "https://www.unionbankofindia.bank.in/",
        "Union Bank of India official website - account, "
        "loan, card aur net banking."),
    "bankofindia.co.in": (
        "Bank of India",
        "https://bankofindia.bank.in/",
        "Bank of India official website - account, loan, "
        "card aur net banking."),
    # 2026-12-28 dopahar check (subah ka wada): sbi.co.in bhi
    # .bank.in par chala gaya, purana address 404/migration
    # deta hai; soda-pdf.com asal site hai hi nahi (domain
    # resolve nahi hota, logo timeout), asal Soda PDF
    # sodapdf.com hai. Case Converter pehle se sahi tha.
    "sbi.co.in": (
        "State Bank of India",
        "https://sbi.bank.in/",
        "State Bank of India official website - account, "
        "loan, card aur net banking."),
    "soda-pdf.com": (
        "Soda PDF",
        "https://www.sodapdf.com/",
        "Soda PDF - online PDF converter aur editor."),
    # 2026-12-28 shaam check: NTES ka asal tool root par nahi,
    # /mntes/ par hai; root khaali/band jaisa khulta tha.
    "enquiry.indianrail.gov.in": (
        "NTES Train Enquiry",
        "https://enquiry.indianrail.gov.in/mntes/",
        "NTES - train kahan hai live status sarkari."),
    # 2026-12-29 live probe: zeenews.india.com 403 deta hai,
    # snippet khaali aata tha; asal English site
    # english.zeenews.com hai (200). Index chhuye bina wahi
    # bhej do; english wala result pehle se ho to ye wala
    # duplicate hat jayega.
    "zeenews.india.com": (
        "Zee News English",
        "https://english.zeenews.com/",
        "Zee News English - latest news, breaking news, "
        "India news aur world news."),
}


def _rewrite_moved_official(results: list) -> list:
    if not results:
        return results
    out = []
    seen_new = {str(r.get("url", "")).rstrip("/") + "/"
                for r in results}
    for r in results:
        host, path = _host_path(str(r.get("url", "")))
        moved = _MOVED_OFFICIAL.get(host.removeprefix("www."))
        if moved and host.removeprefix("www.") == "sbi.co.in" \
                and path.startswith("/web/"):
            # SBI ke andar ke page (careers/loans) naye domain
            # par wahi path par hain; purana path band hai.
            r = dict(r)
            r["url"] = "https://sbi.bank.in" + path
        elif moved and path.rstrip("/") in ("", "/en", "/english",
                                           "/hindi", "/home",
                                           "/index.html",
                                           "/index.aspx"):
            title, url, snippet = moved
            if url in seen_new:
                continue
            seen_new.add(url)
            r = dict(r)
            r["title"], r["url"], r["snippet"] = title, url, snippet
        out.append(r)
    return out


# Naam ke baad juda hua hissa sirf aam shabd ho tabhi wo site
# usi naam ki official mani jayegi (zeenewsindia, bankofindia
# +bankin). Asal shabd juda ho (kingarthur+BAKING aata site)
# to wo doosri entity hai, tier-0 nahi — 2026-12-29 live probe
# me "king arthur" par aata site #1 aa gayi thi.
_ENTITY_GENERIC_SUFFIX = {
    "news", "official", "india", "online", "app", "tv", "live",
    "hindi", "english", "bank", "home", "web", "site",
    "com", "in", "co", "coin", "org", "net", "sa", "pk", "uk",
    "couk", "gov", "govin", "nic", "nicin", "ac", "acin",
    "bankin", "comsa", "compk",
}


def _entity_host_is_exact(label: str, host_flat: str,
                          concat: str) -> bool:
    if label == concat:
        return True
    for cand in (label, host_flat):
        if cand.startswith(concat):
            rem = cand[len(concat):]
            if rem in _ENTITY_GENERIC_SUFFIX:
                return True
    return False


def _apply_single_token_ranking(results: list, tok: str) -> list:
    # Ek-shabd query (wikipedia, enquiry, hotstar): exact
    # host-label wali asal site sab se upar. Pehle entity
    # ranking sirf 2-5 shabd par chalti thi, isliye
    # "wikipedia" par ar/de home aur random article upar the,
    # en.wikipedia.org home top-6 me hi nahi tha.
    # "enquiry" par khabar (snippet-only match) #1 thi aur
    # NTES (host me hi enquiry) #2 — host/title me exact
    # shabd wala snippet-only se upar.
    # Bachaav: title-token wala tier sirf tab jab #1 ka match
    # snippet-only ho AUR kisi result ke host me exact shabd
    # ho; warna cricket/pdf jaisi sahi list nahi chhedte.
    if len(tok) < 3:
        return results
    info = []
    for pos, r in enumerate(results):
        host, path = _host_path(str(r.get("url", "")))
        label = _registrable_domain(host).split(".")[0]
        parts = [p for p in host.split(".") if p]
        title_toks = tokenize(str(r.get("title", "")))
        info.append((pos, r, host, path, label, parts,
                     title_toks))
    # Sirf wahi label-exact asal site mani jayegi jiske title
    # ki shuruaat bhi usi shabd se ho (Wikipedia English,
    # Hotstar). "cricket" par cricket.com.au ka title
    # "Home | cricket.com.au" hai — wo topic hai, brand
    # nahi; use #1 karne se IPL/Cricbuzz neeche chale gaye
    # the (live check 2026-12-29), isliye wo tier-0 nahi.
    def _home_sub(host, path, parts):
        root = path in ("", "/")
        if root and host in (tok + ".org", tok + ".com",
                             "en." + tok + ".org",
                             "en." + tok + ".com",
                             "www." + tok + ".org",
                             "www." + tok + ".com"):
            return 0
        if root and parts and parts[0] in ("en", "www"):
            return 1
        if not root and parts and parts[0] in ("en", "www"):
            return 2
        if root:
            return 3
        return 4

    label_exact = [x for x in info if x[4] == tok
                   and x[6] and x[6][0] == tok]
    # Ek hi asal home tier-0: baaki subdomain/article apni
    # purani jagah rahen, warna hotstar ke live/pay/help
    # subdomain top bhar dete hain (live check 2026-12-29).
    best_home = (min(label_exact,
                     key=lambda x: (_home_sub(x[2], x[3], x[5]),
                                    x[0]))
                 if label_exact else None)
    host_exact = [x for x in info if tok in x[5]]
    first = info[0]
    first_weak = (tok not in first[6] and tok not in first[5]
                  and first[4] != tok)
    title_tier = bool(len(tok) >= 5 and first_weak
                      and host_exact)
    if not best_home and not title_tier:
        return results
    tiered = []
    for pos, r, host, path, label, parts, title_toks in info:
        if best_home is not None and pos == best_home[0]:
            tiered.append((0, 0, pos, r))
        elif title_tier and tok in parts:
            tiered.append((1, 0, pos, r))
        elif title_tier and tok in title_toks:
            tiered.append((2, 0, pos, r))
        else:
            tiered.append((3, 0, pos, r))
    tiered.sort(key=lambda x: (x[0], x[1], x[2]))
    return [r for _t, _s, _p, r in tiered]


def _apply_exact_entity_ranking(results: list, q: str,
                                brain: dict | None = None) -> list:
    results = _rewrite_moved_official(results)
    if not results or len(results) < 3:
        return results
    if brain:
        if brain.get("recommend_sites") or brain.get("is_question"):
            return results
        if "near_me" in (brain.get("intents") or []):
            return results
    toks = _entity_phrase_tokens(q, brain)
    if len(toks) == 1:
        return _apply_single_token_ranking(results, toks[0])
    if not (2 <= len(toks) <= 5):
        return results
    if toks[0] in ("best", "top", "how", "what", "why", "when",
                   "where", "who", "near", "cheap", "free"):
        return results
    concat = "".join(toks)
    if len(concat) < 6:
        return results
    n = len(toks)
    tiered = []
    exact_found = False
    for pos, r in enumerate(results):
        title = str(r.get("title", ""))
        host, path = _host_path(str(r.get("url", "")))
        label = _registrable_domain(host).split(".")[0]
        host_flat = re.sub(r"[^a-z0-9]", "", host)
        tier, sub = 4, 0
        _generic_tail = {"university", "college", "school",
                         "hospital", "institute", "delhi",
                         "india", "online", "official",
                         "website", "login", "app", "home"}
        if label == toks[0] and len(toks[0]) >= 4 and \
                all(t in _generic_tail for t in toks[1:]):
            # alfaisal.edu "alfaisal university" par, aiims.edu
            # "aiims delhi" par — asal site hi hai, title me
            # doosra shabd na ho tab bhi sabse upar
            tier = 0
            sub = 0 if path in ("", "/") else 1
        elif _entity_host_is_exact(label, host_flat, concat):
            tier = 0
            # Official site ka home page pehle, andar ke page baad me
            sub = 0 if path in ("", "/") else 1
        else:
            segments = [tokenize(s) for s in
                        re.split(r"[|\-–—:;•/()\[\]]", title)]
            segments = [s for s in segments if s]
            ttoks = tokenize(title)
            if ttoks == toks or any(s == toks for s in segments):
                tier = 1
                sub = 0 if "wikipedia.org" not in host else 1
            elif any(s[:n] == toks for s in segments):
                tier = 2
            else:
                # Poora naam title me kahan hai, aur usse pehle
                # koi aur naam to nahi juda (Central Bank of India)
                about = False
                for s in segments:
                    for i in range(len(s) - n + 1):
                        if s[i:i + n] != toks:
                            continue
                        if i == 0:
                            about = True
                        elif s[i - 1] in _ENTITY_GENERIC_PREFIX \
                                and i <= 2:
                            # "About Bank of India" haan, lekin
                            # "Chairpersons of the State Bank of
                            # India" us bank ki apni site nahi hai
                            about = True
                        elif i + n < len(s):
                            # Naam beech me hai, khabar usi ke
                            # baare me hai (SBI, Axis, Bank Of
                            # India Among Banks...)
                            about = True
                        # Naam segment ke aakhir me aur pehle ek
                        # aur naam = doosri entity (tier 4)
                if about:
                    tier = 3
                elif concat in host_flat:
                    tier = 3
                    sub = 1
        if tier <= 1:
            exact_found = True
        tiered.append((tier, sub, pos, r))
    if not exact_found:
        return results
    # Tier ke andar purani (score wali) tarteeb barkarar
    tiered.sort(key=lambda x: (x[0], x[1], x[2]))
    return [r for _t, _s, _p, r in tiered]


def save_live_pages(items):
    url_base, token = _redis_env()
    valid = []
    if not isinstance(items, list):
        return valid
    for it in items[:50]:
        if not isinstance(it, dict):
            continue
        url = str(it.get("url", "")).strip()
        title = str(it.get("title", "")).strip()[:200]
        snippet = str(it.get("snippet", "")).strip()[:500]
        if url.startswith("http") and title:
            valid.append({"title": title, "url": url,
                          "snippet": snippet})
    if not valid or not url_base or not token:
        return valid
    try:
        # Quota bachao: pehle ek HMGET se dekho kaun naya hai,
        # phir ek hi multi-field HSET + ek ZADD + trim. Pehle har
        # page par alag HSET jaata tha (15 page = 15+ command) aur
        # pehle se maujood page bhi dobara write hota tha.
        data = _redis_pipeline(
            [["HMGET", "nexa_live_pages"]
             + [v["url"] for v in valid]], timeout=5)
        if not isinstance(data, list) or not data:
            return valid
        raws = data[0].get("result") or []
        if len(raws) < len(valid):
            raws = list(raws) + [None] * (len(valid) - len(raws))
        fresh, to_write = [], []
        for v, raw in zip(valid, raws):
            if raw is None:
                fresh.append(v)
                to_write.append(v)
                continue
            try:
                old = json.loads(raw)
            except Exception:
                old = {}
            if (str(old.get("title", "")) != v["title"]
                    or str(old.get("snippet", ""))
                    != v["snippet"]):
                to_write.append(v)
        cmds = []
        if to_write:
            hset = ["HSET", "nexa_live_pages"]
            for v in to_write:
                hset += [v["url"], json.dumps(v)]
            cmds.append(hset)
        if fresh:
            now = _time.time()
            zadd = ["ZADD", "nexa_recent"]
            for i, v in enumerate(fresh):
                zadd += [now + i / 1000.0, v["url"]]
            cmds.append(zadd)
            cmds.append(["ZREMRANGEBYRANK", "nexa_recent",
                         0, -501])
        resp = _redis_pipeline(cmds, timeout=5) if cmds else []
        if not isinstance(resp, list):
            return valid
        # Cache yahin mila do: agli search par 23k page ki HVALS
        # dobara laana quota/bandwidth dono khata tha.
        if _live_cache["pages"] and \
                _live_cache.get("source") == "redis":
            by_url = {v.get("url"): v
                      for v in _live_cache["pages"]}
            for v in valid:
                by_url[v["url"]] = v
            _live_cache["pages"] = list(by_url.values())
            _live_cache["at"] = _time.time()
            _live_cache["ttl"] = 3600.0
            _live_cache["source"] = "redis"
            try:
                _build_live_processed(_live_cache["pages"])
            except Exception:
                pass
    except Exception:
        pass
    return valid

def get_recent_pages(limit: int = 5) -> list:
    """Sabse naye add hue page, naye se purane ki taraf.
    Record lagne se pehle ke page isme nahi hain."""
    limit = max(1, min(int(limit or 5), 50))
    url_base, token = _redis_env()
    if not url_base or not token:
        return []
    try:
        data = _redis_pipeline(
            [["ZREVRANGE", "nexa_recent", 0, limit - 1,
              "WITHSCORES"]], timeout=5)
        flat = []
        if isinstance(data, list) and data:
            flat = data[0].get("result") or []
        pairs = []
        for i in range(0, len(flat) - 1, 2):
            try:
                pairs.append((str(flat[i]), float(flat[i + 1])))
            except Exception:
                continue
        if not pairs:
            return []
        data = _redis_pipeline(
            [["HMGET", "nexa_live_pages"]
             + [u for u, _ in pairs]], timeout=5)
        raws = []
        if isinstance(data, list) and data:
            raws = data[0].get("result") or []
        out = []
        for (url, ts), raw in zip(pairs, raws):
            title = ""
            try:
                title = str(json.loads(raw).get("title", ""))
            except Exception:
                pass
            out.append({"title": title, "url": url,
                        "added_at": int(ts)})
        return out
    except Exception:
        return []


_live_refreshing = {"on": False}
import threading as _live_threading
_live_fetch_lock = _live_threading.Lock()


def _start_live_refresh():
    """Live pages + processed index peeche se garam karo.
    Single-flight: ek samay par ek hi refresh thread."""
    if _live_refreshing["on"]:
        return
    if _time.time() - _live_refreshing.get("at", 0.0) < 30:
        return
    _live_refreshing["on"] = True
    _live_refreshing["at"] = _time.time()
    import threading as _th

    def _refresh():
        try:
            _live_cache["at"] = 0.0
            pages = _fetch_live_pages()
            _build_live_processed(pages)
        except Exception:
            pass
        finally:
            _live_refreshing["on"] = False
    _th.Thread(target=_refresh, daemon=True).start()


def get_live_pages(blocking: bool = True):
    now = _time.time()
    if now - _live_cache["at"] < _live_cache.get("ttl", 3600.0):
        return _live_cache["pages"]
    if _live_cache["pages"] and _live_cache.get("source") == "redis":
        # Purana data turant do, peeche se fresh lao (search ruke nahi)
        _start_live_refresh()
        return _live_cache["pages"]
    if not blocking:
        # Cold instance: background refresh thread serverless par
        # response ke baad marr sakta hai (2027-01-02 live_pages=0
        # wala jhootha drop yahi tha) — isliye khaali cache kabhi
        # mat do: backup snapshot turant seed karo, refresh peeche
        # se Redis wala asli data la dega; na aaye to ttl ke baad
        # agli blocking call khud fetch karegi (neeche).
        if not _live_cache["pages"]:
            seed = _load_backup_live_pages()
            if seed:
                _live_cache["pages"] = seed
                _live_cache["source"] = "backup"
                _live_cache["ttl"] = 300.0
                _live_cache["at"] = now
        _start_live_refresh()
        return _live_cache["pages"]
    # Single-flight: health/count jaise caller sahi ginati ke liye
    # ruk sakte hain; HVALS fetch sirf ek baar ho.
    with _live_fetch_lock:
        if _time.time() - _live_cache["at"] < \
                _live_cache.get("ttl", 3600.0):
            return _live_cache["pages"]
        pages = _fetch_live_pages()
        _build_live_processed(pages)
        return pages


def _fetch_live_pages():
    now = _time.time()
    url_base, token = _redis_env()
    pages = []
    if url_base and token:
        try:
            data = _redis_pipeline(
                [["HVALS", "nexa_live_pages"]], timeout=5)
            raws = []
            if isinstance(data, list) and data:
                raws = data[0].get("result") or []
            for raw in raws:
                try:
                    pages.append(json.loads(raw))
                except Exception:
                    pass
        except Exception:
            pages = []
    if pages:
        _live_cache["source"] = "redis"
        _live_cache["ttl"] = 3600.0
    else:
        # Redis down/quota: backup snapshot se page wapas lao,
        # count/search me page khoye hue na dikhein. 5 minute
        # baad Redis phir try hoga (circuit breaker ke saath).
        pages = _live_cache["pages"] or _load_backup_live_pages()
        _live_cache["source"] = "backup" if pages else "none"
        _live_cache["ttl"] = 300.0
    _live_cache["at"] = now
    _live_cache["pages"] = pages
    return pages

_live_processed = {"src": None, "items": [], "word_idx": {},
                   "trigram": {}, "vocab": [], "host_idx": {}}


def _build_live_processed(pages):
    """Live pages ka tayyar roop banao aur atomically swap karo.
    Ye ~0.7s ka kaam hai (22k page): search path me kabhi nahi,
    sirf background refresh / blocking health path me chalta hai,
    warna har 60s refresh ke baad ek search slow padti thi."""
    if _live_processed["src"] is pages:
        return _live_processed["items"]
    items = []
    for v in pages:
        url = v.get("url", "")
        if not url or url in _DEAD_URLS:
            continue
        title = v.get("title", "")
        snippet = v.get("snippet", "")
        host, path = _host_path(url)
        hay = (title + " " + snippet).lower()
        items.append({
            "title": title, "url": url, "snippet": snippet,
            "title_lower": title.lower(),
            "hay": hay,
            "hay_words": set(re.findall(r"[a-z0-9]+", hay)),
            "host": host, "path": path,
            "stem": host.split(".")[0],
            "norm_key": host + path.rstrip("/"),
        })
    items.sort(key=lambda v: v["url"])  # tie par order hamesha ek jaisa
    # Inverted index: har search me 6k+ live pages scan nahi,
    # sirf token se match hone wale candidates score hote hain.
    word_idx: dict = {}
    host_idx: dict = {}
    for idx, v in enumerate(items):
        for w in v["hay_words"]:
            word_idx.setdefault(w, []).append(idx)
        host_idx.setdefault(v["host"], []).append(idx)
    trigram: dict = {}
    for w in word_idx:
        for j in range(len(w) - 2):
            trigram.setdefault(w[j:j + 3], []).append(w)
    _live_processed.update(src=pages, items=items, word_idx=word_idx,
                           trigram=trigram, vocab=list(word_idx),
                           host_idx=host_idx)
    return items


def get_live_processed():
    """Search path: kabhi block nahi. Live data tayyar ho to wahi,
    warna purana/empty processed turant do aur background me
    fetch+build shuru kar do (agli search se live jud jayega)."""
    pages = get_live_pages(blocking=False)
    if _live_processed["src"] is not pages:
        _start_live_refresh()
    return _live_processed["items"]


def _live_candidates(tokens, qhost=""):
    """Live items jinme koi token substring ke roop me hai
    (purani scan wali hi shart), plus domain-match wale."""
    items = _live_processed["items"]
    if not items:
        return items
    word_idx = _live_processed["word_idx"]
    trigram = _live_processed["trigram"]
    vocab = _live_processed["vocab"]
    cand: set = set()
    for t in tokens:
        if len(t) >= 3:
            words = [w for w in trigram.get(t[:3], ()) if t in w]
        else:
            words = [w for w in vocab if t in w]
        for w in words:
            cand.update(word_idx[w])
    if qhost:
        cand.update(_live_processed["host_idx"].get(qhost, ()))
    if len(cand) >= len(items):
        return items
    return [items[i] for i in sorted(cand)]


def live_count():
    static_urls = _static_url_set or {d["url"] for d in docs}
    return sum(1 for v in get_live_pages()
               if v.get("url") not in static_urls)

@app.on_event("startup")
def startup() -> None:
    load_index()
    try:
        _maybe_prewarm_bg()
    except Exception:
        pass


@app.get("/privacy", response_class=HTMLResponse)
def privacy_policy():
    """NEXA BROWSER / NEXA SEARCH public privacy policy (Play Store)."""
    return """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NEXA BROWSER Privacy Policy</title>
<style>body{font-family:system-ui,Arial,sans-serif;max-width:760px;margin:0 auto;padding:24px 18px;line-height:1.6;color:#1a1a2e}h1{color:#6d28d9}h2{margin-top:28px}</style>
</head><body>
<h1>NEXA BROWSER Privacy Policy</h1>
<p>Last updated: 27 December 2026. NEXA BROWSER and NEXA SEARCH are made by Zindagi. Contact: ansariatequrrahman@gmail.com</p>
<h2>What stays on your phone</h2>
<p>Browsing history, bookmarks, saved passwords, downloads and files made with the built-in PDF/photo tools stay on your phone. Passwords are stored encrypted on the device. Tool files are created offline and are not uploaded.</p>
<h2>What is sent to the NEXA SEARCH server</h2>
<p>Your search words are sent to the NEXA SEARCH server so it can return results; the server can also see your IP address and app version. While you type in normal mode, typed words are sent for suggestions. In normal mode, result clicks are counted so popular results can rank better. Site logos are requested from the NEXA server and may fall back to Google or the website itself.</p>
<h2>Outside services</h2>
<p>Some results and cards come from outside services such as DuckDuckGo, Bing and Wikipedia. Weather searches send the city name to Open-Meteo. Info cards may ask Wikipedia about the topic. If you use Translate, the page address is sent to Google Translate. Websites you open can see your visit and IP address, like in any browser.</p>
<h2>Location</h2>
<p>NEXA BROWSER asks only for approximate (coarse) location, never precise GPS location. It is used only when you allow it, for near-me and weather results, and is sent to the NEXA SEARCH server for that search.</p>
<h2>Nexa AI</h2>
<p>Questions, photos or files you choose to send to Nexa AI go to the NEXA server and are shared with its AI providers so they can answer. Do not send anything you do not want processed by those providers.</p>
<h2>Incognito mode</h2>
<p>In incognito mode, history and searches are not saved on the phone, typed suggestions and click learning are off, and incognito downloads are removed when the last incognito tab closes. Your search still goes to the NEXA SEARCH server and websites can still see your visit and IP address. First-party cookies are shared with normal tabs; closing the last incognito tab clears all cookies, which also signs out normal tabs.</p>
<h2>Ads and tracking</h2>
<p>NEXA BROWSER contains no advertising or analytics SDKs and does not sell your data.</p>
<h2>Feedback</h2>
<p>Feedback is sent only when you write and send the email yourself.</p>
<h2>Changes</h2>
<p>If this policy changes, the updated version will be published on this page.</p>
</body></html>"""

@app.get("/")
def home():
    return {
        "name": "NEXA SEARCH API",
        "indexed_pages": len(docs) + live_count(),
        "semantic": embedder is not None,
        "try": "/search?q=pakistan+cricket",
    }


_FAVICON_CACHE = {}

# Kuch bank site band/block hain: Google/DDG favicon 404,
# site khud server ko disconnect/timeout karti hai, isliye
# letter badge aata tha (Central/Union Bank, 2026-12-28).
# Unka asal logo Wikimedia se; dusra number = chaudi logo
# photo me left wala nishan kitna hissa hai (gole me wahi
# bada dikhega, poora naam chhota pad jata hai).
_LOGO_OVERRIDES = {
    "centralbankofindia.co.in": (
        "https://thumb.wikimedia.org/wikipedia/en/thumb/0/06/"
        "Central_Bank_of_India.svg/"
        "250px-Central_Bank_of_India.svg.png", 0.24),
    "centralbankofindia.bank.in": (
        "https://thumb.wikimedia.org/wikipedia/en/thumb/0/06/"
        "Central_Bank_of_India.svg/"
        "250px-Central_Bank_of_India.svg.png", 0.24),
    "unionbankofindia.co.in": (
        "https://thumb.wikimedia.org/wikipedia/commons/thumb/"
        "d/d0/Union_Bank_of_India_Logo.svg/"
        "250px-Union_Bank_of_India_Logo.svg.png", 0.25),
    "unionbankofindia.bank.in": (
        "https://thumb.wikimedia.org/wikipedia/commons/thumb/"
        "d/d0/Union_Bank_of_India_Logo.svg/"
        "250px-Union_Bank_of_India_Logo.svg.png", 0.25),
    # IRCTC bot-block (Akamai 403), Google/DDG favicon nahi —
    # letter badge aata tha (2026-12-28 user check).
    "irctc.co.in": (
        "https://thumb.wikimedia.org/wikipedia/en/thumb/4/45/"
        "IRCTC_Logo.svg/250px-IRCTC_Logo.svg.png", 0),
    # 2026-12-28 shaam check: dono par letter badge aata tha
    # (Google/DDG favicon 404). NTES ke liye Indian Railways
    # sarkari nishan, WhereIsMyTrain ka asal logo uski apni
    # site ke /static/img/wimt-logo.png par hai (homepage me
    # <link rel=icon> hai hi nahi, isliye phase-3 miss karta tha).
    "enquiry.indianrail.gov.in": (
        "https://www.google.com/s2/favicons?"
        "domain=indianrailways.gov.in&sz=128", 0),
    "indianrail.gov.in": (
        "https://www.google.com/s2/favicons?"
        "domain=indianrailways.gov.in&sz=128", 0),
    "whereismytrain.in": (
        "https://whereismytrain.in/static/img/wimt-logo.png", 0),
}


@app.get("/favicon")
def favicon_route(host: str = Query(..., min_length=3, max_length=253)):
    """Har website ka logo: site favicon -> www/parent domain ->
    Google favicon service -> letter badge SVG. Hamesha image
    return, kabhi khaali nahi. v13.69: sab candidates parallel
    (pehle ek-ek karke 15s+ lagta tha, logo gayab lagta tha;
    MX Player/JioTV ka /favicon.ico HTML deta hai, asal logo
    Google service se milta hai)."""
    import urllib.request as _ur
    from concurrent.futures import (ThreadPoolExecutor as _Pool,
                                    as_completed as _done)
    from fastapi.responses import Response as _Resp
    h = host.strip().lower().split("/")[0].split(":")[0]
    if not re.fullmatch(r"[a-z0-9.-]+", h) or "." not in h \
            or h.startswith(".") or ".." in h:
        h = "example.com"
    bare = h[4:] if h.startswith("www.") else h
    reg = _registrable_domain(h)
    domains = list(dict.fromkeys([h, "www." + bare, bare, reg]))
    # Fast phase (2026-12-26, user: logo slow): pehle sirf 6
    # sabse kaam ke address parallel — pehle 22+ address har
    # logo par jaate the, phone par 15 logo = 300+ request.
    # Google sz=128: bada saaf logo (YouTube jaisa chhota nahi).
    fast = list(dict.fromkeys([
        f"https://www.google.com/s2/favicons?domain={bare}&sz=128",
        f"https://www.google.com/s2/favicons?domain=www.{bare}&sz=128",
        f"https://{h}/favicon.ico",
        f"https://{reg}/favicon.ico",
        f"https://{reg}/apple-touch-icon.png",
        f"https://{reg}/android-chrome-192x192.png"]))
    cands = []
    for d in domains:
        cands += [f"https://{d}/favicon.png",
                  f"https://{d}/favicon.svg",
                  f"https://{d}/apple-touch-icon.png",
                  f"https://{d}/apple-touch-icon-precomposed.png",
                  f"https://{d}/android-chrome-192x192.png",
                  f"https://{d}/favicon.ico"]
    cands.append(f"https://icons.duckduckgo.com/ip3/{bare}.ico")
    cands.append(f"https://icons.duckduckgo.com/ip3/www.{bare}.ico")
    cands = [c for c in dict.fromkeys(cands) if c not in fast]

    def _fetch(url, timeout=2, ua=None):
        try:
            req = _ur.Request(url, headers={
                "User-Agent": ua or
                "Mozilla/5.0 (Linux; Android 13) "
                "AppleWebKit/537.36 Chrome/120 Safari/537.36"})
            with _ur.urlopen(req, timeout=timeout) as r:
                if r.status != 200:
                    return None
                data = r.read(120_000)
                ctype = (r.headers.get("Content-Type") or "").lower()
            # 1x1 transparent (faviconkit/yandex) size<=100 se
            # reject; SVG/WebP bhi asal logo ho sakta hai.
            if len(data) > 100 and ("image" in ctype or
                    data[:4] in (b"\x00\x00\x01\x00", b"\x89PNG",
                                 b"\xff\xd8\xff\xe0", b"GIF8",
                                 b"RIFF") or
                    b"<svg" in data[:300].lower()):
                if "image" not in ctype:
                    ctype = ("image/svg+xml"
                             if b"<svg" in data[:300].lower()
                             else "image/x-icon")
                return (data, ctype)
        except Exception:
            pass
        return None

    def _normalize(got, crop_left=0):
        # v13.90 logo fix (user video): kuch favicon safed/
        # transparent hote hain (TechCrunch) — pale circle par
        # blank dikhte the; kuch ICO kheenche hue dikhte the.
        # Har logo 64x64 PNG: aspect sahi, safed logo ke peeche
        # dark bg, baaki ke peeche safed bg — har website ka
        # logo saaf dikhe. SVG waisa hi (vector saaf hai).
        data, ctype = got
        if "svg" in ctype or b"<svg" in data[:300].lower():
            return got
        try:
            import io as _io
            from PIL import Image as _Im
            im = _Im.open(_io.BytesIO(data))
            if getattr(im, "n_frames", 1) > 1:
                im.seek(0)
            im = im.convert("RGBA")
            if crop_left:
                im = im.crop((0, 0, max(8, int(
                    im.width * crop_left)), im.height))
            if max(im.width, im.height) > 128:
                im.thumbnail((128, 128), _Im.LANCZOS)
            alpha = im.getchannel("A")
            bbox = alpha.getbbox()
            if not bbox:
                return None
            opaque = sum(1 for a in alpha.getdata() if a > 200)
            if opaque < max(4, im.width * im.height * 0.003):
                return None
            px = [p for p in im.getdata() if p[3] > 200]
            light = sum(1 for r, g, b, a in px
                        if (0.299 * r + 0.587 * g + 0.114 * b) > 215)
            dark_bg = px and light / len(px) > 0.8
            bg = (17, 24, 39, 255) if dark_bg else (255, 255, 255, 255)
            canvas = _Im.new("RGBA", (64, 64), bg)
            full = (opaque > im.width * im.height * 0.95
                    and abs(im.width - im.height) <= 2)
            icon = im if full else im.crop(bbox)
            box = 64 if full else 52
            # thumbnail sirf chhota karta tha — 16px wala
            # YouTube logo 64 ke canvas me tiny reh jata tha.
            # Ab box tak bada bhi hoga, aspect sahi rakh kar.
            scale = min(box / icon.width, box / icon.height)
            icon = icon.resize(
                (max(1, round(icon.width * scale)),
                 max(1, round(icon.height * scale))),
                _Im.LANCZOS)
            canvas.alpha_composite(
                icon, ((64 - icon.width) // 2,
                       (64 - icon.height) // 2))
            out = _io.BytesIO()
            canvas.convert("RGB").save(out, "PNG")
            return (out.getvalue(), "image/png")
        except Exception:
            return got

    def _homepage_icons():
        # Kuch site (IRCTC, Archana Kitchen, WhereIsMyTrain)
        # /favicon.ico par 403/HTML deti hain aur Google/DDG
        # par bhi logo nahi — asal logo homepage ke
        # <link rel="icon"> me hota hai, wahi nikalo.
        from urllib.parse import urljoin as _join
        found = []
        for base in (f"https://www.{bare}/", f"https://{bare}/"):
            try:
                req = _ur.Request(base, headers={
                    "User-Agent": "Mozilla/5.0 (Linux; Android 13) "
                                  "AppleWebKit/537.36 Chrome/120 "
                                  "Safari/537.36"})
                with _ur.urlopen(req, timeout=2) as r:
                    if r.status != 200:
                        continue
                    html = r.read(300_000).decode("utf-8", "ignore")
                for tag in re.findall(r"<link[^>]+>", html, re.I):
                    if "icon" not in tag.lower():
                        continue
                    m = re.search(r'href=["\']([^"\']+)["\']',
                                  tag, re.I)
                    if m:
                        found.append(_join(base, m.group(1)))
                if found:
                    break
            except Exception:
                continue
        return found[:6]

    # v13.70: memory cache (warm instance par 0ms) + race —
    # pehla sahi logo milte hi return, sabse dheeme candidate
    # ka intezaar nahi (pool.map sab ka wait karta tha).
    cached = _FAVICON_CACHE.get(bare)
    if cached:
        data, ctype = cached
        return _Resp(content=data,
                     media_type=ctype.split(";")[0]
                     if "image" in ctype else "image/x-icon",
                     headers={"Cache-Control":
                              "public, max-age=86400, "
                              "s-maxage=604800, "
                              "stale-while-revalidate=86400",
                              "Vercel-CDN-Cache-Control":
                              "public, s-maxage=604800, "
                              "stale-while-revalidate=86400"})
    def _ok(got):
        data, ctype = got
        if len(_FAVICON_CACHE) < 500:
            _FAVICON_CACHE[bare] = got
        return _Resp(content=data,
                     media_type=ctype.split(";")[0]
                     if "image" in ctype else "image/x-icon",
                     headers={"Cache-Control":
                              "public, max-age=86400, "
                              "s-maxage=604800, "
                              "stale-while-revalidate=86400",
                              "Vercel-CDN-Cache-Control":
                              "public, s-maxage=604800, "
                              "stale-while-revalidate=86400"})

    def _race(urls, timeout, fetch_timeout=2):
        pool = _Pool(max_workers=8)
        try:
            for fut in _done(
                    [pool.submit(_fetch, u, fetch_timeout)
                     for u in urls], timeout=timeout):
                got = fut.result()
                if got:
                    got = _normalize(got)
                    if got:
                        return got
        except Exception:
            pass
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return None

    override = _LOGO_OVERRIDES.get(bare)
    if override:
        # Wikimedia aam browser UA par 429 deta hai; apna naam
        # wala UA uski robot policy ke hisab se sahi hai.
        got = _fetch(override[0], timeout=4,
                     ua="NexaSearch/1.0 "
                        "(https://nexa-search-zeta.vercel.app)")
        if got:
            got = _normalize(got, crop_left=override[1])
            if got:
                return _ok(got)
    got = _race(fast, timeout=3, fetch_timeout=2.5)
    if got:
        return _ok(got)
    got = _race(cands, timeout=3)
    if got:
        return _ok(got)
    # Phase 3: homepage <link rel=icon> se asal logo path.
    got = _race(_homepage_icons(), timeout=4, fetch_timeout=2.5)
    if got:
        return _ok(got)
    # NOTE: icon.horse test kiya — asal logo nahi, grey letter
    # deta hai aur ~10s leta hai, isliye NAHI lagaya. Bot-block
    # wali site (IRCTC jaisi) ka asal logo kahin se nahi milta,
    # wahan apna rang wala letter badge hi sahi hai.
    letter = (bare[0] if bare else "N").upper()
    hue = sum(ord(c) for c in bare) % 360
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='64' "
           f"height='64'><rect width='64' height='64' rx='14' "
           f"fill='hsl({hue},65%,45%)'/><text x='32' y='44' "
           f"font-family='Arial,sans-serif' font-size='34' "
           f"font-weight='bold' fill='#fff' text-anchor='middle'>"
           f"{letter}</text></svg>")
    # Letter badge 7 din cache NAHI — warna ek baar fail hua
    # logo hafte bhar letter hi dikhta tha. Chhota cache,
    # agli baar asal logo phir try hoga.
    return _Resp(content=svg, media_type="image/svg+xml",
                 headers={"Cache-Control":
                          "public, max-age=1800, s-maxage=600"})


@app.get("/countries")
def countries():
    counts = {"india": 0, "pakistan": 0, "saudi": 0, "world": 0}
    for d in docs:
        hay = (d["title"] + " " + d["url"]).lower()
        if any(w in hay for w in ["india", "indian", ".in/", "hindi",
                                  "bollywood", "delhi", "mumbai"]):
            counts["india"] += 1
        elif any(w in hay for w in ["pakistan", "pakistani", ".pk/",
                                    "urdu", "lahore", "karachi"]):
            counts["pakistan"] += 1
        elif any(w in hay for w in ["saudi", "riyadh", "jeddah",
                                    "makkah", "madinah", ".sa/", "arab"]):
            counts["saudi"] += 1
        else:
            counts["world"] += 1
    return {"total": len(docs), "countries": counts}


@app.get("/health")
def health():
    url_base, token = _redis_env()
    # Ping minute me ek baar (quota bache); asal error dikhao.
    if _time.time() - _redis_state["health_at"] >= 60:
        _redis_state["health_at"] = _time.time()
        redis_ok = False
        if url_base and token:
            try:
                data = _redis_pipeline(
                    [["PING"]], timeout=5,
                    force=_time.time()
                    >= _redis_state["down_until"])
                redis_ok = bool(
                    isinstance(data, list) and data
                    and data[0].get("result") == "PONG")
            except Exception as e:
                _redis_state["last_error"] = (
                    type(e).__name__ + ": " + str(e)[:120])
        _redis_state["health_ok"] = redis_ok
    # Health sahi ginati de: cold/backup cache par blocking fetch
    # (1 HVALS), warna jhootha page-drop dikhta hai. Redis down ho
    # to circuit breaker turant backup par gira deta hai.
    if _live_cache.get("source") != "redis":
        _live_cache["at"] = 0.0
    live = get_live_pages(blocking=True)
    _static_urls = _static_url_set or {d["url"] for d in docs}
    _live_n = sum(1 for v in live if v.get("url") not in _static_urls)
    return {"ok": True, "indexed_pages": len(docs) + _live_n,
            "static_pages": len(docs),
            "live_pages": len(live),
            "live_source": _live_cache.get("source", "none"),
            "semantic_model": (_semantic_state["tok"] is not None
                               or os.path.exists(_SEMANTIC_FILE)),
            "query_learning": True,
            "learned_pending": len(_trending_pending),
            "redis_env": bool(url_base and token),
            "redis_ok": _redis_state["health_ok"],
            "redis_error": ("" if _redis_state["health_ok"]
                            else _redis_state["last_error"]
                            or "pipeline ping failed")}


# ---- Hinglish (Roman Hindi) intent expansion ----
# "mujhe ai se video banana hai" jaisi query ko English search terms me
# badlo, taaki sahi website mile (Chrome/Google jaisa). "banana hai"
# matlab banana (fruit) nahi, banana = make/create hai.
_HINGLISH_FILLER = {
    "mujhe", "hai", "hain", "chahiye", "chaiye", "kaise", "kya",
    "mera", "meri", "mere", "me", "mein", "par", "pe", "se", "ko",
    "ka", "ki", "ke", "aur", "bhi", "wala", "wali", "wale", "kon",
    "kaun", "kab", "kahan", "kyun", "kyu", "nahi", "nahin", "tum",
    "aap", "hum", "ye", "yeh", "wo", "woh", "is", "us", "ek",
    "karna", "karo", "kare", "kar", "karne", "hona", "ho", "gaya",
    "gayi", "raha", "rahi", "rahe", "tha", "thi", "hoga", "hogi",
    "batao", "bataye", "dikhao", "bhai", "dost", "accha", "acha",
    "theek", "bahut", "abhi", "kaisa", "kaisi", "kitna", "kitni",
    "kitne", "chahta", "chahti", "chahata", "please", "plz", "do",
    "dena", "lena", "sabse", "kuch", "koi", "apna", "apni", "apne",
    "iska", "iski", "uska", "uski", "hota", "hoti", "hote", "raho",
    "dekhe", "suno", "sunao", "bata", "bataiye", "chahie", "hain",
    "wala", "wali", "liye", "bina", "saath", "sath", "baad", "pehle",
    "pahle", "phir", "to", "bhi", "hi", "na", "re", "yaar", "yar",
}
_HINGLISH_MAP = {
    "tasveer": "photo image picture", "gaana": "song music",
    "gana": "song music", "geet": "song music",
    "naukri": "job jobs careers vacancy hiring",
    "rozgar": "job employment careers", "bharti": "recruitment jobs vacancy",
    "paisa": "money earn earning", "paise": "money earn earning",
    "kamana": "earn earning money income", "kamaye": "earn earning money",
    "kamai": "earning income money", "khana": "food recipe cooking",
    "pakwan": "recipe cooking food", "rail": "train railway irctc",
    "jahaz": "flight plane ticket", "hawai": "flight airline",
    "mausam": "weather forecast temperature",
    "barish": "rain weather forecast", "garmi": "temperature weather heat",
    "thand": "temperature weather cold", "khabar": "news latest",
    "samachar": "news latest", "taaza": "latest news today",
    "muft": "free", "ghar": "home house", "makan": "house home rent",
    "kiraya": "rent house rooms", "aspatal": "hospital",
    "ilaaj": "treatment hospital doctor", "khata": "account bank",
    "karz": "loan bank", "pariksha": "exam test",
    "imtihan": "exam test", "natija": "result exam",
    "padhai": "study education course", "padhna": "study learn education",
    "seekhna": "learn course tutorial", "seekho": "learn course",
    "sikhna": "learn course tutorial", "gaadi": "car",
    "gadi": "car", "kapde": "clothes clothing fashion shopping",
    "kapda": "clothes clothing", "joote": "shoes footwear",
    "jute": "shoes footwear", "dawa": "medicine pharmacy",
    "dawai": "medicine pharmacy", "bimari": "disease treatment doctor",
    "vakil": "lawyer legal advocate", "kanoon": "law legal",
    "shaadi": "marriage wedding matrimony",
    "shadi": "marriage wedding matrimony",
    "rishta": "matrimony marriage wedding", "namaz": "prayer salah times",
    "dua": "dua prayer", "azaan": "adhan prayer times",
    "azan": "adhan prayer times", "roza": "fasting ramadan",
    "ramzan": "ramadan fasting", "masjid": "mosque",
    "aadhaar": "aadhaar uidai card", "aadhar": "aadhaar uidai card",
    "bijli": "electricity bill payment", "khel": "game games play",
    "kahani": "story stories", "chutkula": "joke funny",
    "shayari": "shayari poetry status", "sarkari": "government govt jobs",
    "sarkar": "government", "yojana": "scheme government apply",
    "safar": "travel trip booking", "ghumna": "travel tour trip",
    "yatra": "travel yatra booking", "kharidna": "buy shopping price",
    "khareedna": "buy shopping price", "kharidari": "shopping buy",
    "sasta": "cheap price offer shopping", "daam": "price",
    "keemat": "price", "bechna": "sell", "sona": "gold price today",
    "chandi": "silver price", "rupya": "rupee currency exchange rate",
    "aaj": "today latest", "kal": "tomorrow", "dekhna": "watch online",
    "sunna": "listen song music", "khelna": "play game online",
    "bachcha": "kids children", "baccha": "kids children",
    "bachon": "kids children", "pyaar": "love", "mohabbat": "love",
    "janamdin": "birthday wishes", "subah": "morning wishes",
    "bhajan": "devotional song bhajan", "mandir": "temple",
    "jyotish": "astrology horoscope", "rashifal": "horoscope astrology today",
    "kundli": "kundli horoscope astrology", "sapna": "dream meaning",
    "wazan": "weight loss diet", "motapa": "weight loss diet",
    "baal": "hair care", "twacha": "skin care", "chehra": "face skin care",
    "kaam": "work job", "online": "online", "padho": "study learn",
    "likhna": "write writing", "bolna": "speaking learn",
    "samajhna": "learn understand", "jaanna": "know information",
    "janna": "know information", "dhundhna": "search find",
    "dhoondhna": "search find", "milega": "get find", "milegi": "get find",
    "chahiye": "", "banao": "make create generator maker",
    "banani": "make create generator maker",
    "banaye": "make create generator maker",
    "banakar": "make create generator maker",
    "aayega": "", "aayegi": "",
}
_HINGLISH_PHRASES = {
    "paisa kamana": "earn money online income",
    "paise kamana": "earn money online income",
    "paisa kamaye": "earn money online income",
    "ghar baithe": "work from home online earn money",
    "photo editing": "photo editor image editing",
    "video editing": "video editor editing maker",
    "website banana": "website builder create website maker",
    "website banao": "website builder create website maker",
    "app banana": "app builder create app maker",
    "app banao": "app builder create app maker",
    "coding seekhna": "learn coding programming course",
    "english seekhna": "learn english speaking course",
    "english bolna": "learn english speaking course",
    "cricket score": "cricket live score match",
    "bijli bill": "electricity bill payment online",
    "pan card": "pan card apply online",
    "hawai jahaz": "flight booking plane ticket airline",
    "ai se video": "ai video generator maker text to video",
    "ai video banana": "ai video generator maker",
    "ai se photo": "ai image generator photo maker",
    "ai photo banana": "ai image generator photo maker",
    "logo banana": "logo maker generator design",
    "logo banao": "logo maker generator design",
    "resume banana": "resume builder maker cv",
    "train ticket": "irctc train ticket booking railway",
    "flight ticket": "flight booking ticket airline",
    "hotel booking": "hotel booking rooms stay",
    "khana banana": "recipe cooking food",
    "gaana sunna": "song music listen online",
    "movie dekhna": "movie watch online streaming",
    "film dekhna": "movie watch online streaming",
    "game khelna": "play game online games",
    "ticket booking": "ticket booking online",
    "video banana": "video maker generator create",
    "photo banana": "photo maker image generator create",
    "gaana banana": "song maker music generator create",
    "status banana": "status maker video create",
    "wallpaper banana": "wallpaper maker generator",
    "cartoon banana": "cartoon maker animation create",
    "kahani sunna": "story listen audio",
    "naukri chahiye": "jobs vacancy hiring careers apply",
    "job chahiye": "jobs vacancy hiring careers apply",
    "mausam kaisa": "weather forecast temperature today",
    "aaj ka mausam": "weather today forecast temperature",
    "aaj ki khabar": "news today latest headlines",
    "sona ka daam": "gold price today rate",
    "petrol ka daam": "petrol price today",
    "pdf banana": "pdf maker converter create pdf online tool",
    "pdf banao": "pdf maker converter create pdf online tool",
    "pdf banana hai": "pdf maker converter create pdf online tool",
    "photo se pdf": "jpg to pdf converter image to pdf maker",
    "pdf edit": "pdf editor edit pdf online tool",
    "pdf merge": "merge pdf combine pdf online tool",
    "pdf compress": "compress pdf reduce pdf size online",
}
# English shabd jo Hinglish query me aaye to unke matlab wale terms jodo
_ENGLISH_INTENT = {
    "video": "video maker generator", "photo": "photo image",
    "image": "image photo generator", "music": "music song",
    "job": "job jobs vacancy careers", "ticket": "ticket booking",
    "booking": "booking online", "train": "train railway irctc",
    "flight": "flight airline ticket booking", "hotel": "hotel booking rooms",
    "weather": "weather forecast temperature", "news": "news latest today",
    "cricket": "cricket live score match", "movie": "movie film watch",
    "film": "film movie watch", "download": "download app",
    "free": "free online", "hospital": "hospital doctor",
    "bank": "bank account", "exam": "exam test result",
    "course": "course learn online", "mobile": "mobile phone price",
    "laptop": "laptop price buy", "car": "car price buy",
    "bike": "bike price buy", "clothes": "clothes fashion shopping",
    "shoes": "shoes footwear shopping", "medicine": "medicine pharmacy",
    "doctor": "doctor hospital appointment", "lawyer": "lawyer legal",
    "marriage": "marriage matrimony wedding", "prayer": "prayer times",
    "visa": "visa apply", "passport": "passport apply seva",
    "recharge": "recharge online mobile", "internet": "internet broadband",
    "wifi": "wifi internet broadband", "game": "game games play online",
    "cartoon": "cartoon animation watch", "story": "story stories",
    "joke": "joke funny", "status": "status video whatsapp",
    "wallpaper": "wallpaper download hd", "ringtone": "ringtone download",
    "editing": "editor editing maker", "logo": "logo design maker",
    "website": "website builder maker", "app": "app download maker",
    "coding": "coding programming learn course",
    "english": "english learn speaking course", "ai": "ai generator tool",
    "loan": "loan bank apply", "result": "result exam",
    "admission": "admission apply college school",
    "school": "school admission", "college": "college admission course",
    "fees": "fees payment", "form": "form apply online",
    "apply": "apply online form", "price": "price buy",
    "buy": "buy shopping price", "sell": "sell online",
    "rent": "rent house rooms", "gold": "gold price today",
    "petrol": "petrol price today", "live": "live today",
    "match": "match live score", "score": "score live",
    "recipe": "recipe cooking food", "diet": "diet weight loss",
    "yoga": "yoga exercise health", "gym": "gym fitness exercise",
    "birthday": "birthday wishes status", "love": "love status shayari",
    "quran": "quran read listen", "ramadan": "ramadan fasting",
    "hajj": "hajj yatra apply", "umrah": "umrah package booking",
    "sim": "sim recharge mobile", "bill": "bill payment online",
    "ration": "ration card apply", "pan": "pan card apply",
    "edit": "editor editing", "design": "design maker tool",
    "generator": "generator maker tool", "maker": "maker generator tool",
    "pdf": "pdf maker converter editor online tool",
    "converter": "converter convert online tool",
    "convert": "convert converter online tool",
}
_MAKE_NOUNS = {"video", "photo", "image", "website", "app", "logo",
               "resume", "khana", "gaana", "gana", "status",
               "wallpaper", "cartoon", "kahani", "poster", "banner",
               "thumbnail", "reel", "shorts", "song", "music", "cv",
               "pdf", "document", "file", "poster"}


def expand_hinglish(q: str):
    """(content_tokens, expanded_tokens) ya None agar Hinglish nahi hai.

    content = filler hataye hue asli shabd (site-name boost ke liye),
    expanded = BM25/live scoring ke liye English matlab wale terms
    ke saath (matlab wale terms 2 baar, zyada weight ke liye).
    """
    raw = tokenize(q)
    if not raw:
        return None
    ql = " " + " ".join(raw) + " "
    phrase_hits = [p for p in _HINGLISH_PHRASES if " " + p + " " in ql]
    # "banana hai/chahiye", "video banana", "kaise banana" = make,
    # sirf "banana" ya "banana recipe" = fruit, use mat chhedo
    banana_verb = bool(
        re.search(r"\bbanana\s+(hai|chahiye|chaiye)\b", ql)
        or re.search(r"\bkaise\s+banana\b", ql)
        or any(raw[i] in _MAKE_NOUNS and raw[i + 1] == "banana"
               for i in range(len(raw) - 1)))
    hinglish = bool(
        phrase_hits or banana_verb
        or set(raw) & (_HINGLISH_FILLER | set(_HINGLISH_MAP)))
    if not hinglish:
        return None
    content = []
    for t in raw:
        if t in _HINGLISH_FILLER:
            continue
        if t == "banana" and banana_verb:
            continue
        if t in ("banao", "banani", "banaye", "banakar"):
            continue
        content.append(t)
    if not content:
        content = raw
    expanded = list(content)
    extra = []
    for p in phrase_hits:
        extra += _HINGLISH_PHRASES[p].split()
    if banana_verb or set(raw) & {"banao", "banani", "banaye", "banakar"}:
        extra += "make create generator maker".split()
    for t in raw:
        if t in _HINGLISH_MAP and _HINGLISH_MAP[t]:
            extra += _HINGLISH_MAP[t].split()
        if t in _ENGLISH_INTENT:
            extra += _ENGLISH_INTENT[t].split()
    # Matlab wale terms ko do guna weight do
    expanded += extra + extra
    return content, expanded


# ---- NEXA Brain: intent samajh (Google jaisa) ----
# Spelling theek karo, user kya chahta hai pehchano (download, kharidna,
# naukri, khabar, mausam, ticket...), sawal/trending samjho, aur usi
# category ki website upar lao. Rule-based hai, tez hai, Gemini quota
# nahi khata. AI jawab /ai se alag aata hai.
_SPELL_FIX = {
    "youtub": "youtube", "yutube": "youtube", "youtbe": "youtube",
    "yuotube": "youtube", "yotube": "youtube", "youtubr": "youtube",
    "facebok": "facebook", "facbook": "facebook", "faceboook": "facebook",
    "fb": "facebook", "flipcart": "flipkart", "flipkat": "flipkart",
    "flipkrt": "flipkart", "amazn": "amazon", "amzon": "amazon",
    "amazone": "amazon", "watshapp": "whatsapp", "watsapp": "whatsapp",
    "whatsap": "whatsapp", "whatapp": "whatsapp", "whatsup": "whatsapp",
    "instgram": "instagram", "insta": "instagram", "instagrm": "instagram",
    "gogle": "google", "gooogle": "google", "goggle": "google",
    "twiter": "twitter", "tweeter": "twitter", "telegrm": "telegram",
    "telgram": "telegram", "snapcht": "snapchat", "snapchatt": "snapchat",
    "netflx": "netflix", "netfilx": "netflix", "hotstaar": "hotstar",
    "hotster": "hotstar", "primevedio": "prime video",
    "spotfy": "spotify", "spotifiy": "spotify", "gmailcom": "gmail",
    "gamil": "gmail", "yahoomail": "yahoo mail", "linkdin": "linkedin",
    "linkedln": "linkedin", "pintrest": "pinterest",
    "meeshoapp": "meesho", "myntraa": "myntra", "ajioo": "ajio",
    "snapdealapp": "snapdeal", "paytmapp": "paytm", "phonepay": "phonepe",
    "phonpe": "phonepe", "gpayapp": "google pay", "zomatoapp": "zomato",
    "swigy": "swiggy", "swiggi": "swiggy", "olxapp": "olx",
    "quikr": "quikr", "naukari": "naukri", "nokri": "naukri",
    "irct": "irctc", "irtc": "irctc", "makemytripapp": "makemytrip",
    "ntes": "ntes train enquiry", "mntes": "ntes train enquiry",
    "whereismytrain": "where is my train",
    "oyorooms": "oyo", "redbusapp": "redbus", "chatgptapp": "chatgpt",
    "chatgtp": "chatgpt", "geminiapp": "gemini", "wikipidia": "wikipedia",
    "wikepedia": "wikipedia", "cricbuzzapp": "cricbuzz",
    "cricbuz": "cricbuzz", "espninfo": "espncricinfo",
    "absherapp": "absher", "qiwaapp": "qiwa", "noonapp": "noon",
    "temuapp": "temu", "sheinapp": "shein", "alibabaapp": "alibaba",
    "darazapp": "daraz", "darazz": "daraz", "jazzcashapp": "jazzcash",
    "easypaisaapp": "easypaisa", "uidia": "uidai", "adhar": "aadhaar",
    "aadharcard": "aadhaar card", "pancard": "pan card",
    "voterid": "voter id", "drivinglicence": "driving licence",
    "downlod": "download", "dowload": "download", "downlaod": "download",
    "donload": "download", "vedio": "video", "vidoe": "video",
    "moive": "movie", "movei": "movie", "flim": "film",
    "songs": "song", "gaane": "gaana", "wallpapr": "wallpaper",
    "ringtune": "ringtone", "statuss": "status", "cricketmatch": "cricket match",
    "weathar": "weather", "wether": "weather", "mausm": "mausam",
    "namz": "namaz", "namaaz": "namaz", "azaan": "azaan",
    "recahrge": "recharge", "rechage": "recharge", "tickt": "ticket",
    "tiket": "ticket", "bokking": "booking", "bookng": "booking",
    "hotell": "hotel", "hotal": "hotel", "resturant": "restaurant",
    "restorant": "restaurant", "hospitel": "hospital",
    "hospittal": "hospital", "medicin": "medicine", "docter": "doctor",
    "examm": "exam", "reslut": "result", "admisssion": "admission",
    "schol": "school", "collage": "college", "univercity": "university",
    "goverment": "government", "govtjob": "government job",
    "sarkarijob": "sarkari naukri", "onlin": "online",
    "fre": "free", "phonne": "phone", "moblie": "mobile",
    "leptop": "laptop", "labtop": "laptop", "computar": "computer",
    "internat": "internet", "wifii": "wifi", "andriod": "android",
    "iphonee": "iphone", "samsng": "samsung", "redmii": "redmi",
    "realmee": "realme", "vivvo": "vivo", "oppomobile": "oppo",
    "mosam": "mausam", "mausum": "mausam", "mosum": "mausam",
    "bnana": "banana", "banna": "banana", "bananahai": "banana hai",
    "nokari": "naukri", "naukree": "naukri", "nukri": "naukri",
    "watsp": "whatsapp", "whtsapp": "whatsapp", "whatsaap": "whatsapp",
    "instagaram": "instagram", "istagram": "instagram",
    "fecebook": "facebook", "youtubee": "youtube", "yutub": "youtube",
    "utube": "youtube", "flipkard": "flipkart", "flipcaart": "flipkart",
    "amazan": "amazon", "amaazon": "amazon", "gogole": "google",
    "googel": "google", "criket": "cricket",
    "cricketscore": "cricket score", "namaztime": "namaz time",
    "goldprice": "gold price", "petrolprice": "petrol price",
    "rolando": "ronaldo", "ronaldoo": "ronaldo",
    # Bank/naaam wali spelling miss (2026-12-28): chhota shabd
    # "bnk" aam correction se bach jata tha (len < 4)
    "bnk": "bank", "benk": "bank", "bnak": "bank", "bakn": "bank",
    "maharastra": "maharashtra", "maharashra": "maharashtra",
    "barodaa": "baroda", "indai": "india", "inda": "india",
    "indiaa": "india", "indiya": "india",
}
# Aam shabd jinhe spelling-correction kabhi na chhede
_COMMON_WORDS = {
    "movie", "video", "photo", "song", "music", "game", "news",
    "weather", "cricket", "football", "school", "college", "hotel",
    "train", "flight", "ticket", "booking", "online", "free",
    "download", "watch", "play", "price", "today", "live", "score",
    "result", "exam", "job", "jobs", "bank", "banking", "hospital", "doctor",
    "medicine", "recipe", "story", "cartoon", "wallpaper", "status",
    "banana", "apple", "mango", "orange", "india", "pakistan",
    "saudi", "delhi", "mumbai", "karachi", "lahore", "riyadh",
    "gold", "silver", "petrol", "diesel", "dollar", "rupee",
    "namaz", "quran", "dua", "ramadan", "eid", "love", "birthday",
    "morning", "night", "happy", "best", "top", "new", "old",
    "near", "me", "how", "what", "why", "when", "where", "who",
    "meaning", "lyrics", "translate", "login", "account", "care",
    "customer", "number", "recharge", "bill", "payment", "apply",
    "form", "admission", "course", "learn", "study", "english",
    "hindi", "urdu", "arabic", "image", "picture", "editor",
    "app", "apps", "editing", "tool", "tools", "software",
    "maker", "generator", "converter", "calculator", "calendar",
    "downloader", "billing", "reels", "chatbot", "browser",
    "launcher", "subtitle", "caption", "invoice", "scanner",
    "antivirus", "cleaner", "keyboard", "resume", "logo",
    "editing", "vpn", "status", "wallpaper", "ringtone",
    "clock", "time", "date", "day", "year", "world", "people",
    "delivery", "arabia", "areas", "area", "cities", "city", "list",
    "plan", "plans", "offer", "offers", "phone", "mobile", "smartphone",
    "laptop", "sim", "data", "unlimited", "validity", "pack", "packs",
    "places", "district", "districts", "food", "restaurant",
    # 2027-01-01: "compress" ko spelling wala "compass" bana
    # raha tha, isliye compress photo par Compass site upar thi
    "compress", "resize", "crop", "rotate", "merge", "split",
    "unlock", "convert", "generate", "create", "remove",
    "background", "watermark", "signature", "scan", "qr",
    "university", "institute", "college", "school",
}
# (intent, trigger shabd/phrase, expansion terms, boost keywords, boost hosts)
_INTENTS = [
    ("download_app", ["download", "install", "apk", "app download"],
     "download app official play store apk",
     ["download", "app", "play store", "apk"],
     ["play.google.com", "apps.apple.com"]),
    ("watch", ["watch", "dekhna", "dekho", "streaming", "online dekho",
               "movie", "film", "web series", "serial", "episode"],
     "watch online streaming movie film series",
     ["watch", "streaming", "movie", "ott"],
     ["netflix", "hotstar", "primevideo", "zee5", "sonyliv",
      "jiocinema", "youtube", "mxplayer", "voot", "altbalaji"]),
    ("buy", ["buy", "price", "kharidna", "khareedna", "shopping",
             "sasta", "offer", "discount", "order", "par phone",
             "ka price", "kitne ka", "kitne ki"],
     "buy online shopping price offer order",
     ["shopping", "buy", "price", "store", "shop"],
     ["amazon", "flipkart", "meesho", "myntra", "ajio", "noon",
      "daraz", "snapdeal", "jiomart", "bigbasket", "blinkit"]),
    ("job", ["job", "jobs", "naukri", "vacancy", "bharti", "rozgar",
             "hiring", "career", "sarkari naukri", "govt job"],
     "jobs vacancy hiring careers apply recruitment",
     ["job", "careers", "vacancy", "recruitment", "hiring"],
     ["naukri", "linkedin", "indeed", "bayt", "foundit", "shine",
      "sarkariresult", "freejobalert", "rojgar"]),
    ("news", ["news", "khabar", "samachar", "headlines", "taaza khabar",
              "aaj ki khabar", "breaking"],
     "news today latest headlines breaking",
     ["news", "headlines"],
     ["ndtv", "aajtak", "bbc", "dawn", "arynews", "geo", "jang",
      "arabnews", "aljazeera", "timesofindia", "hindustantimes"]),
    ("weather", ["weather", "mausam", "temperature", "barish",
                 "rain forecast", "aaj ka mausam"],
     "weather forecast temperature today rain",
     ["weather", "forecast", "mausam"],
     ["weather.com", "accuweather", "imd", "mausam", "timeanddate"]),
    # near_me par generic expansion/boost NAHI: "near/location/
    # address/maps" shabd aur "maps/zomato" host-boost har maps
    # site ko brand/category se bina matlab upar le aata tha
    # ("Al Rajhi Bank near me" par Zomato/Apple Maps/Mapsofworld,
    # 2026-12-29 video). Google Maps guide result alag se sabse
    # upar lagta hai, isliye yahan expansion khaali hai.
    ("near_me", ["near me", "nearby", "nazdeek", "paas me", "aas paas",
                 "mere paas"],
     "",
     [],
     []),
    ("learn", ["kaise", "how to", "seekhna", "sikhna", "tutorial",
               "course", "learn", "padhai", "guide"],
     "learn how to tutorial course guide step by step",
     ["learn", "course", "tutorial", "guide", "how"],
     ["youtube", "udemy", "coursera", "khanacademy", "w3schools",
      "geeksforgeeks", "byjus", "unacademy", "physicswallah"]),
    ("tool", ["convert", "converter", "compress", "merge",
              "calculator", "pdf"],
     "online tool maker generator converter editor free",
     ["tool", "maker", "generator", "converter", "editor", "online"],
     ["ilovepdf", "smallpdf", "sejda", "canva", "remove.bg",
      "calculator.net"]),
    ("login", ["login", "log in", "sign in", "account", "khata",
               "password", "register", "sign up"],
     "login sign in account official",
     ["login", "sign in", "account"],
     []),
    ("customer_care", ["customer care", "helpline", "toll free",
                       "support number", "complaint", "shikayat"],
     "customer care helpline toll free number support complaint",
     ["customer care", "helpline", "support", "contact"],
     []),
    ("result_exam", ["result", "natija", "exam", "pariksha", "admit card",
                     "answer key", "cut off", "merit list", "board"],
     "exam result admit card answer key board",
     ["result", "exam", "admit card", "board"],
     ["sarkariresult", "results", "cbse", "upmsp", "bseb"]),
    ("ticket", ["ticket", "booking", "train ticket", "flight ticket",
                "bus ticket", "irctc", "pnr", "tatkal"],
     "ticket booking online train flight bus pnr status",
     ["ticket", "booking", "pnr", "railway"],
     ["irctc", "makemytrip", "redbus", "goibibo", "easemytrip",
      "ixigo", "confirmtkt", "railyatri"]),
    ("recharge_bill", ["recharge", "bill payment", "bijli bill",
                       "dth recharge", "fastag", "broadband bill"],
     "recharge bill payment online mobile dth electricity",
     ["recharge", "bill payment", "payment"],
     ["paytm", "phonepe", "google pay", "freecharge", "mobikwik",
      "amazon pay"]),
    ("translate", ["translate", "translation", "tarjuma", "anuvaad",
                   "hindi me matlab", "english me kya"],
     "translate translation hindi english urdu arabic",
     ["translate", "translation", "dictionary"],
     ["translate.google", "deepl", "microsoft translator"]),
    ("meaning", ["meaning", "matlab", "arth", "definition", "mana"],
     "meaning definition dictionary matlab",
     ["meaning", "dictionary", "definition"],
     ["dictionary", "merriam", "oxford", "rekhta", "urdu"]),
    ("lyrics", ["lyrics", "bol", "gaane ke bol", "song lyrics"],
     "lyrics song bol words",
     ["lyrics"],
     ["genius", "musixmatch", "lyrics"]),
    ("status_wallpaper", ["status", "wallpaper", "ringtone", "dp",
                          "profile photo", "shayari status"],
     "status wallpaper ringtone download hd whatsapp",
     ["status", "wallpaper", "ringtone"],
     ["sharechat", "moj", "josh", "pexels", "pixabay", "unsplash"]),
    ("game", ["game", "khelna", "play game", "online game", "gaming"],
     "play game online games free gaming",
     ["game", "games", "play"],
     ["poki", "crazygames", "miniclip", "y8", "friv", "steam",
      "epicgames", "play.google.com"]),
    ("sports_score", ["cricket score", "live score", "match score",
                      "ipl score", "football score", "score"],
     "cricket live score match today ipl",
     ["score", "cricket", "live", "match"],
     ["cricbuzz", "espncricinfo", "cricinfo", "hotstar", "icc",
      "bcci", "psl", "ipl"]),
    ("prayer", ["namaz", "prayer time", "azaan", "azan", "salah",
                "namaz time", "iftar", "sehri"],
     "namaz prayer times salah adhan today",
     ["prayer", "namaz", "salah", "adhan"],
     ["islamicfinder", "timesprayer", "muslimpro", "salah",
      "aladhan", "prayer times"]),
    ("money_rate", ["gold price", "sone ka bhav", "sona ka daam",
                    "gold rate", "silver price", "chandi ka bhav",
                    "petrol price", "petrol ka daam", "diesel price",
                    "dollar rate", "dollar ka rate", "currency rate",
                    "exchange rate", "share price", "stock price",
                    "bitcoin price"],
     "gold price today rate petrol diesel dollar exchange rate",
     ["gold", "price", "rate", "today", "petrol", "dollar"],
     ["goodreturns", "bankbazaar", "xe.com", "wise", "moneycontrol",
      "groww", "zerodha", "coinmarketcap"]),
    ("food", ["recipe", "khana banana", "food order", "khana order",
              "restaurant near", "biryani", "cake recipe"],
     "recipe cooking food order restaurant delivery",
     ["recipe", "food", "restaurant", "delivery"],
     ["zomato", "swiggy", "foodpanda", "talabat", "hungerstation",
      "allrecipes", "hebbarskitchen", "tarladalal"]),
    ("health", ["hospital", "doctor", "dawa", "dawai", "medicine",
                "ilaaj", "bimari", "appointment", "clinic"],
     "hospital doctor medicine appointment treatment pharmacy",
     ["hospital", "doctor", "medicine", "pharmacy", "clinic"],
     ["practo", "apollo", "1mg", "pharmeasy", "netmeds", "sehat"]),
    ("govt", ["aadhaar", "aadhar", "pan card", "voter id", "passport",
              "driving licence", "ration card", "yojana", "sarkari",
              "pm kisan", "ayushman", "iqama", "visa status", "absher",
              "qiwa", "cnic", "bisp"],
     "government apply online official status card scheme",
     ["government", "apply", "official", "status", "scheme"],
     ["uidai", "gov.in", "gov.pk", "gov.sa", "absher", "qiwa",
      "passportindia", "incometax", "pmkisan", "nadra"]),
    ("earn", ["paisa kamana", "paise kamana", "earn money",
              "online earning", "ghar baithe", "freelancing",
              "youtube se paisa", "work from home"],
     "earn money online work from home freelancing income",
     ["earn", "money", "freelancing", "work from home"],
     ["upwork", "fiverr", "freelancer", "youtube", "meesho"]),
]
# ---- Recommendation intent: "best X" / "sabse accha X" / "X wala app" ----
# User jab salah maangta hai (best video ai, best editing app, paisa
# kamane wala app), to asal mashhoor tools/sites sabse upar aayen,
# Wikipedia ki "list of best-selling..." ya junk redirect nahi.
# Har category: (naam, label, strong triggers, weak triggers,
#                expansion terms, [(title, url, snippet), ...])
# Strong trigger akela kaafi hai; weak trigger ke saath best/top/
# sabse/accha/wala/free/app jaisa marker chahiye. Sirf asal, legal,
# mashhoor sites — piracy, betting, fake earning app kabhi nahi.
_RECOMMEND = [
    ("apk_download", "APK download",
     ["apk download", "download apk", "apk download karna hai",
      "apk download karna", "apk chahiye", "android app download",
      "app download karna hai", "app download karna",
      "apk file download", "apk download website",
      "apk download site", "best apk download",
      "old version apk download", "purana version apk",
      "mod apk", "modded apk", "cracked apk", "mod apk download",
      "एपीके डाउनलोड", "ऐप डाउनलोड", "एपीके डाउनलोड करना है",
      "تحميل apk", "تنزيل apk", "تحميل تطبيق", "تنزيل تطبيق"],
     ["apk", "app download", "application download"],
     "apk download android app apkmirror apkpure uptodown aptoide f-droid",
     [("Google Play Store", "https://play.google.com/", "Google Play Store - official Android app download, sabse safe raasta. Mod/cracked APK yahan nahi milta, original app milta hai."),
      ("APKMirror", "https://www.apkmirror.com/", "APKMirror - safe APK download, Android apps aur purane version."),
      ("APKPure", "https://apkpure.com/", "APKPure - APK download, Android apps aur games free."),
      ("Uptodown", "https://www.uptodown.com/", "Uptodown - Android apps APK download free aur safe."),
      ("Aptoide", "https://en.aptoide.com/", "Aptoide - Android app store, apps aur games APK download."),
      ("APKCombo", "https://apkcombo.com/", "APKCombo - APK aur XAPK download, Android apps games."),
      ("F-Droid", "https://f-droid.org/", "F-Droid - free open source Android apps download."),
      ("Aurora Store", "https://auroraoss.com/", "Aurora Store - Play Store ka open source client, bina Google account app download."),
      ("APKFab", "https://apkfab.com/", "APKFab - APK download, Android apps aur games."),
      ("IzzyOnDroid", "https://apt.izzysoft.de/", "IzzyOnDroid - F-Droid repository, open source Android apps APK.")]),
    ("fancy_text", "fancy text generator",
     ["fancy text", "fancy text generator", "stylish font",
      "font generator", "instagram font", "instagram fonts",
      "fancy font", "stylish name", "ig fonts", "igfonts",
      "naam stylish", "naam stylish karna hai", "stylish naam",
      "fancy naam", "cool text generator", "stylish text",
      "fancy writing", "stylish writing", "fancy writing copy paste",
      "insta bio", "instagram bio", "bio font", "bio ke liye font",
      "pubg naam", "pubg name", "bgmi naam", "bgmi name",
      "free fire naam", "free fire name", "gaming naam",
      "gaming name", "naam banane", "naam banana", "name generator",
      "stylish name generator", "pubg stylish name",
      "फैंसी टेक्स्ट", "स्टाइलिश नाम", "फॉन्ट जनरेटर",
      "इंस्टाग्राम फॉन्ट", "خط مزخرف", "خطوط انستقرام",
      "مولد خطوط", "اسم مزخرف"],
     ["fancy", "stylish", "font"],
     "fancy text generator stylish font instagram fonts lingojam igfonts",
     [("LingoJam Fancy Text Generator", "https://lingojam.com/FancyTextGenerator", "LingoJam - stylish fancy text aur Instagram naam banayein copy paste."),
      ("IGFonts", "https://igfonts.io/", "IGFonts - Instagram fonts generator, stylish naam aur bio."),
      ("Picsart Font Generator", "https://tools.picsart.com/text/font-generator/", "Picsart - fancy stylish text aur cool fonts online."),
      ("CoolSymbol Fancy Text", "https://coolsymbol.com/cool-fancy-text-generator.html", "CoolSymbol - fancy text, symbols aur stylish fonts copy paste."),
      ("FontSpace Font Generator", "https://www.fontspace.com/font-generator", "FontSpace - text ko stylish font me badlein."),
      ("MetaTags Font Generator", "https://metatags.io/font-generator", "MetaTags - Instagram ke liye fancy stylish fonts."),
      ("FontGen", "https://fontgen.cool/", "FontGen - cool fancy fonts, stylish naam copy paste."),
      ("Creative Fabrica Font Generator", "https://www.creativefabrica.com/tools/font-generator/", "Creative Fabrica - fancy stylish text aur font styles."),
      ("PiliApp Instagram Fonts", "https://www.piliapp.com/instagram/fonts/", "PiliApp - Instagram naam bio ke liye stylish fonts."),
      ("Lorem Ipsum Font Generator", "https://loremipsum.io/font-generator/", "Lorem Ipsum - fancy stylish text fonts online.")]),
    ("ai_video", "AI video generator",
     ["ai video generator", "video ai generator", "ai video maker",
      "video banane wala", "ai se video", "video banana hai",
      "text to video", "ai video banana"],
     ["video ai", "ai video", "video generator"],
     "ai video generator maker text to video free online",
     [("Kling AI Video", "https://klingai.com/", "Kling AI - AI video generator, text to video aur image to video banayein."),
      ("Runway", "https://runwayml.com/", "Runway - AI video generator aur professional video editing tools."),
      ("Pika", "https://pika.art/", "Pika - AI video generator, text aur photo se video banayein."),
      ("Luma Dream Machine", "https://lumalabs.ai/dream-machine", "Luma Dream Machine - AI video generator, realistic AI videos."),
      ("HeyGen", "https://www.heygen.com/", "HeyGen - AI avatar video maker, bolne wala AI video banayein."),
      ("Invideo AI", "https://invideo.io/", "Invideo - AI video maker, text se video, reels aur ads banayein."),
      ("Hailuo AI", "https://hailuoai.video/", "Hailuo AI by MiniMax - AI video generator free."),
      ("CapCut", "https://www.capcut.com/", "CapCut - free video editor aur AI video tools, reels editing."),
      ("Google Gemini Veo", "https://gemini.google.com/", "Gemini - Google AI, Veo se AI video banana."),
      ("OpenAI Sora", "https://openai.com/sora/", "Sora by OpenAI - AI video generator.")]),
    ("video_editing", "video editing app",
     ["video editing app", "video editor app", "video edit karna",
      "reels editing", "video editing software"],
     ["editing app", "video editing", "video editor", "editing"],
     "video editor editing app free reels capcut kinemaster",
     [("CapCut", "https://www.capcut.com/", "CapCut - best free video editing app, reels aur shorts editing."),
      ("VN Video Editor", "https://www.vlognow.me/", "VN - free video editor app, bina watermark editing."),
      ("KineMaster", "https://kinemaster.com/", "KineMaster - professional video editing app Android aur iPhone."),
      ("Filmora", "https://filmora.wondershare.com/", "Filmora - easy video editor PC aur mobile ke liye."),
      ("Canva Video Editor", "https://www.canva.com/video-editor/", "Canva - online video editor, reels aur ads banayein."),
      ("InShot", "https://inshot.com/", "InShot - video editor aur photo editor app."),
      ("DaVinci Resolve", "https://www.blackmagicdesign.com/products/davinciresolve", "DaVinci Resolve - free professional video editing software."),
      ("Adobe Premiere Pro", "https://www.adobe.com/products/premiere.html", "Premiere Pro - professional video editing software by Adobe."),
      ("Clipchamp", "https://clipchamp.com/", "Clipchamp - free online video editor by Microsoft.")]),
    ("photo_editing", "photo editing app",
     ["photo editing app", "photo editor app", "photo edit karna",
      "ai photo editor", "photo ai editor", "ai photo editing",
      "photo editing ai"],
     ["photo editing", "photo editor", "image editor"],
     "photo editor editing app picsart snapseed lightroom free",
     [("Picsart", "https://picsart.com/", "Picsart - photo editor aur AI image editing app."),
      ("Adobe Lightroom", "https://lightroom.adobe.com/", "Lightroom - professional photo editing aur presets."),
      ("Canva Photo Editor", "https://www.canva.com/photo-editor/", "Canva - online photo editor, design aur poster banayein."),
      ("VSCO", "https://www.vsco.co/", "VSCO - photo editor, filters aur camera app."),
      ("Remini", "https://remini.ai/", "Remini - AI photo enhancer, purani photo saaf karein."),
      ("Pixlr", "https://pixlr.com/", "Pixlr - free online photo editor."),
      ("Fotor", "https://www.fotor.com/", "Fotor - online photo editor aur AI tools."),
      ("Photopea", "https://www.photopea.com/", "Photopea - free online photo editor, Photoshop jaisa.")]),
    ("ai_image", "AI image generator",
     ["ai image generator", "ai photo generator", "ai photo banana",
      "image generator ai", "photo banana hai ai", "text to image",
      # Sirf "photo ai" likhne par bhi sirf photo-AI website upar
      # aayein (user example 2026-12-20) — ulta-seedha dono order,
      # app/website/tool ke saath bhi; lamba trigger "ai app"/
      # "ai website" (ai_tools) se jeet-ta hai.
      "photo ai", "ai photo", "image ai", "ai image",
      "photo ai app", "ai photo app", "photo ai website",
      "ai photo website", "photo ai tool", "ai photo tool",
      "best photo ai", "photo ai generator", "tasveer ai",
      "ai tasveer", "photo wala ai", "photo wali ai"],
     ["image generator", "ai art"],
     "ai image generator photo maker text to image free",
     [("Leonardo AI", "https://leonardo.ai/", "Leonardo AI - AI image generator, photo aur art banayein."),
      ("Ideogram", "https://ideogram.ai/", "Ideogram - AI image generator, text wala poster banayein."),
      ("Midjourney", "https://www.midjourney.com/", "Midjourney - AI art aur image generator."),
      ("Adobe Firefly", "https://firefly.adobe.com/", "Adobe Firefly - AI image generator by Adobe."),
      ("Bing Image Creator", "https://www.bing.com/images/create", "Bing Image Creator - free AI image generator by Microsoft."),
      ("Photo AI", "https://photoai.com/", "Photo AI - AI photo aur avatar banana apni photo se."),
      ("Remini AI Photo", "https://remini.ai/", "Remini - AI photo enhancer, purani photo saaf karein."),
      ("Freepik AI", "https://www.freepik.com/ai", "Freepik AI - AI image generator aur design tools."),
      ("Lexica", "https://lexica.art/", "Lexica - AI image search aur generator."),
      ("Canva AI Image Generator", "https://www.canva.com/ai-image-generator/", "Canva AI - text se image banayein free.")]),
    ("ai_chatbot", "AI chatbot",
     ["ai chatbot", "chatbot ai", "chatgpt jaisa", "ai chat app"],
     ["chatbot", "ai assistant", "ai tools", "ai tool"],
     "ai chatbot assistant chatgpt gemini claude free",
     [("ChatGPT", "https://chatgpt.com/", "ChatGPT by OpenAI - AI chatbot, sawal jawab aur likhai."),
      ("Google Gemini", "https://gemini.google.com/", "Gemini - Google ka AI assistant aur chatbot."),
      ("Claude AI", "https://claude.ai/", "Claude by Anthropic - AI chatbot, coding aur likhai."),
      ("DeepSeek", "https://chat.deepseek.com/", "DeepSeek - free AI chatbot."),
      ("Perplexity AI", "https://www.perplexity.ai/", "Perplexity - AI search aur jawab sources ke saath."),
      ("Microsoft Copilot", "https://copilot.microsoft.com/", "Copilot - Microsoft AI assistant."),
      ("Grok AI", "https://grok.com/", "Grok by xAI - AI chatbot."),
      ("Meta AI", "https://www.meta.ai/", "Meta AI - Facebook aur WhatsApp wala AI assistant."),
      ("Poe", "https://poe.com/", "Poe - ek jagah kai AI chatbot try karein.")]),
    ("browser", "browser",
     ["browser app", "web browser app", "fast browser"],
     ["browser", "web browser"],
     "web browser chrome firefox brave fast secure download",
     [("Google Chrome", "https://www.google.com/chrome/", "Chrome - Google ka fast web browser Android aur PC."),
      ("Mozilla Firefox", "https://www.mozilla.org/firefox/", "Firefox - private aur fast web browser."),
      ("Brave Browser", "https://brave.com/", "Brave - ad block wala private browser."),
      ("Microsoft Edge", "https://www.microsoft.com/edge", "Edge - Microsoft ka web browser."),
      ("Opera Browser", "https://www.opera.com/", "Opera - free VPN wala web browser."),
      ("Arc Browser", "https://arc.net/", "Arc - naya modern web browser."),
      ("DuckDuckGo Browser", "https://duckduckgo.com/", "DuckDuckGo - private search aur browser."),
      ("Vivaldi Browser", "https://vivaldi.com/", "Vivaldi - customizable web browser."),
      ("Tor Browser", "https://www.torproject.org/", "Tor Browser - zyada privacy ke liye browser.")]),
    ("vpn", "VPN",
     ["vpn app", "free vpn", "vpn download"],
     ["vpn"],
     "vpn free secure private proton windscribe download",
     [("Proton VPN", "https://protonvpn.com/", "Proton VPN - free plan wala secure VPN, data limit nahi."),
      ("Windscribe", "https://windscribe.com/", "Windscribe - free VPN 10GB mahina."),
      ("PrivadoVPN", "https://privadovpn.com/", "PrivadoVPN - free VPN plan ke saath."),
      ("TunnelBear", "https://www.tunnelbear.com/", "TunnelBear - asaan free VPN app."),
      ("Hotspot Shield", "https://www.hotspotshield.com/", "Hotspot Shield - free VPN basic plan."),
      ("Mullvad VPN", "https://mullvad.net/", "Mullvad - privacy wala VPN, account bina email."),
      ("NordVPN", "https://nordvpn.com/", "NordVPN - mashhoor paid VPN service."),
      ("Surfshark", "https://surfshark.com/", "Surfshark - sasta VPN, unlimited devices."),
      ("ExpressVPN", "https://www.expressvpn.com/", "ExpressVPN - fast paid VPN service.")]),
    ("pdf", "PDF tool",
     ["pdf banana", "pdf converter", "pdf editor", "pdf tool",
      "pdf merge", "pdf compress", "word to pdf", "pdf to word"],
     ["pdf"],
     "pdf converter editor merge compress online free tool",
     [("iLovePDF", "https://www.ilovepdf.com/", "iLovePDF - PDF merge, compress, convert online free."),
      ("Smallpdf", "https://smallpdf.com/", "Smallpdf - PDF converter aur editor online."),
      ("Sejda PDF", "https://www.sejda.com/", "Sejda - PDF editor aur converter online free."),
      ("PDF24", "https://www.pdf24.org/", "PDF24 - free PDF tools online."),
      ("Adobe Acrobat", "https://www.adobe.com/acrobat.html", "Adobe Acrobat - PDF editor aur reader."),
      ("Foxit PDF", "https://www.foxit.com/", "Foxit - PDF reader aur editor."),
      ("Soda PDF", "https://www.sodapdf.com/", "Soda PDF - online PDF converter aur editor.")]),
    ("music", "music app",
     ["music app", "gaana app", "song app", "music streaming"],
     ["music", "gaana", "song streaming"],
     "music streaming app songs spotify jiosaavn free",
     [("YouTube Music", "https://music.youtube.com/", "YouTube Music - gaane aur music videos online."),
      ("Spotify", "https://www.spotify.com/", "Spotify - music streaming app, gaane aur podcast."),
      ("JioSaavn", "https://www.jiosaavn.com/", "JioSaavn - Hindi aur Indian gaane online."),
      ("Gaana", "https://gaana.com/", "Gaana - Hindi gaane aur music app."),
      ("Apple Music", "https://music.apple.com/", "Apple Music - music streaming service."),
      ("Amazon Music", "https://music.amazon.in/", "Amazon Music - gaane streaming Prime ke saath."),
      ("Hungama Music", "https://www.hungama.com/", "Hungama - Bollywood gaane aur music."),
      ("SoundCloud", "https://soundcloud.com/", "SoundCloud - naye gaane aur artists."),
      ("Deezer", "https://www.deezer.com/", "Deezer - music streaming app.")]),
    ("downloader", "downloader",
     ["reels downloader", "video downloader", "instagram downloader",
      "tiktok downloader", "reel download", "status download"],
     ["downloader"],
     "instagram reels downloader video download online free",
     [("SnapInsta", "https://snapinsta.to/", "SnapInsta - Instagram reels, video aur photo downloader."),
      ("iGram", "https://igram.world/", "iGram - Instagram video aur reels downloader."),
      ("SaveInsta", "https://savesinsta.net/", "SaveInsta - Instagram reels downloader online."),
      ("SSSTik", "https://ssstik.io/", "SSSTik - TikTok video downloader bina watermark."),
      ("SnapTik", "https://snaptik.app/", "SnapTik - TikTok downloader online."),
      ("FastDL", "https://fastdl.app/", "FastDL - Instagram downloader reels aur story.")]),
    ("earning", "earning app",
     ["paisa kamana", "paisa kamane", "paise kamana", "paise kamane",
      "earn money", "online earning", "ghar baithe kaam",
      "ghar baithe paisa", "freelancing app"],
     ["earning", "freelancing", "work from home"],
     "earn money online freelancing upwork fiverr work from home",
     [("Upwork", "https://www.upwork.com/", "Upwork - freelancing kaam, client se paisa kamayein."),
      ("Fiverr", "https://www.fiverr.com/", "Fiverr - apni service bech kar online paisa kamayein."),
      ("Freelancer", "https://www.freelancer.com/", "Freelancer.com - online kaam aur projects."),
      ("Meesho", "https://www.meesho.com/", "Meesho - reselling se ghar baithe paisa kamayein."),
      ("PeoplePerHour", "https://www.peopleperhour.com/", "PeoplePerHour - freelancing kaam online."),
      ("Clickworker", "https://www.clickworker.com/", "Clickworker - chhote online task se earning."),
      ("Toloka", "https://toloka.ai/", "Toloka - online task karke paisa kamayein."),
      ("Swagbucks", "https://www.swagbucks.com/", "Swagbucks - survey aur task se rewards.")]),
    ("shopping", "shopping app",
     ["shopping app", "online shopping app", "online shopping"],
     ["shopping"],
     "online shopping app amazon flipkart meesho offer",
     [("Amazon India", "https://www.amazon.in/", "Amazon India - online shopping, mobile aur electronics."),
      ("Flipkart", "https://www.flipkart.com/", "Flipkart - online shopping India, sale aur offer."),
      ("Meesho", "https://www.meesho.com/", "Meesho - sasti online shopping aur reselling."),
      ("Myntra", "https://www.myntra.com/", "Myntra - fashion aur kapde online shopping."),
      ("AJIO", "https://www.ajio.com/", "AJIO - fashion shopping app Reliance ka."),
      ("Snapdeal", "https://www.snapdeal.com/", "Snapdeal - online shopping saste daam."),
      ("JioMart", "https://www.jiomart.com/", "JioMart - grocery aur shopping online."),
      ("Daraz", "https://www.daraz.pk/", "Daraz Pakistan - online shopping."),
      ("Noon", "https://www.noon.com/", "Noon - Saudi aur UAE online shopping."),
      ("Temu", "https://www.temu.com/", "Temu - sasti online shopping app.")]),
    ("job", "job app",
     ["job app", "naukri app", "job dhundna", "naukri dhundna"],
     ["job", "jobs", "naukri", "vacancy"],
     "jobs naukri vacancy hiring apply online careers",
     [("Naukri", "https://www.naukri.com/", "Naukri.com - India ki sabse badi job website."),
      ("Bayt", "https://www.bayt.com/", "Bayt - Saudi aur Gulf jobs website."),
      ("LinkedIn Jobs", "https://www.linkedin.com/jobs/", "LinkedIn Jobs - professional naukri aur networking."),
      ("Indeed India", "https://in.indeed.com/", "Indeed - job search India aur duniya bhar."),
      ("Internshala", "https://internshala.com/", "Internshala - internship aur fresher jobs."),
      ("Apna", "https://apna.co/", "Apna - local jobs aur naukri app."),
      ("Foundit", "https://www.foundit.in/", "Foundit - job search website India."),
      ("Shine", "https://www.shine.com/", "Shine.com - jobs aur career website."),
      ("Sarkari Result", "https://www.sarkariresult.com/", "Sarkari Result - sarkari naukri aur result."),
      ("WorkIndia", "https://www.workindia.in/", "WorkIndia - local naukri app.")]),
    ("study", "study app",
     ["study app", "padhai app", "online course app", "exam app"],
     ["study", "padhai", "online course", "learning app"],
     "online study course exam preparation physics wallah unacademy",
     [("Physics Wallah", "https://www.pw.live/", "Physics Wallah - JEE NEET aur board padhai saste course."),
      ("Unacademy", "https://unacademy.com/", "Unacademy - online course aur exam preparation."),
      ("Khan Academy", "https://www.khanacademy.org/", "Khan Academy - free padhai maths science sab."),
      ("Coursera", "https://www.coursera.org/", "Coursera - university online course certificate ke saath."),
      ("Udemy", "https://www.udemy.com/", "Udemy - online course har topic par."),
      ("Duolingo", "https://www.duolingo.com/", "Duolingo - English aur language seekhna free."),
      ("Vedantu", "https://www.vedantu.com/", "Vedantu - live online class school bachon ke liye."),
      ("Testbook", "https://testbook.com/", "Testbook - sarkari exam test preparation."),
      ("Adda247", "https://www.adda247.com/", "Adda247 - bank SSC railway exam preparation.")]),
    ("coding", "coding app",
     ["coding app", "coding seekhna", "programming app",
      "code seekhna hai"],
     ["coding", "programming"],
     "learn coding programming practice geeksforgeeks leetcode",
     [("GeeksforGeeks", "https://www.geeksforgeeks.org/", "GeeksforGeeks - coding seekhna aur interview preparation."),
      ("LeetCode", "https://leetcode.com/", "LeetCode - coding practice aur interview sawal."),
      ("HackerRank", "https://www.hackerrank.com/", "HackerRank - coding practice aur skill test."),
      ("CodeChef", "https://www.codechef.com/", "CodeChef - coding competition aur practice."),
      ("freeCodeCamp", "https://www.freecodecamp.org/", "freeCodeCamp - free coding course certificate ke saath."),
      ("W3Schools", "https://www.w3schools.com/", "W3Schools - HTML CSS JavaScript seekhna."),
      ("Codecademy", "https://www.codecademy.com/", "Codecademy - interactive coding course."),
      ("Coding Ninjas", "https://www.codingninjas.com/", "Coding Ninjas - coding course India."),
      ("Programiz", "https://www.programiz.com/", "Programiz - programming seekhna asaan bhasha me.")]),
    ("screen_recorder", "screen recorder",
     ["screen recorder", "screen recording app", "screen record karna"],
     ["screen record"],
     "screen recorder app record mobile pc obs free",
     [("OBS Studio", "https://obsproject.com/", "OBS Studio - free screen recorder PC ke liye."),
      ("Mobizen", "https://www.mobizen.com/", "Mobizen - mobile screen recorder app."),
      ("Loom", "https://www.loom.com/", "Loom - screen recording aur video message."),
      ("Bandicam", "https://www.bandicam.com/", "Bandicam - PC screen recorder game recording."),
      ("ShareX", "https://getsharex.com/", "ShareX - free screen capture aur recorder Windows."),
      ("Camtasia", "https://www.techsmith.com/camtasia/", "Camtasia - screen recording aur video editing.")]),
    ("file_transfer", "file transfer",
     ["file transfer", "file bhejna", "badi file bhejna",
      "file share karna"],
     ["file share", "send file"],
     "send large files transfer online wetransfer free",
     [("WeTransfer", "https://wetransfer.com/", "WeTransfer - badi file bhejna online free."),
      ("Send Anywhere", "https://send-anywhere.com/", "Send Anywhere - file transfer phone se phone."),
      ("Snapdrop", "https://snapdrop.net/", "Snapdrop - paas wale device ko file bhejna browser se."),
      ("PairDrop", "https://pairdrop.net/", "PairDrop - local network file share browser se."),
      ("Filemail", "https://www.filemail.com/", "Filemail - badi file email se bhejna."),
      ("Smash", "https://fromsmash.com/", "Smash - badi file transfer online."),
      ("Wormhole", "https://wormhole.app/", "Wormhole - secure file sharing link se.")]),
    ("scanner", "document scanner",
     ["document scanner", "scanner app", "scan karna hai",
      "photo scan karna"],
     ["scanner", "scan app"],
     "document scanner app scan pdf camscanner free",
     [("CamScanner", "https://www.camscanner.com/", "CamScanner - document scanner app PDF banayein."),
      ("Adobe Scan", "https://www.adobe.com/acrobat/mobile/scanner-app.html", "Adobe Scan - free document scanner app."),
      ("Microsoft Lens", "https://www.microsoft.com/en-us/microsoft-365/onedrive/online-file-storage", "Microsoft Lens - document aur whiteboard scanner."),
      ("Genius Scan", "https://thegrizzlylabs.com/genius-scan/", "Genius Scan - document scanner app."),
      ("Scanbot", "https://scanbot.io/", "Scanbot - document scanner aur PDF app."),
      ("ABBYY FineReader", "https://www.abbyy.com/finereader/", "ABBYY FineReader - OCR aur document scan software.")]),
    ("weather", "weather app",
     ["weather app", "mausam app"],
     ["weather", "mausam"],
     "weather forecast temperature today mausam",
     [("Weather.com", "https://weather.com/", "Weather.com - mausam forecast duniya bhar."),
      ("AccuWeather", "https://www.accuweather.com/", "AccuWeather - sahi mausam forecast."),
      ("IMD Mausam", "https://mausam.imd.gov.in/", "IMD - India ka sarkari mausam vibhag."),
      ("Windy", "https://www.windy.com/", "Windy - hawa barish ka live mausam map."),
      ("BBC Weather", "https://www.bbc.com/weather", "BBC Weather - mausam forecast.")]),
    ("news", "news app",
     ["news app", "khabar app", "samachar app"],
     ["news", "khabar", "samachar"],
     "news today latest headlines khabar",
     [("NDTV", "https://www.ndtv.com/", "NDTV - India aur duniya ki taaza khabar."),
      ("Aaj Tak", "https://www.aajtak.in/", "Aaj Tak - Hindi news live khabar."),
      ("BBC News", "https://www.bbc.com/news", "BBC - duniya bhar ki khabar English me."),
      ("Times of India", "https://timesofindia.indiatimes.com/", "Times of India - English news India."),
      ("Dawn", "https://www.dawn.com/", "Dawn - Pakistan ki English khabar."),
      ("Arab News", "https://www.arabnews.com/", "Arab News - Saudi Arabia ki English khabar."),
      ("Al Jazeera", "https://www.aljazeera.com/", "Al Jazeera - duniya ki khabar English Arabic.")]),
    ("cricket", "cricket score",
     ["cricket score app", "live score app"],
     ["cricket score", "live score"],
     "cricket live score match ipl cricbuzz",
     [("Cricbuzz", "https://www.cricbuzz.com/", "Cricbuzz - cricket live score aur commentary."),
      ("ESPNcricinfo", "https://www.espncricinfo.com/", "ESPNcricinfo - cricket score khabar aur record."),
      ("ICC Cricket", "https://www.icc-cricket.com/", "ICC - international cricket official website."),
      ("BCCI", "https://www.bcci.tv/", "BCCI - Indian cricket board official."),
      ("IPL", "https://www.iplt20.com/", "IPL - Indian Premier League official website.")]),
    ("train", "train ticket",
     ["train ticket booking", "train ticket", "railway ticket",
      "pnr status"],
     ["train booking", "railway booking"],
     "train ticket booking irctc pnr status railway",
     [("IRCTC", "https://www.irctc.co.in/", "IRCTC - train ticket booking sarkari website."),
      ("Ixigo Trains", "https://www.ixigo.com/trains", "Ixigo - train ticket aur PNR status."),
      ("ConfirmTKT", "https://www.confirmtkt.com/", "ConfirmTKT - train ticket booking aur PNR prediction."),
      ("RailYatri", "https://www.railyatri.in/", "RailYatri - train ticket aur khana booking."),
      ("MakeMyTrip Trains", "https://www.makemytrip.com/railways/", "MakeMyTrip - train ticket booking online."),
      ("redRail", "https://www.redrail.in/", "redRail - train ticket booking redBus ka.")]),
    ("travel_booking", "hotel flight booking",
     ["hotel booking", "flight booking", "flight ticket",
      "hotel book karna", "ticket booking app"],
     ["hotel", "flight", "travel booking"],
     "hotel flight booking travel makemytrip booking agoda",
     [("MakeMyTrip", "https://www.makemytrip.com/", "MakeMyTrip - flight hotel train booking India."),
      ("Goibibo", "https://www.goibibo.com/", "Goibibo - flight aur hotel booking saste daam."),
      ("Booking.com", "https://www.booking.com/", "Booking.com - hotel booking duniya bhar."),
      ("Agoda", "https://www.agoda.com/", "Agoda - hotel booking Asia aur duniya."),
      ("EaseMyTrip", "https://www.easemytrip.com/", "EaseMyTrip - flight booking bina convenience fee."),
      ("Cleartrip", "https://www.cleartrip.com/", "Cleartrip - flight aur hotel booking."),
      ("Yatra", "https://www.yatra.com/", "Yatra - flight hotel holiday booking."),
      ("Airbnb", "https://www.airbnb.co.in/", "Airbnb - ghar aur room kiraye par travel me."),
      ("Skyscanner", "https://www.skyscanner.co.in/", "Skyscanner - sasti flight dhundna compare karke.")]),
    ("food_delivery", "food delivery app",
     ["food delivery", "khana order", "food order app",
      "khana mangwana"],
     ["food order", "restaurant app"],
     "food delivery order restaurant zomato swiggy talabat",
     [("Zomato", "https://www.zomato.com/", "Zomato - khana order online restaurant se."),
      ("Swiggy", "https://www.swiggy.com/", "Swiggy - food delivery aur Instamart grocery."),
      ("Talabat", "https://www.talabat.com/", "Talabat - Saudi Gulf food delivery."),
      ("HungerStation", "https://hungerstation.com/", "HungerStation - Saudi Arabia food delivery."),
      ("Jahez", "https://www.jahez.net/", "Jahez - Saudi food delivery app."),
      ("Foodpanda Pakistan", "https://www.foodpanda.pk/", "Foodpanda - Pakistan food delivery."),
      ("Uber Eats", "https://www.ubereats.com/", "Uber Eats - khana delivery online."),
      ("DoorDash", "https://www.doordash.com/", "DoorDash - food delivery America me.")]),
    ("cab", "cab app",
     ["cab booking", "taxi app", "cab app", "ride booking"],
     ["cab", "taxi"],
     "cab taxi ride booking uber ola rapido careem",
     [("Uber", "https://www.uber.com/", "Uber - cab booking duniya bhar."),
      ("Ola Cabs", "https://www.olacabs.com/", "Ola - India cab booking app."),
      ("Rapido", "https://rapido.bike/", "Rapido - bike taxi aur auto booking sasta."),
      ("Careem", "https://www.careem.com/", "Careem - Saudi Gulf cab aur delivery."),
      ("Bolt", "https://bolt.eu/", "Bolt - cab ride booking app."),
      ("inDrive", "https://indrive.com/", "inDrive - apna kiraya khud tay karke cab."),
      ("BluSmart", "https://blusmart.com/", "BluSmart - electric cab booking India.")]),
    ("banking_app", "banking app",
     ["banking app", "banking apps", "bank app", "bank apps",
      "mobile banking", "net banking app", "online banking app",
      "banking wala app", "bank ka app"],
     ["banking", "mobile bank"],
     "banking app mobile banking net banking yono hdfc icici axis kotak",
     [("YONO SBI", "https://yonosbi.sbi/", "YONO SBI - State Bank of India mobile banking app, account balance aur paisa bhejna."),
      ("HDFC Bank MobileBanking", "https://www.hdfcbank.com/", "HDFC Bank - mobile banking app, account, card aur loan India."),
      ("ICICI iMobile Pay", "https://www.icicibank.com/mobile-banking/imobile-pay", "ICICI iMobile Pay - ICICI Bank mobile banking aur UPI app."),
      ("Axis Bank Mobile App", "https://www.axisbank.com/", "Axis Bank - mobile banking app, account aur card India."),
      ("Kotak Mobile Banking", "https://www.kotak.com/", "Kotak Mahindra Bank - mobile banking app aur account."),
      ("PNB One", "https://www.pnbindia.in/", "PNB One - Punjab National Bank mobile banking app."),
      ("bob World", "https://www.bankofbaroda.in/", "bob World - Bank of Baroda mobile banking app."),
      ("Paytm", "https://paytm.com/", "Paytm - UPI, wallet, recharge aur bill payment app."),
      ("PhonePe", "https://www.phonepe.com/", "PhonePe - UPI payment aur paisa bhejne wala app."),
      ("Google Pay", "https://pay.google.com/", "Google Pay - UPI paisa bhejna aur payment app."),
      ("Al Rajhi Bank App", "https://www.alrajhibank.com.sa/", "Al Rajhi Bank - Saudi Arabia mobile banking app, account aur card."),
      ("SNB AlAhli Mobile", "https://www.alahli.com/", "SNB - Saudi National Bank mobile banking app."),
      ("STC Pay", "https://www.stcpay.com.sa/", "STC Pay - Saudi Arabia digital wallet aur paisa bhejna."),
      ("JazzCash", "https://www.jazzcash.com.pk/", "JazzCash - Pakistan mobile banking aur paisa bhejna."),
      ("Easypaisa", "https://easypaisa.com.pk/", "Easypaisa - Pakistan mobile account aur paisa bhejna."),
      ("Meezan Bank App", "https://www.meezanbank.com/", "Meezan Bank - Pakistan Islamic mobile banking app."),
      ("HBL Mobile", "https://www.hbl.com/", "HBL Mobile - Habib Bank Pakistan mobile banking app.")]),
    ("payment", "payment app",
     ["payment app", "upi app", "paisa bhejne wala app",
      "money transfer app", "send money", "send money app",
      "money bhejne wala app"],
     ["upi", "payment", "money transfer"],
     "upi payment app phonepe google pay paytm money transfer",
     [("PhonePe", "https://www.phonepe.com/", "PhonePe - UPI payment aur recharge app."),
      ("Google Pay", "https://pay.google.com/", "Google Pay - UPI paisa bhejna aur payment."),
      ("Paytm", "https://paytm.com/", "Paytm - UPI wallet recharge bill payment."),
      ("BHIM UPI", "https://www.bhimupi.org.in/", "BHIM - sarkari UPI payment app NPCI ka."),
      ("MobiKwik", "https://www.mobikwik.com/", "MobiKwik - wallet aur UPI payment."),
      ("JazzCash", "https://www.jazzcash.com.pk/", "JazzCash - Pakistan mobile payment."),
      ("Easypaisa", "https://easypaisa.com.pk/", "Easypaisa - Pakistan paisa bhejna mobile se."),
      ("STC Pay", "https://www.stcpay.com.sa/", "STC Pay - Saudi Arabia digital payment wallet.")]),
    ("antivirus", "antivirus",
     ["antivirus app", "antivirus software"],
     ["antivirus"],
     "antivirus security protection malware bitdefender norton",
     [("Bitdefender", "https://www.bitdefender.com/", "Bitdefender - best antivirus protection."),
      ("Norton", "https://us.norton.com/", "Norton - antivirus aur security software."),
      ("Malwarebytes", "https://www.malwarebytes.com/", "Malwarebytes - malware hatane wala antivirus."),
      ("Avast", "https://www.avast.com/", "Avast - free antivirus app."),
      ("AVG Antivirus", "https://www.avg.com/", "AVG - free antivirus protection."),
      ("ESET", "https://www.eset.com/", "ESET - antivirus security software."),
      ("Quick Heal", "https://www.quickheal.com/", "Quick Heal - Indian antivirus company."),
      ("Kaspersky", "https://www.kaspersky.com/", "Kaspersky - antivirus aur internet security.")]),
    ("cleaner", "cleaner app",
     ["cleaner app", "phone cleaner", "storage cleaner",
      "junk cleaner"],
     ["cleaner", "booster"],
     "phone cleaner storage junk files ccleaner",
     [("Files by Google", "https://files.google.com/", "Files by Google - junk saaf karna aur storage khali."),
      ("CCleaner", "https://www.ccleaner.com/", "CCleaner - PC aur mobile cleaner mashhoor company ka."),
      ("BleachBit", "https://www.bleachbit.org/", "BleachBit - free open source cleaner PC ke liye.")]),
    ("keyboard", "keyboard app",
     ["keyboard app", "hindi keyboard", "urdu keyboard"],
     ["keyboard"],
     "keyboard app typing gboard swiftkey hindi urdu",
     [("Microsoft SwiftKey", "https://www.microsoft.com/en-us/swiftkey", "SwiftKey - smart keyboard app kai bhasha me."),
      ("Grammarly Keyboard", "https://www.grammarly.com/", "Grammarly - English theek likhne wala keyboard."),
      ("Fleksy Keyboard", "https://www.fleksy.com/", "Fleksy - tez typing keyboard app."),
      ("Typewise Keyboard", "https://www.typewise.app/", "Typewise - privacy wala keyboard app.")]),
    ("launcher", "launcher app",
     ["launcher app", "home screen launcher"],
     ["launcher"],
     "android launcher home screen nova niagara customize",
     [("Nova Launcher", "https://novalauncher.com/", "Nova Launcher - Android home screen badalna."),
      ("Niagara Launcher", "https://niagaralauncher.app/", "Niagara - saaf suthra minimal launcher."),
      ("Smart Launcher", "https://smartlauncher.net/", "Smart Launcher - asaan Android launcher."),
      ("Lawnchair", "https://lawnchair.app/", "Lawnchair - free open source launcher Pixel jaisa.")]),
    ("wallpaper", "wallpaper app",
     ["wallpaper app", "wallpaper download", "hd wallpaper"],
     ["wallpaper"],
     "hd wallpaper download free pexels unsplash zedge",
     [("Pexels", "https://www.pexels.com/", "Pexels - free HD photo aur wallpaper."),
      ("Pixabay", "https://pixabay.com/", "Pixabay - free wallpaper aur photo."),
      ("Unsplash", "https://unsplash.com/", "Unsplash - high quality free photo wallpaper."),
      ("Zedge", "https://www.zedge.net/", "Zedge - wallpaper ringtone download app."),
      ("WallpaperAccess", "https://wallpaperaccess.com/", "WallpaperAccess - HD wallpaper download."),
      ("Wallhaven", "https://wallhaven.cc/", "Wallhaven - wallpaper collection HD.")]),
    ("ringtone", "ringtone app",
     ["ringtone app", "ringtone download", "new ringtone"],
     ["ringtone"],
     "ringtone download free zedge mobile tone",
     [("Zedge Ringtones", "https://www.zedge.net/ringtones", "Zedge - ringtone download free mobile ke liye."),
      ("Audiko", "https://audiko.net/", "Audiko - ringtone banana aur download."),
      ("MobCup", "https://mobcup.net/", "MobCup - ringtone download website.")]),
    ("status", "status app",
     ["status saver", "whatsapp status", "status app",
      "shayari status"],
     ["status video"],
     "whatsapp status video shayari sharechat moj",
     [("ShareChat", "https://sharechat.com/", "ShareChat - Hindi status video aur shayari."),
      ("Moj", "https://mojapp.in/", "Moj - short video aur status app India."),
      ("Josh", "https://myjosh.in/", "Josh - short video status app.")]),
    ("subtitle", "subtitle app",
     ["subtitle app", "caption app", "subtitles banana",
      "auto caption"],
     ["subtitle", "caption"],
     "subtitle caption generator video kapwing veed descript",
     [("Kapwing", "https://www.kapwing.com/", "Kapwing - auto subtitle aur caption video me."),
      ("VEED", "https://www.veed.io/", "VEED - online video editor auto subtitle ke saath."),
      ("Descript", "https://www.descript.com/", "Descript - video editing aur caption likh kar."),
      ("Happy Scribe", "https://www.happyscribe.com/", "Happy Scribe - subtitle aur transcription service."),
      ("CapCut Captions", "https://www.capcut.com/", "CapCut - auto caption reels video me free.")]),
    ("voice_changer", "voice changer",
     ["voice changer", "awaz badalna", "voice change app"],
     ["voice change"],
     "voice changer app awaz badalna voicemod ai voice",
     [("Voicemod", "https://www.voicemod.net/", "Voicemod - live voice changer PC gaming ke liye."),
      ("ElevenLabs", "https://elevenlabs.io/", "ElevenLabs - AI voice banana aur badalna."),
      ("Voice.ai", "https://voice.ai/", "Voice.ai - real time AI voice changer."),
      ("Clownfish Voice Changer", "https://clownfish-translator.com/voicechanger/", "Clownfish - free voice changer Windows."),
      ("MorphVox", "https://screamingbee.com/", "MorphVox - voice changer software.")]),
    ("bg_remover", "background remover",
     ["background remover", "background hatana", "bg remover",
      "background remove karna"],
     ["background remove"],
     "background remover photo online free remove bg",
     [("Remove.bg", "https://www.remove.bg/", "Remove.bg - photo ka background hatana online free."),
      ("Photoroom", "https://www.photoroom.com/", "Photoroom - background remover aur product photo."),
      ("Canva Background Remover", "https://www.canva.com/features/background-remover/", "Canva - background remover online tool."),
      ("Pixlr Background Remover", "https://pixlr.com/remove-background/", "Pixlr - free background remover online."),
      ("Fotor Background Remover", "https://www.fotor.com/features/background-remover/", "Fotor - AI background remover."),
      ("Slazzer", "https://www.slazzer.com/", "Slazzer - background remove API aur tool.")]),
    ("logo", "logo maker",
     ["logo maker", "logo banana", "logo design app"],
     ["logo design"],
     "logo maker design free canva looka brand",
     [("Canva Logo Maker", "https://www.canva.com/create/logos/", "Canva - logo banana free online design."),
      ("Looka", "https://looka.com/", "Looka - AI logo maker brand design."),
      ("LogoMaker", "https://www.logomaker.com/", "LogoMaker - asaan logo banana online."),
      ("DesignEvo", "https://www.designevo.com/", "DesignEvo - free logo maker templates."),
      ("Adobe Express Logo", "https://www.adobe.com/express/create/logo", "Adobe Express - logo maker free."),
      ("Freepik Logo", "https://www.freepik.com/", "Freepik - logo design aur vector free.")]),
    ("resume", "resume maker",
     ["resume maker", "resume banana", "cv banana", "resume builder"],
     ["resume", "cv maker"],
     "resume maker builder cv template canva novoresume",
     [("Canva Resume", "https://www.canva.com/resumes/", "Canva - resume banana free templates ke saath."),
      ("Novoresume", "https://novoresume.com/", "Novoresume - professional resume builder."),
      ("Resume.io", "https://resume.io/", "Resume.io - online resume maker asaan."),
      ("Zety", "https://zety.com/", "Zety - resume builder aur templates."),
      ("Kickresume", "https://www.kickresume.com/", "Kickresume - AI resume maker."),
      ("Enhancv", "https://enhancv.com/", "Enhancv - modern resume builder."),
      ("FlowCV", "https://flowcv.com/", "FlowCV - free resume maker bina watermark.")]),
    ("invoice", "billing app",
     ["billing app", "invoice app", "dukaan billing",
      "shop billing software", "gst billing"],
     ["invoice", "billing"],
     "billing invoice app shop gst vyapar khatabook tally",
     [("Vyapar", "https://vyaparapp.in/", "Vyapar - dukaan billing aur GST invoice app."),
      ("Khatabook", "https://khatabook.com/", "Khatabook - udhaar khata aur billing app."),
      ("myBillBook", "https://mybillbook.in/", "myBillBook - GST billing software dukaan ke liye."),
      ("Zoho Invoice", "https://www.zoho.com/invoice/", "Zoho Invoice - free invoice banana online."),
      ("Tally", "https://tallysolutions.com/", "Tally - accounting aur billing software India."),
      ("Marg ERP", "https://margerp.com/", "Marg - billing aur inventory software."),
      ("Swipe Billing", "https://getswipe.in/", "Swipe - GST billing app chhoti dukaan ke liye.")]),
    ("whatsapp_tools", "WhatsApp business tool",
     ["whatsapp business tool", "whatsapp marketing",
      "whatsapp api", "whatsapp bulk message"],
     ["whatsapp business"],
     "whatsapp business api marketing tool wati aisensy",
     [("WhatsApp Business", "https://www.whatsapp.com/business/", "WhatsApp Business - dukaan ke liye official app."),
      ("Wati", "https://www.wati.io/", "Wati - WhatsApp API marketing tool."),
      ("AiSensy", "https://aisensy.com/", "AiSensy - WhatsApp marketing India ke liye."),
      ("Interakt", "https://www.interakt.shop/", "Interakt - WhatsApp business tool dukaan ke liye."),
      ("Gallabox", "https://gallabox.com/", "Gallabox - WhatsApp API aur chatbot."),
      ("DoubleTick", "https://doubletick.io/", "DoubleTick - WhatsApp business CRM.")]),
]
# ---- Sab ki list: har main category par list (user 2026-12-19) ----
# Purani categories me aur sites, aur nayi categories, taaki
# "shopping app / video app / health app ..." har search par
# mashhoor naam ki list aaye. India pehle, phir Saudi/Pakistan/world.
_EXTRA_SITES = {
    "music": [("Wynk Music", "https://wynk.in/", "Wynk - Hindi gaane aur music app Airtel ka."),
              ("Hungama Music", "https://www.hungama.com/music", "Hungama Music - Bollywood gaane online."),
              ("Anghami", "https://www.anghami.com/", "Anghami - Arabic aur international music app.")],
    "video_editing": [("PowerDirector", "https://www.cyberlink.com/products/powerdirector-video-editing-software/", "PowerDirector - video editing app mobile aur PC."),
                      ("Alight Motion", "https://alightcreative.com/", "Alight Motion - animation aur video editing app."),
                      ("YouCut", "https://play.google.com/store/apps/details?id=com.camerasideas.trimmer", "YouCut - free video editor bina watermark.")],
    "study": [("BYJU'S", "https://byjus.com/", "BYJUS - online padhai school aur exam ke liye."),
              ("Doubtnut", "https://www.doubtnut.com/", "Doubtnut - maths science sawal ka jawab photo se."),
              ("Toppr", "https://www.toppr.com/", "Toppr - board aur JEE NEET padhai app.")],
    "payment": [("Amazon Pay", "https://www.amazon.in/amazonpay", "Amazon Pay - UPI aur bill payment."),
                ("Freecharge", "https://www.freecharge.in/", "Freecharge - recharge aur bill payment app."),
                ("CRED", "https://cred.club/", "CRED - credit card bill payment rewards ke saath.")],
    "news": [("ABP News", "https://www.abplive.com/", "ABP News - Hindi khabar live."),
             ("India TV", "https://www.indiatvnews.com/", "India TV - Hindi news channel khabar."),
             ("Geo News", "https://www.geo.tv/", "Geo News - Pakistan ki khabar Urdu me."),
             ("Saudi Gazette", "https://saudigazette.com.sa/", "Saudi Gazette - Saudi Arabia English news.")],
    "weather": [("Skymet Weather", "https://www.skymetweather.com/", "Skymet - India mausam aur barish forecast."),
                ("Timeanddate Weather", "https://www.timeanddate.com/weather/", "Timeanddate - sheher ka mausam forecast."),
                ("Saudi NCM", "https://ncm.gov.sa/", "NCM - Saudi Arabia sarkari mausam vibhag.")],
    "cab": [("Namma Yatri", "https://nammayatri.in/", "Namma Yatri - auto cab booking bina commission."),
            ("Meru Cabs", "https://www.meru.in/", "Meru - cab booking India."),
            ("Jeeny", "https://www.jeeny.me/", "Jeeny - Saudi Arabia cab ride app.")],
    "scanner": [("Clear Scanner", "https://www.indymobileapp.com/", "Clear Scanner - document scan PDF app."),
                ("Google Drive Scan", "https://drive.google.com/", "Google Drive - document scan karke PDF save karein."),
                ("PDF Scanner", "https://www.pdfscannerapp.com/", "PDF Scanner - kagaz scan karke PDF banayein.")],
    "downloader": [("SaveFrom", "https://en.savefrom.net/", "SaveFrom - online video downloader."),
                   ("Y2Mate", "https://www.y2mate.com/", "Y2Mate - video aur MP3 downloader online."),
                   ("FastSave", "https://fastsave.app/", "FastSave - Instagram reels downloader.")],
    "antivirus": [("Microsoft Defender", "https://www.microsoft.com/en-us/windows/comprehensive-security", "Microsoft Defender - Windows ka apna antivirus."),
                  ("TotalAV", "https://www.totalav.com/", "TotalAV - antivirus protection app."),
                  ("McAfee", "https://www.mcafee.com/", "McAfee - antivirus aur security software.")],
    "keyboard": [("Gboard", "https://support.google.com/gboard/", "Gboard - Google keyboard Hindi Urdu typing ke saath."),
                 ("Indic Keyboard", "https://indic.app/", "Indic Keyboard - Hindi aur Indian bhasha keyboard."),
                 ("Urdu Keyboard", "https://www.urdukeyboard.com/", "Urdu Keyboard - Urdu typing online.")],
    "wallpaper": [("Backdrops", "https://backdrops.io/", "Backdrops - HD wallpaper app."),
                  ("Walpy", "https://walpy.app/", "Walpy - wallpaper app roz naye wallpaper."),
                  ("Wallpaper Cave", "https://wallpapercave.com/", "Wallpaper Cave - HD wallpaper download.")],
    "ringtone": [("Mobile9 Ringtones", "https://www.mobile9.com/", "Mobile9 - ringtone aur wallpaper download."),
                 ("Phoneky", "https://phoneky.com/", "Phoneky - ringtone download free."),
                 ("Tones7", "https://tones7.com/", "Tones7 - MP3 ringtone download.")],
    "status": [("Chingari", "https://chingari.io/", "Chingari - short video aur status app India."),
               ("Roposo", "https://www.roposo.com/", "Roposo - short video app India."),
               ("SnackVideo", "https://www.snackvideo.com/", "SnackVideo - short video aur status app.")],
    "resume": [("Resume Worded", "https://resumeworded.com/", "Resume Worded - AI resume check aur sudhar."),
               ("Rezi", "https://www.rezi.ai/", "Rezi - AI resume maker."),
               ("Naukri Resume Maker", "https://www.naukri.com/resume-maker", "Naukri - resume banana job ke liye.")],
    "invoice": [("OkCredit", "https://okcredit.in/", "OkCredit - dukaan udhaar khata app."),
                ("Zoho Books", "https://www.zoho.com/books/", "Zoho Books - billing aur accounting software."),
                ("Busy Accounting", "https://busy.in/", "Busy - GST billing accounting software India.")],
    "subtitle": [("Subtitle Edit", "https://www.nikse.dk/subtitleedit", "Subtitle Edit - subtitle banana aur theek karna."),
                 ("Opensubtitles", "https://www.opensubtitles.org/", "OpenSubtitles - film subtitle download."),
                 ("SubDL", "https://subdl.com/", "SubDL - subtitle download website.")],
    "voice_changer": [("VoiceMod Mobile", "https://www.voicemod.net/en/mobile-app/", "Voicemod Mobile - awaz badalna phone par."),
                      ("BVoice", "https://bvoice.app/", "BVoice - voice changer app."),
                      ("Resemble AI", "https://www.resemble.ai/", "Resemble - AI voice banana.")],
    "bg_remover": [("Adobe Express Background Remover", "https://www.adobe.com/express/feature/image/remove-background", "Adobe Express - background hatana free online."),
                   ("Removal.ai", "https://removal.ai/", "Removal.ai - AI background remover."),
                   ("Cutout.pro", "https://www.cutout.pro/", "Cutout.pro - background remover aur photo tool.")],
    "file_transfer": [("SHAREit", "https://www.ushareit.com/", "SHAREit - file transfer phone se phone tez."),
                      ("Xender", "https://www.xender.com/", "Xender - file share app bina internet."),
                      ("Files by Google Share", "https://files.google.com/", "Files by Google - paas wale phone ko file bhejna.")],
    "screen_recorder": [("AZ Screen Recorder", "https://azscreenrecorder.pro/", "AZ Screen Recorder - mobile screen recording app."),
                        ("XRecorder", "https://xrecorder.app/", "XRecorder - screen recorder video app."),
                        ("DU Recorder", "https://www.du-recorder.com/", "DU Recorder - screen recording app.")],
    "launcher": [("Microsoft Launcher", "https://www.microsoft.com/en-us/launcher", "Microsoft Launcher - Android home screen."),
                 ("Apex Launcher", "https://apexlauncher.com/", "Apex Launcher - Android customize launcher."),
                 ("Hyperion Launcher", "https://hyperionlauncher.com/", "Hyperion - saaf Android launcher.")],
    "cleaner": [("SD Maid", "https://sdmaid.darken.eu/", "SD Maid - phone saaf karne wala mashhoor app."),
                ("AVG Cleaner", "https://play.google.com/store/apps/details?id=com.avg.cleaner", "AVG Cleaner - junk saaf aur storage khali."),
                ("Avast Cleanup", "https://www.avast.com/cleanup", "Avast Cleanup - phone cleaner app.")],
    "shopping": [("Nykaa", "https://www.nykaa.com/", "Nykaa - beauty aur fashion shopping India."),
                 ("Croma", "https://www.croma.com/", "Croma - electronics aur mobile shopping."),
                 ("Reliance Digital", "https://www.reliancedigital.in/", "Reliance Digital - electronics shopping."),
                 ("AliExpress", "https://www.aliexpress.com/", "AliExpress - duniya bhar se sasti shopping."),
                 ("Jarir Bookstore", "https://www.jarir.com/", "Jarir - Saudi Arabia electronics aur kitab shopping."),
                 ("Extra Stores", "https://www.extra.com/", "Extra - Saudi Arabia electronics shopping.")],
    "job": [("Sarkari Naukri", "https://www.sarkarinaukri.com/", "Sarkari Naukri - govt job khabar."),
            ("FreeJobAlert", "https://www.freejobalert.com/", "FreeJobAlert - sarkari naukri aur result."),
            ("Rozee.pk", "https://www.rozee.pk/", "Rozee - Pakistan jobs website."),
            ("Jadarat", "https://jadarat.sa/", "Jadarat - Saudi Arabia sarkari naukri portal.")],
    "browser": [("Samsung Internet", "https://www.samsung.com/apps/samsung-internet/", "Samsung Internet - Samsung phone ka browser."),
                ("Kiwi Browser", "https://kiwibrowser.com/", "Kiwi Browser - extension wala Android browser."),
                ("Yandex Browser", "https://browser.yandex.com/", "Yandex Browser - fast web browser.")],
    "vpn": [("Psiphon", "https://psiphon.ca/", "Psiphon - free VPN band website kholne ke liye."),
            ("1.1.1.1 WARP", "https://one.one.one.one/", "1.1.1.1 WARP by Cloudflare - fast private internet."),
            ("Windscribe", "https://windscribe.com/", "Windscribe - free VPN 10GB mahina.")],
    "pdf": [("PDFescape", "https://www.pdfescape.com/", "PDFescape - online PDF editor free."),
            ("Jotform PDF Editor", "https://www.jotform.com/pdf-editor/", "Jotform - PDF editor online."),
            ("Canva PDF Editor", "https://www.canva.com/pdf-editor/", "Canva - PDF edit karna online free.")],
    "cricket": [("Sportskeeda Cricket", "https://www.sportskeeda.com/cricket", "Sportskeeda - cricket khabar aur live score."),
                ("CricTracker", "https://www.crictracker.com/", "CricTracker - cricket khabar aur score."),
                ("PCB", "https://www.pcb.com.pk/", "PCB - Pakistan Cricket Board official."),
                ("PSL", "https://psl-t20.com/", "PSL - Pakistan Super League official.")],
    "train": [("NTES Train Enquiry", "https://enquiry.indianrail.gov.in/mntes/", "NTES - train kahan hai live status sarkari."),
              ("Where is My Train", "https://whereismytrain.in/", "Where is My Train - train live status bina internet bhi."),
              ("Pakistan Railways", "https://www.pakrail.gov.pk/", "Pakistan Railways - train ticket aur timing."),
              ("Saudi Arabia Railways", "https://www.sar.com.sa/", "SAR - Saudi Arabia train booking.")],
    "travel_booking": [("Ixigo Flights", "https://www.ixigo.com/flights", "Ixigo - sasti flight booking India."),
                       ("Hopper", "https://www.hopper.com/", "Hopper - flight hotel saste daam par."),
                       ("Wego", "https://www.wego.com/", "Wego - flight hotel compare Saudi Gulf."),
                       ("Almosafer", "https://www.almosafer.com/", "Almosafer - Saudi Arabia flight hotel booking."),
                       ("Sastaticket", "https://www.sastaticket.pk/", "Sastaticket - Pakistan flight hotel booking.")],
    "food_delivery": [("Blinkit", "https://blinkit.com/", "Blinkit - 10 minute grocery delivery India."),
                      ("Zepto", "https://www.zeptonow.com/", "Zepto - tez grocery delivery app."),
                      ("BigBasket", "https://www.bigbasket.com/", "BigBasket - online grocery shopping."),
                      ("Mrsool", "https://mrsool.co/", "Mrsool - Saudi Arabia delivery app sab kuch.")],
    "ai_chatbot": [("Poe AI", "https://poe.com/", "Poe - kai AI chatbot ek jagah."),
                   ("HuggingChat", "https://huggingface.co/chat/", "HuggingChat - free open AI chatbot."),
                   ("You.com AI", "https://you.com/", "You.com - AI search aur chatbot.")],
    "ai_video": [("Runway Gen", "https://runwayml.com/", "Runway - AI video generator professional."),
                 ("Google Flow Veo", "https://labs.google/flow/", "Google Flow - Veo AI video banana.")],
    "photo_editing": [("Snapseed", "https://support.google.com/snapseed/", "Snapseed by Google - free photo editor app."),
                      ("AirBrush", "https://airbrush.com/", "AirBrush - selfie photo editor app."),
                      ("FaceApp", "https://www.faceapp.com/", "FaceApp - AI photo editor chehra badalna.")],
    "ai_image": [("Craiyon", "https://www.craiyon.com/", "Craiyon - free AI image generator."),
                 ("Playground AI", "https://playground.com/", "Playground - AI image banana free."),
                 ("Krea AI", "https://www.krea.ai/", "Krea - AI image generator tez.")],
    "earning": [("Truelancer", "https://www.truelancer.com/", "Truelancer - Indian freelancing website."),
                ("Workana", "https://www.workana.com/", "Workana - freelancing kaam online."),
                ("Remotasks", "https://www.remotasks.com/", "Remotasks - online task se earning.")],
    "coding": [("Scaler", "https://www.scaler.com/", "Scaler - coding course job ke liye India."),
               ("Apna College", "https://www.apnacollege.in/", "Apna College - coding seekhna Hindi me."),
               ("CodeWithHarry", "https://www.codewithharry.com/", "CodeWithHarry - coding seekhna Hindi me free.")],
    "logo": [("Hatchful Logo Maker", "https://www.shopify.com/tools/logo-maker", "Hatchful by Shopify - free logo maker."),
             ("BrandCrowd", "https://www.brandcrowd.com/", "BrandCrowd - logo maker templates."),
             ("Wix Logo Maker", "https://www.wix.com/logo/maker", "Wix - logo banana online free.")],
    "antivirus": [("Norton 360", "https://us.norton.com/", "Norton 360 - antivirus security suite.")],
}
for _cat, _label, _strong, _weak, _exp, _sites in _RECOMMEND:
    for _s in _EXTRA_SITES.get(_cat, []):
        if all(_s[1].rstrip("/") != _x[1].rstrip("/") for _x in _sites):
            _sites.append(_s)
# Purani category ke naye trigger shabd
_TRIGGER_ADD = {
    "travel_booking": ["travel app", "flight app", "hotel app",
                       "travel booking app", "trip app"],
    "food_delivery": ["food app", "food delivery app", "khana app"],
    "train": ["train app", "railway app", "train booking app"],
    "cricket": ["cricket app", "score app", "cricket score app"],
    "logo": ["logo app", "logo maker app"],
    "shopping": ["online shopping app", "shopping website"],
    "browser": ["browser app", "web browser"],
    "vpn": ["vpn app"],
    "pdf": ["pdf app", "pdf wala app"],
    "news": ["news website", "khabar wala app"],
    "weather": ["mausam app", "weather website"],
}
for _cat, _label, _strong, _weak, _exp, _sites in _RECOMMEND:
    for _t in _TRIGGER_ADD.get(_cat, []):
        if _t not in _strong:
            _strong.append(_t)

_RECOMMEND += [
    # 2027-01-01: "compress photo" par Compass (getwhys.io)
    # sabse upar tha, "qr code" par khabar. Tool wali query par
    # asal tool hi upar aayega.
    ("image_compress", "photo compress tool",
     ["compress photo", "photo compress", "image compress",
      "compress image", "photo size kam", "image size kam",
      "photo ka size kam", "compress jpg", "jpg compress",
      "compress png", "photo compressor", "image compressor"],
     ["compress photo online", "photo compress online"],
     "compress image photo jpg png size reduce online free tool",
     [("TinyPNG", "https://tinypng.com/", "TinyPNG - photo aur image compress karke size kam karein free."),
      ("iLoveIMG Compress", "https://www.iloveimg.com/compress-image", "iLoveIMG - image compress online free, quality rakhe."),
      ("Compress JPEG", "https://compressjpeg.com/", "Compress JPEG - JPG photo ka size kam karein online."),
      ("Squoosh", "https://squoosh.app/", "Squoosh by Google - image compress aur convert browser me."),
      ("ShortPixel", "https://shortpixel.com/online-image-compression", "ShortPixel - online image compression free.")]),
    ("qr_code", "QR code tool",
     ["qr code", "qr generator", "qr code generator",
      "qr code banana", "qr banana", "qr code maker",
      "qr code scan", "qr scanner"],
     ["qr code online"],
     "qr code generator maker scan online free tool",
     [("QR.io", "https://qr.io/", "QR.io - QR code banana online free."),
      ("QR Code Generator", "https://www.qr-code-generator.com/", "QR Code Generator - link aur text ka QR banayein."),
      ("goQR.me", "https://goqr.me/", "goQR.me - free QR code generator online."),
      ("QRCode Monkey", "https://www.qrcode-monkey.com/", "QRCode Monkey - design wala QR code free."),
      ("ZXing Decoder", "https://zxing.org/w/decode.jspx", "ZXing - QR code photo se scan karke padhein.")]),
    ("video_ott", "video app",
     ["video app", "movie app", "ott app", "live tv app",
      "web series app", "film app", "video dekhne wala app",
      "movie dekhne wala app"],
     ["ott", "live tv", "web series"],
     "video movie ott app netflix hotstar prime video watch online",
     [("YouTube", "https://www.youtube.com/", "YouTube - video dekhna duniya ka sabse bada app."),
      ("Netflix", "https://www.netflix.com/", "Netflix - film aur web series dekhna."),
      ("Amazon Prime Video", "https://www.primevideo.com/", "Prime Video - film aur series Amazon ka."),
      ("JioHotstar", "https://www.hotstar.com/", "JioHotstar - cricket, film aur series India."),
      ("ZEE5", "https://www.zee5.com/", "ZEE5 - Hindi film series aur TV show."),
      ("SonyLIV", "https://www.sonyliv.com/", "SonyLIV - cricket, film aur series."),
      ("JioCinema", "https://www.jiocinema.com/", "JioCinema - free film series aur cricket."),
      ("MX Player", "https://www.mxplayer.in/", "MX Player - free web series aur film."),
      ("Shahid", "https://shahid.mbc.net/", "Shahid - Arabic film aur series MBC ka."),
      ("Tapmad", "https://www.tapmad.com/", "Tapmad - Pakistan live TV aur cricket."),
      ("ARY Digital", "https://arydigital.tv/", "ARY Digital - Pakistan drama aur show."),
      ("Disney+ Hotstar", "https://www.hotstar.com/in", "Disney Hotstar - Marvel Disney film series.")]),
    ("ai_tools", "AI app",
     ["ai app", "ai apps", "ai tool app", "best ai app",
      "ai wala app", "artificial intelligence app"],
     ["ai tools list"],
     "ai app tools chatgpt gemini ai video ai photo free",
     [("ChatGPT", "https://chatgpt.com/", "ChatGPT - AI chatbot sawal jawab likhai."),
      ("Google Gemini", "https://gemini.google.com/", "Gemini - Google AI assistant photo video bhi."),
      ("Claude AI", "https://claude.ai/", "Claude - AI chatbot coding aur likhai."),
      ("DeepSeek", "https://chat.deepseek.com/", "DeepSeek - free AI chatbot."),
      ("Perplexity AI", "https://www.perplexity.ai/", "Perplexity - AI search jawab sources ke saath."),
      ("Kling AI", "https://klingai.com/", "Kling AI - AI video banana."),
      ("Leonardo AI", "https://leonardo.ai/", "Leonardo AI - AI photo banana."),
      ("CapCut AI", "https://www.capcut.com/", "CapCut - AI video editing reels ke liye."),
      ("Canva AI", "https://www.canva.com/ai/", "Canva AI - design photo video AI se."),
      ("ElevenLabs", "https://elevenlabs.io/", "ElevenLabs - AI awaz banana."),
      ("Microsoft Copilot", "https://copilot.microsoft.com/", "Copilot - Microsoft AI assistant."),
      ("Grok AI", "https://grok.com/", "Grok - xAI ka AI chatbot.")]),
    ("govt_app", "sarkari app",
     ["govt app", "sarkari app", "government app", "sarkari kaam app",
      "gov app"],
     ["sarkari seva"],
     "sarkari govt app digilocker umang aadhaar india saudi absher",
     [("DigiLocker", "https://www.digilocker.gov.in/", "DigiLocker - sarkari document phone me rakhein."),
      ("UMANG", "https://web.umang.gov.in/", "UMANG - ek app me kai sarkari seva India."),
      ("mAadhaar", "https://uidai.gov.in/", "mAadhaar - Aadhaar card phone me UIDAI ka."),
      ("MyGov India", "https://www.mygov.in/", "MyGov - sarkari yojana aur khabar India."),
      ("IRCTC Rail Connect", "https://www.irctc.co.in/", "IRCTC - train ticket sarkari app."),
      ("Absher", "https://www.absher.sa/", "Absher - Saudi Arabia sarkari seva app."),
      ("Nafath", "https://www.iam.gov.sa/", "Nafath - Saudi Arabia pehchan wala sarkari app."),
      ("Qiwa", "https://www.qiwa.sa/", "Qiwa - Saudi Arabia kaam aur visa seva."),
      ("Pakistan Citizen Portal", "https://citizenportal.gov.pk/", "Pakistan Citizen Portal - shikayat sarkari app."),
      ("NADRA Pak ID", "https://www.nadra.gov.pk/", "NADRA - Pakistan CNIC sarkari seva.")]),
    ("health_app", "health app",
     ["health app", "doctor app", "medicine app", "dawai app",
      "hospital app", "sehat app", "medical app"],
     ["healthcare app"],
     "health doctor medicine app practo 1mg apollo pharmacy",
     [("Practo", "https://www.practo.com/", "Practo - doctor appointment online India."),
      ("Tata 1mg", "https://www.1mg.com/", "1mg - dawai order online aur lab test."),
      ("Apollo 24|7", "https://www.apollo247.com/", "Apollo 24|7 - doctor dawai aur test ek app me."),
      ("PharmEasy", "https://pharmeasy.in/", "PharmEasy - dawai ghar baithe mangwayein."),
      ("Netmeds", "https://www.netmeds.com/", "Netmeds - online pharmacy dawai order."),
      ("MFine", "https://www.mfine.co/", "MFine - online doctor salah."),
      ("Seha Saudi", "https://www.seha.sa/", "Seha - Saudi Arabia sehat sarkari app."),
      ("Marham", "https://www.marham.pk/", "Marham - Pakistan doctor appointment."),
      ("Oladoc", "https://oladoc.com/", "Oladoc - Pakistan doctor dhundna."),
      ("HealthifyMe", "https://www.healthifyme.com/", "HealthifyMe - wazan aur sehat track karna.")]),
    ("recharge_app", "recharge app",
     ["recharge app", "mobile recharge app", "bill payment app",
      "recharge wala app", "dth recharge app"],
     ["recharge offer app"],
     "mobile recharge bill payment app paytm phonepe freecharge",
     [("Paytm Recharge", "https://paytm.com/recharge", "Paytm - mobile recharge aur bill payment."),
      ("PhonePe Recharge", "https://www.phonepe.com/", "PhonePe - recharge bill payment UPI se."),
      ("Google Pay Recharge", "https://pay.google.com/", "Google Pay - recharge aur bill payment."),
      ("Freecharge", "https://www.freecharge.in/", "Freecharge - recharge bill payment cashback."),
      ("Amazon Pay Recharge", "https://www.amazon.in/amazonpay", "Amazon Pay - mobile recharge offer ke saath."),
      ("MobiKwik", "https://www.mobikwik.com/", "MobiKwik - recharge wallet bill payment."),
      ("Jio Recharge", "https://www.jio.com/selfcare/recharge/mobility/", "Jio - apna number recharge karein."),
      ("Airtel Thanks", "https://www.airtel.in/", "Airtel - recharge aur bill payment app."),
      ("STC App", "https://www.stc.com.sa/", "STC - Saudi Arabia recharge aur bill."),
      ("JazzCash Recharge", "https://www.jazzcash.com.pk/", "JazzCash - Pakistan mobile recharge.")]),
    ("gaming", "gaming app",
     ["gaming app", "game app", "games app", "khelne wala app",
      "online game app"],
     ["gaming"],
     "game gaming app play online free poki steam epic games",
     [("Poki", "https://poki.com/", "Poki - free online game browser me khelein."),
      ("CrazyGames", "https://www.crazygames.com/", "CrazyGames - free online games."),
      ("Steam", "https://store.steampowered.com/", "Steam - PC game kharidna aur khelna."),
      ("Epic Games", "https://store.epicgames.com/", "Epic Games - free game har hafte."),
      ("Miniclip", "https://www.miniclip.com/", "Miniclip - chhote online game."),
      ("Ludo King", "https://www.ludoking.com/", "Ludo King - ludo game doston ke saath."),
      ("Roblox", "https://www.roblox.com/", "Roblox - game banana aur khelna."),
      ("Minecraft", "https://www.minecraft.net/", "Minecraft - mashhoor building game."),
      ("Google Play Games", "https://play.google.com/store/games", "Play Games - Android game download."),
      ("Friv", "https://www.friv.com/", "Friv - bachon ke free online game.")]),
    ("social", "social media app",
     ["social media app", "social app", "photo share app"],
     ["social media"],
     "social media app instagram facebook whatsapp twitter sharechat",
     [("Instagram", "https://www.instagram.com/", "Instagram - photo reels aur story share karein."),
      ("Facebook", "https://www.facebook.com/", "Facebook - dost parivar se judna."),
      ("WhatsApp", "https://www.whatsapp.com/", "WhatsApp - message call photo bhejna."),
      ("X Twitter", "https://x.com/", "X - khabar aur chhoti post share karein."),
      ("Snapchat", "https://www.snapchat.com/", "Snapchat - photo video doston ko bhejna."),
      ("Telegram", "https://telegram.org/", "Telegram - message aur channel app."),
      ("ShareChat", "https://sharechat.com/", "ShareChat - Hindi social media app."),
      ("LinkedIn", "https://www.linkedin.com/", "LinkedIn - naukri aur professional dost."),
      ("Pinterest", "https://www.pinterest.com/", "Pinterest - photo idea aur design dekhna."),
      ("Reddit", "https://www.reddit.com/", "Reddit - sawal jawab aur community.")]),
    ("messaging", "messaging app",
     ["messaging app", "message app", "chat app", "baat karne wala app",
      "video call app", "calling app"],
     ["messenger app"],
     "messaging chat video call app whatsapp telegram signal",
     [("WhatsApp", "https://www.whatsapp.com/", "WhatsApp - message video call duniya bhar."),
      ("Telegram", "https://telegram.org/", "Telegram - tez message aur badi file bhejna."),
      ("Signal", "https://signal.org/", "Signal - private message app surakshit."),
      ("Messenger", "https://www.messenger.com/", "Messenger - Facebook doston se chat."),
      ("imo", "https://imo.im/", "imo - video call halka app kam data me."),
      ("Botim", "https://botim.me/", "Botim - video call Gulf deshon me mashhoor."),
      ("Zoom", "https://zoom.us/", "Zoom - video meeting aur class."),
      ("Google Meet", "https://meet.google.com/", "Google Meet - video call meeting free."),
      ("Viber", "https://www.viber.com/", "Viber - message aur call app."),
      ("Discord", "https://discord.com/", "Discord - gaming doston se baat karna.")]),
    ("email", "email app",
     ["email app", "mail app", "email wala app"],
     ["email client"],
     "email app gmail outlook yahoo mail proton",
     [("Gmail", "https://mail.google.com/", "Gmail - Google email sabse mashhoor."),
      ("Outlook", "https://outlook.live.com/", "Outlook - Microsoft email app."),
      ("Yahoo Mail", "https://mail.yahoo.com/", "Yahoo Mail - email account free."),
      ("Proton Mail", "https://proton.me/mail", "Proton Mail - private surakshit email."),
      ("Zoho Mail", "https://www.zoho.com/mail/", "Zoho Mail - business email India company ka."),
      ("Rediffmail", "https://mail.rediff.com/", "Rediffmail - Indian email seva."),
      ("iCloud Mail", "https://www.icloud.com/mail", "iCloud Mail - Apple email."),
      ("GMX Mail", "https://www.gmx.com/", "GMX - free email account.")]),
    ("maps", "maps app",
     ["maps app", "map app", "rasta dikhane wala app",
      "navigation app", "location app"],
     ["maps"],
     "maps navigation app google maps rasta location directions",
     [("Google Maps", "https://maps.google.com/", "Google Maps - rasta, jagah aur traffic dekhna."),
      ("MapmyIndia Mappls", "https://www.mappls.com/", "Mappls - India ka apna map app."),
      ("Waze", "https://www.waze.com/", "Waze - traffic ke saath rasta dikhana."),
      ("Apple Maps", "https://maps.apple.com/", "Apple Maps - iPhone map app."),
      ("HERE WeGo", "https://wego.here.com/", "HERE WeGo - offline map aur rasta."),
      ("OsmAnd", "https://osmand.net/", "OsmAnd - offline map bina internet."),
      ("Citymapper", "https://citymapper.com/", "Citymapper - sheher me bus metro rasta.")]),
    ("translate_app", "translate app",
     ["translate app", "translation app", "tarjuma app",
      "bhasha badalne wala app"],
     ["translator app"],
     "translate app google translate hindi urdu arabic english",
     [("Google Translate", "https://translate.google.com/", "Google Translate - Hindi Urdu Arabic English tarjuma."),
      ("DeepL Translator", "https://www.deepl.com/translator", "DeepL - sahi tarjuma karne wala tool."),
      ("Microsoft Translator", "https://www.microsoft.com/en-us/translator/", "Microsoft Translator - bhasha tarjuma app."),
      ("iTranslate", "https://www.itranslate.com/", "iTranslate - awaz se tarjuma karna."),
      ("Yandex Translate", "https://translate.yandex.com/", "Yandex Translate - online tarjuma."),
      ("Rekhta Dictionary", "https://www.rekhta.org/", "Rekhta - Urdu Hindi shabd matlab aur shayari.")]),
    ("calculator", "calculator app",
     ["calculator app", "hisab app", "calculator wala app"],
     ["calculator"],
     "calculator app hisab scientific emi gst calculator",
     [("Calculator.net", "https://www.calculator.net/", "Calculator.net - har tarah ka hisab online."),
      ("Desmos Calculator", "https://www.desmos.com/calculator", "Desmos - graph wala scientific calculator."),
      ("WolframAlpha", "https://www.wolframalpha.com/", "WolframAlpha - mushkil hisab aur sawal jawab."),
      ("EMI Calculator", "https://emicalculator.net/", "EMI Calculator - loan ki kist hisab karein."),
      ("GST Calculator", "https://cleartax.in/s/gst-calculator", "GST Calculator - tax hisab India."),
      ("Percentage Calculator", "https://percentagecalculator.net/", "Percentage Calculator - percent hisab asaan.")]),
    ("notes", "notes app",
     ["note app", "notes app", "likhne wala app", "diary app",
      "notebook app"],
     ["note taking"],
     "notes app likhna google keep notion evernote onenote",
     [("Google Keep", "https://keep.google.com/", "Google Keep - note likhna yaad dilana."),
      ("Notion", "https://www.notion.so/", "Notion - note, kaam aur page banana."),
      ("Evernote", "https://evernote.com/", "Evernote - note save karna har device par."),
      ("Microsoft OneNote", "https://www.onenote.com/", "OneNote - notebook jaisa note app."),
      ("Obsidian", "https://obsidian.md/", "Obsidian - note likhna apne phone computer me."),
      ("Zoho Notebook", "https://www.zoho.com/notebook/", "Zoho Notebook - rang biranga note app."),
      ("ColorNote", "https://www.colornote.com/", "ColorNote - halka note app Android.")]),
    ("cloud", "cloud storage",
     ["cloud storage app", "cloud app", "online storage",
      "photo save karne wala app", "backup app"],
     ["cloud storage"],
     "cloud storage drive backup google drive dropbox onedrive",
     [("Google Drive", "https://drive.google.com/", "Google Drive - file photo online save 15GB free."),
      ("Google Photos", "https://photos.google.com/", "Google Photos - photo backup online."),
      ("Dropbox", "https://www.dropbox.com/", "Dropbox - file cloud storage share karna."),
      ("Microsoft OneDrive", "https://onedrive.live.com/", "OneDrive - Microsoft cloud storage."),
      ("iCloud", "https://www.icloud.com/", "iCloud - Apple photo file backup."),
      ("MEGA", "https://mega.io/", "MEGA - bada free cloud storage."),
      ("pCloud", "https://www.pcloud.com/", "pCloud - cloud storage lifetime plan."),
      ("Zoho WorkDrive", "https://www.zoho.com/workdrive/", "Zoho WorkDrive - team file storage India.")]),
    ("password_manager", "password manager",
     ["password manager app", "password app", "password yaad rakhne wala app"],
     ["password manager"],
     "password manager app bitwarden 1password lastpass surakshit",
     [("Bitwarden", "https://bitwarden.com/", "Bitwarden - free password manager surakshit."),
      ("1Password", "https://1password.com/", "1Password - password aur card save karna."),
      ("LastPass", "https://www.lastpass.com/", "LastPass - password yaad rakhne wala app."),
      ("NordPass", "https://nordpass.com/", "NordPass - password manager Nord ka."),
      ("Dashlane", "https://www.dashlane.com/", "Dashlane - password aur VPN ek saath."),
      ("Proton Pass", "https://proton.me/pass", "Proton Pass - private password manager."),
      ("Google Password Manager", "https://passwords.google.com/", "Google Password Manager - Chrome me save password.")]),
    ("grocery", "grocery app",
     ["grocery app", "kirana app", "ration app", "sabzi app",
      "grocery delivery app"],
     ["grocery delivery"],
     "grocery kirana delivery app blinkit zepto bigbasket jiomart",
     [("Blinkit", "https://blinkit.com/", "Blinkit - 10 minute me kirana ghar par."),
      ("Zepto", "https://www.zeptonow.com/", "Zepto - tez grocery delivery."),
      ("BigBasket", "https://www.bigbasket.com/", "BigBasket - online grocery sabse bada."),
      ("JioMart", "https://www.jiomart.com/", "JioMart - kirana aur shopping sasta."),
      ("Swiggy Instamart", "https://www.swiggy.com/instamart", "Instamart - Swiggy grocery tez delivery."),
      ("Amazon Fresh", "https://www.amazon.in/fresh", "Amazon Fresh - grocery delivery Amazon se."),
      ("Ninja Saudi", "https://ninja.sa/", "Ninja - Saudi Arabia grocery delivery."),
      ("Krave Mart Pakistan", "https://kravemart.com/", "Krave Mart - Pakistan grocery delivery.")]),
    ("english_learning", "English seekhna",
     ["english seekhne wala app", "english learning app",
      "english sikhna app", "spoken english app"],
     ["english seekhna", "spoken english"],
     "english seekhna learning app duolingo spoken english course",
     [("Duolingo", "https://www.duolingo.com/", "Duolingo - English seekhna game ki tarah free."),
      ("Hello English", "https://helloenglish.com/", "Hello English - Hindi se English seekhna."),
      ("Cake English", "https://mycake.me/", "Cake - video dekh kar English seekhna."),
      ("ELSA Speak", "https://elsaspeak.com/", "ELSA - English bolna theek karna AI se."),
      ("Cambly", "https://www.cambly.com/", "Cambly - angrez teacher se English baat karna."),
      ("Busuu", "https://www.busuu.com/", "Busuu - bhasha seekhna course ke saath."),
      ("Memrise", "https://www.memrise.com/", "Memrise - shabd yaad karke bhasha seekhna.")]),
    ("quran_app", "Quran app",
     ["quran app", "quran padhne wala app", "quran majeed app"],
     ["quran online app"],
     "quran app padhna tarjuma quran.com muslim pro",
     [("Quran.com", "https://quran.com/", "Quran.com - Quran padhna tarjuma ke saath."),
      ("Muslim Pro", "https://www.muslimpro.com/", "Muslim Pro - namaz time Quran aur dua."),
      ("Quran Majeed", "https://www.pakdata.com/", "Quran Majeed - Quran app tarjuma tafseer."),
      ("Al Quran Tafsir", "https://quran.ksu.edu.sa/", "Quran KSU - Saudi university Quran tafseer."),
      ("Sunnah.com", "https://sunnah.com/", "Sunnah.com - Hadith padhna English Arabic."),
      ("IslamicFinder", "https://www.islamicfinder.org/", "IslamicFinder - namaz time aur Quran.")]),
    ("islamic_knowledge", "Islamic jankari",
     ["hadith padhna", "hadith", "islamic jankari", "islamic knowledge",
      "quran hadith", "deen ki baat", "dua seekhna", "fatwa",
      "seerat", "islamic sawal jawab", "quran tarjuma tafseer"],
     ["hadith padhna", "islamic jankari"],
     "islamic knowledge quran hadith dua sunnah islamqa islamweb",
     [("Quran.com", "https://quran.com/", "Quran.com - Quran tarjuma tafseer ke saath."),
      ("Sunnah.com", "https://sunnah.com/", "Sunnah.com - Hadith ki kitab padhna."),
      ("IslamQA", "https://islamqa.info/", "IslamQA - Islamic sawal jawab fatwa."),
      ("IslamWeb", "https://www.islamweb.net/", "IslamWeb - Quran hadith fatwa jankari."),
      ("SeekersGuidance", "https://seekersguidance.org/", "SeekersGuidance - Islamic course aur sawal jawab."),
      ("MyIslam", "https://myislam.org/", "MyIslam - dua aur Islamic jaankari."),
      ("IslamicFinder", "https://www.islamicfinder.org/", "IslamicFinder - namaz time Quran dua.")]),
    ("electrical_knowledge", "bijli ka kaam",
     ["bijli ka kaam", "electrician course", "electrical wiring",
      "motor wiring", "house wiring", "bijli seekhna",
      "electrical engineering", "wire size chart"],
     ["bijli ka kaam seekhna", "electrical wiring"],
     "electrical wiring motor electrician formula safety",
     [("Electrical Technology", "https://www.electricaltechnology.org/", "Electrical Technology - wiring motor formula seekhna."),
      ("Electrical4U", "https://www.electrical4u.com/", "Electrical4U - electrical engineering jankari."),
      ("All About Circuits", "https://www.allaboutcircuits.com/", "All About Circuits - circuit seekhna free."),
      ("Electronics Tutorials", "https://www.electronics-tutorials.ws/", "Electronics Tutorials - basic se advance."),
      ("Engineering ToolBox", "https://www.engineeringtoolbox.com/", "Engineering ToolBox - formula aur chart."),
      ("Schneider Electric", "https://www.se.com/", "Schneider Electric - MCB switchgear jankari."),
      ("Havells", "https://havells.com/", "Havells - wire switch MCB India.")]),
    ("india_knowledge", "India jankari",
     ["india jankari", "sarkari yojana", "sarkari naukri",
      "aadhaar card", "pan card apply", "voter id apply",
      "india government services", "pm kisan"],
     ["sarkari yojana list", "india govt services"],
     "india government services aadhaar pan voter yojana naukri",
     [("India.gov.in", "https://www.india.gov.in/", "India.gov.in - Bharat sarkar ki sab service."),
      ("UIDAI Aadhaar", "https://uidai.gov.in/", "UIDAI - Aadhaar card download sudhar."),
      ("DigiLocker", "https://www.digilocker.gov.in/", "DigiLocker - document online rakhein."),
      ("UMANG", "https://web.umang.gov.in/", "UMANG - sarkari service ek app me."),
      ("MyGov", "https://www.mygov.in/", "MyGov - yojana aur sarkari jankari."),
      ("Sarkari Result", "https://www.sarkariresult.com/", "Sarkari Result - naukri exam form result."),
      ("IRCTC", "https://www.irctc.co.in/", "IRCTC - train ticket booking India.")]),
    ("prayer_app", "namaz app",
     ["namaz app", "prayer app", "azaan app", "namaz time app",
      "salah app"],
     ["namaz time app"],
     "namaz prayer time app azaan salah muslim pro islamicfinder",
     [("Muslim Pro", "https://www.muslimpro.com/", "Muslim Pro - namaz time azaan aur qibla."),
      ("IslamicFinder", "https://www.islamicfinder.org/", "IslamicFinder - namaz time duniya bhar."),
      ("Athan App", "https://athanapp.com/", "Athan - namaz time aur azaan app."),
      ("Prayer Times", "https://prayertimes.date/", "Prayer Times - sheher ka namaz time."),
      ("Aladhan", "https://aladhan.com/", "Aladhan - namaz time hisab sahi tareeke se."),
      ("Qibla Finder", "https://qiblafinder.withgoogle.com/", "Qibla Finder - Google se qibla disha dekhein.")]),
    ("astrology", "jyotish app",
     ["astrology app", "jyotish app", "kundli app", "rashifal app",
      "horoscope app"],
     ["astrology", "kundli"],
     "astrology jyotish kundli rashifal horoscope app astrotalk",
     [("AstroTalk", "https://astrotalk.com/", "AstroTalk - jyotish se baat kundli rashifal."),
      ("AstroSage", "https://www.astrosage.com/", "AstroSage - kundli banana free jyotish."),
      ("Drik Panchang", "https://www.drikpanchang.com/", "Drik Panchang - panchang muhurat rashifal."),
      ("Astroyogi", "https://www.astroyogi.com/", "Astroyogi - jyotish salah aur rashifal."),
      ("ClickAstro", "https://www.clickastro.com/", "ClickAstro - kundli aur jyotish online.")]),
    ("matrimonial", "shaadi app",
     ["matrimonial app", "shaadi app", "rishta app",
      "marriage app", "shadi wala app"],
     ["matrimonial", "rishta"],
     "matrimonial shaadi rishta app shaadi.com jeevansathi bharatmatrimony",
     [("Shaadi.com", "https://www.shaadi.com/", "Shaadi.com - rishta dhundna sabse bada."),
      ("Jeevansathi", "https://www.jeevansathi.com/", "Jeevansathi - shaadi rishta website."),
      ("BharatMatrimony", "https://www.bharatmatrimony.com/", "BharatMatrimony - rishta dhundna India."),
      ("Muslim Matrimony", "https://www.muslimmatrimony.com/", "Muslim Matrimony - Muslim rishta dhundna."),
      ("NikahForever", "https://www.nikahforever.com/", "NikahForever - Muslim shaadi rishta app."),
      ("Dil Mil", "https://dilmil.co/", "Dil Mil - desi rishta dating app bahar desh.")]),
    ("real_estate", "property app",
     ["real estate app", "property app", "ghar app", "makan app",
      "flat app", "property website"],
     ["real estate", "property"],
     "property ghar flat rent app magicbricks 99acres housing",
     [("Magicbricks", "https://www.magicbricks.com/", "Magicbricks - ghar flat kharidna kiraya."),
      ("99acres", "https://www.99acres.com/", "99acres - property kharidna bechna India."),
      ("Housing.com", "https://housing.com/", "Housing - ghar flat kiraya par dhundna."),
      ("NoBroker", "https://www.nobroker.in/", "NoBroker - bina broker ghar kiraya."),
      ("Square Yards", "https://www.squareyards.com/", "Square Yards - property kharidna India Gulf."),
      ("Bayut Saudi", "https://www.bayut.sa/", "Bayut - Saudi Arabia ghar flat property."),
      ("Zameen.com", "https://www.zameen.com/", "Zameen - Pakistan property website.")]),
    ("car_app", "car app",
     ["car app", "gaadi app", "car buying app", "second hand car app",
      "car website"],
     ["car buying"],
     "car gaadi kharidna app cars24 cardekho olx autos",
     [("Cars24", "https://www.cars24.com/", "Cars24 - purani car kharidna bechna."),
      ("CarDekho", "https://www.cardekho.com/", "CarDekho - nayi car daam aur review."),
      ("CarWale", "https://www.carwale.com/", "CarWale - car daam compare karein."),
      ("Spinny", "https://www.spinny.com/", "Spinny - bharose wali purani car."),
      ("OLX Autos", "https://www.olx.in/", "OLX - purani car gaadi kharidna bechna."),
      ("Syarah Saudi", "https://syarah.com/", "Syarah - Saudi Arabia car kharidna online."),
      ("PakWheels", "https://www.pakwheels.com/", "PakWheels - Pakistan car kharidna bechna.")]),
    ("fashion", "fashion app",
     ["fashion app", "kapde app", "clothes app", "fashion shopping app"],
     ["fashion shopping"],
     "fashion kapde shopping app myntra ajio nykaa meesho",
     [("Myntra", "https://www.myntra.com/", "Myntra - fashion kapde jute shopping."),
      ("AJIO", "https://www.ajio.com/", "AJIO - fashion shopping Reliance ka."),
      ("Meesho Fashion", "https://www.meesho.com/", "Meesho - saste kapde fashion shopping."),
      ("Nykaa Fashion", "https://www.nykaafashion.com/", "Nykaa Fashion - kapde aur style shopping."),
      ("Zara", "https://www.zara.com/", "Zara - duniya bhar ka fashion brand."),
      ("H&M", "https://www.hm.com/", "H&M - fashion kapde saste daam."),
      ("SHEIN", "https://www.shein.com/", "SHEIN - fashion shopping online."),
      ("Namshi", "https://www.namshi.com/", "Namshi - Saudi Gulf fashion shopping.")]),
    ("beauty", "beauty app",
     ["beauty app", "makeup app", "beauty shopping app",
      "salon app"],
     ["beauty shopping"],
     "beauty makeup shopping app nykaa purplle salon urban company",
     [("Nykaa", "https://www.nykaa.com/", "Nykaa - makeup beauty shopping India."),
      ("Purplle", "https://www.purplle.com/", "Purplle - beauty product saste daam."),
      ("Mamaearth", "https://mamaearth.in/", "Mamaearth - natural beauty product India."),
      ("Urban Company", "https://www.urbancompany.com/", "Urban Company - ghar par salon seva."),
      ("Sephora", "https://www.sephora.com/", "Sephora - duniya bhar ka makeup brand store."),
      ("Faces Canada", "https://www.facescanada.com/", "Faces Canada - makeup product India.")]),
    ("fitness", "fitness app",
     ["fitness app", "yoga app", "exercise app", "gym app",
      "meditation app", "wazan kam karne wala app"],
     ["fitness", "yoga", "meditation"],
     "fitness yoga exercise meditation app healthifyme cult fit",
     [("HealthifyMe", "https://www.healthifyme.com/", "HealthifyMe - wazan kam karna khana track."),
      ("Cult.fit", "https://www.cult.fit/", "Cult.fit - gym yoga fitness class."),
      ("Yoga With Adriene", "https://yogawithadriene.com/", "Yoga With Adriene - ghar par yoga seekhna."),
      ("Headspace", "https://www.headspace.com/", "Headspace - dhyaan meditation app."),
      ("Calm", "https://www.calm.com/", "Calm - neend aur dhyaan meditation."),
      ("Nike Training Club", "https://www.nike.com/ntc-app", "Nike Training - free exercise workout."),
      ("Strava", "https://www.strava.com/", "Strava - daud cycle track karna."),
      ("Fittr", "https://www.fittr.com/", "Fittr - fitness coach aur diet plan India.")]),
    ("photo_camera", "camera app",
     ["camera app", "photo app", "selfie app", "camera wala app"],
     ["camera"],
     "camera photo selfie app gcam snapchat instagram filter",
     [("Google Camera", "https://support.google.com/pixelphone/", "Google Camera - Pixel phone ki best camera."),
      ("Snapchat Camera", "https://www.snapchat.com/", "Snapchat - filter wali selfie camera."),
      ("Instagram Camera", "https://www.instagram.com/", "Instagram - reels story camera filter."),
      ("B612 Camera", "https://b612.snow.me/", "B612 - selfie camera filter app."),
      ("BeautyPlus", "https://www.beautyplus.com/", "BeautyPlus - selfie sundar karne wala camera."),
      ("Open Camera", "https://opencamera.org.uk/", "Open Camera - free camera app zyada setting.")]),
    ("book", "book app",
     ["book app", "ebook app", "kitab app", "padhne wala app",
      "audiobook app"],
     ["ebook", "audiobook"],
     "book ebook kitab padhna app kindle audible pratilipi",
     [("Amazon Kindle", "https://www.amazon.in/kindle-dbs/storefront", "Kindle - ebook kitab padhna phone par."),
      ("Audible", "https://www.audible.in/", "Audible - kitab sunna audiobook."),
      ("Pratilipi", "https://www.pratilipi.com/", "Pratilipi - Hindi kahani kitab padhna free."),
      ("Kuku FM", "https://kukufm.com/", "Kuku FM - Hindi audio kahani sunna."),
      ("Google Play Books", "https://play.google.com/books", "Play Books - ebook kharidna padhna."),
      ("Internet Archive", "https://archive.org/", "Internet Archive - purani kitab free padhna."),
      ("Wattpad", "https://www.wattpad.com/", "Wattpad - kahani padhna likhna free.")]),
    ("dictionary", "dictionary app",
     ["dictionary app", "shabd app", "meaning app",
      "english hindi dictionary"],
     ["dictionary"],
     "dictionary meaning matlab app hindi urdu english shabd",
     [("Cambridge Dictionary", "https://dictionary.cambridge.org/", "Cambridge Dictionary - English shabd matlab."),
      ("Oxford Learners Dictionary", "https://www.oxfordlearnersdictionaries.com/", "Oxford Dictionary - English seekhne walon ke liye."),
      ("Shabdkosh", "https://www.shabdkosh.com/", "Shabdkosh - Hindi English dictionary."),
      ("Rekhta Dictionary", "https://www.rekhta.org/", "Rekhta - Urdu shabd matlab aur shayari."),
      ("Merriam Webster", "https://www.merriam-webster.com/", "Merriam Webster - American English dictionary."),
      ("Urdu Dictionary", "https://www.urdupoint.com/dictionary/", "UrduPoint Dictionary - Urdu English matlab.")]),
    ("dating", "dating app",
     ["dating app", "dating website"],
     ["dating"],
     "dating app tinder bumble hinge dost banana",
     [("Tinder", "https://tinder.com/", "Tinder - dating app duniya bhar."),
      ("Bumble", "https://bumble.com/", "Bumble - dating app ladki pehle baat kare."),
      ("Hinge", "https://hinge.co/", "Hinge - serious rishta dating app."),
      ("QuackQuack", "https://www.quackquack.in/", "QuackQuack - Indian dating app."),
      ("Aisle", "https://www.aisle.co/", "Aisle - Indian dating app sheher walon ke liye.")]),
]

# Natural Roman Hindi bolne ke tareeke (2026-12-19): log sirf
# "banking app" nahi likhte, "paise bhejne ka app" / "recharge
# karna hai" bhi likhte hain — un par bhi wahi list aaye.
# Sirf strong phrase jode hain, bare shabd (cricket/news/weather)
# par list nahi aayegi, wo jaan bujh kar waisa hi hai.
_RECOMMEND += [
    ("mobile_phone", "best mobile",
     ["best mobile", "sasta mobile", "mobile kharidna hai", "best phone",
      "sasta phone", "mobile phone list", "मोबाइल खरीदना है", "सस्ता मोबाइल",
      "أفضل هاتف", "هاتف رخيص"],
     ["mobile price list"],
     "best mobile phone sasta smartphone samsung xiaomi realme vivo",
     [("Samsung India", "https://www.samsung.com/in/", "Samsung - Galaxy mobile phone India."),
      ("Xiaomi India", "https://www.mi.com/in/", "Xiaomi Redmi - sasta accha mobile."),
      ("Realme India", "https://www.realme.com/in/", "Realme - budget smartphone India."),
      ("Vivo India", "https://www.vivo.com/in/", "Vivo - camera wala mobile."),
      ("Oppo India", "https://www.oppo.com/in/", "Oppo - smartphone India."),
      ("OnePlus India", "https://www.oneplus.in/", "OnePlus - tez premium mobile."),
      ("Apple iPhone", "https://www.apple.com/in/iphone/", "iPhone - Apple ka premium phone."),
      ("Motorola India", "https://www.motorola.in/", "Motorola - saaf Android mobile."),
      ("91mobiles", "https://www.91mobiles.com/", "91mobiles - mobile price aur compare."),
      ("GSMArena", "https://www.gsmarena.com/", "GSMArena - mobile specs aur review.")]),
    ("laptop", "best laptop",
     ["best laptop", "sasta laptop", "laptop kharidna hai", "laptop list",
      "बेस्ट लैपटॉप", "أفضل لابتوب"],
     ["laptop price"],
     "best laptop sasta hp dell lenovo asus acer student",
     [("HP India", "https://www.hp.com/in-en/shop/laptops-tablets.html", "HP - laptop student aur office ke liye."),
      ("Dell India", "https://www.dell.com/en-in/shop/laptops", "Dell - laptop bharosemand service ke saath."),
      ("Lenovo India", "https://www.lenovo.com/in/en/laptops/", "Lenovo - IdeaPad ThinkPad laptop."),
      ("Asus India", "https://www.asus.com/in/laptops/", "Asus - Vivobook gaming laptop."),
      ("Acer India", "https://www.acer.com/in-en/laptops", "Acer - sasta laptop student ke liye."),
      ("Apple MacBook", "https://www.apple.com/in/mac/", "MacBook - Apple laptop editing coding ke liye."),
      ("Amazon Laptops", "https://www.amazon.in/laptops/b?node=1375424031", "Amazon - laptop offer ke saath."),
      ("Flipkart Laptops", "https://www.flipkart.com/laptops-store", "Flipkart - laptop sale price.")]),
    ("tv_electronics", "best TV",
     ["best tv", "sasta tv", "tv kharidna hai", "smart tv list",
      "बेस्ट टीवी", "أفضل تلفزيون"],
     ["smart tv price"],
     "best smart tv sasta samsung lg sony mi tcl",
     [("Samsung TV", "https://www.samsung.com/in/tvs/", "Samsung - Crystal QLED smart TV."),
      ("LG TV India", "https://www.lg.com/in/tvs-soundbars/", "LG - OLED aur smart TV."),
      ("Sony Bravia", "https://www.sony.co.in/bravia", "Sony Bravia - best picture TV."),
      ("Mi TV India", "https://www.mi.com/in/tv/", "Mi TV - sasta smart TV."),
      ("TCL India", "https://www.tcl.com/in/en/tvs", "TCL - budget 4K TV."),
      ("Croma TV", "https://www.croma.com/televisions-accessories/c/997", "Croma - TV store offer ke saath."),
      ("Reliance Digital TV", "https://www.reliancedigital.in/televisions/c/S101711", "Reliance Digital - TV kharidna."),
      ("Amazon TV Store", "https://www.amazon.in/televisions/b?node=1389396031", "Amazon - smart TV sale.")]),
    ("home_appliance", "fridge AC washing machine",
     ["best fridge", "best ac", "best washing machine", "fridge kharidna hai",
      "ac kharidna hai", "washing machine list", "home appliance",
      "फ्रिज खरीदना है", "أفضل مكيف"],
     ["appliance price"],
     "fridge ac washing machine home appliance lg samsung voltas",
     [("LG India", "https://www.lg.com/in/", "LG - fridge AC washing machine."),
      ("Samsung Appliances", "https://www.samsung.com/in/home-appliances/", "Samsung - ghar ke appliance."),
      ("Voltas", "https://www.voltas.com/", "Voltas - India ka mashhoor AC."),
      ("Daikin India", "https://www.daikinindia.com/", "Daikin - premium AC thanda zyada."),
      ("Whirlpool India", "https://www.whirlpoolindia.com/", "Whirlpool - fridge washing machine."),
      ("Godrej Appliances", "https://www.godrej.com/appliances", "Godrej - fridge AC washing machine."),
      ("Croma Appliances", "https://www.croma.com/home-appliances/c/991", "Croma - appliance store."),
      ("Vijay Sales", "https://www.vijaysales.com/", "Vijay Sales - electronics appliance sasta.")]),
    ("smartwatch", "smartwatch",
     ["best smartwatch", "sasti smartwatch", "smartwatch list", "watch app",
      "स्मार्टवॉच", "ساعة ذكية"],
     ["smart watch price"],
     "best smartwatch sasti noise boat fire boltt amazfit",
     [("Noise", "https://www.gonoise.com/", "Noise - sasti smartwatch India."),
      ("boAt", "https://www.boat-lifestyle.com/", "boAt - smartwatch earbuds sasta."),
      ("Fire-Boltt", "https://www.fireboltt.com/", "Fire-Boltt - budget smartwatch."),
      ("Amazfit", "https://www.amazfit.com/", "Amazfit - battery wali smartwatch."),
      ("Samsung Galaxy Watch", "https://www.samsung.com/in/watches/", "Galaxy Watch - premium smartwatch."),
      ("Apple Watch", "https://www.apple.com/in/watch/", "Apple Watch - iPhone ke liye best."),
      ("Fastrack", "https://www.fastrack.in/", "Fastrack - style wali watch."),
      ("Titan", "https://www.titan.co.in/", "Titan - bharosemand ghadi India.")]),
    ("earbuds", "earbuds headphone",
     ["best earbuds", "saste earbuds", "best headphone", "earbuds list",
      "headphone kharidna hai", "ईयरबड्स", "سماعات"],
     ["earphone price"],
     "best earbuds headphone boat noise sony jbl sasta",
     [("boAt Audio", "https://www.boat-lifestyle.com/", "boAt - saste earbuds bass wala."),
      ("Noise Audio", "https://www.gonoise.com/", "Noise - earbuds smartwatch."),
      ("Sony Headphones", "https://www.sony.co.in/headphones", "Sony - best sound headphone."),
      ("JBL India", "https://in.jbl.com/", "JBL - speaker headphone bass."),
      ("Boult Audio", "https://www.boultaudio.com/", "Boult - budget earbuds."),
      ("Realme Buds", "https://www.realme.com/in/audio", "Realme Buds - saste earbuds."),
      ("Apple AirPods", "https://www.apple.com/in/airpods/", "AirPods - iPhone ke liye."),
      ("Sennheiser India", "https://www.sennheiser-hearing.com/en-IN/", "Sennheiser - saaf awaz headphone.")]),
    ("bike", "bike motorcycle",
     ["best bike", "sasti bike", "bike kharidna hai", "motorcycle list",
      "बाइक खरीदना है", "دراجة نارية"],
     ["bike price"],
     "best bike motorcycle hero honda bajaj tvs royal enfield",
     [("Hero MotoCorp", "https://www.heromotocorp.com/", "Hero - Splendor sabse zyada bikne wali bike."),
      ("Honda 2Wheelers", "https://www.honda2wheelersindia.com/", "Honda - Activa Shine bike scooter."),
      ("Bajaj Auto", "https://www.bajajauto.com/", "Bajaj - Pulsar Platina bike."),
      ("TVS Motor", "https://www.tvsmotor.com/", "TVS - Apache Raider bike."),
      ("Royal Enfield", "https://www.royalenfield.com/in/en/home/", "Royal Enfield - Bullet Classic."),
      ("Yamaha India", "https://www.yamaha-motor-india.com/", "Yamaha - MT R15 sports bike."),
      ("BikeWale", "https://www.bikewale.com/", "BikeWale - bike price compare."),
      ("BikeDekho", "https://www.bikedekho.com/", "BikeDekho - nayi bike jaankari.")]),
    ("bicycle", "cycle bicycle",
     ["best cycle", "sasti cycle", "bicycle list", "cycle kharidna hai",
      "साइकिल", "دراجة هوائية"],
     ["bicycle price"],
     "best cycle bicycle hero atlas firefox sasti",
     [("Hero Cycles", "https://www.herocycles.com/", "Hero Cycles - India ki mashhoor cycle."),
      ("Atlas Cycles", "https://atlascycles.co.in/", "Atlas - sasti mazboot cycle."),
      ("Firefox Bikes", "https://www.firefoxbikes.com/", "Firefox - premium cycle."),
      ("Decathlon Cycling", "https://www.decathlon.in/cycling", "Decathlon - cycle aur samaan."),
      ("Amazon Cycles", "https://www.amazon.in/bicycles/b?node=3403556031", "Amazon - cycle online kharidna."),
      ("Flipkart Cycles", "https://www.flipkart.com/sports/cycles/pr?sid=abc,lgv", "Flipkart - cycle offer ke saath.")]),
    ("shoes", "shoes jute",
     ["best shoes", "saste shoes", "shoes kharidna hai", "jute list",
      "running shoes", "जूते", "أحذية"],
     ["shoes price"],
     "best shoes running saste nike adidas puma campus",
     [("Nike India", "https://www.nike.com/in/", "Nike - running shoes premium."),
      ("Adidas India", "https://www.adidas.co.in/", "Adidas - sports shoes."),
      ("Puma India", "https://in.puma.com/", "Puma - style wale shoes."),
      ("Campus Shoes", "https://www.campusshoes.com/", "Campus - saste running shoes India."),
      ("Red Tape", "https://redtape.com/", "Red Tape - budget shoes."),
      ("Skechers India", "https://www.skechers.in/", "Skechers - aaram wale shoes."),
      ("Bata India", "https://www.bata.com/in/", "Bata - school office jute."),
      ("Myntra Shoes", "https://www.myntra.com/shoes", "Myntra - shoes sale online.")]),
    ("furniture", "furniture",
     ["furniture app", "furniture website", "sofa kharidna hai", "bed kharidna hai",
      "फर्नीचर", "أثاث"],
     ["furniture price"],
     "furniture sofa bed wardrobe ikea pepperfry urban ladder",
     [("IKEA India", "https://www.ikea.com/in/en/", "IKEA - ghar ka furniture sasta design."),
      ("Pepperfry", "https://www.pepperfry.com/", "Pepperfry - sofa bed table online."),
      ("Urban Ladder", "https://www.urbanladder.com/", "Urban Ladder - premium furniture."),
      ("Wakefit", "https://www.wakefit.co/", "Wakefit - mattress bed sofa."),
      ("Nilkamal", "https://www.nilkamal.com/", "Nilkamal - plastic furniture kursi."),
      ("Amazon Furniture", "https://www.amazon.in/furniture/b?node=1380441031", "Amazon - furniture online."),
      ("Flipkart Furniture", "https://www.flipkart.com/furniture-store", "Flipkart - furniture offer.")]),
    ("kitchen", "kitchen samaan",
     ["kitchen app", "kitchen website", "bartan kharidna hai", "kitchen items list",
      "रसोई सामान", "أدوات مطبخ"],
     ["kitchen price"],
     "kitchen items bartan cooker mixer prestige pigeon",
     [("Prestige", "https://www.prestige.in/", "Prestige - cooker gas stove kitchen."),
      ("Pigeon", "https://www.pigeonkitchen.in/", "Pigeon - kitchen samaan sasta."),
      ("Milton", "https://www.milton.in/", "Milton - bottle tiffin thermos."),
      ("Butterfly", "https://www.butterflyindia.com/", "Butterfly - mixer grinder kitchen."),
      ("Wonderchef", "https://wonderchef.com/", "Wonderchef - premium kitchen samaan."),
      ("Amazon Kitchen", "https://www.amazon.in/kitchen/b?node=976442031", "Amazon - kitchen samaan online."),
      ("Croma Kitchen", "https://www.croma.com/kitchen-appliances/c/992", "Croma - mixer oven kitchen appliance.")]),
    ("exam_prep", "exam taiyari",
     ["exam app", "neet app", "jee app", "upsc app", "exam taiyari app",
      "परीक्षा ऐप", "تطبيق امتحان"],
     ["exam preparation"],
     "neet jee upsc ssc exam preparation app physics wallah unacademy",
     [("Physics Wallah", "https://www.pw.live/", "PW - NEET JEE sasta course."),
      ("Unacademy", "https://unacademy.com/", "Unacademy - UPSC SSC bank exam."),
      ("BYJU'S", "https://byjus.com/", "BYJU'S - school aur exam padhai."),
      ("Vedantu", "https://www.vedantu.com/", "Vedantu - live class NEET JEE."),
      ("Testbook", "https://testbook.com/", "Testbook - SSC bank railway mock test."),
      ("Gradeup BYJU'S Exam Prep", "https://byjusexamprep.com/", "Exam Prep - sarkari exam taiyari."),
      ("Adda247", "https://www.adda247.com/", "Adda247 - bank SSC railway course."),
      ("Khan Academy", "https://www.khanacademy.org/", "Khan Academy - free padhai sab subject.")]),
    ("scholarship", "scholarship",
     ["scholarship app", "scholarship website", "scholarship chahiye",
      "छात्रवृत्ति", "منحة دراسية"],
     ["scholarship list"],
     "scholarship india students nsp buddy4study apply",
     [("National Scholarship Portal", "https://scholarships.gov.in/", "NSP - sarkari scholarship apply India."),
      ("Buddy4Study", "https://www.buddy4study.com/", "Buddy4Study - scholarship dhundna."),
      ("Vidya Lakshmi", "https://www.vidyalakshmi.co.in/", "Vidya Lakshmi - education loan scholarship."),
      ("PM YASASVI", "https://yet.nta.ac.in/", "YASASVI - OBC EBC scholarship exam."),
      ("UP Scholarship", "https://scholarship.up.gov.in/", "UP Scholarship - Uttar Pradesh students."),
      ("MahaDBT", "https://mahadbt.maharashtra.gov.in/", "MahaDBT - Maharashtra scholarship.")]),
    ("result_app", "result",
     ["result app", "board result", "exam result website", "result dekhna hai",
      "रिजल्ट", "نتيجة امتحان"],
     ["result check"],
     "board result exam result sarkari result cbse up board",
     [("Sarkari Result", "https://www.sarkariresult.com/", "Sarkari Result - naukri aur exam result."),
      ("CBSE Results", "https://results.cbse.nic.in/", "CBSE - board result official."),
      ("UP Board Results", "https://upresults.nic.in/", "UP Board - 10th 12th result."),
      ("India Results", "https://www.indiaresults.com/", "India Results - sab board result."),
      ("Jagran Josh Results", "https://www.jagranjosh.com/results", "Jagran Josh - exam result khabar."),
      ("FreeJobAlert Results", "https://www.freejobalert.com/results/", "FreeJobAlert - sarkari result list.")]),
    ("loan_app", "loan app",
     ["loan app", "personal loan app", "loan chahiye", "udhar app",
      "लोन ऐप", "تطبيق قرض"],
     ["loan apply"],
     "personal loan app bank nbfc bajaj tata capital safe",
     [("Bajaj Finserv", "https://www.bajajfinserv.in/", "Bajaj - personal loan badi company."),
      ("Tata Capital", "https://www.tatacapital.com/", "Tata Capital - loan bharosemand."),
      ("HDFC Bank Loan", "https://www.hdfcbank.com/personal/borrow", "HDFC - bank personal loan."),
      ("SBI Loan", "https://sbi.co.in/web/personal-banking/loans", "SBI - sarkari bank loan sasta byaj."),
      ("ICICI Bank Loan", "https://www.icicibank.com/personal-banking/loans", "ICICI - personal loan online."),
      ("KreditBee", "https://www.kreditbee.in/", "KreditBee - chhota loan app, byaj pehle check karein."),
      ("MoneyTap", "https://www.moneytap.com/", "MoneyTap - credit line loan.")]),
    ("credit_card", "credit card",
     ["credit card app", "best credit card", "credit card chahiye",
      "क्रेडिट कार्ड", "بطاقة ائتمان"],
     ["credit card apply"],
     "best credit card india hdfc sbi axis cashback",
     [("HDFC Credit Card", "https://www.hdfcbank.com/personal/pay/cards/credit-cards", "HDFC - cashback credit card."),
      ("SBI Card", "https://www.sbicard.com/", "SBI Card - sarkari bank credit card."),
      ("Axis Bank Card", "https://www.axisbank.com/retail/cards/credit-card", "Axis - Flipkart cashback card."),
      ("ICICI Credit Card", "https://www.icicibank.com/personal-banking/cards/credit-card", "ICICI - Amazon Pay card."),
      ("Kotak Credit Card", "https://www.kotak.com/en/personal-banking/cards/credit-cards.html", "Kotak - credit card offer."),
      ("Paisabazaar Cards", "https://www.paisabazaar.com/credit-card/", "Paisabazaar - card compare karein.")]),
    ("insurance", "insurance bima",
     ["insurance app", "bima app", "health insurance", "car insurance app",
      "बीमा ऐप", "تطبيق تأمين"],
     ["insurance policy"],
     "insurance bima health car life lic policybazaar acko",
     [("Policybazaar", "https://www.policybazaar.com/", "Policybazaar - bima compare sasta."),
      ("LIC India", "https://licindia.in/", "LIC - life insurance sarkari bharosa."),
      ("ACKO", "https://www.acko.com/", "ACKO - car bike health insurance online."),
      ("Digit Insurance", "https://www.godigit.com/", "Digit - car health insurance asaan."),
      ("Star Health", "https://www.starhealth.in/", "Star Health - health bima."),
      ("HDFC Life", "https://www.hdfclife.com/", "HDFC Life - term insurance."),
      ("ICICI Lombard", "https://www.icicilombard.com/", "ICICI Lombard - car health bima.")]),
    ("investment", "investment share market",
     ["investment app", "share market app", "stock app", "mutual fund app",
      "paisa invest karna hai", "निवेश ऐप", "تطبيق استثمار"],
     ["share bazaar app"],
     "investment share market mutual fund zerodha groww upstox",
     [("Groww", "https://groww.in/", "Groww - share mutual fund asaan app."),
      ("Zerodha", "https://zerodha.com/", "Zerodha - India ka bada broker Kite."),
      ("Upstox", "https://upstox.com/", "Upstox - share trading sasta."),
      ("Angel One", "https://www.angelone.in/", "Angel One - share market app."),
      ("Dhan", "https://dhan.co/", "Dhan - tez trading app."),
      ("ET Money", "https://www.etmoney.com/", "ET Money - mutual fund SIP."),
      ("Moneycontrol", "https://www.moneycontrol.com/", "Moneycontrol - share khabar price.")]),
    ("gold_price", "sona ka bhav",
     ["gold price", "sona ka bhav", "aaj ka sona", "gold rate app",
      "सोने का भाव", "سعر الذهب"],
     ["sona chandi bhav"],
     "gold price today sona ka bhav chandi rate india saudi",
     [("Goodreturns Gold", "https://www.goodreturns.in/gold-rates/", "Goodreturns - aaj ka sona bhav sheher wise."),
      ("IBJA", "https://ibja.co/", "IBJA - official sona chandi rate India."),
      ("Tanishq Gold Rate", "https://www.tanishq.co.in/gold-rate.html", "Tanishq - aaj ka gold rate."),
      ("Kalyan Jewellers", "https://www.kalyanjewellers.net/gold-rate/", "Kalyan - sona bhav aaj ka."),
      ("Saudi Gold Price", "https://saudigoldprice.com/", "Saudi Gold Price - Saudi me sona bhav."),
      ("Moneycontrol Gold", "https://www.moneycontrol.com/commodity/gold-price.html", "Moneycontrol - gold price live.")]),
    ("converter", "currency converter",
     ["currency converter", "dollar rate", "riyal rate", "converter app",
      "unit converter", "मुद्रा बदलना", "تحويل عملة"],
     ["exchange rate"],
     "currency converter dollar riyal rupee rate xe",
     [("XE Currency", "https://www.xe.com/currencyconverter/", "XE - dollar riyal rupee rate live."),
      ("Google Finance", "https://www.google.com/finance/", "Google Finance - currency rate."),
      ("Wise Converter", "https://wise.com/gb/currency-converter/", "Wise - paisa bhejne ka asal rate."),
      ("OANDA Converter", "https://www.oanda.com/currency-converter/en/", "OANDA - currency rate check."),
      ("UnitConverters", "https://www.unitconverters.net/", "UnitConverters - kilo meter liter badalna."),
      ("Calculator.net", "https://www.calculator.net/", "Calculator.net - har hisaab tool.")]),
    ("farming", "kisan farming",
     ["farming app", "kisan app", "mandi bhav", "kheti app",
      "किसान ऐप", "مزارع"],
     ["kisan seva"],
     "kisan farming mandi bhav mausam fasal app india",
     [("AgriApp", "https://www.agriapp.co.in/", "AgriApp - kisan salah fasal bimari."),
      ("Kisan Suvidha", "https://www.india.gov.in/spotlight/kisan-suvidha", "Kisan Suvidha - sarkari kisan app jaankari."),
      ("PM-KISAN", "https://pmkisan.gov.in/", "PM-KISAN - kisan paisa status check."),
      ("Agmarknet Mandi Bhav", "https://agmarknet.gov.in/", "Agmarknet - mandi bhav official."),
      ("DeHaat", "https://www.dehaat.com/", "DeHaat - beej khaad fasal bechna."),
      ("AgroStar", "https://agrostar.in/", "AgroStar - kheti samaan online."),
      ("Skymet Kisan", "https://www.skymetweather.com/", "Skymet - kisan mausam jaankari.")]),
    ("visa_passport", "visa passport",
     ["visa app", "passport app", "passport banana hai", "visa website",
      "पासपोर्ट", "تأشيرة جواز"],
     ["passport seva"],
     "passport seva visa apply india saudi vfs",
     [("Passport Seva India", "https://www.passportindia.gov.in/", "Passport Seva - naya passport apply official."),
      ("Indian Visa Online", "https://indianvisaonline.gov.in/", "Indian Visa - videshi ke liye e-visa."),
      ("VFS Global", "https://www.vfsglobal.com/", "VFS - visa appointment center."),
      ("Saudi Visa Platform", "https://visa.mofa.gov.sa/", "Saudi Visa - Saudi visa official."),
      ("Nusuk Hajj Umrah", "https://www.nusuk.sa/", "Nusuk - Umrah visa permit Saudi."),
      ("Pakistan Passport", "https://onlinemrp.dgip.gov.pk/", "Pakistan Passport - online renewal.")]),
    ("wedding", "shaadi wedding",
     ["wedding app", "shaadi planning app", "wedding website",
      "शादी ऐप", "تطبيق زفاف"],
     ["shaadi taiyari"],
     "wedding planning shaadi venue makeup photographer wedmegood",
     [("WedMeGood", "https://www.wedmegood.com/", "WedMeGood - shaadi venue makeup photographer."),
      ("WeddingWire India", "https://www.weddingwire.in/", "WeddingWire - shaadi vendor dhundna."),
      ("Shaadi.com", "https://www.shaadi.com/", "Shaadi.com - rishta dhundna."),
      ("Jeevansathi", "https://www.jeevansathi.com/", "Jeevansathi - rishta website."),
      ("BharatMatrimony", "https://www.bharatmatrimony.com/", "BharatMatrimony - rishta seva."),
      ("Canva Wedding Card", "https://www.canva.com/create/wedding-invitations/", "Canva - shaadi card banana free.")]),
    ("baby_kids", "baby kids",
     ["baby app", "kids app", "baccho ka app", "baby shopping",
      "बच्चों का ऐप", "تطبيق أطفال"],
     ["baccha app"],
     "baby kids shopping parenting firstcry hopscotch",
     [("FirstCry", "https://www.firstcry.com/", "FirstCry - baccho ka samaan kapde khilona."),
      ("Hopscotch", "https://www.hopscotch.in/", "Hopscotch - baccho ke kapde."),
      ("BabyChakra", "https://babychakra.com/", "BabyChakra - maa baccha salah."),
      ("Amazon Baby Store", "https://www.amazon.in/baby/b?node=1571274031", "Amazon Baby - diaper khilona."),
      ("Hamleys India", "https://www.hamleys.in/", "Hamleys - baccho ke khilone."),
      ("YouTube Kids", "https://www.youtubekids.com/", "YouTube Kids - baccho ke video safe.")]),
    ("pet", "pet janwar",
     ["pet app", "dog app", "cat app", "pet food app",
      "पालतू जानवर", "حيوانات أليفة"],
     ["janwar app"],
     "pet dog cat food doctor heads up for tails supertails",
     [("Heads Up For Tails", "https://headsupfortails.com/", "HUFT - kutta billi khana samaan."),
      ("Supertails", "https://supertails.com/", "Supertails - pet khana doctor salah."),
      ("Petsy", "https://petsy.online/", "Petsy - pet samaan online."),
      ("Amazon Pet Supplies", "https://www.amazon.in/pet-supplies/b?node=2454181031", "Amazon Pet - khana khilona."),
      ("Wiggles", "https://wiggles.in/", "Wiggles - pet dekhbhal product."),
      ("Just Dogs", "https://justdogsstore.com/", "Just Dogs - kutte ka samaan.")]),
    ("football_app", "football app",
     ["football app", "football score app", "फुटबॉल ऐप", "تطبيق كرة قدم"],
     ["football live score"],
     "football live score app fotmob onefootball premier league",
     [("FotMob", "https://www.fotmob.com/", "FotMob - football live score best."),
      ("OneFootball", "https://onefootball.com/", "OneFootball - football khabar score."),
      ("Premier League", "https://www.premierleague.com/", "Premier League - England football official."),
      ("FIFA", "https://www.fifa.com/", "FIFA - World Cup official."),
      ("Saudi Pro League", "https://www.spl.com.sa/", "Saudi Pro League - Ronaldo wali league."),
      ("ISL India", "https://www.indiansuperleague.com/", "ISL - India football league."),
      ("ESPN Football", "https://www.espn.in/football/", "ESPN - football score khabar.")]),
    ("hindu_app", "hindu aarti bhajan",
     ["hindu app", "aarti app", "bhajan app", "hanuman chalisa app",
      "हिंदू ऐप", "आरती ऐप"],
     ["aarti bhajan"],
     "hindu aarti bhajan chalisa panchang temple darshan",
     [("Drik Panchang", "https://www.drikpanchang.com/", "Drik Panchang - tithi tyohar muhurat."),
      ("AstroSage", "https://www.astrosage.com/", "AstroSage - kundli jyotish Hindi."),
      ("Sri Mandir", "https://www.srimandir.com/", "Sri Mandir - online puja darshan."),
      ("VAMA", "https://www.vama.app/", "VAMA - online puja mandir seva."),
      ("TemplePurohit", "https://www.templepurohit.com/", "TemplePurohit - aarti mantra jaankari."),
      ("Gita Press", "https://gitapress.org/", "Gita Press - dharmik kitab Gorakhpur."),
      ("ISKCON", "https://www.iskcon.org/", "ISKCON - Krishna bhajan mandir.")]),
    ("islamic_app", "islamic app",
     ["islamic app", "islam app", "muslim app", "इस्लामिक ऐप", "تطبيق إسلامي"],
     ["islamic website"],
     "islamic app quran hadith dua namaz muslim pro",
     [("Quran.com", "https://quran.com/", "Quran.com - Quran padhna tarjuma ke saath."),
      ("Sunnah.com", "https://sunnah.com/", "Sunnah.com - Hadith ki kitab."),
      ("Muslim Pro", "https://www.muslimpro.com/", "Muslim Pro - namaz time Quran dua."),
      ("IslamicFinder", "https://www.islamicfinder.org/", "IslamicFinder - namaz time masjid."),
      ("MyIslam", "https://myislam.org/", "MyIslam - dua aur Islamic jaankari."),
      ("Athan App", "https://athanapp.com/", "Athan - azaan namaz time."),
      ("Nusuk", "https://www.nusuk.sa/", "Nusuk - Hajj Umrah permit Saudi.")]),
    ("podcast_radio", "podcast radio",
     ["podcast app", "radio app", "fm radio app", "पॉडकास्ट ऐप", "تطبيق بودكاست"],
     ["podcast sunna"],
     "podcast radio app spotify gaana jiosaavn hindi",
     [("Spotify Podcasts", "https://www.spotify.com/in-en/podcasts/", "Spotify - podcast gaana ek app."),
      ("Gaana", "https://gaana.com/", "Gaana - Hindi gaana radio podcast."),
      ("JioSaavn", "https://www.jiosaavn.com/", "JioSaavn - gaana podcast free."),
      ("Kuku FM", "https://kukufm.com/", "Kuku FM - Hindi kahani audio sunna."),
      ("Pocket FM", "https://www.pocketfm.com/", "Pocket FM - audio kahani serial."),
      ("AIR Radio", "https://prasarbharati.gov.in/", "All India Radio - sarkari radio."),
      ("Apple Podcasts", "https://www.apple.com/apple-podcasts/", "Apple Podcasts - iPhone podcast.")]),
    ("audiobook", "audiobook",
     ["audiobook app", "kitab sunna hai", "audio book app",
      "ऑडियोबुक", "كتاب صوتي"],
     ["audio kitab"],
     "audiobook app audible kuku fm storytel kitab sunna",
     [("Audible India", "https://www.audible.in/", "Audible - kitab awaz me sunna."),
      ("Kuku FM", "https://kukufm.com/", "Kuku FM - Hindi audio kahani."),
      ("Pocket FM", "https://www.pocketfm.com/", "Pocket FM - lambi audio kahani."),
      ("Storytel", "https://www.storytel.com/in/", "Storytel - audiobook Hindi English."),
      ("Google Play Books", "https://play.google.com/books", "Play Books - ebook audiobook."),
      ("LibriVox", "https://librivox.org/", "LibriVox - free purani kitab audio.")]),
    ("comics_manga", "comics manga",
     ["comics app", "manga app", "comic padhna hai", "कॉमिक्स ऐप", "مانجا"],
     ["manga padhna"],
     "comics manga app webtoon tapas hindi comic",
     [("Webtoon", "https://www.webtoons.com/", "Webtoon - free comics manga phone par."),
      ("Tapas", "https://tapas.io/", "Tapas - comics kahani padhna."),
      ("Manga Plus", "https://mangaplus.shueisha.co.jp/", "Manga Plus - official manga free chapter."),
      ("Pratilipi Comics", "https://comics.pratilipi.com/", "Pratilipi Comics - Hindi comics."),
      ("Amar Chitra Katha", "https://www.amarchitrakatha.com/", "Amar Chitra Katha - baccho ki comics."),
      ("DC Comics", "https://www.dc.com/", "DC - Batman Superman comics."),
      ("Marvel Comics", "https://www.marvel.com/comics", "Marvel - Spider-Man Avengers comics.")]),
    ("recipe", "recipe khana banana",
     ["recipe app", "khana banana hai", "recipe website", "khana banana sikhna",
      "रेसिपी ऐप", "تطبيق وصفات"],
     ["khana recipe"],
     "recipe khana banana hindi hebbars kitchen cookpad",
     [("Hebbar's Kitchen", "https://hebbarskitchen.com/", "Hebbar's Kitchen - asaan recipe video ke saath."),
      ("Cookpad India", "https://cookpad.com/in/", "Cookpad - ghar ki recipe Hindi me."),
      ("Tarla Dalal", "https://www.tarladalal.com/", "Tarla Dalal - mashhoor recipe website."),
      ("NDTV Food", "https://food.ndtv.com/", "NDTV Food - recipe aur khana khabar."),
      ("Sanjeev Kapoor Khazana", "https://www.sanjeevkapoor.com/", "Sanjeev Kapoor - chef ki recipe."),
      ("YouTube Recipes", "https://www.youtube.com/results?search_query=hindi+recipe", "YouTube - Hindi recipe video."),
      ("Allrecipes", "https://www.allrecipes.com/", "Allrecipes - duniya ki recipe.")]),
    ("home_services", "ghar seva plumber",
     ["home service app", "plumber app", "electrician app", "ghar safai app",
      "घर सेवा ऐप", "خدمات منزلية"],
     ["plumber electrician"],
     "home services plumber electrician safai urban company",
     [("Urban Company", "https://www.urbancompany.com/", "Urban Company - safai plumber salon ghar par."),
      ("JustDial", "https://www.justdial.com/", "JustDial - paas ka plumber dukaan number."),
      ("Housejoy", "https://www.housejoy.in/", "Housejoy - ghar seva repair."),
      ("NoBroker Services", "https://www.nobroker.in/", "NoBroker - ghar kiraya aur seva."),
      ("Sulekha", "https://www.sulekha.com/", "Sulekha - local seva dhundna."),
      ("IndiaMART Services", "https://www.indiamart.com/", "IndiaMART - kaam wale log dhundna.")]),
    ("courier_tracking", "courier tracking",
     ["courier app", "parcel tracking", "courier tracking website",
      "पार्सल ट्रैक", "تتبع شحنة"],
     ["parcel kahan hai"],
     "courier parcel tracking india post dtdc delhivery bluedart",
     [("India Post Tracking", "https://www.indiapost.gov.in/VAS/Pages/trackconsignment.aspx", "India Post - parcel track sarkari."),
      ("DTDC Tracking", "https://www.dtdc.in/tracking.asp", "DTDC - courier track karna."),
      ("Delhivery Tracking", "https://www.delhivery.com/tracking", "Delhivery - parcel kahan hai."),
      ("Blue Dart Tracking", "https://www.bluedart.com/tracking", "Blue Dart - tez courier track."),
      ("Ecom Express", "https://www.ecomexpress.in/tracking/", "Ecom Express - online order parcel."),
      ("DHL Tracking", "https://www.dhl.com/in-en/home/tracking.html", "DHL - videsh parcel track."),
      ("Aramex Tracking", "https://www.aramex.com/track/shipments", "Aramex - Saudi parcel track.")]),
    ("used_secondhand", "second hand purana samaan",
     ["second hand app", "purana samaan bechna", "used mobile app",
      "सेकंड हैंड ऐप", "مستعمل"],
     ["purana bechna"],
     "second hand used samaan bechna olx quikr cashify",
     [("OLX India", "https://www.olx.in/", "OLX - purana samaan bechna kharidna."),
      ("Quikr", "https://www.quikr.com/", "Quikr - second hand samaan."),
      ("Cashify", "https://www.cashify.in/", "Cashify - purana mobile bechna."),
      ("OLX Pakistan", "https://www.olx.com.pk/", "OLX Pakistan - purana samaan."),
      ("Haraj Saudi", "https://haraj.com.sa/", "Haraj - Saudi second hand bazaar."),
      ("Facebook Marketplace", "https://www.facebook.com/marketplace/", "Facebook Marketplace - paas ka samaan.")]),
    ("qr_scanner", "qr scanner",
     ["qr scanner app", "qr code app", "barcode scanner",
      "क्यूआर स्कैनर", "ماسح QR"],
     ["qr scan karna"],
     "qr code scanner barcode app google lens",
     [("Google Lens", "https://lens.google/", "Google Lens - photo QR scan sab."),
      ("QR Scanner Kaspersky", "https://www.kaspersky.com/qr-scanner", "Kaspersky QR - safe scan."),
      ("QR Code Generator", "https://www.qr-code-generator.com/", "QR Generator - apna QR banana."),
      ("ZXing Barcode Scanner", "https://github.com/zxing/zxing", "ZXing - open source barcode scanner."),
      ("Paytm QR", "https://paytm.com/", "Paytm - payment QR scan."),
      ("PhonePe QR", "https://www.phonepe.com/", "PhonePe - UPI QR scan payment.")]),
    ("caller_id", "caller id spam call",
     ["caller id app", "spam call app", "unknown number app",
      "कॉलर आईडी", "معرفة المتصل"],
     ["number kis ka hai"],
     "caller id spam call block truecaller whoscall",
     [("Truecaller", "https://www.truecaller.com/", "Truecaller - number kis ka hai pata karo."),
      ("Whoscall", "https://whoscall.com/", "Whoscall - spam call pehchanna."),
      ("Google Phone", "https://www.google.com/phone/", "Google Phone - spam call chetaavni."),
      ("CallApp", "https://callapp.com/", "CallApp - caller naam dikhana."),
      ("TRAI DND", "https://www.trai.gov.in/", "TRAI - spam call band karna DND.")]),
    ("speed_test", "internet speed test",
     ["speed test app", "internet speed check", "net speed app",
      "स्पीड टेस्ट", "اختبار سرعة"],
     ["speed check karna"],
     "internet speed test ookla fast.com net speed",
     [("Speedtest Ookla", "https://www.speedtest.net/", "Ookla - internet speed check mashhoor."),
      ("Fast.com", "https://fast.com/", "Fast.com - Netflix ka speed test."),
      ("Google Speed Test", "https://www.google.com/search?q=speed+test", "Google - speed test search me."),
      ("TRAI MySpeed", "https://myspeed.trai.gov.in/", "TRAI MySpeed - sarkari speed check."),
      ("nPerf", "https://www.nperf.com/en/", "nPerf - speed aur network map.")]),
    ("file_manager", "file manager",
     ["file manager app", "files app", "फाइल मैनेजर", "مدير ملفات"],
     ["file app"],
     "file manager app google files solid explorer",
     [("Google Files", "https://files.google.com/", "Google Files - safai aur file dhundna."),
      ("Solid Explorer", "https://neatbytes.com/solidexplorer/", "Solid Explorer - premium file manager."),
      ("Mi File Manager", "https://www.mi.com/in/", "Mi File Manager - Xiaomi phone file."),
      ("CX File Explorer", "https://cxfileexplorer.com/", "CX File Explorer - halka saaf app."),
      ("Total Commander", "https://www.ghisler.com/android.htm", "Total Commander - purana bharosemand manager.")]),
    ("todo_app", "todo reminder",
     ["todo app", "reminder app", "kaam yaad app", "टू डू ऐप", "تذكير"],
     ["reminder lagana"],
     "todo reminder task app google tasks ticktick",
     [("Google Tasks", "https://tasks.google.com/", "Google Tasks - kaam ki list reminder."),
      ("TickTick", "https://ticktick.com/", "TickTick - todo aur aadat track."),
      ("Todoist", "https://todoist.com/", "Todoist - kaam list mashhoor app."),
      ("Microsoft To Do", "https://to-do.office.com/", "Microsoft To Do - reminder list."),
      ("Any.do", "https://www.any.do/", "Any.do - todo calendar ek saath.")]),
    ("meeting_app", "video meeting",
     ["meeting app", "video call meeting app", "online meeting app",
      "मीटिंग ऐप", "اجتماع فيديو"],
     ["zoom meeting"],
     "video meeting app zoom google meet teams",
     [("Zoom", "https://zoom.us/", "Zoom - online meeting class."),
      ("Google Meet", "https://meet.google.com/", "Google Meet - free video meeting."),
      ("Microsoft Teams", "https://www.microsoft.com/en-in/microsoft-teams/group-chat-software", "Teams - office meeting chat."),
      ("Webex", "https://www.webex.com/", "Webex - Cisco meeting app."),
      ("JioMeet", "https://jiomeetpro.jio.com/", "JioMeet - India ka meeting app.")]),
    ("thumbnail_maker", "thumbnail maker",
     ["thumbnail maker", "youtube thumbnail app", "thumbnail banana hai",
      "थंबनेल मेकर", "صورة مصغرة"],
     ["thumbnail banana"],
     "youtube thumbnail maker canva picsart pixel lab",
     [("Canva Thumbnail", "https://www.canva.com/create/youtube-thumbnails/", "Canva - YouTube thumbnail free banana."),
      ("Picsart", "https://picsart.com/", "Picsart - thumbnail photo editing."),
      ("PixelLab", "https://play.google.com/store/apps/details?id=com.imaginstudio.imagetools.pixellab", "PixelLab - text wala thumbnail."),
      ("Adobe Express", "https://www.adobe.com/express/", "Adobe Express - design thumbnail."),
      ("Fotor Thumbnail", "https://www.fotor.com/", "Fotor - thumbnail photo banana.")]),
    ("font_theme", "font theme",
     ["font app", "theme app", "font style app", "फॉन्ट ऐप", "خطوط"],
     ["font badalna"],
     "font style theme icon pack app phone sajana",
     [("DaFont", "https://www.dafont.com/", "DaFont - free font download."),
      ("Google Fonts", "https://fonts.google.com/", "Google Fonts - free font website ke liye."),
      ("Zedge", "https://www.zedge.net/", "Zedge - wallpaper ringtone theme."),
      ("Fonts Keyboard", "https://play.google.com/store/apps/details?id=com.fontskeyboard.fonts", "Fonts Keyboard - stylish likhai."),
      ("Icon Pack Studio", "https://play.google.com/store/apps/details?id=ginlemon.iconpackstudio", "Icon Pack Studio - apna icon banana.")]),
    ("women_safety", "mahila suraksha",
     ["women safety app", "mahila suraksha app", "ladki safety app",
      "महिला सुरक्षा", "سلامة المرأة"],
     ["suraksha app"],
     "women safety app sos india 112 mahila helpline",
     [("112 India Emergency", "https://112.gov.in/", "112 - police ambulance aag ek number."),
      ("Women Helpline 181", "https://wcd.nic.in/", "181 - mahila helpline India."),
      ("Himmat App Delhi", "https://delhipolice.gov.in/", "Himmat - Delhi mahila suraksha app."),
      ("bSafe", "https://getbsafe.com/", "bSafe - dost ko location bhejna SOS."),
      ("My Safetipin", "https://safetipin.com/", "Safetipin - surakshit jagah map.")]),
    ("pregnancy_app", "pregnancy garbh",
     ["pregnancy app", "garbh app", "period tracker app",
      "गर्भावस्था ऐप", "تطبيق حمل"],
     ["period app"],
     "pregnancy period tracker app babycenter flo",
     [("BabyCenter", "https://www.babycenter.in/", "BabyCenter - garbh hafte ki jaankari."),
      ("Flo", "https://flo.health/", "Flo - period aur pregnancy track."),
      ("What to Expect", "https://www.whattoexpect.com/", "What to Expect - maa banne ki jaankari."),
      ("Pregnancy+ Philips", "https://www.philips.co.in/c-e/mo/pregnancy-plus-app.html", "Pregnancy+ - bacche ki badhat photo."),
      ("Glow Period Tracker", "https://glowing.com/", "Glow - period ovulation track.")]),
    ("yoga_meditation", "yoga dhyan",
     ["yoga app", "meditation app", "dhyan app", "योग ऐप", "تطبيق يوغا"],
     ["yoga karna hai"],
     "yoga meditation dhyan app curefit headspace",
     [("Curefit", "https://www.cure.fit/", "Curefit - yoga exercise ghar par."),
      ("Headspace", "https://www.headspace.com/", "Headspace - dhyan neend ke liye."),
      ("Calm", "https://www.calm.com/", "Calm - mann shant karna dhyan."),
      ("Art of Living", "https://www.artofliving.org/in-en", "Art of Living - Sudarshan Kriya yoga."),
      ("Patanjali", "https://www.patanjaliayurved.net/", "Patanjali - yoga ayurved Baba Ramdev."),
      ("Daily Yoga", "https://www.dailyyoga.com/", "Daily Yoga - roz yoga seekhna.")]),
    ("newspaper", "akhbar newspaper",
     ["newspaper app", "akhbar app", "hindi akhbar", "e paper app",
      "अखबार ऐप", "تطبيق أخبار"],
     ["akhbar padhna"],
     "hindi newspaper akhbar e paper dainik bhaskar jagran",
     [("Dainik Bhaskar", "https://www.bhaskar.com/", "Dainik Bhaskar - Hindi akhbar."),
      ("Dainik Jagran", "https://www.jagran.com/", "Dainik Jagran - Hindi khabar akhbar."),
      ("Amar Ujala", "https://www.amarujala.com/", "Amar Ujala - UP Hindi akhbar."),
      ("Times of India", "https://timesofindia.indiatimes.com/", "TOI - English akhbar India."),
      ("Hindustan Times", "https://www.hindustantimes.com/", "Hindustan Times - English khabar."),
      ("Arab News", "https://www.arabnews.com/", "Arab News - Saudi English akhbar."),
      ("Dawn Pakistan", "https://www.dawn.com/", "Dawn - Pakistan English akhbar.")]),
    ("driving_licence", "driving licence rto",
     ["driving licence app", "licence banana hai", "rto app", "challan check app",
      "ड्राइविंग लाइसेंस", "رخصة قيادة"],
     ["licence apply"],
     "driving licence rto challan rc parivahan sarathi",
     [("Parivahan Sewa", "https://parivahan.gov.in/", "Parivahan - licence RC challan sarkari."),
      ("Sarathi Licence", "https://sarathi.parivahan.gov.in/", "Sarathi - driving licence apply."),
      ("mParivahan", "https://parivahan.gov.in/en/content/mparivahan", "mParivahan - RC licence phone me."),
      ("DigiLocker Licence", "https://www.digilocker.gov.in/", "DigiLocker - licence digital copy."),
      ("Saudi Absher Traffic", "https://www.absher.sa/", "Absher - Saudi licence challan.")]),
    ("charity_zakat", "zakat daan charity",
     ["zakat app", "charity app", "daan app", "zakat calculator",
      "ज़कात", "زكاة صدقة"],
     ["daan karna hai"],
     "zakat calculator charity daan donation india saudi",
     [("Zakat Foundation India", "https://www.zakatindia.org/", "Zakat Foundation - zakat dena India."),
      ("GiveIndia", "https://www.giveindia.org/", "GiveIndia - daan bharosemand website."),
      ("PM CARES", "https://www.pmcares.gov.in/", "PM CARES - sarkari daan fund."),
      ("Saudi Ehsan", "https://ehsan.sa/", "Ehsan - Saudi sarkari daan zakat."),
      ("LaunchGood", "https://www.launchgood.com/", "LaunchGood - Muslim charity duniya bhar."),
      ("Islamic Relief", "https://islamic-relief.org/", "Islamic Relief - zakat sadqa madad.")]),
    ("hajj_umrah", "hajj umrah",
     ["hajj app", "umrah app", "hajj website", "हज उमराह", "حج عمرة"],
     ["umrah jana hai"],
     "hajj umrah nusuk visa permit saudi makkah madinah",
     [("Nusuk", "https://www.nusuk.sa/", "Nusuk - Umrah permit visa Saudi official."),
      ("Haj Committee India", "https://hajcommittee.gov.in/", "Haj Committee - India se Haj apply."),
      ("Saudi Ministry Hajj", "https://www.haj.gov.sa/", "Ministry of Hajj - Saudi official."),
      ("Visit Saudi", "https://www.visitsaudi.com/", "Visit Saudi - Saudi ghumna jaankari."),
      ("Almosafer", "https://www.almosafer.com/", "Almosafer - Saudi flight hotel booking.")]),
    ("panchang", "panchang calendar",
     ["panchang app", "hindi calendar app", "tithi app",
      "पंचांग ऐप", "تقويم هندي"],
     ["panchang dekhna"],
     "panchang hindi calendar tithi tyohar muhurat",
     [("Drik Panchang", "https://www.drikpanchang.com/", "Drik Panchang - tithi nakshatra muhurat."),
      ("AstroSage Panchang", "https://www.astrosage.com/", "AstroSage - panchang kundli Hindi."),
      ("Prokerala Panchang", "https://www.prokerala.com/astrology/panchangam/", "Prokerala - panchangam South India."),
      ("Calendar Labs Hindi", "https://www.calendarlabs.com/", "Calendar Labs - Hindi calendar chhapna."),
      ("Time and Date Calendar", "https://www.timeanddate.com/calendar/", "Timeanddate - duniya ka calendar tyohar.")]),
    ("typing_app", "typing seekhna",
     ["typing app", "typing seekhna hai", "hindi typing app",
      "टाइपिंग ऐप", "تعلم الكتابة"],
     ["typing practice"],
     "typing seekhna hindi english practice keybr typingclub",
     [("TypingClub", "https://www.typingclub.com/", "TypingClub - typing seekhna free."),
      ("Keybr", "https://www.keybr.com/", "Keybr - typing speed practice."),
      ("Monkeytype", "https://monkeytype.com/", "Monkeytype - typing speed test."),
      ("Hindi Typing Tutor", "https://hinditypingtutor.com/", "Hindi Typing - Mangal font practice."),
      ("Typing.com", "https://www.typing.com/", "Typing.com - baccho ke liye typing.")]),
    ("kids_learning", "baccho ki padhai",
     ["kids learning app", "baccho ki padhai app", "abcd app",
      "बच्चों की पढ़ाई", "تعليم أطفال"],
     ["baccha padhai"],
     "kids learning baccho padhai abcd rhymes khan academy kids",
     [("Khan Academy Kids", "https://learn.khanacademy.org/khan-academy-kids/", "Khan Kids - free baccho ki padhai."),
      ("YouTube Kids", "https://www.youtubekids.com/", "YouTube Kids - rhymes kahani safe."),
      ("BYJU'S Early Learn", "https://byjus.com/", "BYJU'S - chhote baccho ki padhai."),
      ("Duolingo ABC", "https://abc.duolingo.com/", "Duolingo ABC - English padhna baccho ke liye."),
      ("ChuChu TV", "https://www.chuchutv.com/", "ChuChu TV - Hindi rhymes baccho ke."),
      ("PBS Kids", "https://pbskids.org/", "PBS Kids - khel khel me padhai.")]),
    ("gallery_app", "photo gallery",
     ["gallery app", "photo gallery app", "गैलरी ऐप", "معرض صور"],
     ["photo dekhna app"],
     "photo gallery app google photos simple gallery",
     [("Google Photos", "https://photos.google.com/", "Google Photos - photo backup gallery."),
      ("Simple Gallery", "https://www.simplemobiletools.com/gallery/", "Simple Gallery - halka bina ad app."),
      ("F-Stop Gallery", "https://www.fstopapp.com/", "F-Stop - photo sajana tag karna."),
      ("Piktures", "https://piktures.app/", "Piktures - sundar gallery app.")]),
    ("call_recorder", "call recording",
     ["call recorder app", "call recording app", "कॉल रिकॉर्डर", "تسجيل مكالمة"],
     ["call record karna"],
     "call recorder app cube acr recording",
     [("Cube ACR", "https://cubeacr.app/", "Cube ACR - call recording app."),
      ("Google Phone Recorder", "https://www.google.com/phone/", "Google Phone - kuch phone me recording."),
      ("Truecaller Call Recorder", "https://www.truecaller.com/", "Truecaller - call record feature."),
      ("Call Recorder ACR", "https://nllapps.com/apps/acr/", "ACR - purana call recorder.")]),
    ("wifi_app", "wifi app",
     ["wifi app", "wifi password app", "wifi analyzer",
      "वाईफाई ऐप", "تطبيق واي فاي"],
     ["wifi check"],
     "wifi analyzer password sharing app speed",
     [("WiFi Analyzer", "https://vremsoftwaredevelopment.github.io/WiFiAnalyzer/", "WiFi Analyzer - signal check karna."),
      ("Google Home WiFi", "https://home.google.com/", "Google Home - router wifi sambhalna."),
      ("Fing", "https://www.fing.com/", "Fing - wifi me kaun hai pata karo."),
      ("Speedtest", "https://www.speedtest.net/", "Speedtest - wifi speed check.")]),
    ("alarm_clock", "alarm ghadi",
     ["alarm app", "ghadi app", "world clock app", "अलार्म ऐप", "منبه"],
     ["alarm lagana"],
     "alarm clock world time app google clock",
     [("Google Clock", "https://clock.google.com/", "Google Clock - alarm timer world clock."),
      ("Time and Date", "https://www.timeanddate.com/", "Timeanddate - duniya ka samay."),
      ("Alarmy", "https://alar.my/", "Alarmy - subah uthane wala alarm."),
      ("World Clock", "https://www.worldclock.com/", "World Clock - sab desh ka time.")]),
    ("compass_tools", "compass disha",
     ["compass app", "disha app", "qibla app", "कंपास ऐप", "بوصلة قبلة"],
     ["qibla direction"],
     "compass qibla direction app disha",
     [("Qibla Finder Google", "https://qiblafinder.withgoogle.com/", "Qibla Finder - Kaaba ki disha."),
      ("Muslim Pro Qibla", "https://www.muslimpro.com/", "Muslim Pro - qibla namaz time."),
      ("Compass Galaxy", "https://play.google.com/store/apps/details?id=com.gn.android.compass", "Compass - disha dekhna app."),
      ("IslamicFinder Qibla", "https://www.islamicfinder.org/qibla/", "IslamicFinder - qibla disha online.")]),
]

_NATURAL_TRIGGER_ADD = {
    "video_editing": ["वीडियो एडिटिंग ऐप", "वीडियो एडिटर", "वीडियो एडिट करना",
                      "تطبيق تحرير فيديو", "تحرير فيديو", "تحرير الفيديو",
                      "مونتاج فيديو", "أفضل تطبيق تحرير", "تطبيق مونتاج"],
    "photo_editing": ["फोटो एडिटिंग ऐप", "फोटो एडिटर", "تطبيق تحرير صور",
                      "تحرير الصور", "تعديل الصور"],
    "pdf": ["pdf बनाना", "पीडीएफ बनाना", "pdf बनाना है", "إنشاء pdf",
            "تحويل pdf", "تطبيق pdf"],
    "ai_video": ["ai वीडियो बनाना", "एआई वीडियो", "فيديو بالذكاء الاصطناعي",
                 "إنشاء فيديو ai"],
    "ai_image": ["ai फोटो बनाना", "एआई इमेज", "صورة بالذكاء الاصطناعي",
                 "फोटो ai", "ai फोटो", "एआई फोटो", "फोटो एआई",
                 "صورة ai", "ai صورة", "صور بالذكاء الاصطناعي"],
    "food_delivery": ["खाना ऑर्डर", "खाना मंगवाना", "طلب طعام", "توصيل طعام"],
    "browser": ["ब्राउज़र ऐप", "متصفح سريع", "تطبيق متصفح"],
    "payment": ["paise bhejne ka app", "paise bhejne wala app",
                "paisa bhejna hai", "paise bhejna hai",
                "paise bhejne hai", "paisa transfer karna",
                "paise transfer karna", "paisa wala app",
                "paise wala app", "paisa app",
                "पेमेंट ऐप", "पैसे भेजने का ऐप"],
    "fashion": ["kapde kharidne wala app", "kapde kharidna hai",
                "kapde lene wala app", "kapdon wala app",
                "kapda app", "kapde app"],
    "shopping": ["online kharidari", "kharidari wala app",
                 "saman kharidne wala app",
                 "शॉपिंग ऐप", "खरीदारी ऐप",
                 "تطبيق تسوق", "تطبيقات التسوق"],
    "video_ott": ["film dekhne ka app", "film dekhna hai",
                  "movie dekhna hai", "video dekhna hai",
                  "film dekhne wala app", "video dekhne ka app",
                  "movie dekhne ka app",
                  "वीडियो ऐप", "मूवी ऐप",
                  "تطبيق فيديو", "تطبيقات فيديو"],
    "english_learning": ["english sikhna hai", "english seekhna hai",
                         "english sikhna", "angrezi sikhna hai",
                         "angrezi seekhna hai", "english app",
                         "english bolna sikhna hai",
                         "english bolna seekhna hai",
                         "english bolna sikhna",
                         "english bolna seekhna"],
    "quran_app": ["quran padhna hai", "quran padhne ka app",
                  "quran shareef app",
                  "कुरान ऐप", "تطبيق قرآن"],
    "health_app": ["doctor se baat karni hai", "doctor se baat",
                   "dawai mangani hai", "dawai mangwana hai",
                   "dawai order karna", "online doctor"],
    "recharge_app": ["recharge karna hai", "mobile recharge karna",
                     "recharge karna", "bill bharna hai",
                     "bijli bill bharna"],
    "real_estate": ["ghar kharidna hai", "ghar kharidna",
                    "flat kharidna hai", "makan kharidna hai",
                    "ghar lena hai", "kiraye ka ghar"],
    "car_app": ["car kharidni hai", "car kharidna hai",
                "gaadi kharidni hai", "second hand car"],
    "matrimonial": ["shadi ke liye rishta", "shaadi ke liye rishta",
                    "rishta dhundna hai", "shadi wala app",
                    "rishta chahiye"],
    "grocery": ["kirana mangwana hai", "ration mangwana hai",
                "sabzi mangwani hai", "grocery mangwana"],
    "job": ["naukri chahiye", "kaam chahiye", "job dhundna hai",
            "नौकरी ऐप", "जॉब ऐप", "تطبيق وظائف"],
    "travel_booking": ["ghumne jana hai", "safar karna hai",
                       "flight ticket book karna hai"],
    "food_delivery": ["khana mangwana hai", "khana order karna hai"],
    "banking_app": ["banking apps list", "bank apps list",
                    "banking ki list", "bank ki list",
                    "बैंकिंग ऐप", "बैंक ऐप",
                    "تطبيق بنكي", "تطبيقات بنكية"],
    "cricket": ["cricket dekhne ka app", "cricket dekhne wala app",
                "match dekhne ka app", "match dekhne wala app",
                "live match app"],
    "govt_app": ["sarkari website", "government website", "sarkari site"],
    "ai_tools": ["ai website", "ai site", "ai websites list"],
    "status": ["status lagane wala app", "status wala app"],
    "prayer_app": ["नमाज़ ऐप", "नमाज ऐप", "تطبيق أذان"],
    "music": ["गाना ऐप", "تطبيق أغاني",
              "online songs", "online song", "songs online",
              "song online", "online gaana", "online gaane",
              "gaana online", "gaane online", "online music",
              "music online", "listen songs", "listen song",
              "gaana sunna hai", "gaane sunna hai",
              "gaana sunna", "hindi songs online",
              "free songs online", "online hindi songs",
              "ऑनलाइन गाना", "ऑनलाइन गाने",
              "أغاني أونلاين", "استماع أغاني"],
}
for _cat, _label, _strong, _weak, _exp, _sites in _RECOMMEND:
    for _t in _NATURAL_TRIGGER_ADD.get(_cat, []):
        if _t not in _strong:
            _strong.append(_t)

_RECOMMEND_MARKERS = {
    "best", "top", "sabse", "accha", "achha", "acha", "badhiya",
    "wala", "wali", "wale", "free", "konsa", "kaun", "which",
    "recommend", "suggest", "chahiye", "app", "apps", "tool",
    "tools", "website", "site", "software", "download",
}


def _detect_recommend(corrected_q: str, corrected_tokens: list):
    """Salah wali query pehchano: (category, label, expansion, sites)
    ya None. Longest trigger jeet-ta hai taaki 'photo editing' par
    video editing na lage."""
    # Plural bhi wahi list de: "video apps" = "video app"
    _plural = {"apps": "app", "movies": "movie", "videos": "video",
               "tools": "tool", "websites": "website",
               "songs": "song", "gaane": "gaana"}
    _norm_tokens = [_plural.get(t, t) for t in corrected_tokens]
    ql = " " + corrected_q + " " + " ".join(_norm_tokens) + " "
    tokset = set(corrected_tokens) | set(_norm_tokens)
    has_marker = bool(tokset & _RECOMMEND_MARKERS)
    best = None
    for cat, label, strong, weak, expansion, sites in _RECOMMEND:
        # Negative case: "best browser game" par browser nahi,
        # "best music video" par music app nahi
        if cat == "browser" and "game" in tokset \
                and "browser app" not in corrected_q:
            continue
        if cat == "music" and "video" in tokset \
                and "app" not in tokset:
            continue
        if cat == "apk_download":
            _apk_generic = {
                "apk", "download", "app", "apps", "android", "file",
                "karna", "hai", "chahiye", "free", "best", "website",
                "site", "old", "version", "purana", "mod", "modded",
                "cracked", "application", "karo", "kar", "do",
                "एपीके", "ऐप", "डाउनलोड", "करना", "है",
                "تحميل", "تنزيل", "تطبيق",
            }
            if tokset - _apk_generic:
                continue
        for triggers, is_strong in ((strong, True), (weak, False)):
            for tr in triggers:
                hit = (" " + tr + " " in ql) if " " in tr \
                    else tr in tokset
                # Akela "pdf" likha ho to PDF tool hi matlab hai:
                # bina iske generic tool expansion (editor/maker)
                # YouCut jaise video editor ko pehle le aata tha.
                # "hdfc bank pdf" jaisi lambi query par nahi lagega.
                if cat == "pdf" and tokset == {"pdf"}:
                    is_strong = True
                if hit and (is_strong or has_marker):
                    score = len(tr) + (100 if is_strong else 0)
                    if best is None or score > best[0]:
                        best = (score, cat, label, expansion, sites)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def _apply_recommend(results: list, brain: dict, limit: int) -> list:
    """Curated category tools sabse upar (curated order me), phir
    baaki results. Wikipedia 'list of best-selling' aur junk redirect
    sabse neeche. Curated site index me na mile to curated entry hi
    dikhao (ingest se wo index me bhi jodi jati hai)."""
    sites = brain.get("recommend_sites") or []
    if not sites:
        return _dedupe_one_per_site(results, limit)
    used = set()
    curated = []
    # Har result ka host/path ek hi baar: pehle har curated site ke
    # liye poori list par _host_path dobara chalta tha (17 x 2400).
    _pre = [(_host_path(r["url"]), r["url"].rstrip("/"))
            for r in results]
    for idx, (title, url, snippet) in enumerate(sites[:max(10, limit)]):
        if url in _DEAD_URLS:
            continue
        host, _path = _host_path(url)
        # Match ki tarteeb: exact URL > host+path > sirf host
        # (google.com/chrome par chrome webstore wala page na lage)
        match, match_rank = None, 99
        _url_noslash = url.rstrip("/")
        for j, r in enumerate(results):
            if j in used:
                continue
            (rhost, rpath), _rurl_noslash = _pre[j]
            if _rurl_noslash == _url_noslash:
                rank = 0
            elif (rhost == host or rhost.endswith("." + host)) and \
                    _path.rstrip("/") and \
                    rpath.rstrip("/").startswith(_path.rstrip("/")):
                rank = 1
            elif (rhost == host or rhost.endswith("." + host)) and \
                    not _path.rstrip("/"):
                rank = 2
            else:
                continue
            if rank < match_rank:
                match, match_rank = j, rank
                if rank == 0:
                    break
        if match is not None:
            used.add(match)
            entry = dict(results[match])
            # Guide/redirect wala ajeeb title ho to saaf naam dikhao
            if "nexa-guide" in entry["url"] or \
                    entry["title"].strip().lower() in ("visit", "", "music"):
                entry["title"] = title
                entry["url"] = url
                entry["snippet"] = snippet
        else:
            entry = {"title": title, "url": url,
                     "snippet": snippet, "own": True}
        entry["score"] = round(9.9 - idx * 0.01, 4)
        curated.append(entry)
    rest, junk = [], []
    for j, r in enumerate(results):
        if j in used:
            continue
        tl = r["title"].lower()
        host = _pre[j][0][0]
        if "best-selling" in tl or "best selling" in tl or \
                "/redirect/" in r["url"] or \
                host.endswith("thataicollection.com"):
            junk.append(r)
        else:
            rest.append(r)
    # Ek website ek baar: curated ke baad usi site ke doosre
    # address (open.spotify.com, /in-en/, guide page) nahi aayenge
    return _dedupe_one_per_site(curated + rest + junk, limit)


# ---- Upcoming movies: all-world Wikipedia lists ----
# "upcoming movies / aane wali movies / nayi movies 2026" par
# Wikipedia ki saal-wali film lists sabse upar: generic query par
# all-world list pehle, desh/bhasha naam ho to wahi list pehle.
# Har URL en.wikipedia.org par 200 verify karke joda gaya hai
# (2026-12-18); jo page hai hi nahi (Turkish/Egyptian/Arabic/
# Punjabi/German/Italian 2026) wo nahi joda — unke liye all-world
# list hi upar aati hai. Sirf jaankari wale page, koi piracy nahi.
_UPCOMING_PAGES = {
    "world26": ("Upcoming Movies 2026 - All World Films (Wikipedia)",
        "https://en.wikipedia.org/wiki/2026_in_film",
        "2026 ki all world upcoming movies aur films ki poori list Wikipedia par - Hollywood, Bollywood, Indian, Pakistani, Korean, Japanese aur duniya bhar ki aane wali movies release date ke saath."),
    "world27": ("Upcoming Movies 2027 - All World Films (Wikipedia)",
        "https://en.wikipedia.org/wiki/2027_in_film",
        "2027 ki all world upcoming movies aur films ki list Wikipedia par - duniya bhar ki aane wali movies release date ke saath."),
    "indian26": ("Upcoming Indian Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Indian_films_of_2026",
        "2026 ki upcoming Indian movies ki list Wikipedia par - Hindi, Tamil, Telugu, Malayalam, Kannada sab bhasha ki aane wali Indian films."),
    "hindi26": ("Upcoming Hindi Movies 2026 - Bollywood (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Hindi_films_of_2026",
        "2026 ki upcoming Hindi Bollywood movies ki list Wikipedia par - aane wali Hindi films release date ke saath."),
    "american26": ("Upcoming Hollywood Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_American_films_of_2026",
        "2026 ki upcoming Hollywood American movies ki list Wikipedia par - aane wali English films release date ke saath."),
    "pakistani26": ("Upcoming Pakistani Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Pakistani_films_of_2026",
        "2026 ki upcoming Pakistani Urdu movies ki list Wikipedia par - aane wali Pakistani films."),
    "british26": ("Upcoming British Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_British_films_of_2026",
        "2026 ki upcoming British UK movies ki list Wikipedia par."),
    "korean26": ("Upcoming Korean Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_South_Korean_films_of_2026",
        "2026 ki upcoming South Korean movies ki list Wikipedia par - aane wali Korean films."),
    "japanese26": ("Upcoming Japanese Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Japanese_films_of_2026",
        "2026 ki upcoming Japanese movies aur anime films ki list Wikipedia par."),
    "chinese26": ("Upcoming Chinese Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Chinese_films_of_2026",
        "2026 ki upcoming Chinese movies ki list Wikipedia par."),
    "bangladeshi26": ("Upcoming Bangladeshi Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Bangladeshi_films_of_2026",
        "2026 ki upcoming Bangladeshi movies ki list Wikipedia par."),
    "tamil26": ("Upcoming Tamil Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Tamil_films_of_2026",
        "2026 ki upcoming Tamil movies ki list Wikipedia par - aane wali Tamil films."),
    "telugu26": ("Upcoming Telugu Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Telugu_films_of_2026",
        "2026 ki upcoming Telugu movies ki list Wikipedia par - aane wali Telugu films."),
    "malayalam26": ("Upcoming Malayalam Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Malayalam_films_of_2026",
        "2026 ki upcoming Malayalam movies ki list Wikipedia par."),
    "kannada26": ("Upcoming Kannada Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Kannada_films_of_2026",
        "2026 ki upcoming Kannada movies ki list Wikipedia par."),
    "marathi26": ("Upcoming Marathi Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Marathi_films_of_2026",
        "2026 ki upcoming Marathi movies ki list Wikipedia par."),
    "bengali26": ("Upcoming Bengali Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Bengali_films_of_2026",
        "2026 ki upcoming Bengali movies ki list Wikipedia par."),
    "french26": ("Upcoming French Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_French_films_of_2026",
        "2026 ki upcoming French movies ki list Wikipedia par."),
    "spanish26": ("Upcoming Spanish Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Spanish_films_of_2026",
        "2026 ki upcoming Spanish movies ki list Wikipedia par."),
    "philippine26": ("Upcoming Philippine Movies 2026 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Philippine_films_of_2026",
        "2026 ki upcoming Philippine Filipino movies ki list Wikipedia par."),
    "indian27": ("Upcoming Indian Movies 2027 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Indian_films_of_2027",
        "2027 ki upcoming Indian movies ki list Wikipedia par - aane wali Indian films."),
    "hindi27": ("Upcoming Hindi Movies 2027 - Bollywood (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_Hindi_films_of_2027",
        "2027 ki upcoming Hindi Bollywood movies ki list Wikipedia par."),
    "american27": ("Upcoming Hollywood Movies 2027 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_American_films_of_2027",
        "2027 ki upcoming Hollywood American movies ki list Wikipedia par."),
    "animated27": ("Upcoming Animated Movies 2027 (Wikipedia)",
        "https://en.wikipedia.org/wiki/List_of_animated_films_of_2027",
        "2027 ki upcoming animated cartoon movies ki list Wikipedia par."),
}
_UPCOMING_GENERIC = ["world26", "indian26", "hindi26", "american26",
                     "pakistani26", "british26", "korean26",
                     "japanese26", "chinese26", "bangladeshi26"]
_UPCOMING_GENERIC27 = ["world27", "indian27", "hindi27",
                       "american27", "animated27", "world26",
                       "indian26", "hindi26", "american26",
                       "pakistani26"]
# Query me ye shabd aaye to wahi desh/bhasha ki list pehle.
_UPCOMING_SPECIFIC = [
    (("hindi", "bollywood"), "hindi"),
    (("tamil",), "tamil26"), (("telugu",), "telugu26"),
    (("malayalam",), "malayalam26"), (("kannada",), "kannada26"),
    (("marathi",), "marathi26"), (("bengali",), "bengali26"),
    (("indian", "india"), "indian"),
    (("hollywood", "american", "america", "usa"), "american"),
    (("pakistani", "pakistan", "urdu"), "pakistani26"),
    (("korean", "korea"), "korean26"),
    (("japanese", "japan", "anime"), "japanese26"),
    (("chinese", "china"), "chinese26"),
    (("british", "uk", "england"), "british26"),
    (("bangladeshi", "bangladesh"), "bangladeshi26"),
    (("french", "france"), "french26"),
    (("spanish", "spain"), "spanish26"),
    (("philippine", "filipino", "philippines"), "philippine26"),
    (("animated", "animation", "cartoon"), "animated"),
]


# Shah Rukh Khan ki upcoming film "King" (Siddharth Anand, Suhana
# Khan) — Wikipedia page 200 verify kiya gaya. Sirf movie-intent
# query par upar aaye; bare "king" par nahi (wo aam search rahe).
_KING_PAGE = (
    "King Movie 2026 - Shah Rukh Khan Upcoming Film (Wikipedia)",
    "https://en.wikipedia.org/wiki/King_(2026_film)",
    "King movie - Shah Rukh Khan (SRK) ki upcoming Hindi action "
    "thriller film, director Siddharth Anand, Suhana Khan, "
    "Abhishek Bachchan, Deepika Padukone. King film 2026 release, "
    "cast aur jaankari Wikipedia par.")


def _detect_king_movie(corrected_q: str, corrected_tokens: list):
    tokset = set(corrected_tokens)
    srk = ("shah rukh" in corrected_q or "shahrukh" in corrected_q
           or "srk" in tokset)
    movie_word = bool(tokset & {"movie", "movies", "film", "films"})
    king_intent = "king" in tokset and (
        movie_word or srk or "upcoming" in tokset
        or "2026" in tokset)
    srk_upcoming = srk and (
        "upcoming" in tokset or "aane wali" in corrected_q
        or "aane wala" in corrected_q
        or (bool(tokset & {"nayi", "naye", "new"}) and movie_word))
    if not (king_intent or srk_upcoming):
        return None
    sites = [_KING_PAGE, _UPCOMING_PAGES["hindi26"],
             _UPCOMING_PAGES["indian26"], _UPCOMING_PAGES["world26"]]
    expansion = ("king movie shah rukh khan srk upcoming film 2026 "
                 "siddharth anand suhana khan wikipedia")
    return ("king_movie", "King movie Shah Rukh Khan",
            expansion, sites)


def _detect_upcoming_movies(corrected_q: str, corrected_tokens: list):
    """Upcoming-movie query pehchano. Return recommend-jaisa tuple
    (category, label, expansion, sites) ya None. Sirf upcoming /
    aane wali / nayi / saal-list wali query par lage — 'King movie'
    jaisi aam movie search par nahi."""
    tokset = set(corrected_tokens)
    ql = " " + corrected_q + " "
    movie_word = bool(tokset & {"movie", "movies", "film", "films",
                                 "picture"})
    if not movie_word:
        return None
    year27 = "2027" in tokset
    year = bool(tokset & {"2026", "2027"})
    trigger = (
        "upcoming" in tokset
        or "aane wali" in corrected_q or "aane wala" in corrected_q
        or "aane wale" in corrected_q
        or bool(tokset & {"nayi", "naye"}) 
        or ("new" in tokset and (year or "list" in tokset))
        or (year and bool(tokset & {"list", "release", "releases",
                                     "releasing"}))
        or "release date" in corrected_q and year
    )
    if not trigger:
        return None
    specific = ""
    for words, key in _UPCOMING_SPECIFIC:
        if tokset & set(words):
            specific = key
            break
    keys = []
    if specific == "hindi":
        keys.append("hindi27" if year27 else "hindi26")
    elif specific == "indian":
        keys.append("indian27" if year27 else "indian26")
    elif specific == "american":
        keys.append("american27" if year27 else "american26")
    elif specific == "animated":
        keys.append("animated27")
    elif specific:
        keys.append(specific)
    keys += _UPCOMING_GENERIC27 if year27 else _UPCOMING_GENERIC
    seen, sites = set(), []
    for k in keys:
        if k in seen or k not in _UPCOMING_PAGES:
            continue
        seen.add(k)
        sites.append(_UPCOMING_PAGES[k])
        if len(sites) >= 10:
            break
    label = "upcoming movies 2027" if year27 else "upcoming movies 2026"
    expansion = ("upcoming movies films wikipedia list release dates "
                 "all world aane wali movies nayi movies")
    return ("upcoming_movies", label, expansion, sites)


_GENERIC_STEMS = {
    "download", "watch", "free", "online", "news", "live", "best",
    "top", "india", "world", "home", "search", "video", "movie",
    "music", "song", "game", "games", "shop", "store", "price",
    "today", "daily", "times", "express", "digital", "smart",
    "easy", "fast", "quick", "real", "true", "king", "star",
    "booking", "ticket", "hotels", "hotel", "jobs", "career",
    "careers", "result", "results", "exam", "school", "college",
}
_QUESTION_WORDS = {
    "kaise", "kya", "kyun", "kyu", "kab", "kahan", "kon", "kaun",
    "kitna", "kitni", "kitne", "how", "what", "why", "when", "where",
    "who", "which", "whose", "whom",
}
_TRENDING = {
    "cricket score": "cricket live score match today",
    "live cricket": "cricket live score match today",
    "ipl score": "ipl cricket live score match",
    "gold price today": "gold rate today price 22 carat 24 carat",
    "sone ka bhav": "gold rate today price aaj sone ka bhav",
    "sona ka daam": "gold rate today price",
    "petrol price today": "petrol diesel price today rate",
    "petrol ka daam": "petrol diesel price today rate",
    "namaz time": "namaz prayer times today salah",
    "weather today": "weather forecast temperature today",
    "aaj ka mausam": "weather today forecast temperature",
    "dollar rate": "dollar exchange rate today currency",
    "dollar ka rate": "dollar exchange rate today currency",
    "aaj ki khabar": "news today latest headlines",
    "breaking news": "breaking news today latest headlines",
    "rashifal": "horoscope today astrology rashifal",
    "horoscope today": "horoscope astrology today rashifal",
}

# Mashhoor naam (entity): "game of thrones" me "game" shabd hai lekin
# ye TV series hai, game website nahi. Entity pehchan se sahi intent,
# sahi sujhav aur sahi ranking milti hai (Chrome jaisa).
_KNOWN_ENTITIES = {
    "game of thrones": ("series", "television series hbo cast episodes seasons watch online",
                        ["wikipedia.org", "hbo.com", "hotstar.com", "imdb.com"]),
    "house of the dragon": ("series", "television series hbo cast episodes watch online",
                            ["wikipedia.org", "hbo.com", "hotstar.com"]),
    "breaking bad": ("series", "television series cast episodes watch online netflix",
                     ["wikipedia.org", "netflix.com", "imdb.com"]),
    "stranger things": ("series", "television series cast episodes watch online netflix",
                        ["wikipedia.org", "netflix.com", "imdb.com"]),
    "squid game": ("series", "television series cast episodes watch online netflix",
                   ["wikipedia.org", "netflix.com", "imdb.com"]),
    "the witcher": ("series", "television series cast episodes watch online netflix",
                    ["wikipedia.org", "netflix.com", "imdb.com"]),
    "peaky blinders": ("series", "television series cast episodes watch online netflix",
                       ["wikipedia.org", "netflix.com", "imdb.com"]),
    "wednesday": ("series", "television series cast episodes watch online netflix",
                  ["wikipedia.org", "netflix.com", "imdb.com"]),
    "money heist": ("series", "television series cast episodes watch online netflix",
                    ["wikipedia.org", "netflix.com", "imdb.com"]),
    "mirzapur": ("series", "web series cast episodes watch online prime video",
                 ["wikipedia.org", "primevideo.com", "imdb.com"]),
    "panchayat": ("series", "web series cast episodes watch online prime video",
                  ["wikipedia.org", "primevideo.com", "imdb.com"]),
    "scam 1992": ("series", "web series cast episodes watch online sonyliv",
                  ["wikipedia.org", "sonyliv.com", "imdb.com"]),
    "sacred games": ("series", "web series cast episodes watch online netflix",
                     ["wikipedia.org", "netflix.com", "imdb.com"]),
    "the boys": ("series", "television series cast episodes watch online prime video",
                 ["wikipedia.org", "primevideo.com", "imdb.com"]),
    "dangal": ("movie", "film movie cast watch online box office",
               ["wikipedia.org", "imdb.com", "hotstar.com"]),
    "pathaan": ("movie", "film movie cast watch online box office",
                ["wikipedia.org", "imdb.com", "primevideo.com"]),
    "jawan": ("movie", "film movie cast watch online box office",
              ["wikipedia.org", "imdb.com", "netflix.com"]),
    "avengers": ("movie", "film movie cast watch online marvel",
                 ["wikipedia.org", "imdb.com", "hotstar.com"]),
    "virat kohli": ("person", "cricketer biography age records india",
                    ["wikipedia.org", "espncricinfo.com", "cricbuzz.com"]),
    "rohit sharma": ("person", "cricketer biography age records india",
                     ["wikipedia.org", "espncricinfo.com", "cricbuzz.com"]),
    "salman khan": ("person", "actor biography age movies bollywood",
                    ["wikipedia.org", "imdb.com"]),
    "shah rukh khan": ("person", "actor biography age movies bollywood",
                       ["wikipedia.org", "imdb.com"]),
    "narendra modi": ("person", "prime minister india biography age",
                      ["wikipedia.org", "pmindia.gov.in"]),
    "cristiano ronaldo": ("person", "footballer biography age records goals",
                          ["wikipedia.org"]),
    "lionel messi": ("person", "footballer biography age records goals",
                     ["wikipedia.org"]),
    "delhi": ("place", "city india weather hotels travel map",
              ["wikipedia.org"]),
    "mumbai": ("place", "city india weather hotels travel map",
               ["wikipedia.org"]),
    "dubai": ("place", "city uae weather hotels travel map",
              ["wikipedia.org"]),
    "riyadh": ("place", "city saudi arabia weather hotels travel map",
               ["wikipedia.org"]),
    "makkah": ("place", "city saudi arabia weather hotels travel map",
               ["wikipedia.org"]),
    "goa": ("place", "india weather hotels travel beaches map",
            ["wikipedia.org"]),
    "kashmir": ("place", "india weather hotels travel map",
                ["wikipedia.org"]),
    "iphone 16": ("product", "apple phone price specifications review buy",
                  ["apple.com", "amazon", "flipkart"]),
    "iphone": ("product", "apple phone price specifications review buy",
               ["apple.com", "amazon", "flipkart"]),
}


def _known_entity(corrected_q: str):
    """Query kisi mashhoor naam se shuru hoti hai to (naam, category,
    expansion, hosts) do, warna None."""
    for name, (cat, expansion, hosts) in _KNOWN_ENTITIES.items():
        if corrected_q == name or corrected_q.startswith(name + " "):
            return name, cat, expansion, hosts
    return None

_site_vocab_cache = {"n": -1, "vocab": set(), "by_first": {},
                     "sorted": []}
_correct_cache: dict = {}


def _site_vocab():
    """Index ki site-naam wali vocabulary (spelling correction ke liye)."""
    if _site_vocab_cache["n"] == len(docs):
        return _site_vocab_cache["vocab"]
    vocab = set()
    for d in docs:
        if d.get("source") == "site":
            for t in tokenize(d["title"]):
                if len(t) >= 4:
                    vocab.add(t)
            host, _ = _host_path(d["url"])
            stem = host.split(".")[0]
            if len(stem) >= 4:
                vocab.add(stem)
    by_first: dict = {}
    for v in vocab:
        by_first.setdefault(v[0], []).append(v)
    _site_vocab_cache.update(n=len(docs), vocab=vocab,
                             by_first=by_first,
                             sorted=sorted(vocab))
    _correct_cache.clear()
    return vocab


def _edit_dist(a: str, b: str, cap: int) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def _correct_token(t: str) -> str:
    _hit = _correct_cache.get(t)
    if _hit is not None:
        return _hit
    _out = _correct_token_uncached(t)
    if len(_correct_cache) >= 5000:
        _correct_cache.clear()
    _correct_cache[t] = _out
    return _out


# Aam search shabd jo site-naam vocabulary me nahi hote lekin
# typo correction ka nishana bante hain (stylsh->stylish,
# fncy->fancy, rechrge->recharge). RapidFuzz inhi + site vocab
# par chalta hai, poore 1 lakh shabd scan nahi karta (slow hota).
_TYPO_VOCAB = {
    "stylish", "fancy", "writing", "generator", "recharge",
    "banking", "iphone", "download", "booking", "hotel",
    "movies", "shopping", "restaurant", "weather", "cricket",
    "instagram", "youtube", "whatsapp", "facebook", "flipkart",
    "amazon", "google", "netflix", "spotify", "telegram",
    "hospital", "medicine", "ticket", "flight", "train",
    "school", "college", "exam", "result", "naukri", "sarkari",
    "wallpaper", "ringtone", "status", "photo", "video",
    "music", "song", "movie", "game", "news", "font", "fonts",
    "name", "naam", "bio", "copy", "paste", "text", "cool",
    "pubg", "bgmi", "gaming", "player", "free", "fire",
    "mobile", "phone", "price", "offer", "plan", "online",
    "editor", "editing", "maker", "converter", "calculator",
    # Aam English shabd: inhe typo mat samjho ("send" -> "seed"
    # ho jata tha, payment category hi gayab ho jati thi)
    "send", "money", "friend", "friends", "learn", "english",
    "speak", "speaking", "battery", "drain", "fast", "slow",
    "job", "jobs", "find", "book", "room", "cheap", "flight",
    "flights", "make", "take", "give", "help", "home", "work",
    "play", "watch", "read", "write", "open", "close", "start",
    "stop", "love", "live", "life", "good", "best", "new",
    "old", "big", "small", "day", "night", "time", "year",
    "people", "world", "india", "city", "food", "water",
    # Sahi English shabd jo site vocab me kam hain: inhe typo
    # mat samjho ("trekking" -> "tracking" ho jata tha, phir
    # search hi galat disha me chali jati thi)
    "trekking", "waterproof", "monsoon", "jacket", "shoes",
    "quantum", "research", "papers", "ladakh", "hiking",
    "camping", "backpack", "sneakers", "running", "fitness",
    "recipe", "recipes", "tutorial", "course", "learn",
    "history", "science", "physics", "chemistry", "biology",
    "mathematics", "geography", "economics", "politics",
    # Bank/state ke naam: spelling miss par sahi naam hi mile
    # (maharastra -> maharashtra site vocab me na ho tab bhi)
    "bank", "maharashtra", "baroda", "punjab", "national",
    "central", "reserve", "union", "state", "gujarat",
    "rajasthan", "karnataka", "kerala", "bengal", "assam",
    "odisha", "bihar", "haryana", "himachal", "uttarakhand",
    "jharkhand", "chhattisgarh", "andhra", "telangana",
    "madhya", "pradesh", "uttar", "tamil", "nadu", "goa",
}


def _correct_token_uncached(t: str) -> str:
    if t in _SPELL_FIX:
        return _SPELL_FIX[t]
    if len(t) < 4 or t in _COMMON_WORDS or not t.isalpha() \
            or not t.isascii() \
            or t in _HINGLISH_FILLER or t in _HINGLISH_MAP \
            or t in _QUESTION_WORDS or t in _TYPO_VOCAB:
        return t
    vocab = _site_vocab()
    if t in vocab:
        return t
    # Adhoora shabd ("resta" -> restaurant) spelling galti nahi hai;
    # prefix matching use sambhalega, "rest" mat banao
    import bisect as _bisect
    _sorted_vocab = _site_vocab_cache["sorted"]
    _pos = _bisect.bisect_left(_sorted_vocab, t)
    if _pos < len(_sorted_vocab) and \
            _sorted_vocab[_pos].startswith(t) and \
            len(_sorted_vocab[_pos]) > len(t):
        return t
    cap = 1 if len(t) < 7 else 2
    _cands = [v for v in _site_vocab_cache["by_first"].get(t[0], ())
              if abs(len(v) - len(t)) <= cap]
    _cands += [v for v in _TYPO_VOCAB
               if v[0] == t[0] and abs(len(v) - len(t)) <= cap
               and v not in vocab]
    if _rf_process is not None:
        # RapidFuzz Damerau: ulta-pulta akshar (amzaon->amazon)
        # bhi 1 galti ginta hai, purana edit-distance 2 ginta tha.
        _hits = _rf_process.extract(
            t, _cands, scorer=_rf_dl.distance,
            score_cutoff=cap, limit=5)
        if not _hits:
            return t
        _best_d = _hits[0][1]
        _tied = [h[0] for h in _hits if h[1] == _best_d]
        if len(_tied) == 1:
            return _tied[0]
        # Barabari par aam search shabd jeete (generater->generator,
        # fontt->font); phir bhi barabar ho to chhodo, galat
        # correction se behtar hai asal shabd rahe.
        _curated = [v for v in _tied if v in _TYPO_VOCAB]
        if len(_curated) == 1:
            return _curated[0]
        return t
    best, best_d, ties = None, cap + 1, 0
    for v in _cands:
        d = _edit_dist(t, v, cap)
        if d < best_d:
            best, best_d, ties = v, d, 1
        elif d == best_d:
            ties += 1
    if best and best_d <= cap and ties == 1:
        return best
    return t


# ---- Smart synonyms + typo + intent (user Part 1, merged) ----
# Hinglish/Arabic slang -> English keywords, difflib typo fix mashhoor
# naam par, aur local/shopping/ai_answer intent. Ye purane dimag ke
# UPAR lagta hai, uski jagah nahi leta: 40 recommend categories,
# Hinglish expansion aur spelling sab waisa hi chalta hai.
import difflib as _difflib

_SYNONYMS = {
    "sasta": ["cheap", "budget", "low price"],
    "mehenga": ["expensive", "premium"],
    "ilaj": ["treatment", "medicine", "doctor"],
    "bukhar": ["fever"],
    "nazdeek": ["near me", "nearby"],
    "paas": ["near me", "nearby"],
    "khabar": ["news", "latest"],
    "mausam": ["weather", "temperature"],
    "naukri": ["jobs", "vacancy", "hiring"],
    "tasveer": ["photo", "image", "wallpaper"],
    "mustashfa": ["hospital", "clinic"],
    "matam": ["restaurant", "food"],
    "dukaan": ["shop", "store", "supermarket"],
    "dukan": ["shop", "store", "supermarket"],
    "medical": ["pharmacy", "medicine", "chemist"],
    "dawa": ["pharmacy", "medicine"],
    "dawai": ["pharmacy", "medicine"],
    "dawakhana": ["pharmacy", "medicine"],
    "khana": ["restaurant", "food"],
    "masjid": ["mosque"],
    "petrol": ["fuel", "petrol station"],
    "bazaar": ["market", "shop"],
    "bazar": ["market", "shop"],
}

_KNOWN_VOCAB = [
    "instagram", "youtube", "whatsapp", "facebook", "chatgpt", "gemini",
    "amazon", "flipkart", "netflix", "hospital", "restaurant", "weather",
    "cricket", "football", "khafji", "riyadh", "jeddah", "dammam", "mumbai",
    "delhi", "salman khan", "shah rukh khan", "virat kohli", "iphone",
    "samsung",
]


def smart_understand_query(q: str):
    ql = q.strip().lower()
    words = re.findall(r"[a-z0-9\u0900-\u097F\u0600-\u06FF]+", ql)
    corrected_words = []
    did_spell_fix = False
    extra_tokens = []
    for w in words:
        # 1. Synonym expansion (Hinglish / Arabic -> English)
        if w in _SYNONYMS:
            extra_tokens.extend(_SYNONYMS[w])
        # 2. Typo correction (e.g. "instagrm" -> "instagram")
        if len(w) >= 4 and w.isascii() and w.isalpha() \
                and w not in _KNOWN_VOCAB and w not in _COMMON_WORDS \
                and w not in _SYNONYMS and w not in _HINGLISH_MAP \
                and w not in _QUESTION_WORDS \
                and w not in ("phone", "mobile", "price", "nearby",
                              "clinic", "fever", "budget", "premium"):
            matches = _difflib.get_close_matches(
                w, _KNOWN_VOCAB, n=1, cutoff=0.82)
            if matches and matches[0] != w:
                corrected_words.append(matches[0])
                did_spell_fix = True
                continue
        corrected_words.append(w)
    corrected_q = " ".join(corrected_words) if did_spell_fix else ""
    # 3. Intent detection
    intent = "general"
    # Shabd-poora match: "shopping" me "shop", "banking" me "bank"
    # local intent na lagaye (list wali search kharab hoti thi)
    if any(k in ql for k in ["near me"]) or set(words) & {
            "nearby", "nazdeek", "paas", "hospital", "restaurant",
            "dukaan", "dukan", "medical", "pharmacy", "clinic",
            "shop", "store", "market", "masjid", "mosque", "hotel",
            "petrol", "mustashfa", "matam", "dawa", "khana"}:
        intent = "local"
    elif set(words) & {"kya", "kaise", "kyun", "kyu", "what", "how",
                       "why", "who", "battery", "drain", "khatm",
                       "problem", "fix", "repair", "band", "slow",
                       "hang", "garam", "heat"}:
        # Sawal/problem wali query shopping nahi hai:
        # "phone battery jaldi khatm" par Flipkart upar aata tha.
        intent = "ai_answer"
    elif any(k in ql for k in ["price", "buy", "sasta", "review",
                               "specs", "mobile", "phone"]):
        intent = "shopping"
    elif any(k in ql for k in ["kya", "kaise", "kyun", "what", "how",
                               "why", "who", "ilaj", "age", "bio"]):
        intent = "ai_answer"
    return {
        "corrected_query": corrected_q,
        "extra": extra_tokens,
        "intent": intent,
    }


def _localize_related(items: list, base: str, lang: str) -> list:
    # Group C75: Hinglish/Hindi/Arabic query par English chips nahi.
    L = (lang or "").lower()
    hing = L in ("hir", "ur", "hinglish") or bool(
        set(base.lower().split()) & {"kya", "hai", "kaise", "mein",
        "me", "wala", "wali", "chahiye", "batao", "khabar",
        "mausam", "naukri", "paas", "nazdeek"})
    if L == "hi" or any("\u0900" <= c <= "\u097f" for c in base):
        return [base + " समाचार", base + " हिंदी में",
                base + " वीडियो", base + " भारत में कीमत",
                base + " ताज़ा जानकारी"]
    if L == "ar" or any("\u0600" <= c <= "\u06ff" for c in base):
        return [base + " أخبار", base + " فيديو",
                base + " الموقع الرسمي", base + " آخر التحديثات"]
    if hing:
        out = []
        for it in items:
            t = it
            for a, b in ((" latest news", " taaza khabar"),
                         (" news", " khabar"), (" video", " video"),
                         (" price in india", " ki keemat india me"),
                         (" price", " ki keemat"),
                         (" official website", " ki official website"),
                         (" reviews", " ka review"),
                         (" review", " ka review"),
                         (" near me", " paas me"),
                         (" download", " download"),
                         (" online", " online"),
                         (" latest", " taaza")):
                if t.lower().endswith(a):
                    t = t[:-len(a)] + b
                    break
            if t not in out:
                out.append(t)
        if (base + " hindi me" not in out
                and not base.lower().endswith("hindi me")):
            out.append(base + " hindi me")
        return out[:6]
    return items

def _custom_related(base: str) -> list:
    """Har search ke hisaab se chhote useful related chips.
    Sirf related list ke liye hai — ranking/index ko nahi chhedta."""
    q = " " + base.lower().strip() + " "
    words = set(base.lower().split())
    def has(*ws):
        return bool(words & set(ws)) or any(w in q for w in ws if " " in w)
    # Social / video
    if has("instagram", "insta", "reels", "reel"):
        return ["Instagram Reels", "insta video download",
                "reels editor", "insta photo editor", "video maker"]
    if has("youtube", "yt"):
        return ["YouTube video download", "youtube shorts",
                "video editor", "youtube shorts editor", "youtube music"]
    if has("whatsapp", "wa"):
        return ["WhatsApp download", "whatsapp status",
                "whatsapp web", "whatsapp business", "sticker maker"]
    if has("facebook", "fb"):
        return ["Facebook watch", "facebook video download",
                "facebook reels", "facebook lite", "messenger"]
    # PDF / document
    if has("pdf", "document", "doc", "docx", "word", "excel", "ppt"):
        return ["PDF to Word", "merge PDF", "compress PDF",
                "PDF editor", "Word to PDF"]
    # Jagah / near me (hospital in Hail jaisi)
    if has("hospital", "clinic", "doctor", "pharmacy", "medical",
           "restaurant", "hotel", "masjid", "mosque", "petrol",
           "school", "bank", "atm") or " near me " in q or " in " in q and has("hail", "riyadh", "jeddah", "delhi", "mumbai"):
        place = base
        for w in ("hospital", "clinic", "doctor", "pharmacy",
                  "restaurant", "hotel", "near me", "in"):
            place = re.sub(r"\b" + w + r"\b", "", place, flags=re.I)
        place = " ".join(place.split()).title()
        kind = ("hospital" if has("hospital", "clinic", "doctor")
                else base.split()[0] if base.split() else "place")
        out = [kind + " near me"]
        if place:
            out += [kind + " in " + place, place + " map"]
        out += ["doctor appointment", "pharmacy near me",
                "emergency number"]
        return out[:6]
    # Phone / product
    if has("phone", "mobile", "smartphone", "laptop", "tv",
           "earbuds", "watch", "shoes", "camera"):
        core = base
        for w in ("best", "price", "buy", "online", "offer"):
            core = re.sub(r"\b" + w + r"\b", "", core, flags=re.I)
        core = " ".join(core.split()) or base
        brands = (["samsung " + core, "redmi " + core]
                  if has("phone", "mobile", "smartphone", "laptop", "tv")
                  else [core + " offer", core + " online"])
        return ["best " + core, core + " under 15000",
                core + " price in india", core + " review"] + brands
    # Cricket / sports / news topic
    if has("cricket", "ipl", "match", "score"):
        return ["cricket live score", "cricket match today",
                "ipl score", "cricket news", "india match"]
    if has("news", "khabar", "samachar"):
        return [base + " latest news", "aaj ki khabar",
                "breaking news", "india news", "live news"]
    # Website naam (ek shabd, jaana-pehchana)
    if len(words) == 1:
        w = base.strip()
        # Group C105: login/customer-care chip tabhi jab user
        # khud maange; aam naam par kaam ke chip.
        return [w + " official website", w + " reviews",
                w + " latest news", w + " features",
                w + " app download"]
    # Aam query: chhota saaf, lamba template repeat nahi
    short = " ".join(base.split()[:3])
    out = []
    for cand in (short + " online", "best " + short,
                 short + " free", short + " hindi me",
                 short + " latest"):
        cand = re.sub(r"\b(\w+)( \1\b)+", r"\1", cand.strip())
        if cand.lower() != base.lower() and cand not in out:
            out.append(cand)
    return out[:5]


def understand_query(q: str, lang: str = "") -> dict:
    """Query ka matlab samjho: spelling, intent, sawal, trending."""
    raw = tokenize(q)
    corrected = []
    for t in raw:
        corrected += _correct_token(t).split()
    # Smart typo fix sirf tab, jab purana dimag kuch na badle
    smart = smart_understand_query(q)
    if smart["corrected_query"] and corrected == raw:
        corrected = smart["corrected_query"].split()
    corrected_q = " ".join(corrected)
    ql = " " + corrected_q + " "
    intents, extra, boost_kw, boost_hosts = [], [], [], []
    entity = _known_entity(corrected_q)
    for name, triggers, expansion, kw, hosts in _INTENTS:
        # "game of thrones" TV series hai: sirf "game" shabd par
        # game-website intent mat lagao (jab tak play/online game na ho)
        if name == "game" and entity and entity[1] in ("series", "movie") \
                and "play game" not in corrected_q \
                and "online game" not in corrected_q:
            continue
        if name == "news" and entity and "news" not in corrected \
                and "khabar" not in corrected:
            continue
        hit = any((" " + tr + " " in ql) if " " in tr
                  else tr in corrected for tr in triggers)
        if hit:
            intents.append(name)
            extra += expansion.split()
            boost_kw += kw
            boost_hosts += hosts
    if entity:
        _ename, _ecat, _eexp, _ehosts = entity
        extra += _eexp.split()
        boost_hosts += _ehosts
        if _ecat in ("series", "movie") and "watch" not in intents:
            intents.append("watch")
    for phrase, expansion in _TRENDING.items():
        if " " + phrase + " " in ql:
            extra += expansion.split()
            if "trending" not in intents:
                intents.append("trending")
    is_question = bool(set(raw) & _QUESTION_WORDS) or q.strip().endswith("?")
    if is_question:
        intents.append("question")
    # Upcoming movies: Wikipedia all-world list pehle (recommend
    # se pehle, taaki "best upcoming movies" par bhi list aaye)
    # Recommendation intent: "best X" / "X wala app" par curated tools
    recommend = _detect_king_movie(corrected_q, corrected) \
        or _detect_upcoming_movies(corrected_q, corrected) \
        or _detect_recommend(corrected_q, corrected)
    recommend_cat, recommend_label, recommend_sites = "", "", []
    if recommend:
        recommend_cat, recommend_label, _rexp, recommend_sites = recommend
        intents.append("recommend:" + recommend_cat)
        extra += _rexp.split()
        boost_hosts += [_host_path(u)[0] for _t, u, _s in recommend_sites]
        boost_kw += _rexp.split()
    # Smart synonyms: English matlab wale terms search expansion me,
    # aur local/shopping/ai_answer ko purane intent naam par map karo
    # taaki boost/related sab purane raste se chale.
    for _phrase in smart["extra"]:
        extra += _phrase.split()
        boost_kw += _phrase.split()
    _smart_map = {"local": "near_me", "shopping": "buy",
                  "ai_answer": "question"}
    _mapped = _smart_map.get(smart["intent"])
    # List wali search ("hotel app") par Maps pehle na aaye: near_me
    # sirf tab jab user khud near me/nazdeek/paas likhe
    _explicit_near = bool(set(corrected) & {"nearby", "nazdeek",
                                            "paas"}) \
        or "near me" in corrected_q
    if recommend_cat and not _explicit_near:
        if "near_me" in intents:
            intents.remove("near_me")
        if _mapped == "near_me":
            _mapped = None
            smart = dict(smart, intent="general")
    if _mapped and _mapped not in intents:
        intents.append(_mapped)
    if smart["intent"] == "local":
        # Generic near/location/address/maps expansion yahan bhi
        # nahi (upar _INTENTS near_me wali wajah); sirf category
        # wale shabd (hospital/restaurant/shop/pharmacy) judenge.
        if set(corrected) & {"mustashfa", "hospital", "clinic"} \
                and "health" not in intents:
            intents.append("health")
            extra += "hospital doctor clinic appointment".split()
            boost_hosts += ["practo", "apollo", "1mg", "pharmeasy"]
        if set(corrected) & {"matam", "restaurant"} \
                and "food" not in intents:
            intents.append("food")
            extra += "restaurant food delivery order".split()
            boost_hosts += ["zomato", "swiggy", "talabat"]
        if set(corrected) & {"dukaan", "dukan", "shop", "store",
                             "market", "bazaar", "bazar"}:
            extra += "shop store supermarket grocery market".split()
            boost_kw += ["shop", "store", "supermarket", "grocery"]
        if set(corrected) & {"medical", "pharmacy", "dawa", "dawai",
                             "dawakhana", "chemist"}:
            if "health" not in intents:
                intents.append("health")
            extra += "pharmacy medicine chemist medical store".split()
            boost_kw += ["pharmacy", "medicine", "chemist"]
            boost_hosts += ["apollo", "1mg", "pharmeasy", "netmeds"]
    elif smart["intent"] == "shopping":
        extra += "buy online shopping price offer".split()
        boost_kw += ["shopping", "buy", "price", "store"]
        boost_hosts += ["amazon", "flipkart", "meesho", "myntra",
                        "noon", "daraz"]
    if set(corrected) & {"ilaj", "bukhar"} and "health" not in intents:
        intents.append("health")
        extra += "treatment medicine doctor fever hospital".split()
        boost_kw += ["treatment", "medicine", "doctor", "fever"]
        boost_hosts += ["practo", "apollo", "1mg", "pharmeasy",
                        "netmeds"]
    # Related searches: pehle har search ke hisaab se customize,
    # phir intent wale sujhav (ranking/index isse nahi badalta)
    base = corrected_q
    related = [r for r in _custom_related(base)
               if r.lower() != base.lower()]
    related = _localize_related(related, base, lang)
    templates = {
        "download_app": [base + " download free", base + " latest version"],
        "watch": [base + " watch online", base + " trailer"],
        "buy": [base + " price", base + " offer", "best " + base],
        "job": [base + " apply online", "sarkari naukri", base + " vacancy"],
        "news": [base + " today", "breaking news", "aaj ki khabar"],
        "weather": ["weather today", "aaj ka mausam", base + " forecast"],
        "learn": [base + " step by step", base + " free course"],
        "tool": [base + " free online", base + " without watermark"],
        "result_exam": [base + " result", base + " admit card"],
        "ticket": [base + " booking", "pnr status", base + " ticket price"],
        "sports_score": ["cricket live score", "ipl score", "match today"],
        "prayer": ["namaz time today", "azaan time", "iftar time"],
        "money_rate": ["gold price today", "sone ka bhav",
                       "petrol price today", "dollar rate"],
        "earn": ["online paisa kamana", "ghar baithe kaam",
                 "freelancing kaise kare"],
        "govt": [base + " apply online", base + " status check"],
        "health": [base + " near me", "doctor appointment online"],
        "near_me": [base + " near me", base + " nearby"],
        "game": [base + " play online", "free online games"],
    }
    if entity:
        _sfx = {
            "series": ["cast", "season 1", "watch online", "episodes",
                       "characters", "trailer"],
            "movie": ["cast", "watch online", "trailer", "box office",
                      "review"],
            "person": ["age", "biography", "net worth", "latest news"],
            "place": ["weather", "hotels", "tourist places", "map"],
            "product": ["price", "price in india", "buy online",
                        "review", "specifications"],
        }.get(entity[1], [])
        for _t in _sfx:
            _r = entity[0] + " " + _t
            if _r != base and _r not in related:
                related.append(_r)
    if recommend_cat == "king_movie":
        for r in ("king movie shah rukh khan",
                  "shah rukh khan upcoming movie",
                  "upcoming hindi movies", "upcoming movies"):
            if r != base and r not in related:
                related.append(r)
    elif recommend_cat == "upcoming_movies":
        for r in ("upcoming movies", "upcoming hindi movies",
                  "hollywood upcoming movies", "aane wali movies",
                  "2026 movies list"):
            if r != base and r not in related:
                related.append(r)
    elif recommend_cat:
        for r in ("best " + recommend_label,
                  "free " + recommend_label,
                  recommend_label + " download"):
            if r != base and r not in related:
                related.append(r)
    for name in intents:
        for r in templates.get(name, []):
            r = re.sub(r"\b(\w+)( \1\b)+", r"\1", r.strip())
            if r and r != base and r not in related:
                related.append(r)
    # Pirated naam (bolly4u/hdhub4u/play4u.org) result me block
    # hai, lekin related chip "bolly4u login / app download"
    # bol kar wahi pirated site ki taraf bhej raha tha
    # (live saboot 2026-12-26). Aisi query par related sirf
    # legal movie/streaming naam honge, pirated naam kabhi nahi.
    _base_sq = re.sub(r"[^a-z0-9]", "", base.lower())
    if any(re.sub(r"[^a-z0-9]", "", _t) in _base_sq
           for _t in _PIRATED_TERMS):
        related = ["legal movie apps", "official streaming apps",
                   "youtube movies", "hotstar", "netflix",
                   "amazon prime video", "zee5", "sony liv"]
    return {
        "corrected_query": corrected_q if corrected_q != " ".join(raw) else "",
        "corrected_tokens": corrected,
        "intents": intents,
        "extra": extra,
        "boost_kw": sorted(set(boost_kw)),
        "boost_hosts": sorted(set(boost_hosts)),
        "is_question": is_question,
        "related": related[:8],
        "recommend": recommend_cat,
        "recommend_sites": recommend_sites,
        "smart": smart,
    }


# ---- Live search suggestions (ultra fast, server-side) ----
# Type karte hi sujhav: popular searches + index ki site-naam +
# Hinglish phrases. Prefix index pehle se tayyar, bisect se <50ms.
_POPULAR_SEARCHES = [
    "youtube", "youtube download", "youtube video download",
    "whatsapp", "whatsapp download", "whatsapp status",
    "instagram", "instagram download", "instagram reels download",
    "facebook", "facebook login", "facebook download",
    "flipkart", "flipkart sale", "flipkart mobile offer",
    "amazon", "amazon sale", "amazon prime video",
    "google", "gmail login", "google maps", "google translate",
    "chatgpt", "gemini ai", "ai video banana hai",
    "mujhe ai se video banana hai", "ai photo banana hai",
    "ai image generator free", "ai video generator free",
    "mujhe pdf banana hai", "pdf banana hai", "pdf converter online free",
    "pdf to word converter", "word to pdf", "photo to pdf",
    "cricket score", "cricket live score", "ipl score", "ipl live score",
    "india vs pakistan match", "cricket news",
    "gold price today", "sone ka bhav", "sona ka daam aaj",
    "petrol price today", "petrol ka daam", "diesel price today",
    "namaz time", "namaz time today", "azaan time", "iftar time",
    "weather today", "aaj ka mausam", "mausam kaisa hai",
    "dollar rate", "dollar ka rate", "riyal rate today",
    "aaj ki khabar", "breaking news", "india news today",
    "naukri chahiye", "sarkari naukri", "govt job vacancy",
    "online paisa kamana", "ghar baithe kaam", "freelancing kaise kare",
    "train ticket booking", "pnr status", "irctc login",
    "flight ticket booking", "hotel booking", "bus ticket booking",
    "game of thrones", "game of thrones cast",
    "game of thrones season 1", "game of thrones watch online",
    "game of thrones episodes", "game of thrones characters",
    "money heist cast", "money heist watch online",
    "breaking bad cast", "stranger things cast",
    "squid game season 2", "mirzapur season 3",
    "movie download", "new movie 2026", "bollywood movie",
    "movie trailer", "movie review", "movie cast", "movie songs",
    "movie ticket booking", "movies", "movies near me",
    "upcoming movies", "aane wali movies", "upcoming hindi movies",
    "hollywood upcoming movies", "2026 movies list",
    "hindi news", "hindi news live", "hindi samachar",
    "hindi song", "hindi songs", "hindi movie", "hindi movies",
    "hindi to english", "hindi to english translation",
    "hindi language", "hindi serial", "hindi cartoon",
    "hindi shayari", "hindi status", "hindi news today",
    "photo ai", "photo ai generator", "photo ai generator free",
    "photo ai app", "photo ai website", "photo ai online",
    "photo editing",
    "photo editor online", "video ai", "video ai generator",
    "web series watch online", "hotstar", "netflix", "prime video",
    "gaana download", "new song 2026", "mp3 song download",
    "photo editing app", "video editing app", "logo banana hai",
    "website banana hai", "app banana hai", "resume banana hai",
    "english seekhna hai", "coding seekhna hai", "computer course",
    "aadhaar card download", "pan card apply online",
    "ration card list", "pm kisan status", "voter id download",
    "bijli bill check", "mobile recharge offer", "jio recharge plan",
    "bank balance check", "atm near me", "hospital near me",
    "restaurant near me", "petrol pump near me", "masjid near me",
    "exam result", "board result", "admit card download",
    "shayari status", "wallpaper download", "ringtone download",
    "free online games", "car game download", "cartoon video",
    "khana banana recipe", "biryani recipe", "cake banana hai",
    "weight loss tips", "doctor appointment online",
    "saudi visa check", "iqama check", "absher login",
    "pakistan news", "india news", "saudi news",
    "calculator", "age calculator", "emi calculator",
    "translate hindi to english", "english to hindi meaning",
]
# Autocomplete popular queries (user code 2026-12-22): popularity
# score jitna zyada, sujhav utna upar. Prefix > substring > fuzzy.
# Pehle 10 user ke bheje hue hain; baaki usi category ke jode hue
# (pubg naam khaali aata tha, fancy text category nayi hai).
_POPULAR_QUERIES = [
    ("instagram bio stylish fonts", 98),
    ("instagram profile name generator", 92),
    ("stylish text copy paste", 95),
    ("fancy font generator online", 88),
    ("pubg stylish name maker", 90),
    ("free fire nickname with symbols", 89),
    ("cursive writing generator", 82),
    ("aesthetic text for whatsapp", 85),
    ("glitch text generator", 76),
    ("calligraphy font copy paste", 79),
    ("fancy text generator", 97),
    ("stylish name generator", 93),
    ("pubg naam stylish", 96),
    ("free fire naam stylish", 91),
    ("instagram stylish name", 87),
    ("fancy writing copy paste", 86),
]
_POPULAR_QUERY_SCORE = {q: s for q, s in _POPULAR_QUERIES}
# ---- Cache policy: fresh (news/score/weather) vs evergreen ----
# Fresh query lambi cache nahi hoti (purani khabar/score na dikhe);
# evergreen/popular query lambi CDN + memory cache se turant aati hai.
_FRESH_TOKENS = {
    "news", "latest", "today", "aaj", "khabar", "samachar", "taaza",
    "breaking", "headline", "headlines", "weather", "mausam",
    "score", "scores", "namaz", "azaan", "iftar", "sehri",
    "sensex", "nifty", "bhav", "daam", "price", "prices",
    "rate", "rates", "live", "cricket", "ipl", "match",
    "stock", "share", "gold", "petrol", "diesel", "dollar",
    "riyal", "currency", "result", "results",
}
_FRESH_PHRASES = (
    "live score", "live match", "live cricket", "live news",
    "upcoming movie", "upcoming movies", "aane wali movie",
    "king movie", "srk upcoming", "shah rukh khan upcoming",
    "aane wali movies", "nayi movies", "new movies 2026",
    "gold price", "silver price", "petrol price", "diesel price",
    "dollar rate", "riyal rate", "exchange rate", "stock price",
    "share price", "prayer time", "abhi ka", "current price",
    "result today", "match today", "vs pakistan", "vs india",
)

def _is_fresh_query(q: str) -> bool:
    qn = _WS_RE.sub(" ", (q or "").strip().lower())
    if not qn:
        return False
    toks = set(tokenize(qn))
    if toks & _FRESH_TOKENS:
        return True
    # Upcoming movies time-sensitive: list badalti rehti hai
    if "upcoming" in toks and toks & {"movie", "movies", "film",
                                       "films"}:
        return True
    return any(ph in qn for ph in _FRESH_PHRASES)

def _is_popular_query(q: str) -> bool:
    # Sirf tay-shuda popular list ko sabse lambi cache. Trending
    # query (maslan kisi shakhs ka naam, khabar bhari) ko aam
    # evergreen wali 15 minute cache milti hai, 1 ghanta nahi.
    qn = _WS_RE.sub(" ", (q or "").strip().lower())
    return qn in _POPULAR_SET

def _search_cache_policy(q: str, count: int = -1):
    """(memory_ttl, Cache-Control) query ki taazgi ke hisab se."""
    if _is_fresh_query(q):
        return 300, ("public, max-age=60, s-maxage=300, "
                    "stale-while-revalidate=600")
    if count == 0:
        # Khaali result lamba cache nahi: naya ingest jaldi dikhe
        return 300, ("public, max-age=60, s-maxage=300, "
                    "stale-while-revalidate=600")
    if _is_popular_query(q):
        return 21600, ("public, max-age=3600, s-maxage=86400, "
                      "stale-while-revalidate=604800")
    return 7200, ("public, max-age=600, s-maxage=21600, "
                 "stale-while-revalidate=86400")

def _etag_json(request, payload, cache_control):
    """JSON + ETag: dobara validate par 304 (body nahi bhejta)."""
    import hashlib
    from fastapi.responses import JSONResponse, Response
    body = json.dumps(payload, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")
    etag = '"' + hashlib.sha1(body).hexdigest()[:20] + '"'
    headers = {"Cache-Control": cache_control, "ETag": etag,
               "Vercel-CDN-Cache-Control": cache_control,
               "Vary": "Accept-Encoding"}
    inm = ""
    try:
        inm = request.headers.get("if-none-match", "") if request else ""
    except Exception:
        inm = ""
    if inm and etag in [t.strip() for t in inm.split(",")]:
        return Response(status_code=304, headers=headers)
    # Bade JSON (search/news) gzip: phone par kam data, jaldi khule.
    # Sirf is helper se (AI stream isse nahi guzarta, buffering nahi).
    try:
        _ae = request.headers.get("accept-encoding", "") if request else ""
    except Exception:
        _ae = ""
    if len(body) > 800 and "gzip" in _ae.lower():
        import gzip as _gz
        headers["Content-Encoding"] = "gzip"
        body = _gz.compress(body, compresslevel=6)
    return Response(content=body, media_type="application/json",
                    headers=headers)

_POPULAR_SET = {p.lower() for p in _POPULAR_SEARCHES}
_suggest_state = {"n": -1, "keys": [], "items": []}
_SUGGEST_CACHE: dict = {}  # qn -> (time, [suggestions up to 20])
_SUGGEST_CACHE_TTL = 1800
_SUGGEST_CACHE_MAX = 5000


def _build_suggest_index():
    if _suggest_state["n"] == len(docs):
        return
    entries = {}  # lower text -> (text, weight)

    def add(text, weight):
        t = re.sub(r"\s+", " ", (text or "").strip())
        if not t or len(t) > 60:
            return
        k = t.lower()
        if k not in entries or entries[k][1] < weight:
            entries[k] = (t, weight)

    for i, p in enumerate(_POPULAR_SEARCHES):
        add(p, 1000 - i)
    # User autocomplete popular queries: popularity ke hisab se
    # weight (800+score), taaki "ins" par instagram pehle rahe
    # lekin "pubg" par pubg stylish name maker upar aaye.
    for _q, _score in _POPULAR_QUERIES:
        add(_q, 800 + _score)
    for phrase in _TRENDING:
        add(phrase, 900)
    seen_hosts = set()
    for d in docs:
        if d.get("source") != "site":
            continue
        host, _ = _host_path(d["url"])
        if host in seen_hosts:
            continue
        seen_hosts.add(host)
        title = re.split(r"\s[-|]\s", d["title"])[0].strip()
        if 2 <= len(title) <= 40:
            add(title, 500)
            add(title.lower(), 499)
        stem = host.split(".")[0]
        if len(stem) >= 3:
            add(stem, 480)
    items = sorted(entries.items())  # (lower, (text, weight))
    _suggest_state.update(
        n=len(docs), keys=[k for k, _ in items],
        items=[v for _, v in items])
    _SUGGEST_CACHE.clear()


def _prefix_matches(prefix, limit=40):
    import bisect
    _build_suggest_index()
    keys = _suggest_state["keys"]
    lo = bisect.bisect_left(keys, prefix)
    out = []
    i = lo
    while i < len(keys) and keys[i].startswith(prefix) and len(out) < 400:
        out.append(_suggest_state["items"][i])
        i += 1
    import heapq as _heapq
    return _heapq.nlargest(limit, out, key=lambda x: x[1])


_ROMAN_SUGGEST_WORDS = {
    "mujhe", "hai", "hain", "banana", "banao", "kaise", "chahiye",
    "seekhna", "sikhna", "kamana", "bhav", "daam", "khabar",
    "mausam", "naukri", "wala", "wali", "karo", "kare", "karna",
    "batao", "aaj", "sone", "sona", "kaisa", "kitna", "kitne",
    "ghar", "baithe", "sarkari", "bijli", "gaana", "khana",
    "azaan", "namaz", "riyal", "tarikh", "baje", "dekho", "naam",
    "dekhna", "khelna", "padhai", "pariksha", "shayari",
}
_ENTITY_SUFFIXES = {
    "series": ["cast", "season 1", "watch online", "episodes",
               "characters", "trailer", "all seasons"],
    "movie": ["cast", "watch online", "trailer", "box office",
              "review"],
    "person": ["age", "biography", "net worth", "latest news"],
    "place": ["weather", "hotels", "tourist places", "map",
              "near me"],
    "product": ["price", "price in india", "buy online", "review",
                "specifications"],
}
_KNOWN_SITE_SUGGEST = {
    "youtube", "whatsapp", "instagram", "facebook", "flipkart",
    "amazon", "google", "chatgpt", "netflix", "hotstar",
    "telegram", "twitter", "snapchat", "linkedin", "github",
    "spotify", "gmail", "paytm", "phonepe", "irctc",
}
# Ek shabd wali query ke khaas tail (aam tail se pehle ye)
_SUGGEST_TAILS = {
    "hindi": ("news", "song", "movie", "to english", "language",
              "samachar"),
    "movie": ("trailer", "review", "cast", "songs", "download",
              "ticket booking"),
    "movies": ("near me", "trailer", "review", "download"),
    "photo": ("ai", "editing app", "editor online", "to pdf"),
    "video": ("ai", "editing app", "download", "converter"),
    "song": ("download", "lyrics", "video", "mp3"),
    "cricket": ("live score", "news", "match today", "score"),
    "news": ("today", "live", "hindi", "india"),
    "game": ("download", "online", "free", "play online"),
}


def suggest_queries(q: str, limit: int = 8, lang: str = "") -> list:
    # User code autocomplete max_length=50: 422 error ki jagah
    # chup-chaap 50 akshar tak kaato, lambi query par app na toote
    # Group C67: 50 par kaatne se aakhri shabd adhoora reh jata
    # tha aur lambi typing par sujhav band ho jate the.
    qn = re.sub(r"\s+", " ", (q or "").strip().lower())[:500]
    if not qn:
        merged = []
        for t in get_trending(10) + _POPULAR_SEARCHES:
            if t.lower() not in [m.lower() for m in merged]:
                merged.append(t)
            if len(merged) >= limit:
                break
        return merged[:limit]
    _skey = (qn, (lang or "").lower())
    _hit = _SUGGEST_CACHE.get(_skey)
    if _hit and _time.time() - _hit[0] < _SUGGEST_CACHE_TTL:
        return _hit[1][:limit]
    tokens = qn.split()
    roman_query = bool(set(tokens) & _ROMAN_SUGGEST_WORDS)
    found = {}  # lower -> (text, score)

    def offer(text, score):
        k = text.lower()
        # Language rule: English query par Roman Hindi sujhav nahi
        # ("game of thrones banana hai" jaisa bug dobara na ho)
        if not roman_query and set(k.split()) & _ROMAN_SUGGEST_WORDS:
            return
        if k == qn:
            score += 5
        if k not in found or found[k][1] < score:
            found[k] = (text, score)

    # 1) Mashhoor naam (entity): Chrome jaisi sujhav
    #    "game of thrones" -> cast / season 1 / watch online ...
    entity = _known_entity(qn)
    if entity:
        ename, ecat = entity[0], entity[1]
        if qn == ename:
            offer(ename, 990)
        for i, tail in enumerate(_ENTITY_SUFFIXES.get(ecat, [])):
            offer(ename + " " + tail, 980 - i * 10)
    elif len(qn) >= 4:
        # Naam adhoora likha ho: "game of thr" -> poora naam + sujhav
        for ename, (ecat, _e, _h) in _KNOWN_ENTITIES.items():
            if ename.startswith(qn) and ename != qn:
                offer(ename, 970)
                for i, tail in enumerate(
                        _ENTITY_SUFFIXES.get(ecat, [])[:4]):
                    offer(ename + " " + tail, 950 - i * 10)
    # 2) Poori query se shuru hone wale popular/site sujhav
    for text, w in _prefix_matches(qn):
        offer(text, w)
    # 2b) Substring match (user autocomplete code): shabd beech me
    #     ho to bhi sujhav - "bio" -> instagram bio stylish fonts,
    #     "naam" -> pubg naam stylish. Sirf poora shabd ya shabd
    #     ki shuruaat, taaki "app" par whatsapp na ghus aaye.
    #     Score prefix (800+) se neeche, fuzzy se upar.
    if len(qn) >= 3:
        for _q, _score in _POPULAR_QUERIES:
            if _q.startswith(qn):
                continue  # prefix stage me pehle se hai
            _words = _q.split()
            if f" {qn} " in f" {_q} " or (
                    " " not in qn
                    and any(w.startswith(qn) for w in _words[1:])):
                offer(_q, 700 + _score)
    last = tokens[-1]
    head = " ".join(tokens[:-1])
    # 3) Aakhri shabd poora karo, sirf mashhoor phrase se:
    #    "mujhe pdf" -> "mujhe pdf banana hai" (popular phrase hai)
    #    Har query ke peeche generic tail (banana hai/kaise kare)
    #    NAHI jodte - wahi purana bug tha.
    if head and roman_query:
        for text, w in _prefix_matches(last):
            if w >= 850:  # sirf popular/trending phrase
                offer(head + " " + text.lower(), w - 50)
        # Iraade ke hisab se tail, sirf jab query se saaf pata chale
        tool_words = {"pdf", "video", "photo", "image", "logo",
                      "website", "app", "resume", "ai", "poster",
                      "banner", "thumbnail"}
        media_words = {"movie", "film", "gaana", "song", "cartoon",
                       "series", "serial"}
        if roman_query and len(tokens) <= 6 and set(tokens) & tool_words:
            offer(qn + " banana hai", 420)
            offer(qn + " online free", 410)
        elif roman_query and len(tokens) <= 6 and set(tokens) & media_words:
            offer(qn + " download", 420)
            offer(qn + " online dekho", 410)
        elif not roman_query and entity:
            pass  # entity sujhav upar de diye
        elif not roman_query and len(tokens) >= 2 and \
                tokens[-1] in ("price", "buy"):
            offer(qn + " online", 400)
    # 3b) Sirf poori query se match hone wale ya relevant
    #     suggestions do ("editing app" par "editing apple app
    #     store" jaisa galat jod band) - user piece 2026-12-18
    if len(found) < 4 and len(tokens) >= 2:
        for text, w in _prefix_matches(tokens[0]):
            if qn in text.lower() and text.lower() != qn:
                offer(text, w - 30)
    # English tool query par relevant tail: "editing app" ->
    # best editing app / editing app download (galat jod nahi)
    if not roman_query and len(tokens) >= 2 and \
            tokens[-1] in ("app", "apps", "tool", "tools"):
        offer("best " + qn, 430)
        offer(qn + " download", 420)
        offer(qn + " free", 410)
    # 3c) Iraade wale sujhav (v12.98): "jio recharge plan" par
    #     playground/play.ht jaisi bakwaas ki jagah plan/price/offer,
    #     "5g phone" par phonepe ki jagah price/best/review.
    if not roman_query and len(tokens) >= 2:
        if "recharge" in tokens:
            offer(qn + "s" if last == "plan" else qn + " plans", 890)
            offer(qn + " price" if last in ("plan", "plans")
                  else qn + " plan price", 880)
            offer("best " + qn if last in ("plan", "plans")
                  else "best " + qn + " plan", 870)
            offer(head + " offers" if last in ("plan", "plans")
                  else qn + " offers", 860)
            offer(qn + " online", 850)
        elif last in ("plan", "plans"):
            offer(qn + " price", 880); offer("best " + qn, 870)
            offer(qn + " offers", 860)
        elif last in ("phone", "mobile", "smartphone", "laptop"):
            offer(qn + " price", 880); offer("best " + qn, 870)
            offer(qn + " price in india", 860)
            offer(qn + " review", 850); offer(qn + " buy online", 840)
        elif last == "booking":
            offer(qn + " online", 870); offer("best " + qn, 860)
            offer(qn + " offers", 850)
    # 4) Spelling galat ho to sahi shabd ke sujhav: yutu -> youtube
    #    ("app" jaisa poora shabd _COMMON_WORDS me hai, isliye
    #    usse "apple" jaisa galat vistaar nahi hota)
    # Poori query ka asal sujhav mil gaya ho to spelling vistaar
    # band (plan -> playground jaisa jod dobara na ho, v12.98)
    if len(found) < 4 and len(last) >= 3 and last not in _COMMON_WORDS \
            and qn not in found \
            and not any(k.startswith(qn) for k in found):
        fixed = _SPELL_FIX.get(last, "")
        if not fixed:
            for k, v in _SPELL_FIX.items():
                if k.startswith(last) or last.startswith(k):
                    fixed = v
                    break
        cands = [fixed] if fixed else []
        if not cands:
            vocab = _site_vocab()
            scored = []
            for v in vocab:
                if v[0] != last[0] or abs(len(v) - len(last)) > 2:
                    continue
                d = _edit_dist(last, v[:len(last) + 1], 1)
                it = iter(v[:len(last) + 3])
                sub = all(c in it for c in last)
                if (d <= 1 or sub) and v.startswith(last[:1]):
                    scored.append(v)
            cands = scored[:5]
        for c in cands:
            if not c:
                continue
            for text, w in _prefix_matches(c):
                # play -> playground ai jaisa lamba ajnabee vistaar nahi
                fw = text.lower().split()[0] if text.split() else ""
                if len(fw) > len(last) + 4 and not fw.startswith(last):
                    continue
                offer((head + " " + text.lower()).strip(), w - 100)
    # 4a) Fuzzy / typo tolerance (user autocomplete code): spelling
    #     galat ho to milta-julta popular sujhav - "stylsh" ->
    #     stylish..., "instagrm" -> instagram... RapidFuzz WRatio,
    #     score_cutoff 70. Sirf jab asal sujhav kam hon (<4), taaki
    #     sahi query (hin/cricket/hotel booking) par bakwaas na aaye.
    #     Score substring (700+) se neeche rakha hai.
    _fuzzy_added = False
    if len(found) < 4 and len(qn) >= 3 and _rf_process is not None \
            and _rf_fuzz is not None:
        # Pool sirf popular queries (user code jaisa): poori popular
        # list par "cricket" -> "ticket booking" jaisa galat fuzzy
        # match aa raha tha, wo band.
        _pool = [q for q, _s in _POPULAR_QUERIES
                 if q not in found]
        try:
            for _text, _score, _idx in _rf_process.extract(
                    qn, _pool, scorer=_rf_fuzz.WRatio,
                    limit=8, score_cutoff=70):
                _before = len(found)
                # Saajha shabd wala match upar: "pubg naam" par
                # pubg stylish name, free fire naam se pehle
                _shared = len(set(tokens) & set(_text.split()))
                offer(_text, 550 + _score + _shared * 20
                      + _POPULAR_QUERY_SCORE.get(_text, 0) / 10)
                if len(found) > _before:
                    _fuzzy_added = True
        except Exception:
            pass
    # 4b) Auto-learned query stats (user SQLite code): seekhi hui
    #     query popularity ke hisab se. Prefix sabse upar, phir
    #     substring, phir fuzzy (cutoff 75). Seekhi query dusro
    #     ko tabhi dikhti hai jab kam se kam 3 baar ho
    #     (MIN_POPULARITY anti-spam), junk pool cap
    #     aur score cap se mashhoor sujhav ko nahi dabata.
    import math as _math
    _learned = [(t, sc) for t, sc in get_learned_queries(200)
                if sc >= _LEARNED_MIN_SHOW]
    for t, sc in _learned:
        tl = t.lower()
        _pop = min(35.0, _math.log1p(sc) * 8)
        if tl.startswith(qn):
            offer(t, 925 + _pop)
        elif len(qn) >= 3 and (" " + qn) in (" " + tl):
            offer(t, 705 + _pop)
    if len(found) < 6 and len(qn) >= 3 and _rf_process is not None \
            and _rf_fuzz is not None:
        _lpool = [t for t, _sc in _learned if t.lower() not in found]
        if _lpool:
            try:
                for _text, _score, _idx in _rf_process.extract(
                        qn, _lpool, scorer=_rf_fuzz.WRatio,
                        limit=5, score_cutoff=75):
                    offer(_text, 540 + _score)
            except Exception:
                pass
    # 5) Mashhoor site naam par aam iraade wale sujhav
    top = sorted(found.values(), key=lambda x: -x[1])
    if top and " " not in qn and len(qn) >= 3:
        base = top[0][0].lower()
        if base in _KNOWN_SITE_SUGGEST:
            for tail in ("download", "online", "official website"):
                offer(base + " " + tail, 300)
    # 6) DuckDuckGo jaisa: ek shabd par sujhav kam hon to aam
    #    iraade wale tail do ("hindi" -> hindi news/song/movie,
    #    "movie" -> movie trailer/review). Sirf jab kuch asal
    #    sujhav mila ho, taaki bekaar shabd ("asdfqwer") par
    #    zabardasti ke sujhav na banein. Roman Hindi query par
    #    offer() ka language rule inhe khud rok deta hai.
    if found and len(found) < 6 and " " not in qn and len(qn) >= 3 \
            and qn not in _KNOWN_SITE_SUGGEST \
            and not (_fuzzy_added and qn not in _SUGGEST_TAILS) \
            and not (roman_query and qn not in _SUGGEST_TAILS):
        tails = _SUGGEST_TAILS.get(qn) or (
            "news", "video", "online", "download", "app", "website")
        for i, tail in enumerate(tails):
            offer(qn + " " + tail, 340 - i * 10)
    # Group C66: browser language ka asar — Hindi/Arabic/Roman
    # Hindi user ko usi bhasha ke tail sujhav, English ko English.
    _L = (lang or "").lower()
    if len(qn) >= 3 and " " not in qn:
        _tails = {"hi": ["समाचार", "हिंदी में", "वीडियो", "कीमत"],
                  "ar": ["أخبار", "فيديو", "السعر"],
                  "hir": ["khabar", "hindi me", "video", "keemat"],
                  "ur": ["khabar", "hindi me", "video", "keemat"]
                  }.get(_L)
        if _tails:
            for i, tail in enumerate(_tails):
                offer(qn + " " + tail, 360 - i * 10)
    # Lambi query: aakhri shabd ke prefix sujhav head ke saath
    if len(tokens) >= 2 and len(last) >= 2 and len(found) < 4:
        for text, w in _prefix_matches(last):
            if text.lower() != last:
                offer((head + " " + text.lower()).strip(), w - 60)
    # Group C67: lambi typing par sujhav band nahi — kuch na
    # mile to bhasha ke hisab se aam tail do.
    if not found and len(tokens) >= 3:
        _lt = {"hi": ["हिंदी में", "वीडियो", "कीमत"],
               "ar": ["فيديو", "السعر"],
               "hir": ["hindi me", "video", "keemat"],
               "ur": ["hindi me", "video", "keemat"]}.get(
                   _L, ["video", "price", "online"])
        for i, tail in enumerate(_lt):
            offer(qn + " " + tail, 300 - i * 10)
    result = [t for t, _ in
              sorted(found.values(), key=lambda x: -x[1])]
    # Adhoori query khud sujhav na bane ("you" -> "you" nahi),
    # lekin mashhoor poora naam ("flipkart") pehle rahe
    if len(result) > 1 and qn not in _POPULAR_SEARCHES:
        result = [t for t in result if t.lower() != qn] or result
    # Poora (20 tak) cache karo, limit sirf return par lago:
    # pehle chhota limit baad wale bade limit ko kaat deta tha
    result = result[:20]
    while len(_SUGGEST_CACHE) >= _SUGGEST_CACHE_MAX:
        _SUGGEST_CACHE.pop(next(iter(_SUGGEST_CACHE)), None)
    _SUGGEST_CACHE[_skey] = (_time.time(), result)
    return result[:limit]


def _detect_suggest_lang(q: str, fallback_lang: str) -> str:
    if re.search(r"[\u0900-\u097F]", q):
        return "hi"
    if re.search(r"[\u0600-\u06FF]", q):
        return "ar"
    words = set(re.findall(r"[a-z]+", q.lower()))
    hir_markers = {
        "kya", "kaise", "kyun", "kab", "kahan", "kaun", "hai", "mein",
        "mausam", "samay", "waqt", "mujhe", "chahiye", "karo", "wala",
        "wali", "batao", "btao", "karna", "hoga", "khabar", "keemat"
    }
    if words & hir_markers:
        return "hir"
    return fallback_lang or "en"

def get_suggestions_for_query(q: str, lang: str = "", limit: int = 8) -> list:
    return suggest_queries(q, limit, lang)

@app.get("/suggest")
def suggest(request: Request, q: str = Query("", max_length=500),
            limit: int = 8, lang: str = ""):
    limit = max(1, min(limit, 20))
    _maybe_prewarm_bg()
    q = q.strip()[:300]
    ui_lang = (lang or "en").strip().lower()
    if not q:
        return _etag_json(request, {"suggestions": []}, "private, no-store")
    effective_lang = _detect_suggest_lang(q, ui_lang)
    suggestions = get_suggestions_for_query(q, lang=effective_lang, limit=limit)
    # v12.98: sujhav fix ghante bhar CDN cache me na atke
    cc = ("public, max-age=600, s-maxage=3600, "
          "stale-while-revalidate=86400")
    return _etag_json(
        request, {"query": q,
                  "suggestions": suggestions}, cc)


@app.get("/autocomplete")
def autocomplete(request: Request,
                 q: str = Query("", max_length=500),
                 limit: int = 8, lang: str = ""):
    """Website search bar ke liye (user code): /autocomplete?q=ins
    -> {"query": "ins", "suggestions": [...]}. /suggest wali hi
    logic hai. Khaali q par error nahi, khaali list (app na toote).
    CORS upar allow_origins=["*"] se website se bhi chalega."""
    limit = max(1, min(limit, 20))
    _maybe_prewarm_bg()
    cc = ("public, max-age=600, s-maxage=3600, "
          "stale-while-revalidate=86400")
    sugg = suggest_queries(q, limit, lang) if q.strip() else []
    return _etag_json(
        request, {"query": q, "suggestions": sugg}, cc)


import hashlib
import hmac
import ipaddress
import os
import re
import time
from urllib.parse import urlparse

CLICK_SIGNING_SECRET = os.environ.get("NEXA_CLICK_SECRET", "nexa-click-guard-v1-2027").encode("utf-8")
_click_ip_window = {}       # ip -> [timestamps]
_click_dedup_cache = {}     # (ip, q_norm, url_norm) -> last_counted_ts


def _client_ip(request):
    xff = (request.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
    if xff:
        return xff
    xri = (request.headers.get("X-Real-IP") or "").strip()
    return xri or (request.client.host if request.client else "unknown")


def _is_public_http_url(raw_url: str) -> bool:
    try:
        u = urlparse(raw_url.strip())
        if u.scheme not in ("http", "https") or not u.hostname:
            return False
        host = u.hostname.lower().strip("[]")
        if host in ("localhost", "nexa.search") or host.endswith(".localhost") or host.endswith(".local"):
            return False
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        except ValueError:
            if "." not in host:
                return False
        return True
    except Exception:
        return False


def _verify_click_signature(q: str, url: str, ts_str: str, nonce: str, sig: str) -> bool:
    if not ts_str or not nonce or not sig:
        return False
    try:
        ts_val = int(ts_str)
    except ValueError:
        return False
    now_sec = int(time.time())
    # Token 15 minute se purana ya future ka nahi hona chahiye
    if abs(now_sec - ts_val) > 900:
        return False
    if not re.match(r"^[a-zA-Z0-9_-]{6,32}$", nonce):
        return False
    msg = f"{q.strip().lower()}|{url.strip()}|{ts_val}|{nonce}".encode("utf-8")
    expected = hmac.new(CLICK_SIGNING_SECRET, msg, hashlib.sha256).hexdigest()[:24]
    return hmac.compare_digest(expected, sig.strip().lower())


def _allow_click_rate_limit(ip: str, q_norm: str, url_norm: str) -> bool:
    now = time.time()

    # 1. Per-IP sliding window: max 12 clicks per 60 seconds
    recent = [t for t in _click_ip_window.get(ip, []) if now - t < 60.0]
    if len(recent) >= 12:
        _click_ip_window[ip] = recent
        return False
    recent.append(now)
    _click_ip_window[ip] = recent
    if len(_click_ip_window) > 5000:
        cutoff = now - 60.0
        for k in list(_click_ip_window.keys()):
            vals = [t for t in _click_ip_window[k] if t > cutoff]
            if vals:
                _click_ip_window[k] = vals
            else:
                _click_ip_window.pop(k, None)

    # 2. Deduplicate same (IP, query, URL) for 24 hours so repeat clicks cannot boost rank
    dedup_key = f"{ip}|{q_norm}|{url_norm[:300]}"
    last_ts = _click_dedup_cache.get(dedup_key, 0.0)
    if now - last_ts < 86400.0:
        return False
    _click_dedup_cache[dedup_key] = now
    if len(_click_dedup_cache) > 20000:
        day_cutoff = now - 86400.0
        for k, v in list(_click_dedup_cache.items()):
            if v < day_cutoff:
                _click_dedup_cache.pop(k, None)
    return True


def record_verified_click(q_norm: str, url_norm: str) -> bool:
    url_base, token = _redis_env()
    if not url_base or not token:
        return False
    key = _click_key(q_norm)
    resp = _redis_pipeline([
        ["ZINCRBY", key, 1, url_norm],
        ["EXPIRE", key, 2592000],
    ], timeout=3)
    if not isinstance(resp, list):
        return False
    _click_boost_cache.pop(q_norm, None)
    for _k in [k for k in SEARCH_CACHE if k[1] == q_norm]:
        SEARCH_CACHE.pop(_k, None)
    return True


@app.api_route("/click", methods=["GET", "POST"])
async def click_route(request: Request):
    from fastapi.responses import JSONResponse
    try:
        data = await request.json()
        if not isinstance(data, dict):
            data = {}
    except Exception:
        data = {}
    form = {}
    try:
        form = dict(await request.form())
    except Exception:
        pass
    def _get(name):
        return str(data.get(name) or form.get(name) or request.query_params.get(name) or "").strip()
    q = _get("q")[:300]
    url = _strip_url_credentials(_get("url"))[:1000]
    ts_str = _get("ts")
    nonce = _get("nonce")
    sig = _get("sig")

    if not q or not url or not _is_public_http_url(url):
        return JSONResponse({"ok": False, "error": "invalid_params"}, status_code=400)

    # Block empty/bot User-Agents
    ua = (request.headers.get("User-Agent") or "").strip()
    if len(ua) < 10 or any(bot in ua.lower() for bot in ("curl/", "python-requests", "wget/", "scrapy", "httpclient")):
        return JSONResponse({"ok": False, "error": "unauthorized_client"}, status_code=403)

    # Verify HMAC signature generated by NexaSearch page
    if not _verify_click_signature(q, url, ts_str, nonce, sig):
        return JSONResponse({"ok": False, "error": "invalid_signature"}, status_code=403)

    q_norm = re.sub(r"\s+", " ", q.lower()).strip()
    url_norm = url.split("#")[0].rstrip("/")

    # Relevance check: query ka kam se kam 1 token URL host/path me hona chahiye
    q_tokens = [t for t in re.split(r"[^a-z0-9]+", q_norm) if len(t) >= 2]
    url_tokens = set(re.split(r"[^a-z0-9]+", url_norm.lower()))
    if q_tokens and not any(tok in url_tokens for tok in q_tokens):
        return JSONResponse({"ok": True, "counted": False}, status_code=200)

    ip = _client_ip(request)
    if not _allow_click_rate_limit(ip, q_norm, url_norm):
        return JSONResponse({"ok": True, "counted": False, "reason": "rate_limited"}, status_code=200)

    # Valid unique click: record in your existing click-boost store (bounded increment)
    try:
        counted = record_verified_click(q_norm, url_norm)
    except Exception:
        counted = False
    return JSONResponse({"ok": True, "counted": counted}, status_code=200,
                        headers={"Cache-Control": "no-store"})

@app.get("/trending")
def trending():
    from fastapi.responses import JSONResponse
    return JSONResponse(
        {"trending": get_trending(10)},
        headers={"Cache-Control": "public, max-age=300, "
                 "s-maxage=3600, stale-while-revalidate=86400"})



# ---- Web fallback: apna index pehle, kamzor ho to bahar ke results ----
# User rule (2026-12-20): jo apne search engine me nahi hai wo
# dusre search engine se aaye, apna result hamesha pehle, aur
# kaam ke naye page apne aap index me jud jayein taaki engine
# bada ho. Pehle normal search sirf apna index deti thi (phone
# fallback sirf server fail/khaali par chalta tha), isliye
# kamzor query par 40 alag-alag own result aa jate the.
_WEB_FB_CACHE: dict = {}
_WEB_FB_TTL = 86400  # CPU saver
_WEB_BLOCK_TERMS = (
    "torrent", "pirated", "pirate bay", "1win", "bet365",
    "betting", "casino", "stake.com", "dream11", "mod apk",
    "modded apk", "happymod", "lucky patcher", "cracked apk",
    "free movie download", "watch free movies online hd",
)
_WEB_BLOCK_HOSTS = ("duckduckgo.com", "bing.com", "startpage.com",
                    "google.com", "search.yahoo.com")
_WEB_STOP = {
    "kya", "hai", "hain", "kaise", "kon", "kaun", "kab", "kahan",
    "kyun", "mein", "ka", "ki", "ke", "ko", "se", "aur", "bhi",
    "nahi", "mera", "meri", "mujhe", "tum", "aap", "the", "a",
    "an", "of", "to", "in", "on", "for", "and", "is", "are",
    "how", "what", "where", "when", "why", "who", "best",
}


def _web_tokens(q: str) -> list:
    return [t for t in dict.fromkeys(tokenize(q))
            if len(t) > 2 and t not in _WEB_STOP]


def _result_hits(r: dict, tokens: list) -> int:
    # Shabd-poora match: "bigbasket" me "basket" ginne se
    # kamzor result relevant lagta tha.
    words = set(tokenize(str(r.get("title", "")) + " " +
                         str(r.get("snippet", "")) + " " +
                         str(r.get("url", ""))))
    return sum(1 for t in tokens if t in words)


# v13.78: pirated movie sites kabhi result me nahi — own/live
# index me purane ghus gaye the (bolly4u video), isliye ye
# block har result par lagta hai, sirf web fallback par nahi.
_PIRATED_TERMS = (
    "bolly4u", "boly4u", "hdhub4u", "moviesflix", "vegamovies",
    "mkvcinemas", "9xmovies", "filmyzilla", "extramovies",
    "moviesmod", "katmovie", "123movies", "fmovies", "putlocker",
    "rarbg", "torrentgalaxy", "thepiratebay", "piratebay",
    "1337x", "limetorrents", "tamilrockers", "isaimini",
    "movierulz", "worldfree4u", "desiremovies", "skymovies",
    "downloadhub", "hdpopcorns", "moviescounter", "filmywap",
    "jalshamoviez", "mp4moviez", "khatrimaza", "pagalmovies",
    "bollyflix", "cinevood", "hdmovieshub", "movieswood",
    "dailymovieshub", "300mbfilms", "yts.mx", "yts.am",
    "torrentz", "kickasstorrents", "eztv", "nyaa.si",
    # 2026-12-26 user screenshot: play4u.org free HD movie
    # streaming (pirated), play4u.net slot demos (betting).
    "play4u.org", "play4u.net",
)


# Dangerous/phishing site kabhi result me nahi — user video
# 2026-12-26: pixelz.ai par Safe Browsing phishing warning
# aaya, site survey-twist.com / anthe-qpp.com (cert galat)
# par bhejti hai. Index se hatayi, yahan block taaki web
# fallback/auto-add se dobara na jude.
_DANGEROUS_HOSTS = (
    "pixelz.ai",
    "survey-twist.com",
    "anthe-qpp.com",
    # Audit 2026-12-26 (904 AI-tool hosts): band AI site ke
    # domain ab gambling/spam par bhejte hain.
    "genshare.io",          # -> prisminfracon.in (B52club)
    "prisminfracon.in",
    "scribblediffusion.com",  # -> xoilac football streaming
    "xoilac-bongdatructiep.lol",
    "dreamlike.art",        # -> meega188.com (gambling)
    "meega188.com",
    "chatarena.org",        # -> linkd5fire138.com (spam)
    "linkd5fire138.com",
)


def _pirated_blocked(title: str, url: str) -> bool:
    host, _p = _host_path(url)
    if any(host == h or host.endswith("." + h)
           for h in _DANGEROUS_HOSTS):
        return True
    hay = (str(title) + " " + str(url)).lower()
    return any(term in hay for term in _PIRATED_TERMS)


def _web_blocked(title: str, url: str) -> bool:
    host, _p = _host_path(url)
    if any(host == h or host.endswith("." + h)
           for h in _WEB_BLOCK_HOSTS):
        return True
    if _pirated_blocked(title, url):
        return True
    hay = (title + " " + url).lower()
    return any(term in hay for term in _WEB_BLOCK_TERMS)


def _strip_html(s: str) -> str:
    import html as _html
    s = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    return _WS_RE.sub(" ", _html.unescape(s)).strip()


def _clean_snippet(s: str) -> str:
    # Wikipedia wikitext kabhi snippet me aa jaye to toota
    # [[...]] / {{...}} user ko na dikhe: [[a|b]] -> b,
    # [[b]] -> b, {{...}} hatao. Aaj data saaf hai, ye
    # bachaav hai (2026-12-29).
    s = str(s or "")
    if "[[" in s:
        s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)
        s = s.replace("[[", "").replace("]]", "")
    if "{{" in s:
        for _ in range(3):
            s2 = re.sub(r"\{\{[^{}]*\}\}", " ", s)
            if s2 == s:
                break
            s = s2
        s = s.replace("{{", "").replace("}}", "")
    return _WS_RE.sub(" ", s).strip()


# Ek aam shabd wali junk site (title sirf "My", host
# my.clevelandclinic.org / my.gov.sa) "where is my train"
# jaisi query me upar aa jati thi — match sirf chhote aam
# shabd par tha, asal shabd (train) kahin nahi. Aisi entry
# final list se hatao; asal shabd title/host/snippet me ho
# to kabhi nahi hat ti.
_COMMON_JUNK_TITLES = {
    "my", "is", "where", "the", "home", "login", "app",
    "online", "official", "welcome", "index", "main",
    "page", "site", "web", "portal",
}
_QUERY_COMMON_STOP = {
    "kya", "hai", "hain", "kaise", "kon", "kaun", "kab",
    "kahan", "kyun", "mein", "ka", "ki", "ke", "ko", "se",
    "aur", "bhi", "nahi", "mera", "meri", "mujhe", "tum",
    "aap", "the", "a", "an", "of", "to", "in", "on", "for",
    "and", "is", "are", "my", "does", "do", "why", "how",
    "what", "when", "where", "who", "can", "i", "me",
}


def _common_word_junk(r: dict, q: str) -> bool:
    strong = [t for t in tokenize(q)
              if len(t) > 2 and t not in _QUERY_COMMON_STOP]
    if not strong:
        return False
    title_toks = tokenize(str(r.get("title", "")))
    if len(title_toks) != 1:
        return False
    tok = title_toks[0]
    if tok not in _COMMON_JUNK_TITLES or tok in strong:
        return False
    host, _p = _host_path(str(r.get("url", "")))
    if tok not in host.split("."):
        return False
    hay = set(tokenize(str(r.get("title", "")) + " " +
                       str(r.get("snippet", "")) + " " + host))
    return not any(t in hay for t in strong)


def _web_fetch(url: str, timeout: float = 2.6,
               ua: str = "") -> str:
    import urllib.request
    req = urllib.request.Request(url, headers={
        "User-Agent": ua or ("Mozilla/5.0 (Linux; Android 14) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/124.0 Mobile Safari/537.36"),
        "Accept-Language": "en-US,en;q=0.9,hi;q=0.8",
    })
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return res.read(900_000).decode("utf-8", "replace")


def _web_from_ddg(q: str) -> list:
    import urllib.parse
    out = []
    html = _web_fetch("https://html.duckduckgo.com/html/?q=" +
                      urllib.parse.quote_plus(q))
    pat = re.compile(
        r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>'
        r'([\s\S]*?)</a>[\s\S]*?'
        r'(?:<a[^>]+class="result__snippet"[^>]*>([\s\S]*?)</a>)?')
    for m in pat.finditer(html):
        if len(out) >= 15:
            break
        url = m.group(1).replace("&amp;", "&")
        uddg = re.search(r"[?&]uddg=([^&]+)", url)
        if uddg:
            url = urllib.parse.unquote(uddg.group(1))
        if url.startswith("//"):
            url = "https:" + url
        if url.startswith("http"):
            out.append({"title": _strip_html(m.group(2)),
                        "url": url,
                        "snippet": _strip_html(m.group(3) or "")})
    return out


def _web_from_bing(q: str) -> list:
    import base64
    import urllib.parse
    out = []
    # RSS pehle: halka hai aur format pakka hai. HTML markup
    # baar-baar badalta hai (mobile par b_algoheader, desktop
    # par h2>a), isliye dono parser backup me hain.
    try:
        xml = _web_fetch(
            "https://www.bing.com/search?format=rss&count=15&q=" +
            urllib.parse.quote_plus(q))
        for m in re.finditer(
                r"<item><title>(.*?)</title><link>(.*?)</link>"
                r"<description>(.*?)</description>", xml, re.S):
            if len(out) >= 15:
                break
            url = _strip_html(m.group(2))
            if url.startswith("http"):
                out.append({"title": _strip_html(m.group(1)),
                            "url": url,
                            "snippet": _strip_html(m.group(3))})
        if out:
            return out
    except Exception:
        pass
    html = _web_fetch(
        "https://www.bing.com/search?count=15&mkt=en-US&q=" +
        urllib.parse.quote_plus(q))
    for block in html.split('<li class="b_algo"')[1:]:
        if len(out) >= 15:
            break
        link = (re.search(
                    r'b_algoheader"><a[^>]+href="([^"]+)"[^>]*>'
                    r"<h2>([\s\S]*?)</h2>", block)
                or re.search(
                    r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>'
                    r"([\s\S]*?)</a>", block))
        if not link:
            continue
        url = link.group(1).replace("&amp;", "&")
        enc = re.search(r"[?&]u=a1([^&]+)", url)
        if enc:
            try:
                b64 = enc.group(1).replace("-", "+").replace("_", "/")
                b64 += "=" * (-len(b64) % 4)
                url = base64.b64decode(b64).decode("utf-8", "replace")
            except Exception:
                pass
        snip = re.search(r"<p[^>]*>([\s\S]*?)</p>", block)
        if url.startswith("http"):
            out.append({"title": _strip_html(link.group(2)),
                        "url": url,
                        "snippet": _strip_html(
                            snip.group(1) if snip else "")})
    return out


def _web_from_ddg_lite(q: str) -> list:
    import urllib.parse
    out = []
    html = _web_fetch("https://lite.duckduckgo.com/lite/?q=" +
                      urllib.parse.quote_plus(q))
    link_re = re.compile(
        r"<a[^>]+href=['\"]([^'\"]+)['\"][^>]*"
        r"class=['\"][^'\"]*result-link[^'\"]*['\"][^>]*>"
        r"([\s\S]*?)</a>")
    snips = re.findall(
        r"<td[^>]*class=['\"][^'\"]*result-snippet[^'\"]*['\"]"
        r"[^>]*>([\s\S]*?)</td>", html)
    for i, m in enumerate(link_re.finditer(html)):
        if len(out) >= 15:
            break
        url = m.group(1).replace("&amp;", "&")
        uddg = re.search(r"[?&]uddg=([^&]+)", url)
        if uddg:
            url = urllib.parse.unquote(uddg.group(1))
        if url.startswith("//"):
            url = "https:" + url
        if url.startswith("http"):
            out.append({"title": _strip_html(m.group(2)),
                        "url": url,
                        "snippet": _strip_html(
                            snips[i] if i < len(snips) else "")})
    return out


def _web_from_wikipedia(q: str) -> list:
    import urllib.parse
    out = []
    # Wikimedia robot policy: pehchan wala UA do, warna
    # shared IP par 429 milta hai aur web khaali reh jata hai.
    data = json.loads(_web_fetch(
        "https://en.wikipedia.org/w/api.php?action=query"
        "&list=search&format=json&srlimit=10&srsearch=" +
        urllib.parse.quote_plus(q),
        ua="NexaSearch/1.0 (https://nexa-search-zeta.vercel.app)"))
    for r in (data.get("query") or {}).get("search") or []:
        title = str(r.get("title", "")).strip()
        if title:
            out.append({
                "title": title,
                "url": "https://en.wikipedia.org/wiki/" +
                       urllib.parse.quote(title.replace(" ", "_")),
                "snippet": _strip_html(str(r.get("snippet", "")))})
    return out


import ipaddress
import re
from urllib.parse import urlparse

TRUSTED_OWN_SUFFIXES = (
    ".gov.in", ".nic.in", ".ac.in", ".edu.in", ".res.in", ".org.in",
    ".gov", ".edu", ".mil",
    "wikipedia.org", "wikimedia.org", "wiktionary.org",
    "google.com", "youtube.com", "github.com", "stackoverflow.com",
    "microsoft.com", "apple.com", "mozilla.org", "android.com",
    "amazon.in", "amazon.com", "flipkart.com", "myntra.com",
    "irctc.co.in", "sbi.co.in", "hdfcbank.com", "icicibank.com",
    "nsdl.co.in", "proteantech.in", "uidai.gov.in", "incometax.gov.in",
    "bbc.com", "bbc.co.uk", "ndtv.com", "indianexpress.com",
    "thehindu.com", "hindustantimes.com", "cricbuzz.com", "espncricinfo.com"
)

SUSPICIOUS_TLDS = (
    ".xyz", ".top", ".click", ".buzz", ".gq", ".ml", ".tk", ".cf", ".ga",
    ".work", ".loan", ".cam", ".icu", ".monster", ".rest", ".fit"
)

PROTECTED_BRANDS = {
    "google", "gemini", "youtube", "gmail", "whatsapp", "instagram", "facebook",
    "amazon", "flipkart", "paytm", "phonepe", "gpay", "sbi", "hdfc", "icici",
    "axis", "kotak", "nsdl", "uidai", "aadhaar", "irctc", "openai", "chatgpt",
    "claude", "microsoft", "apple", "netflix", "telegram", "twitter"
}

def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]

def is_lookalike_typo_host(host: str) -> bool:
    h = (host or "").lower().strip()
    if h.startswith("www."):
        h = h[4:]
    if not h or "." not in h:
        return True
    if any(h.endswith(tld) for tld in SUSPICIOUS_TLDS):
        # Check if brand name appears inside a suspicious TLD domain
        for brand in PROTECTED_BRANDS:
            if brand in h:
                return True

    labels = [p for p in h.split(".") if p]
    if len(labels) < 2:
        return True
    main_label = labels[-3] if (len(labels) >= 3 and len(labels[-2]) <= 3 and len(labels[-1]) == 2) else labels[-2]
    normalized_homoglyph = (
        main_label.replace("0", "o")
        .replace("1", "l")
        .replace("3", "e")
        .replace("5", "s")
        .replace("@", "a")
        .replace("-", "")
    )
    for brand in PROTECTED_BRANDS:
        if main_label == brand:
            continue
        if normalized_homoglyph == brand:
            return True
        if len(brand) >= 4 and _edit_distance(main_label, brand) == 1:
            return True
    return False

def is_trusted_own_index_url(raw_url: str) -> bool:
    try:
        u = urlparse((raw_url or "").strip())
        if u.scheme != "https" or not u.hostname:
            return False
        host = u.hostname.lower().strip("[]")
        if host.startswith("www."):
            host = host[4:]
        if "." not in host or is_lookalike_typo_host(host):
            return False
        try:
            ipaddress.ip_address(host)
            return False
        except ValueError:
            pass
        return any(host == s.lstrip(".") or host.endswith("." + s.lstrip(".")) for s in TRUSTED_OWN_SUFFIXES)
    except Exception:
        return False

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9\u0600-\u06FF\u0900-\u097F]+")

def _word_tokens(text: str) -> set:
    if not text:
        return set()
    return {t for t in _TOKEN_SPLIT_RE.split(text.lower()) if t}

def _has_whole_word(text: str, token: str) -> bool:
    if not text or not token:
        return False
    return token in _word_tokens(text)

def score_live_result(query: str, item: dict, base_index: int = 0) -> int:
    q_tokens = [t for t in _TOKEN_SPLIT_RE.split((query or "").lower()) if len(t) >= 2]
    if not q_tokens:
        return -base_index

    title = (item.get("title") or "").strip()
    snippet = (item.get("snippet") or "").strip()
    url = (item.get("url") or "").strip()

    title_tokens = _word_tokens(title)
    snippet_tokens = _word_tokens(snippet)
    try:
        u = urlparse(url)
        host = (u.hostname or "").lower().removeprefix("www.")
        host_tokens = _word_tokens(host)
        path_tokens = _word_tokens(u.path or "")
    except Exception:
        host = ""
        host_tokens = set()
        path_tokens = set()

    all_tokens = title_tokens | snippet_tokens | host_tokens | path_tokens

    score = -base_index * 2
    if item.get("answer"):
        score += 1000
    if item.get("own"):
        score += 10

    matched = 0
    for tok in q_tokens:
        # Strict word-boundary token check: "ai" will NOT match inside "rail" or "aiims"
        if tok in title_tokens:
            score += 35
            matched += 1
        elif tok in host_tokens or tok in path_tokens:
            score += 25
            matched += 1
        elif tok in snippet_tokens:
            score += 15
            matched += 1

    if matched == 0:
        score -= 250
    elif len(q_tokens) >= 2 and matched == len(q_tokens):
        score += 80
    elif len(q_tokens) >= 2 and matched < len(q_tokens):
        score -= 120 * (len(q_tokens) - matched)

    return score


def _fetch_web_results(q: str, tokens: list, private: bool = False) -> list:
    """Public web sources parallel; har source fail ho sakta hai,
    jo aaye wahi, relevance + blocklist + dedupe ke baad."""
    key = _WS_RE.sub(" ", q.strip().lower())
    hit = None if private else _WEB_FB_CACHE.get(key)
    if hit and _time.time() - hit[0] < _WEB_FB_TTL:
        return [dict(r) for r in hit[1]]
    import threading as _th
    buckets: dict = {}

    def _run(name, fn):
        try:
            buckets[name] = fn(q)
        except Exception:
            buckets[name] = []

    threads = [_th.Thread(target=_run, args=(n, f), daemon=True)
               for n, f in (("ddg", _web_from_ddg),
                            ("lite", _web_from_ddg_lite),
                            ("bing", _web_from_bing),
                            ("wiki", _web_from_wikipedia))]
    for t in threads:
        t.start()
    # Fast deadline 1.6s + early return: 2 source aa jayein
    # ya 15+ raw result mil jayein to baaki slow source ka
    # wait nahi — pehle har kamzor query poora 2.7s rukti thi.
    _deadline = _time.time() + 1.6
    while _time.time() < _deadline:
        _done = [n for n in buckets]
        _raw = sum(len(buckets.get(n) or []) for n in _done)
        if len(_done) >= 4 or (len(_done) >= 2 and _raw >= 10) \
                or _raw >= 20:
            break
        _time.sleep(0.03)
    need = min(2, len(tokens)) if tokens else 0
    out, seen = [], set()
    for name in ("ddg", "lite", "bing", "wiki"):
        for r in buckets.get(name) or []:
            title = str(r.get("title", "")).strip()[:200]
            url = _strip_url_credentials(r.get("url", ""))
            snippet = str(r.get("snippet", "")).strip()[:300]
            if len(title) < 3 or not url.startswith("http"):
                continue
            if _web_blocked(title, url):
                continue
            cand = {"title": title, "url": url, "snippet": snippet,
                    "score": 0.1, "own": False}
            if tokens and _result_hits(cand, tokens) < need:
                continue
            k = _norm_url_key(url)
            if k in seen:
                continue
            seen.add(k)
            out.append(cand)
            if len(out) >= 20:
                break
    out = [r for _, r in sorted(
        enumerate(out),
        key=lambda pair: score_live_result(q, pair[1], pair[0]),
        reverse=True)]
    # Khaali web cache mat karo: ek baar source slow/fail ho
    # jaye to 30 minute tak har search bina web ke aati thi.
    if out and not private:
        if len(_WEB_FB_CACHE) >= 500:
            _WEB_FB_CACHE.pop(next(iter(_WEB_FB_CACHE)), None)
        _WEB_FB_CACHE[key] = (_time.time(),
                              [dict(r) for r in out])
    return out


def _auto_add_web_pages(web: list, own: list) -> None:
    """Kaam ke naye web page peeche se index me jodo (dedupe,
    pirated/betting/modded kabhi nahi). Search ruke nahi."""
    own_keys = {_norm_url_key(str(r.get("url", ""))) for r in own}
    items, seen = [], set()
    for r in web[:15]:
        url = str(r.get("url", "")).strip()
        title = str(r.get("title", "")).strip()
        k = _norm_url_key(url)
        if (not url.startswith("http") or len(title) < 3
                or k in own_keys or k in seen
                or _web_blocked(title, url)):
            continue
        seen.add(k)
        items.append({"title": title[:200], "url": url,
                      "snippet": str(r.get("snippet", ""))[:500]})
    if not items:
        return

    def _save():
        try:
            save_live_pages(items)
            # save_live_pages naye page cache me mila deta hai jab
            # cache Redis se aaya ho; tab poori 23k list ki HVALS
            # dobara laana sirf quota/bandwidth khata tha. Refresh
            # sirf tab jab cache khaali/backup wala ho.
            if not (_live_cache["pages"]
                    and _live_cache.get("source") == "redis"):
                _live_refreshing["at"] = 0.0
                _start_live_refresh()
        except Exception:
            pass

    import threading as _th
    _th.Thread(target=_save, daemon=True).start()


def _maybe_web_fallback(q: str, result: dict, limit: int, private: bool = False) -> dict:
    """Own results kamzor hon to web results merge karo.
    Order hamesha: apne (relevant) pehle, phir web, phir baaki
    apne. Mazboot own search par web fetch bilkul nahi (speed)."""
    if os.environ.get("NEXA_WEB_FALLBACK", "1") == "0":
        return result
    if _query_domain(q):
        return result
    if "near_me" in (result.get("intent") or []):
        return result
    own = list(result.get("results") or [])
    web_q = str(result.get("corrected_query") or q).strip() or q
    tokens = _web_tokens(web_q)
    if not tokens:
        return result
    # Relevance HAR result par alag napo, top-10 ke shabd
    # mila kar nahi: "best trekking shoes monsoon india" par
    # ek result me "shoes", dusre me "monsoon", teesre me
    # "india" tha — kul coverage poora, lekin ek bhi result
    # asal me relevant nahi tha, aur web fallback ruk gaya.
    # Mazboot result = query ke zyadaatar shabd EK hi result me.
    if len(tokens) <= 1:
        need_hits = 1
    elif len(tokens) == 2:
        need_hits = 2
    elif len(tokens) == 3:
        need_hits = 2
    elif len(tokens) == 4:
        need_hits = 3
    else:
        need_hits = -(-len(tokens) * 3 // 5)  # ceil(60%)
    hits = [_result_hits(r, tokens) for r in own]
    strong = [r for r, h in zip(own, hits) if h >= need_hits]
    # Dimag category (recommend) wali curated list bhari ho
    # (>=8) to web merge nahi — warna "फोटो ai" jaisi query
    # par web results curated photo-AI websites ko neeche
    # dhakel dete the.
    _intent = result.get("intent") or []
    if any(str(i).startswith("recommend:") for i in _intent) \
            and len(own) >= 8:
        return result
    # Kaafi mazboot own results hon to web fetch bilkul nahi
    # (speed): chhoti query par 3, lambi par 5.
    strong_need = 3 if len(tokens) <= 2 else 5
    if len(strong) >= strong_need and len(own) >= 8:
        return result
    try:
        web = _fetch_web_results(web_q, tokens, private=private)
    except Exception:
        web = []
    if not web:
        # Kamzor result lambi cache me na atke: agli search
        # par web dobara try ho.
        result = dict(result)
        result["weak_no_web"] = True
        return result
    own_keys = {_norm_url_key(str(r.get("url", ""))) for r in own}
    web = [r for r in web
           if _norm_url_key(r["url"]) not in own_keys
           and not _web_blocked(str(r.get("title", "")),
                                str(r.get("url", "")))]
    if not web:
        return result
    # Order: mazboot own pehle, phir web, phir baaki own.
    # Mazboot ek bhi na ho to web pehle — aadhe-relevant own
    # ("Nike shoes India" trekking query par) web ko neeche
    # nahi dhakelenge, wo web ke baad aayenge.
    head = strong[:10]
    head_keys = {_norm_url_key(str(r.get("url", ""))) for r in head}
    rest_own = [r for r in own
                if _norm_url_key(str(r.get("url", "")))
                not in head_keys]
    merged = _apply_exact_entity_ranking(
        head + web + rest_own, web_q)[:limit]
    result = dict(result)
    result["results"] = merged
    result["count"] = len(merged)
    result["web_fallback"] = True
    result["own_count"] = sum(1 for r in merged if r.get("own"))
    if not private:
        _auto_add_web_pages(web, own)
    return result


SEARCH_CACHE: dict = {}  # key -> (time, ttl, result)
_SEARCH_CACHE_MAX = 5000
_SEARCH_CACHE_VERSION = [0]  # ingest par badhta hai: purani entry bekaar



# ---- Currency converter card (Google jaisa, server-side) ----
# "1 sar to inr", "100 riyal kitne rupee", "dollar ka rate" par
# live rate sabse upar. Free source: open.er-api.com (bina key,
# roz update). Purana app bhi bina naye version ke dikhayega:
# search result card + AI instant jawab dono yahi se aate hain.
_CURRENCIES = {
    "SAR": ("Saudi Riyal", ["sar", "saudi riyal", "riyal", "rial",
                             "ريال", "रियाल"]),
    "INR": ("Indian Rupee", ["inr", "indian rupee", "rupee", "rupees",
                             "rupya", "rupaye", "rs", "روبية",
                             "रुपये", "रुपया"]),
    "PKR": ("Pakistani Rupee", ["pkr", "pakistani rupee", "pak rupee",
                             "روبية باكستانية"]),
    "USD": ("US Dollar", ["usd", "us dollar", "dollar", "dollars",
                           "دولار", "डॉलर"]),
    "AED": ("UAE Dirham", ["aed", "dirham", "uae dirham", "dubai dirham",
                           "درهم", "दिरहम"]),
    "EUR": ("Euro", ["eur", "euro", "euros", "يورو"]),
    "GBP": ("British Pound", ["gbp", "pound", "pounds", "british pound"]),
    "BDT": ("Bangladeshi Taka", ["bdt", "taka", "bangladeshi taka"]),
    "QAR": ("Qatari Riyal", ["qar", "qatari riyal", "qatar riyal",
                             "ريال قطري"]),
    "KWD": ("Kuwaiti Dinar", ["kwd", "kuwaiti dinar", "kuwait dinar",
                             "دينار كويتي"]),
    "OMR": ("Omani Rial", ["omr", "omani rial", "oman rial",
                           "ريال عماني"]),
    "BHD": ("Bahraini Dinar", ["bhd", "bahraini dinar", "bahrain dinar",
                             "دينار بحريني"]),
    "JPY": ("Japanese Yen", ["jpy", "yen", "japanese yen"]),
    "CNY": ("Chinese Yuan", ["cny", "yuan", "chinese yuan"]),
    "AUD": ("Australian Dollar", ["aud", "australian dollar"]),
    "CAD": ("Canadian Dollar", ["cad", "canadian dollar"]),
    "NPR": ("Nepalese Rupee", ["npr", "nepali rupee", "nepal rupee"]),
    "LKR": ("Sri Lankan Rupee", ["lkr", "sri lankan rupee"]),
    "EGP": ("Egyptian Pound", ["egp", "egyptian pound"]),
    "TRY": ("Turkish Lira", ["try", "lira", "turkish lira"]),
    "SGD": ("Singapore Dollar", ["sgd", "singapore dollar"]),
    "MYR": ("Malaysian Ringgit", ["myr", "ringgit", "malaysian ringgit"]),
    "IDR": ("Indonesian Rupiah", ["idr", "rupiah", "indonesian rupiah"]),
    "PHP": ("Philippine Peso", ["php", "peso", "philippine peso"]),
    "KRW": ("South Korean Won", ["krw", "won", "korean won"]),
    "RUB": ("Russian Ruble", ["rub", "ruble", "russian ruble"]),
    "ZAR": ("South African Rand", ["zar", "rand", "south african rand"]),
    "CHF": ("Swiss Franc", ["chf", "swiss franc", "franc"]),
    "NZD": ("New Zealand Dollar", ["nzd", "new zealand dollar"]),
}
# Duniya ki saari currency (166 code, free source wali list)
_ALL_CURRENCY_NAMES = {
    "AED": "UAE Dirham",
    "AFN": "Afghan Afghani",
    "ALL": "Albanian Lek",
    "AMD": "Armenian Dram",
    "ANG": "Netherlands Antillean Guilder",
    "AOA": "Angolan Kwanza",
    "ARS": "Argentine Peso",
    "AUD": "Australian Dollar",
    "AWG": "Aruban Florin",
    "AZN": "Azerbaijani Manat",
    "BAM": "Bosnia-Herzegovina Mark",
    "BBD": "Barbadian Dollar",
    "BDT": "Bangladeshi Taka",
    "BGN": "Bulgarian Lev",
    "BHD": "Bahraini Dinar",
    "BIF": "Burundian Franc",
    "BMD": "Bermudian Dollar",
    "BND": "Brunei Dollar",
    "BOB": "Bolivian Boliviano",
    "BRL": "Brazilian Real",
    "BSD": "Bahamian Dollar",
    "BTN": "Bhutanese Ngultrum",
    "BWP": "Botswanan Pula",
    "BYN": "Belarusian Ruble",
    "BZD": "Belize Dollar",
    "CAD": "Canadian Dollar",
    "CDF": "Congolese Franc",
    "CHF": "Swiss Franc",
    "CLF": "Chilean Unit of Account",
    "CLP": "Chilean Peso",
    "CNH": "Chinese Yuan (Offshore)",
    "CNY": "Chinese Yuan",
    "COP": "Colombian Peso",
    "CRC": "Costa Rican Colon",
    "CUP": "Cuban Peso",
    "CVE": "Cape Verdean Escudo",
    "CZK": "Czech Koruna",
    "DJF": "Djiboutian Franc",
    "DKK": "Danish Krone",
    "DOP": "Dominican Peso",
    "DZD": "Algerian Dinar",
    "EGP": "Egyptian Pound",
    "ERN": "Eritrean Nakfa",
    "ETB": "Ethiopian Birr",
    "EUR": "Euro",
    "FJD": "Fijian Dollar",
    "FKP": "Falkland Islands Pound",
    "FOK": "Faroese Krona",
    "GBP": "British Pound",
    "GEL": "Georgian Lari",
    "GGP": "Guernsey Pound",
    "GHS": "Ghanaian Cedi",
    "GIP": "Gibraltar Pound",
    "GMD": "Gambian Dalasi",
    "GNF": "Guinean Franc",
    "GTQ": "Guatemalan Quetzal",
    "GYD": "Guyanese Dollar",
    "HKD": "Hong Kong Dollar",
    "HNL": "Honduran Lempira",
    "HRK": "Croatian Kuna",
    "HTG": "Haitian Gourde",
    "HUF": "Hungarian Forint",
    "IDR": "Indonesian Rupiah",
    "ILS": "Israeli Shekel",
    "IMP": "Isle of Man Pound",
    "INR": "Indian Rupee",
    "IQD": "Iraqi Dinar",
    "IRR": "Iranian Rial",
    "ISK": "Icelandic Krona",
    "JEP": "Jersey Pound",
    "JMD": "Jamaican Dollar",
    "JOD": "Jordanian Dinar",
    "JPY": "Japanese Yen",
    "KES": "Kenyan Shilling",
    "KGS": "Kyrgyzstani Som",
    "KHR": "Cambodian Riel",
    "KID": "Kiribati Dollar",
    "KMF": "Comorian Franc",
    "KRW": "South Korean Won",
    "KWD": "Kuwaiti Dinar",
    "KYD": "Cayman Islands Dollar",
    "KZT": "Kazakhstani Tenge",
    "LAK": "Laotian Kip",
    "LBP": "Lebanese Pound",
    "LKR": "Sri Lankan Rupee",
    "LRD": "Liberian Dollar",
    "LSL": "Lesotho Loti",
    "LYD": "Libyan Dinar",
    "MAD": "Moroccan Dirham",
    "MDL": "Moldovan Leu",
    "MGA": "Malagasy Ariary",
    "MKD": "Macedonian Denar",
    "MMK": "Myanmar Kyat",
    "MNT": "Mongolian Tugrik",
    "MOP": "Macanese Pataca",
    "MRU": "Mauritanian Ouguiya",
    "MUR": "Mauritian Rupee",
    "MVR": "Maldivian Rufiyaa",
    "MWK": "Malawian Kwacha",
    "MXN": "Mexican Peso",
    "MYR": "Malaysian Ringgit",
    "MZN": "Mozambican Metical",
    "NAD": "Namibian Dollar",
    "NGN": "Nigerian Naira",
    "NIO": "Nicaraguan Cordoba",
    "NOK": "Norwegian Krone",
    "NPR": "Nepalese Rupee",
    "NZD": "New Zealand Dollar",
    "OMR": "Omani Rial",
    "PAB": "Panamanian Balboa",
    "PEN": "Peruvian Sol",
    "PGK": "Papua New Guinean Kina",
    "PHP": "Philippine Peso",
    "PKR": "Pakistani Rupee",
    "PLN": "Polish Zloty",
    "PYG": "Paraguayan Guarani",
    "QAR": "Qatari Riyal",
    "RON": "Romanian Leu",
    "RSD": "Serbian Dinar",
    "RUB": "Russian Ruble",
    "RWF": "Rwandan Franc",
    "SAR": "Saudi Riyal",
    "SBD": "Solomon Islands Dollar",
    "SCR": "Seychellois Rupee",
    "SDG": "Sudanese Pound",
    "SEK": "Swedish Krona",
    "SGD": "Singapore Dollar",
    "SHP": "Saint Helena Pound",
    "SLE": "Sierra Leonean Leone",
    "SLL": "Sierra Leonean Leone",
    "SOS": "Somali Shilling",
    "SRD": "Surinamese Dollar",
    "SSP": "South Sudanese Pound",
    "STN": "Sao Tome Dobra",
    "SYP": "Syrian Pound",
    "SZL": "Swazi Lilangeni",
    "THB": "Thai Baht",
    "TJS": "Tajikistani Somoni",
    "TMT": "Turkmenistani Manat",
    "TND": "Tunisian Dinar",
    "TOP": "Tongan Paanga",
    "TRY": "Turkish Lira",
    "TTD": "Trinidad and Tobago Dollar",
    "TVD": "Tuvaluan Dollar",
    "TWD": "Taiwan Dollar",
    "TZS": "Tanzanian Shilling",
    "UAH": "Ukrainian Hryvnia",
    "UGX": "Ugandan Shilling",
    "USD": "US Dollar",
    "UYU": "Uruguayan Peso",
    "UZS": "Uzbekistani Som",
    "VES": "Venezuelan Bolivar",
    "VND": "Vietnamese Dong",
    "VUV": "Vanuatu Vatu",
    "WST": "Samoan Tala",
    "XAF": "Central African Franc",
    "XCD": "East Caribbean Dollar",
    "XCG": "Caribbean Guilder",
    "XDR": "Special Drawing Rights",
    "XOF": "West African Franc",
    "XPF": "CFP Franc",
    "YER": "Yemeni Rial",
    "ZAR": "South African Rand",
    "ZMW": "Zambian Kwacha",
    "ZWG": "Zimbabwe Gold",
    "ZWL": "Zimbabwean Dollar",
}
_CUR_CODE_ALIAS_SKIP = ['ALL', 'ANG', 'AWG', 'BAM', 'BBD', 'BIF', 'BMD', 'BND', 'BOB', 'BSD', 'BTN', 'BWP', 'BYN', 'BZD', 'CDF', 'CLF', 'COP', 'CRC', 'CUP', 'CVE', 'DJF', 'DOP', 'ERN', 'FKP', 'FOK', 'GEL', 'GGP', 'GIP', 'GMD', 'GNF', 'GTQ', 'GYD', 'HNL', 'HRK', 'HTG', 'IMP', 'JEP', 'KID', 'KMF', 'KYD', 'LAK', 'LRD', 'LSL', 'MAD', 'MDL', 'MGA', 'MKD', 'MMK', 'MNT', 'MOP', 'MRU', 'MUR', 'MVR', 'MWK', 'MZN', 'NAD', 'NGN', 'NIO', 'PAB', 'PEN', 'PGK', 'PYG', 'RON', 'RSD', 'RWF', 'SBD', 'SCR', 'SDG', 'SHP', 'SLE', 'SLL', 'SOS', 'SRD', 'SSP', 'STN', 'SZL', 'TJS', 'TMT', 'TOP', 'TRY', 'TTD', 'TVD', 'TZS', 'UGX', 'UYU', 'UZS', 'VES', 'VUV', 'WST', 'XAF', 'XCD', 'XCG', 'XDR', 'XOF', 'XPF', 'YER', 'ZMW', 'ZWG', 'ZWL']
for _code, _name in _ALL_CURRENCY_NAMES.items():
    if _code not in _CURRENCIES:
        _CURRENCIES[_code] = (_name, [] if _code in
                              _CUR_CODE_ALIAS_SKIP else
                              [_code.lower()])
_CUR_ALIAS = {}
for _code, (_name, _aliases) in _CURRENCIES.items():
    for _a in _aliases:
        _CUR_ALIAS.setdefault(_a, _code)
# Lamba alias pehle, taaki "saudi riyal" "riyal" se pehle mile
_CUR_ALIASES_SORTED = sorted(_CUR_ALIAS, key=len, reverse=True)
_cur_cache = {}  # base -> (time, rates dict, updated str)

def _parse_currency_query(q: str):
    """(amount, from_code, to_code) ya None. Sirf saaf currency
    sawal par chale, aam search kabhi na bigde."""
    raw = q.strip().lower()
    # Arabic-Indic / Devanagari ank -> aam ank (١٠٠ -> 100)
    for _i in range(10):
        raw = raw.replace(chr(0x660 + _i), str(_i)) \
                 .replace(chr(0x966 + _i), str(_i))
    # 1,000 / 1,00,000 ka comma amount me hi rahe, 1 na bane
    raw = re.sub(r"(?<=\d),(?=\d)", "", raw)
    ql = " " + re.sub(r"[^a-z0-9. \u0600-\u06ff\u0900-\u097f]+",
                      " ", raw) + " "
    ql = re.sub(r"\s+", " ", ql)
    found = []  # (pos, code, alias)
    taken = []
    for alias in _CUR_ALIASES_SORTED:
        for m in re.finditer(r"(?<![a-z])" + re.escape(alias) +
                             r"(?![a-z])", ql):
            if any(m.start() < e and m.end() > st for st, e in taken):
                continue
            taken.append((m.start(), m.end()))
            found.append((m.start(), _CUR_ALIAS[alias], alias))
    if not found:
        return None
    found.sort()
    codes, alias_of = [], {}
    for _pos, code, alias in found:
        if code not in codes:
            codes.append(code)
            alias_of[code] = alias
    amount = 1.0
    m = re.search(r"(\d+(?:\.\d+)?)", ql)
    if m:
        try:
            amount = float(m.group(1))
        except Exception:
            amount = 1.0
    if amount <= 0 or amount > 1e9:
        amount = 1.0
    # won/try/php/pound/rand/franc/rs aam English shabd bhi hain:
    # "india won today", "learn php today" par card na aaye.
    _amb = {"won", "try", "php", "pound", "pounds", "rand",
            "franc", "rs", "peso"}
    _strong = re.search(
        r"\b(rate|price|kitna|kitne|bhav|value|convert|exchange)\b"
        r"|سعر|كم|صرف|تحويل|कितने|कितना|रेट|भाव", ql)
    if len(codes) >= 2:
        if all(alias_of[c] in _amb for c in codes[:2]) \
                and not _strong and not m \
                and not re.search(r"\b(to|in)\b", ql):
            return None
        return amount, codes[0], codes[1]
    # Ek hi currency: sirf rate wala sawal ho to default jodi.
    # Ambiguous naam par sirf pakka rate shabd, "today" akela nahi.
    _weak = re.search(r"\b(aaj ka|today)\b|اليوم|आज", ql)
    if _strong or (_weak and alias_of[codes[0]] not in _amb):
        frm = codes[0]
        to = "INR" if frm != "INR" else "SAR"
        return amount, frm, to
    return None

def _currency_rate(frm: str, to: str):
    """(rate, updated) ya (None, ""). 1 ghante cache, free API."""
    now = _time.time()
    hit = _cur_cache.get(frm)
    if hit and now - hit[0] < 3600 and to in hit[1]:
        return hit[1][to], hit[2]
    try:
        req = _urlreq.Request(
            "https://open.er-api.com/v6/latest/" + frm,
            headers={"User-Agent": "NEXA-SEARCH/1.0"})
        with _urlreq.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
        rates = data.get("rates") or {}
        if data.get("result") != "success" or to not in rates:
            return None, ""
        updated = str(data.get("time_last_update_utc") or "")[:16]
        _cur_cache[frm] = (now, rates, updated)
        return float(rates[to]), updated
    except Exception:
        if hit and to in hit[1]:  # purana rate, khaali se behtar
            return hit[1][to], hit[2]
        return None, ""

def _fmt_money(v: float) -> str:
    if v == int(v) and abs(v) < 1e12:
        return f"{int(v):,}"
    if v >= 100:
        return f"{v:,.2f}"
    if v >= 1:
        return f"{v:,.2f}".rstrip("0").rstrip(".") \
            if "." in f"{v:,.2f}" else f"{v:,.2f}"
    return f"{v:.4f}".rstrip("0").rstrip(".")

def _currency_card(q: str):
    """Search result card dict ya None."""
    parsed = _parse_currency_query(q)
    if not parsed:
        return None
    amount, frm, to = parsed
    if frm == to:
        return None
    rate, updated = _currency_rate(frm, to)
    if not rate:
        return None
    result = amount * rate
    fname, tname = _CURRENCIES[frm][0], _CURRENCIES[to][0]
    snip = (f"{_fmt_money(amount)} {fname} = {_fmt_money(result)} "
            f"{tname} \u00b7 1 {frm} = {_fmt_money(rate)} {to} \u00b7 "
            f"100 {frm} = {_fmt_money(100 * rate)} {to} \u00b7 "
            f"1000 {frm} = {_fmt_money(1000 * rate)} {to}")
    if updated:
        snip += f" \u00b7 Rate: {updated}"
    return {
        "title": f"{_fmt_money(amount)} {frm} = "
                 f"{_fmt_money(result)} {to} \u2014 {fname} to {tname}",
        "url": ("https://www.xe.com/currencyconverter/convert/"
                f"?Amount={amount:g}&From={frm}&To={to}"),
        "snippet": snip, "score": 9999, "own": True,
        "currency": {"amount": amount, "from": frm, "to": to,
                     "from_name": fname, "to_name": tname,
                     "rate": rate, "result": result,
                     "updated": updated},
    }


# ---- Saudi har city / area location card (server-side, naya version nahi) ----
# "Riyadh location", "hospital in Jeddah", "restaurant Khafji",
# "Al Olaya Riyadh location", "Al Hamra area Jeddah" -> upar location
# card(s), tap = Google Maps. Purana app inhe aam result card ki
# tarah dikhata hai, isliye naya APK nahi chahiye.
_SAUDI_CITIES = {
    "riyadh": ("Riyadh", 24.7136, 46.6753),
    "riyad": ("Riyadh", 24.7136, 46.6753),
    "jeddah": ("Jeddah", 21.4858, 39.1925),
    "jedda": ("Jeddah", 21.4858, 39.1925),
    "jiddah": ("Jeddah", 21.4858, 39.1925),
    "makkah": ("Makkah", 21.3891, 39.8579),
    "mecca": ("Makkah", 21.3891, 39.8579),
    "makka": ("Makkah", 21.3891, 39.8579),
    "madinah": ("Madinah", 24.5247, 39.5692),
    "medina": ("Madinah", 24.5247, 39.5692),
    "madina": ("Madinah", 24.5247, 39.5692),
    "dammam": ("Dammam", 26.4207, 50.0888),
    "khobar": ("Al Khobar", 26.2172, 50.1971),
    "al khobar": ("Al Khobar", 26.2172, 50.1971),
    "dhahran": ("Dhahran", 26.2361, 50.0393),
    "taif": ("Taif", 21.2703, 40.4158),
    "al taif": ("Taif", 21.2703, 40.4158),
    "tabuk": ("Tabuk", 28.3838, 36.5550),
    "buraidah": ("Buraidah", 26.3260, 43.9750),
    "buraydah": ("Buraidah", 26.3260, 43.9750),
    "qassim": ("Buraidah (Qassim)", 26.3260, 43.9750),
    "al qassim": ("Buraidah (Qassim)", 26.3260, 43.9750),
    "khamis mushait": ("Khamis Mushait", 18.3060, 42.7333),
    "khamis": ("Khamis Mushait", 18.3060, 42.7333),
    "abha": ("Abha", 18.2164, 42.5053),
    "najran": ("Najran", 17.5656, 44.2289),
    "jubail": ("Al Jubail", 27.0046, 49.6460),
    "al jubail": ("Al Jubail", 27.0046, 49.6460),
    "yanbu": ("Yanbu", 24.0895, 38.0618),
    "hail": ("Hail", 27.5114, 41.7208),
    "hofuf": ("Al Hofuf (Al Ahsa)", 25.3647, 49.5876),
    "al hofuf": ("Al Hofuf (Al Ahsa)", 25.3647, 49.5876),
    "al ahsa": ("Al Ahsa", 25.3647, 49.5876),
    "ahsa": ("Al Ahsa", 25.3647, 49.5876),
    "qatif": ("Qatif", 26.5192, 49.9979),
    "khafji": ("Al Khafji", 28.4322, 48.4917),
    "al khafji": ("Al Khafji", 28.4322, 48.4917),
    "arar": ("Arar", 30.9753, 41.0381),
    "sakaka": ("Sakaka", 29.9697, 40.2064),
    "jazan": ("Jazan", 16.8892, 42.5511),
    "jizan": ("Jazan", 16.8892, 42.5511),
    "al baha": ("Al Baha", 20.0129, 41.4677),
    "al kharj": ("Al Kharj", 24.1554, 47.3346),
    "kharj": ("Al Kharj", 24.1554, 47.3346),
    "unaizah": ("Unaizah", 26.0844, 43.9936),
    "al rass": ("Al Rass", 25.8694, 43.4972),
    "hafr al batin": ("Hafr Al Batin", 28.4328, 45.9708),
    "al majmaah": ("Al Majmaah", 25.9042, 45.3437),
    "dawadmi": ("Al Dawadmi", 24.5049, 44.4009),
    "al dawadmi": ("Al Dawadmi", 24.5049, 44.4009),
    "afif": ("Afif", 23.9061, 42.9200),
    "wadi al dawasir": ("Wadi Al Dawasir", 20.4620, 44.7845),
    "sharurah": ("Sharurah", 17.4844, 47.1122),
    "al qurayyat": ("Al Qurayyat", 31.3318, 37.3428),
    "turaif": ("Turaif", 31.6736, 38.6639),
    "rafha": ("Rafha", 29.6265, 43.4875),
    "al ula": ("Al Ula", 26.6084, 37.9239),
    "al wajh": ("Al Wajh", 26.2369, 36.4500),
    "duba": ("Duba", 27.3497, 35.6964),
    "haql": ("Haql", 29.2932, 34.9383),
    "rabigh": ("Rabigh", 22.7986, 39.0347),
    "al lith": ("Al Lith", 20.1506, 40.2686),
    "al qunfudhah": ("Al Qunfudhah", 19.1264, 41.0788),
    "sabya": ("Sabya", 17.1493, 42.6253),
    "abu arish": ("Abu Arish", 16.9675, 42.8322),
    "bisha": ("Bisha", 20.0126, 42.6050),
    "al quwayiyah": ("Al Quwayiyah", 24.0610, 45.2719),
    "al zulfi": ("Al Zulfi", 26.3025, 44.8150),
    "diriyah": ("Diriyah", 24.7333, 46.5750),
    "al diriyah": ("Diriyah", 24.7333, 46.5750),
    "badr": ("Badr", 23.7778, 38.7903),
    "khaybar": ("Khaybar", 25.6986, 39.2925),
    "umluj": ("Umluj", 25.0219, 37.2661),
    "tayma": ("Tayma", 27.6333, 38.5500),
    "الرياض": ("Riyadh", 24.7136, 46.6753),
    "جدة": ("Jeddah", 21.4858, 39.1925),
    "مكة": ("Makkah", 21.3891, 39.8579),
    "المدينة": ("Madinah", 24.5247, 39.5692),
    "الدمام": ("Dammam", 26.4207, 50.0888),
    "الخبر": ("Al Khobar", 26.2172, 50.1971),
    "الظهران": ("Dhahran", 26.2361, 50.0393),
    "الطائف": ("Taif", 21.2703, 40.4158),
    "تبوك": ("Tabuk", 28.3838, 36.5550),
    "بريدة": ("Buraidah", 26.3260, 43.9750),
    "خميس مشيط": ("Khamis Mushait", 18.3060, 42.7333),
    "أبها": ("Abha", 18.2164, 42.5053),
    "نجران": ("Najran", 17.5656, 44.2289),
    "الجبيل": ("Al Jubail", 27.0046, 49.6460),
    "ينبع": ("Yanbu", 24.0895, 38.0618),
    "حائل": ("Hail", 27.5114, 41.7208),
    "الأحساء": ("Al Ahsa", 25.3647, 49.5876),
    "القطيف": ("Qatif", 26.5192, 49.9979),
    "الخفجي": ("Al Khafji", 28.4322, 48.4917),
    "عرعر": ("Arar", 30.9753, 41.0381),
    "سكاكا": ("Sakaka", 29.9697, 40.2064),
    "جازان": ("Jazan", 16.8892, 42.5511),
    "الباحة": ("Al Baha", 20.0129, 41.4677),
    "الخرج": ("Al Kharj", 24.1554, 47.3346),
    "عنيزة": ("Unaizah", 26.0844, 43.9936),
    "حفر الباطن": ("Hafr Al Batin", 28.4328, 45.9708),
}
_SAUDI_LOC_WORDS = {"location", "address", "map", "maps", "directions",
                    "direction", "route", "rasta", "kahan", "kidhar",
                    "area", "areas", "district", "districts", "places",
                    "mohalla", "muhalla", "hayy",
                    "حي", "موقع", "عنوان", "خريطة"}
_SAUDI_NO_LOC = {"app", "apps", "website", "online", "download", "job",
                 "jobs", "news", "khabar", "samachar", "weather",
                 "mausam", "price", "rate", "movie", "film", "song",
                 "video", "photo", "images", "cricket", "match",
                 "score", "flight", "ticket", "visa", "salary",
                 "history"}
# Arabic category shabd -> wahi term jo _PLACE_CATEGORIES deta hai
_SAUDI_AR_CATEGORIES = {
    "مستشفى": "hospital", "مستشفيات": "hospital",
    "عيادة": "clinic", "فندق": "hotel", "فنادق": "hotel",
    "مطعم": "restaurant", "مطاعم": "restaurant",
    "مول": "mall", "صيدلية": "pharmacy", "بنك": "bank",
    "مسجد": "mosque", "مدرسة": "school", "سوق": "market",
    "مقهى": "cafe", "كافيه": "cafe", "صراف": "atm",
    "حديقة": "park", "مطار": "airport", "صالون": "salon",
    "مخبز": "bakery", "محطة": "station",
}
_SAUDI_AR_NO_LOC = {"أخبار", "اخبار", "طقس", "تطبيق", "وظائف",
                    "وظيفة", "مباراة", "سعر", "أسعار", "فيلم",
                    "صور", "فيديو", "تذاكر", "طيران"}
_SAUDI_CACHE: dict = {}
_GEO_CACHE: dict = {}  # area geocode: (time, result|None)


def _saudi_dist_km(a, b, c, d):
    import math
    x = math.radians(c - a)
    y = math.radians(d - b)
    h = (math.sin(x / 2) ** 2 + math.cos(math.radians(a)) *
         math.cos(math.radians(c)) * math.sin(y / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(h))


def _saudi_maps_url(query, lat=None, lon=None):
    import urllib.parse as _up
    if lat is not None and lon is not None:
        return ("https://www.google.com/maps/search/?api=1&query=" +
                _up.quote_plus(f"{query} {lat},{lon}"))
    return ("https://www.google.com/maps/search/?api=1&query=" +
            _up.quote_plus(query))


def _saudi_parse(q: str):
    """(city, lat, lon, category_term, area_text) ya None.
    Sirf saaf location iraada: city+category, city+location,
    area+location, ya akela city naam. App/news/weather par nahi."""
    ql = " " + re.sub(r"\s+", " ",
                      re.sub(r"[-_?.,!]+", " ",
                             (q or "").strip().lower())) + " "
    words = re.findall(r"[a-z0-9]+", ql)
    wset = set(words)
    if wset & _SAUDI_NO_LOC:
        return None
    # Arabic token, "ال" hata kar bhi ("المستشفى" -> "مستشفى")
    ar_tokens = [t[2:] if t.startswith("ال") and len(t) > 3 else t
                 for t in ql.split()]
    if set(ar_tokens) & _SAUDI_AR_NO_LOC:
        return None
    if "near me" in ql or wset & {"nearby", "nazdeek", "paas"}:
        return None  # purana near-me card hi chalega
    city_key, city = "", None
    for key in sorted(_SAUDI_CITIES, key=len, reverse=True):
        # Arabic me "بجدة" / "بالرياض" chipka hua bhi aata hai
        if (" " + key + " ") in ql or (" ب" + key + " ") in ql \
                or ql.strip() == key:
            city_key, city = key, _SAUDI_CITIES[key]
            break
    cat_word = next((w for w in words if w in _PLACE_CATEGORIES), "")
    cat_term = _PLACE_CATEGORIES.get(cat_word, ("", ""))[0]
    if not cat_term:
        cat_term = next((_SAUDI_AR_CATEGORIES[t] for t in ar_tokens
                         if t in _SAUDI_AR_CATEGORIES), "")
    loc_word = bool(wset & _SAUDI_LOC_WORDS) or \
        bool(set(ql.split()) & _SAUDI_LOC_WORDS)
    rest = ql
    if city_key:
        rest = rest.replace(" " + city_key + " ", " ")
    rest_words = [w for w in re.findall(r"[a-z0-9]+", rest)
                  if w not in _SAUDI_LOC_WORDS and w != cat_word
                  and w not in ("in", "at", "the", "saudi", "arabia",
                                "ksa", "me", "mein", "mai", "main",
                                "mujhe", "muje", "humein", "ka", "ki",
                                "ke", "hai", "hain", "chahiye",
                                "chahie", "chaiye", "chaye", "batao",
                                "bataiye", "dikhao", "dhundho",
                                "dhoondo", "search", "show", "karo",
                                "kar", "do", "please", "plz", "acha",
                                "achha", "accha", "good", "sasta",
                                "cheap", "wala", "wali", "koi", "ek",
                                "famous", "nearest", "best", "top",
                                "list", "near")]
    area = " ".join(rest_words).strip()
    if city:
        name, lat, lon = city
        if cat_term:
            # "hospital in Jeddah" / "restaurant Khafji" /
            # "Al Rajhi bank Riyadh" (brand area me reh jata hai)
            return (name, lat, lon, cat_term, area)
        if loc_word or area.startswith("al "):
            return (name, lat, lon, "", area)
        if not area:
            return (name, lat, lon, "", "")  # akela city naam
        return None
    # City nahi mila: "Al Olaya location" / "hospital saudi arabia"
    if loc_word and area:
        return ("", 0.0, 0.0, cat_term, area)
    if cat_term and ("saudi" in wset or "ksa" in wset):
        return ("Saudi Arabia", 24.7136, 46.6753, cat_term, area)
    return None


def _saudi_fetch_places(term, lat, lon, city_name, brand=""):
    """City ke aas-paas asal jagah list: Overpass + Nominatim
    (city box ke andar) + apni LOCAL_PLACES, parallel, cache."""
    import urllib.request, urllib.parse, json as _json
    import threading as _th
    ckey = (term, brand, round(lat, 3), round(lon, 3))
    hit = _SAUDI_CACHE.get(ckey)
    if hit and _time.time() - hit[0] < (3600 if hit[1] else 120):
        return hit[1]
    headers = {"User-Agent": "NexaBrowser/6.8 (nexa search)"}
    search_text = (brand + " " + term).strip() if brand else term
    filt = ""
    for _w, (_t, _f) in _PLACE_CATEGORIES.items():
        if _t == term:
            filt = _f
            break
    found = []

    def _overpass():
        if not filt:
            return
        try:
            body = ("[out:json][timeout:3];("
                    f"node{filt}(around:20000,{lat},{lon});"
                    f"way{filt}(around:20000,{lat},{lon});"
                    f"relation{filt}(around:20000,{lat},{lon});"
                    ");out center 25;")
            req = urllib.request.Request(
                "https://overpass-api.de/api/interpreter",
                data=urllib.parse.urlencode({"data": body}).encode(),
                headers=headers)
            data = _json.loads(
                urllib.request.urlopen(req, timeout=3.5).read())
            for el in data.get("elements", []):
                tags = el.get("tags", {})
                name = tags.get("name:en") or tags.get("name")
                if not name:
                    continue
                ctr = el.get("center") or el
                la, lo = ctr.get("lat"), ctr.get("lon")
                if la is None or lo is None:
                    continue
                d = _saudi_dist_km(lat, lon, la, lo)
                if d > 45:
                    continue
                addr = ", ".join([x for x in [
                    tags.get("addr:street"), tags.get("addr:city")]
                    if x])
                found.append({"name": name, "lat": la, "lon": lo,
                              "address": addr, "distance_km": round(d, 1)})
        except Exception:
            pass

    def _nominatim():
        try:
            vb = f"{lon-0.4},{lat+0.35},{lon+0.4},{lat-0.35}"
            url = ("https://nominatim.openstreetmap.org/search?" +
                   urllib.parse.urlencode(
                       {"format": "jsonv2", "limit": 10,
                        "q": search_text + ", " + city_name,
                        "viewbox": vb, "bounded": 1,
                        "countrycodes": "sa", "addressdetails": 1}))
            req = urllib.request.Request(url, headers=headers)
            data = _json.loads(
                urllib.request.urlopen(req, timeout=2.5).read())
            for r in data:
                la, lo = float(r["lat"]), float(r["lon"])
                d = _saudi_dist_km(lat, lon, la, lo)
                name = r.get("name") or \
                    r.get("display_name", "").split(",")[0]
                if not name or d > 45:
                    continue
                found.append({"name": name, "lat": la, "lon": lo,
                              "address": r.get("display_name", "")[:110],
                              "distance_km": round(d, 1)})
        except Exception:
            pass

    threads = [_th.Thread(target=_overpass, daemon=True),
               _th.Thread(target=_nominatim, daemon=True)]
    for t in threads:
        t.start()
    # Loading fix: sabse slow provider (Overpass aksar 5-6s) ka
    # pura intezaar nahi. Kul ~2s deadline; kaafi jagah mil jaye
    # to pehle ruk jao. Der se aane wala thread daemon hai,
    # snapshot ke baad list badle to jawab par asar nahi.
    _t0 = _time.time()
    while _time.time() - _t0 < 2.0:
        if not any(t.is_alive() for t in threads):
            break
        _el = _time.time() - _t0
        if len(found) >= 6 and _el >= 1.0:
            break
        if len(found) >= 3 and _el >= 1.6:
            break
        _time.sleep(0.05)
    found = list(found)
    # Apni local list (Khafji jahan free map data kam hai)
    try:
        qwords = set(search_text.lower().split())
        for name, la, lo, addr, keys in LOCAL_PLACES:
            d = _saudi_dist_km(lat, lon, la, lo)
            if d > 45:
                continue
            if (qwords & set(keys.split())
                    and not ({"bike", "motorcycle", "cycle", "car"}
                             & qwords
                             and not ({"bike", "motorcycle", "cycle",
                                       "car", "dealer", "showroom"}
                                      & set(keys.split())))):
                found.append({"name": name, "lat": la, "lon": lo,
                              "address": addr,
                              "distance_km": round(d, 1)})
    except Exception:
        pass
    out, seen = [], set()
    for p in sorted(found, key=lambda x: x["distance_km"]):
        key = (p["name"].lower(), round(p["lat"], 3), round(p["lon"], 3))
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
        if len(out) >= 6:
            break
    # Khaali jawab bhi 2 minute cache: warna wahi slow query
    # har baar provider par dobara rukti thi (loading).
    if len(_SAUDI_CACHE) >= 500:
        _SAUDI_CACHE.clear()
    _SAUDI_CACHE[ckey] = (_time.time(), out)
    return out


def _saudi_geocode_area(area, city_name="", lat=0.0, lon=0.0):
    """Area/district ka asal point: city ho to usi box ke andar
    dhoondho (galat sheher wala Al Olaya na aaye), warna poora
    Saudi. (lat, lon, display) ya None."""
    import urllib.request, urllib.parse, json as _json
    _gkey = (area.strip().lower(), city_name.strip().lower())
    _ghit = _GEO_CACHE.get(_gkey)
    if _ghit and _time.time() - _ghit[0] < (86400 if _ghit[1] else 300):
        return _ghit[1]
    headers = {"User-Agent": "NexaBrowser/6.8 (nexa search)"}
    params = {"format": "jsonv2", "limit": 5,
              "q": area + (", " + city_name if city_name else "") +
              ", Saudi Arabia",
              "countrycodes": "sa", "addressdetails": 1}
    if lat and lon:
        params["viewbox"] = f"{lon-0.4},{lat+0.35},{lon+0.4},{lat-0.35}"
        params["bounded"] = 1
    try:
        url = ("https://nominatim.openstreetmap.org/search?" +
               urllib.parse.urlencode(params))
        data = _json.loads(urllib.request.urlopen(
            urllib.request.Request(url, headers=headers),
            timeout=2.5).read())
    except Exception:
        if len(_GEO_CACHE) >= 1000:
            _GEO_CACHE.clear()
        _GEO_CACHE[_gkey] = (_time.time(), None)
        return None
    best = None
    for r in data:
        try:
            la, lo = float(r["lat"]), float(r["lon"])
        except Exception:
            continue
        if lat and lon and _saudi_dist_km(lat, lon, la, lo) > 45:
            continue
        score = float(r.get("importance") or 0)
        if r.get("type") in ("suburb", "neighbourhood", "city",
                             "town", "village", "administrative",
                             "quarter", "district"):
            score += 1.0
        if best is None or score > best[0]:
            best = (score, la, lo, r.get("display_name", "")[:110])
    _gres = (best[1], best[2], best[3]) if best else None
    if len(_GEO_CACHE) >= 1000:
        _GEO_CACHE.clear()
    _GEO_CACHE[_gkey] = (_time.time(), _gres)
    return _gres


_NAMED_PLACE_CATS = ("hospital", "clinic", "doctor", "pharmacy",
    "restaurant", "hotel", "bank", "atm", "school", "mall",
    "mosque", "masjid", "petrol", "gym", "salon", "cafe",
    "supermarket", "market", "shop", "store", "station",
    "airport", "park", "bakery", "dentist")
def _named_place_query(q: str):
    """Group C60: 'hospital in Delhi' / 'Delhi me hospital' ->
    (place, category). Named city ho to GPS kabhi nahi."""
    ql = re.sub(r"\s+", " ", (q or "").strip().lower())
    ql = re.sub(r"\bnear me\b|\bnearby\b|\bnazdeek\b|\bpaas\b",
                " ", ql).strip()
    cat = next((c for c in _NAMED_PLACE_CATS
                if re.search(r"\b" + c + r"s?\b", ql)), "")
    if not cat:
        return None
    m = re.search(r"\b(?:in|at)\s+([a-z][a-z .'-]{1,40})$", ql)
    if m:
        place = m.group(1).strip(" .")
        place = re.sub(r"\b(india|pakistan|saudi arabia|uae)$",
                       "", place).strip(" ,") or m.group(1).strip()
        if place and place not in ("me", "my area"):
            return (place.title(), cat)
    m = re.search(r"^([a-z][a-z .'-]{1,40}?)\s+(?:me|mein|mai)\s+",
                  ql)
    if m and cat in ql[m.end():]:
        return (m.group(1).strip().title(), cat)
    return None

def _geocode_place(place: str):
    """Sheher ka center: Open-Meteo geocoding, cache ke saath."""
    key = ("place:", place.strip().lower())
    hit = _GEO_CACHE.get(key)
    if hit and _time.time() - hit[0] < (86400 if hit[1] else 300):
        return hit[1]
    import urllib.request, urllib.parse, json as _json
    res = None
    try:
        url = ("https://geocoding-api.open-meteo.com/v1/search?"
               + urllib.parse.urlencode(
                   {"name": place, "count": 1, "language": "en"}))
        data = _json.loads(urllib.request.urlopen(
            urllib.request.Request(
                url, headers={"User-Agent": "NexaBrowser/6.8"}),
            timeout=2.5).read())
        r0 = (data.get("results") or [None])[0]
        if r0:
            res = (float(r0["latitude"]), float(r0["longitude"]),
                   str(r0.get("name") or place))
    except Exception:
        res = None
    if len(_GEO_CACHE) >= 1000:
        _GEO_CACHE.clear()
    _GEO_CACHE[key] = (_time.time(), res)
    return res

def _saudi_location_cards(q: str):
    """Location card list ya []. Har card tap = Google Maps."""
    parsed = _saudi_parse(q)
    if not parsed:
        return []
    city, lat, lon, cat_term, area = parsed
    hing = any(w in q.lower() for w in
               ("kahan", "paas", "nazdeek", "dukaan", "chahiye",
                "chaye", "batao", "mein", "mujhe"))
    ar = bool(re.search(r"[\u0600-\u06ff]", q))
    tap = ("اضغط لفتح خرائط Google للموقع والاتجاهات." if ar else
           "Touch karo — Google Maps me location aur directions "
           "milenge." if hing else
           "Tap to open Google Maps for location and directions.")
    cards = []
    if cat_term and city:
        brand = area if area and area not in city.lower() else ""
        places = _saudi_fetch_places(cat_term, lat, lon, city, brand)
        label = (brand + " " + cat_term).strip().title()
        cards.append({
            "title": f"\U0001F4CD {label} in {city} — Locations",
            "url": _saudi_maps_url(f"{label} in {city}, Saudi Arabia"),
            "snippet": (f"قائمة {label.lower()} في {city}، "
                        f"السعودية. {tap}" if ar else
                        f"{city}, Saudi Arabia me {label.lower()} ki "
                        f"list. {tap}" if hing else
                        f"List of {label.lower()} in {city}, "
                        f"Saudi Arabia. {tap}"),
            "score": 9999, "own": True,
            "location": {"city": city, "category": cat_term,
                         "lat": lat, "lon": lon}})
        for i, p in enumerate(places):
            addr = f" \u00b7 {p['address']}" if p["address"] else ""
            cards.append({
                "title": f"\U0001F4CD {chr(65+i)}. {p['name']} — {city}",
                "url": _saudi_maps_url(p["name"] + ", " + city,
                                       p["lat"], p["lon"]),
                "snippet": (f"{cat_term.title()} \u00b7 "
                            f"{p['distance_km']} km from {city} "
                            f"center{addr} \u00b7 {tap}"),
                "score": 9998 - i, "own": True,
                "location": {"city": city, "category": cat_term,
                             "name": p["name"], "lat": p["lat"],
                             "lon": p["lon"],
                             "distance_km": p["distance_km"]}})
        return cards
    # City / area location card
    title_name = city
    disp = f"{city}, Saudi Arabia" if city else "Saudi Arabia"
    plat, plon = lat, lon
    if area:
        title_name = area.title() + (f", {city}" if city else "")
        geo = _saudi_geocode_area(area, city, lat, lon)
        if geo:
            plat, plon, disp = geo
        else:
            plat = plon = None
    cards.append({
        "title": f"\U0001F4CD {title_name} — Location",
        "url": _saudi_maps_url(title_name + ", Saudi Arabia",
                               plat, plon),
        "snippet": f"{disp} \u00b7 {tap}",
        "score": 9999, "own": True,
        "location": {"city": city, "area": area,
                     "lat": plat, "lon": plon}})
    if city and not area:
        # City card ke saath aam zaroorat ki list bhi
        for cat in ("hospital", "restaurant", "mall", "hotel"):
            cards.append({
                "title": f"\U0001F4CD {cat.title()} in {city}",
                "url": _saudi_maps_url(
                    f"{cat} in {city}, Saudi Arabia"),
                "snippet": tap, "score": 9990, "own": True,
                "location": {"city": city, "category": cat,
                             "lat": lat, "lon": lon}})
    return cards


from urllib.parse import parse_qsl, urlencode, urlparse

# _registrable_domain ki ek hi definition upar hai (hosting
# suffix + ccTLD heuristic dono ke saath); yahan doosri copy
# pehli ko override kar deti thi, isliye hata di gayi.

TRACKING_QUERY_EXACT = {
    "fbclid", "gclid", "dclid", "msclkid", "igshid", "mc_cid", "mc_eid",
    "vero_id", "rb_clickid", "s_cid", "_hsenc", "_hsmi", "yclid", "twclid",
    "srsltid", "si", "feature", "ref_src", "ref_url"
}

TRACKING_QUERY_PREFIXES = ("utm_", "oly_", "hsa_", "pk_", "mtm_")

def canonical_dedupe_url(raw_url: str) -> str:
    u = urlparse((raw_url or "").strip())
    scheme = (u.scheme or "https").lower()
    host = (u.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = f":{u.port}" if u.port and not ((scheme == "http" and u.port == 80) or (scheme == "https" and u.port == 443)) else ""
    path = (u.path or "/").rstrip("/") or "/"

    kept_params = []
    if u.query:
        for k, v in parse_qsl(u.query, keep_blank_values=True):
            lk = k.lower()
            if lk in TRACKING_QUERY_EXACT or lk.startswith(TRACKING_QUERY_PREFIXES):
                continue
            kept_params.append((k, v))
        kept_params.sort(key=lambda pair: (pair[0].lower(), pair[1]))

    query_part = f"?{urlencode(kept_params, doseq=True)}" if kept_params else ""
    return f"{scheme}://{host}{port}{path}{query_part}"

def dedupe_and_cap_domain_results(results: list, query: str = "", default_cap: int = 3, brand_cap: int = 4) -> list:
    q_tokens = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
    seen_exact_urls = set()
    seen_domain_titles = set()
    domain_counts = {}
    out = []

    for item in results:
        raw_url = (item.get("url") or "").strip()
        title = (item.get("title") or "").strip()
        if not raw_url or not title:
            continue

        try:
            u = urlparse(raw_url)
            if u.scheme not in ("http", "https") or not u.hostname:
                continue
            clean_host = u.hostname.lower()
            if clean_host.startswith("www."):
                clean_host = clean_host[4:]
            exact_key = canonical_dedupe_url(raw_url)
        except Exception:
            continue

        # Distinct functional query strings (?v=1 vs ?v=2, ?id=10 vs ?id=20) alag exact_key banayenge
        if exact_key in seen_exact_urls:
            continue

        reg_domain = _registrable_domain(clean_host)
        # Include query signature in title key when URL has functional query params so paginated/item pages aren't dropped
        q_sig = exact_key.partition("?")[2]
        title_norm = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
        title_key = f"{reg_domain}|{title_norm}|{q_sig}"
        if title_key in seen_domain_titles:
            continue

        domain_labels = set(re.split(r"[.-]", reg_domain))
        cap = brand_cap if (q_tokens and (q_tokens & domain_labels)) else default_cap
        cur_count = domain_counts.get(reg_domain, 0)
        if cur_count >= cap:
            continue

        seen_exact_urls.add(exact_key)
        seen_domain_titles.add(title_key)
        domain_counts[reg_domain] = cur_count + 1
        out.append(item)

    return out


def search(q: str = "", limit: int = 20, country: str = "",
           lang: str = "", private: bool = False):
    """Internal + route dono ke liye: dict return karta hai.
    Cache key me normalized query + limit + country + version hai,
    isliye ek query ka jawab doosri par kabhi nahi chipakta."""
    q = q[:500]
    limit = max(1, min(limit, 100))
    # lang bhi key me: ek bhasha ka cached jawab doosri par na chipke
    cache_key = (_SEARCH_CACHE_VERSION[0],
                 _WS_RE.sub(" ", q.strip().lower()),
                 limit, country.lower(), lang.lower())
    hit = None if private else SEARCH_CACHE.get(cache_key)
    if hit and _time.time() - hit[0] < hit[1]:
        # LRU: hit wali entry peeche le jao taaki popular na ude
        SEARCH_CACHE[cache_key] = SEARCH_CACHE.pop(cache_key)
        return hit[2]
    # Location card provider (Overpass/Nominatim) search ke SAATH
    # parallel chalao: pehle search + web-fallback ke BAAD serial
    # chalta tha, isliye area search 6s tak loading par rukti thi.
    _loc_box: dict = {}
    _loc_thread = None
    _is_loc_q = bool(_saudi_parse(q)) and not _currency_card(q)
    if _is_loc_q:
        import threading as _lth
        def _fetch_loc():
            try:
                _loc_box["cards"] = _saudi_location_cards(q)
            except Exception:
                _loc_box["cards"] = []
        _loc_thread = _lth.Thread(target=_fetch_loc, daemon=True)
        _loc_thread.start()
    result = _search_uncached(q, limit, country.lower(), lang, private)
    _calc = _calc_card(q)
    if not _calc:
        # Web-fallback location thread ke saath overlap hota hai,
        # isliye serial loading nahi badhti; kamzor city/category
        # (hospital Hail jaisi) par result bhi poore rehte hain.
        result = _maybe_web_fallback(q, result, limit, private=private)
    if _loc_thread is not None:
        _loc_thread.join(timeout=2.4)
        _loc_cards = _loc_box.get("cards") or []
    else:
        _loc_cards = [] if _currency_card(q) else _saudi_location_cards(q)
    if _loc_cards:
        _loc_urls = {c["url"] for c in _loc_cards}
        _rest = [r for r in result.get("results", [])
                 if r.get("url") not in _loc_urls
                 and not str(r.get("title", "")).startswith(
                     ("See nearby places", "Google Maps me paas"))]
        result["results"] = _loc_cards + _rest
        result["count"] = len(result["results"])
        result["location_cards"] = len(_loc_cards)
    if _calc:
        _rest = [r for r in result.get("results", [])
                 if r.get("own")]
        result["results"] = [_calc] + _rest
        result["count"] = len(result["results"])
        result["calculator"] = _calc["calculator"]
    _cur = _currency_card(q)
    if _cur and not _calc:
        _rest = [r for r in result.get("results", [])
                 if r.get("url") != _cur["url"]]
        result["results"] = [_cur] + _rest
        result["count"] = len(result["results"])
        result["currency"] = _cur["currency"]
    # v13.78: pirated site own/live/web kahin se bhi aaye,
    # final result se hamesha bahar (bolly4u video fix).
    _clean = [r for r in result.get("results", [])
              if not _pirated_blocked(str(r.get("title", "")),
                                      str(r.get("url", "")))
              and not _common_word_junk(r, q)]
    if len(_clean) != len(result.get("results", [])):
        result["results"] = _clean
        result["count"] = len(_clean)
    # Ek hi round trip me render ka sab kuch: har result par
    # title/url/snippet/score/own pakka (purana app extra field
    # ignore karta hai, naya app own badge isi se lagata hai)
    for r in result.get("results", []):
        r.setdefault("title", "")
        r["url"] = _strip_url_credentials(r.get("url", ""))
        r["snippet"] = _clean_snippet(r.get("snippet", ""))
        r.setdefault("score", 0)
        # Group C86/87: own flag na aaye to badge NAHI —
        # bahar ki site NEXA INDEX nahi dikhegi.
        r.setdefault("own", False)
    ttl, _cc = _search_cache_policy(q, result.get("count", -1))
    if result.get("click_boosted"):
        ttl = min(ttl, 60)  # click boost CDN/memory me na atke
    if result.get("weak_no_web"):
        ttl = min(ttl, 60)  # web fail hua tha, jaldi dobara try
    if result.get("currency"):
        ttl = min(ttl, 3600)  # rate roz badalta hai
    if result.get("location_cards"):
        ttl = min(ttl, 3600)  # jagah list ghante bhar taaza
    if not private:
        while len(SEARCH_CACHE) >= _SEARCH_CACHE_MAX:
            SEARCH_CACHE.pop(next(iter(SEARCH_CACHE)), None)
        SEARCH_CACHE[cache_key] = (_time.time(), ttl, result)
    return result


# ---- Prewarm: popular/trending query pehle se cache me ----
# Halka background thread, max 16 query, fresh query skip,
# trending tracking nahi, cold start block nahi.
# Step 3 sach: free Vercel par 0ms / hamesha-warm server mumkin
# nahi — instance so sakta hai, pehli request cold pad sakti hai.
# Ye sirf jaage hue instance ko garam rakhta hai: cache + Redis
# pool connection tayyar, aur 25 minute baad dobara garam.
# Bahar se baar-baar ping wala trick nahi lagaya (free limit /
# terms ke khilaf ja sakta hai, fayeda bhi pakka nahi).
_prewarm_state = {"started": False, "at": 0.0, "running": False}

def _maybe_prewarm_bg():
    if _prewarm_state["running"]:
        return
    if _prewarm_state["started"] and \
            _time.time() - _prewarm_state["at"] < 1500:
        return
    if os.environ.get("NEXA_PREWARM", "0") != "1":  # CPU saver: prewarm band
        return
    _prewarm_state["started"] = True
    _prewarm_state["running"] = True
    _prewarm_state["at"] = _time.time()
    try:
        import threading as _th
        _th.Thread(target=_prewarm_run, daemon=True).start()
    except Exception:
        _prewarm_state["running"] = False

def _prewarm_run():
    try:
        # Live pages sabse pehle peeche se garam karo: search ab
        # inka intezaar nahi karti, isliye jitni jaldi tayyar
        # hon utni jaldi agli search me judenge.
        _start_live_refresh()
        _time.sleep(0.5)  # pehli asli request ko raasta do
        # Prewarm PING hataya: free quota khata tha, pehli asli
        # Redis call khud connection bana legi.
        queries, seen = [], set()
        try:
            cand = list(get_trending(10)) + list(_POPULAR_SEARCHES[:24])
        except Exception:
            cand = list(_POPULAR_SEARCHES[:24])
        for q in cand:
            qn = _WS_RE.sub(" ", str(q).strip().lower())
            if (not qn or qn in seen or len(qn) < 3 or len(qn) > 50
                    or "@" in qn or _is_fresh_query(qn)):
                continue
            seen.add(qn)
            queries.append(qn)
            if len(queries) >= 16:
                break
        for qn in queries:
            try:
                # Browser limit=99 maangta hai: wahi garam karo,
                # warna prewarm ka cache browser ko kabhi nahi
                # milta tha (cache key me limit hai). Lang bhi
                # cache key me hai, isliye en + hi dono garam karo
                # taaki dono bhasha ke user ko cache hit mile.
                for _lng in ("en", "hi", "hir"):
                    search(q=qn, limit=99, country="", lang=_lng)
                suggest_queries(qn, 8)
            except Exception:
                pass
            _time.sleep(0.05)
        # Discover news bhi peeche se garam: pehli home khulne par
        # RSS fetch ka intezaar na ho. Sirf badi categories.
        for _cat in ("all", "india", "cricket", "world"):
            try:
                get_discover_news(category=_cat)
            except Exception:
                pass
    except Exception:
        pass
    finally:
        _prewarm_state["running"] = False



# ---- Tab relevance (v12.96): News/Shopping/Maps tab par sirf
# query se matlab wale result. Pehle tab param server ignore karta
# tha aur app "Bike news" bhejta tha, isliye generic news sites
# (NDTV/BBC home) upar aa jati thi, Bike ki khabar nahi. Ab base
# shabd (bike) title/snippet/host me hona lazmi hai, tab ka signal
# bhi, apne result pehle, kam hon to web se supplement.
_TAB_STRIP = {"news", "khabar", "price", "buy", "online",
              "shopping", "near", "me", "maps", "map", "location",
              "video", "videos", "images", "image", "photo",
              "samachar", "keemat", "kharid", "kharido", "paas",
              "nazdeek", "समाचार", "खबर", "कीमत", "खरीदारी",
              "मानचित्र", "أخبار", "تسوق", "خرائط", "سعر"}
_NEWS_HOSTS = ("ndtv.com", "aajtak.in", "bbc.com", "bbc.co.uk",
               "indianexpress.com", "hindustantimes.com",
               "timesofindia.indiatimes.com", "news18.com",
               "abplive.com", "zeenews.india.com", "dawn.com",
               "arabnews.com", "aljazeera.com", "reuters.com",
               "thehindu.com", "jagran.com", "amarujala.com",
               "bikewale.com", "carwale.com", "zigwheels.com",
               "gaadiwaadi.com", "rushlane.com", "autocarindia.com",
               "espncricinfo.com", "cricbuzz.com", "gadgets360.com",
               "techcrunch.com", "theverge.com")
_COMMERCE_HOSTS = ("amazon.", "flipkart.com", "meesho.com",
                   "myntra.com", "ajio.com", "snapdeal.com",
                   "jiomart.com", "daraz.", "noon.com", "temu.com",
                   "ebay.", "aliexpress.com", "bikewale.com",
                   "bikedekho.com", "carwale.com", "cardekho.com",
                   "olx.", "quikr.com", "croma.com", "nykaa.com",
                   "jarir.com", "extra.com", "souq.com", "namshi.com",
                   "shein.com", "myntra", "firstcry.com", "pepperfry.com")


def _tab_base_query(q: str) -> str:
    words = [w for w in re.split(r"\s+", q.strip())
             if w and w.lower().strip(".,") not in _TAB_STRIP]
    return " ".join(words) or q.strip()


def _tab_hit(r: dict, base_tokens: list) -> int:
    hay = (str(r.get("title", "")) + " " + str(r.get("snippet", ""))
           + " " + str(r.get("url", ""))).lower()
    words = set(tokenize(hay))
    hits = 0
    for t in base_tokens:
        if t in words or any(w.startswith(t) for w in words if len(w) > len(t)):
            hits += 1
    return hits


def _tab_signal(r: dict, tab: str) -> bool:
    host, path = _host_path(str(r.get("url", "")))
    hay = (str(r.get("title", "")) + " " + str(r.get("snippet", ""))
           + " " + host + " " + path).lower()
    if tab == "news":
        return (any(host == h or host.endswith("." + h) or h in host
                    for h in _NEWS_HOSTS)
                or any(w in hay for w in ("news", "khabar", "article",
                                          "latest update", "breaking")))
    if tab == "shopping":
        return (any(h in host for h in _COMMERCE_HOSTS)
                or any(w in hay for w in ("price", "buy", "shop",
                                          "store", "order", "offer",
                                          "sale", "₹", "rs.", "sar ")))
    if tab == "maps":
        if host in ("maps.apple.com", "bing.com") and path in ("", "/"):
            return False
        if "zomato." in host and not any(
                w in hay for w in ("restaurant", "food", "khana")):
            return False
        return any(w in hay for w in ("showroom", "dealer",
                                      "location", "address",
                                      "directions", "near me", "map",
                                      "justdial", "service centre",
                                      "service center", "nearby"))
    return True


def _tab_filter(results: list, base_tokens: list, tab: str,
                strict: bool = True) -> list:
    need = 1 if len(base_tokens) <= 2 else (len(base_tokens) + 1) // 2
    out = []
    for r in results:
        if tab == "maps":
            _th = {"title": r.get("title", ""), "snippet": "",
                   "url": r.get("url", "")}
            if _tab_hit(_th, base_tokens) < 1:
                continue
        elif _tab_hit(r, base_tokens) < need:
            continue
        if strict and not _tab_signal(r, tab):
            continue
        out.append(r)
    return out



def _bing_news_search(base: str, lang: str = "en") -> list:
    """Asli khabar articles: Bing News RSS. Generic news home
    page ki jagah query wali khabar (Bike news -> bike khabar)."""
    import urllib.parse as _up
    import urllib.request as _ur
    out = []
    try:
        _req = _ur.Request(
            "https://www.bing.com/news/search?format=rss&mkt="
            + {"hi": "hi-IN", "hir": "hi-IN", "ur": "hi-IN",
               "ar": "ar-SA"}.get((lang or "en").lower(), "en-IN")
            + "&q=" + _up.quote_plus(base + " news"),
            headers={"User-Agent": "Mozilla/5.0"})
        with _ur.urlopen(_req, timeout=2.2) as _res:
            xml = _res.read(900_000).decode("utf-8", "replace")
        for m in re.finditer(
                r"<item>\s*<title>(.*?)</title>\s*<link>(.*?)</link>"
                r"\s*<description>(.*?)</description>"
                r"(?:\s*<pubDate>(.*?)</pubDate>)?"
                r"(?:\s*<News:Source>(.*?)</News:Source>)?",
                xml, re.S):
            title = _strip_html(m.group(1))
            link = _strip_html(m.group(2))
            um = re.search(r"[?&]url=([^&]+)", link)
            if um:
                link = _up.unquote(um.group(1))
            if len(title) < 5 or not link.startswith("http"):
                continue
            if _web_blocked(title, link):
                continue
            src = _strip_html(m.group(5) or "")
            _pub = _strip_html(m.group(4) or "")
            snip = ((_pub + " - ") if _pub else "") + \
                _strip_html(m.group(3) or "")
            out.append({"title": title[:200], "url": link,
                        "snippet": ((src + " - ") if src else "")
                        + snip[:240],
                        "score": 0.2, "own": False})
            if len(out) >= 15:
                break
    except Exception:
        pass
    return out


def _tab_search(q: str, tab: str, limit: int, country: str,
                lang: str, private: bool = False) -> dict:
    base = _tab_base_query(q)
    base_tokens = [t for t in _web_tokens(base) if t not in _TAB_STRIP]
    if not base_tokens:
        return search(q=q, limit=limit, country=country,
                      lang=lang, private=private)
    _news_w = {"hi": " समाचार", "ar": " أخبار",
               "hir": " khabar", "ur": " khabar"}.get(lang, " news")
    _shop_w = {"hi": " कीमत", "ar": " السعر",
               "hir": " keemat", "ur": " keemat"}.get(
                   lang, " price buy online")
    mod_q = {"news": base + _news_w,
             "shopping": base + _shop_w,
             "maps": base}[tab]
    own_all = list(search(q=mod_q, limit=40, country=country,
                          lang=lang,
                          private=private).get("results") or [])
    own = _tab_filter(own_all, base_tokens, tab, strict=True)
    if tab != "maps" and len(own) < 8:
        # Signal sakht ho to query-relevant baaki apne result bhi,
        # lekin base shabd bina wala generic kabhi nahi.
        seen = {_norm_url_key(str(r.get("url", ""))) for r in own}
        for r in _tab_filter(own_all, base_tokens, tab, strict=False):
            if _norm_url_key(str(r.get("url", ""))) not in seen:
                own.append(r)
    web = []
    if tab == "news" and len(own) < 10:
        web = _tab_filter(_bing_news_search(base, lang), base_tokens,
                          tab, strict=False)
    if tab != "maps" and len(own) + len(web) < 10:
        try:
            _ctry = {"in": " india", "pk": " pakistan",
                     "sa": " saudi arabia"}.get(
                         (country or "").lower(), "")
            web_q = mod_q + (_ctry if tab == "shopping" else "")
            _wt = base_tokens + (["news"] if tab == "news" else [])
            web_all = _fetch_web_results(web_q, _wt, private=private)
            if not web_all and tab == "shopping":
                web_all = _fetch_web_results(mod_q, _wt, private=private)
            _extra = _tab_filter(web_all, base_tokens, tab, strict=True)
            if len(_extra) < 5:
                seen = {_norm_url_key(str(r.get("url", ""))) for r in _extra}
                for r in _tab_filter(web_all, base_tokens, tab,
                                     strict=False):
                    if _norm_url_key(str(r.get("url", ""))) not in seen:
                        _extra.append(r)
            web = web + _extra
        except Exception:
            web = []
    merged, seen = [], set()
    for r in own + web:
        k = _norm_url_key(str(r.get("url", "")))
        if k in seen or not str(r.get("url", "")).startswith("http"):
            continue
        seen.add(k)
        merged.append(r)
    if web and not private:
        try:
            _auto_add_web_pages(web, own)
        except Exception:
            pass
    if tab == "maps":
        import urllib.parse as _up
        _named = _named_place_query(q)
        _mq = base if _named else base + " near me"
        maps_card = {
            "title": _mq + " - Google Maps",
            "url": ("https://www.google.com/maps/search/?api=1&query="
                    + _up.quote_plus(_mq)),
            "snippet": (("Google Maps me " + _mq +
                         " ki list, distance aur directions dekho.")
                        if _named else
                        ("Tap karke Google Maps me paas ke " + base
                         + " places, distance aur directions dekho.")),
            "score": 999.0, "own": False}
        merged = [maps_card] + [r for r in merged
                                if "google.com/maps" not in
                                str(r.get("url", ""))]
    if tab != "maps":
        merged = dedupe_and_cap_domain_results(
            merged,
            query=q,
            default_cap=3,
            brand_cap=2
        )
    merged = merged[:max(1, min(limit, 100))]
    for r in merged:
        r.setdefault("title", "")
        r["url"] = _strip_url_credentials(r.get("url", ""))
        r["snippet"] = _clean_snippet(r.get("snippet", ""))
        r.setdefault("score", 0)
        r.setdefault("own", False)
    return {"query": q, "tab": tab, "count": len(merged),
            "results": merged, "corrected_query": "",
            "intent": ["tab:" + tab], "fresh": tab == "news"}



# ---- Images/Videos tab (search?tab=images|videos) ----
# Pehle tab param sirf news/shopping/maps par lagta tha, isliye
# Images/Videos tab par All jaisi list bina photo ke aati thi.
# Browser result me title/url/snippet/own ke saath imgUrl
# (ya image/img/thumbnail) aur duration/source padhta hai,
# isliye wahi field naam yahan diye jate hain. Asal photo
# /images aur /videos wale source se aati hai; apne index ke
# matlab wale video/photo result sabse pehle (own-first).
_MEDIA_TAB_CACHE: dict = {}
_MEDIA_TAB_TTL = 3600


def _media_tab_search(q: str, tab: str, limit: int, country: str,
                      lang: str, private: bool = False) -> dict:
    import threading as _th
    base = _tab_base_query(q) or q.strip()
    cap = max(1, min(int(limit or 20), 72))
    cache_key = (tab, base.lower(), (lang or "").lower(),
                 (country or "").lower(), cap)
    if not private:
        hit = _MEDIA_TAB_CACHE.get(cache_key)
        if hit and _time.time() - hit[0] < _MEDIA_TAB_TTL:
            cached = dict(hit[1])
            cached["results"] = [dict(r) for r in hit[1]["results"]]
            cached["query"] = q
            return cached
    base_tokens = [t for t in _web_tokens(base)
                   if t not in _TAB_STRIP]
    own_box: dict = {}

    def _own():
        # Apna index pehle, lekin sirf asal video/photo wale
        # result: videos me YouTube watch page (thumb video id
        # se), images me jinke paas asal photo field ho.
        out = []
        try:
            rows = list(search(q=base, limit=20, country=country,
                               lang=lang,
                               private=private).get("results") or [])
        except Exception:
            rows = []
        for r in rows:
            if not r.get("own"):
                continue
            url = _strip_url_credentials(str(r.get("url", "")))
            title = _clean_snippet(str(r.get("title", "")))
            if not title or not url.startswith("http"):
                continue
            if base_tokens and _tab_hit(r, base_tokens) < 1:
                continue
            if _web_blocked(title, url):
                continue
            if tab == "videos":
                m = re.search(r"(?:v=|youtu\.be/|/shorts/)"
                              r"([\w-]{11})", url)
                if not m:
                    continue
                thumb = ("https://i.ytimg.com/vi/" + m.group(1)
                         + "/hqdefault.jpg")
                out.append({"title": title, "url": url,
                            "snippet": _clean_snippet(
                                str(r.get("snippet", ""))) or "YouTube",
                            "score": r.get("score", 0), "own": True,
                            "imgUrl": thumb, "image": thumb,
                            "thumbnail": thumb, "thumb": thumb,
                            "source": "YouTube"})
            else:
                img = str(r.get("imgUrl") or r.get("image")
                          or r.get("img") or r.get("thumbnail")
                          or "")
                if not img.startswith("http"):
                    continue
                out.append({"title": title, "url": url,
                            "snippet": _clean_snippet(
                                str(r.get("snippet", ""))),
                            "score": r.get("score", 0), "own": True,
                            "imgUrl": img, "image": img,
                            "thumbnail": img, "thumb": img,
                            "source": _host_path(url)[0]})
            if len(out) >= 8:
                break
        own_box["rows"] = out

    own_thread = _th.Thread(target=_own, daemon=True)
    own_thread.start()
    media_rows = []
    try:
        if tab == "images":
            # Relevance filter ke baad bhi kaafi photo bachein,
            # isliye source se cap se zyada mangao (max 72).
            data = _images_uncached(
                base, min(72, max(cap, cap * 2)), lang=lang)
            for it in data.get("images") or []:
                img = str(it.get("image") or "")
                thumb = str(it.get("thumb") or img)
                page = str(it.get("page") or img)
                title = _clean_snippet(str(it.get("title") or base))
                if not img.startswith("http") \
                        or not thumb.startswith("http"):
                    continue
                if _web_blocked(title, page) \
                        or _web_blocked(title, img):
                    continue
                host = _host_path(page)[0]
                media_rows.append({
                    "title": title or base, "url": img, "page": page,
                    "snippet": host, "score": 0, "own": False,
                    "imgUrl": thumb, "image": img,
                    "thumbnail": thumb, "thumb": thumb,
                    "source": host})
        else:
            data = _videos_uncached(base, cap, lang=lang)
            for it in data.get("videos") or []:
                url = str(it.get("url") or "")
                thumb = str(it.get("thumb") or "")
                title = _clean_snippet(str(it.get("title") or base))
                if not url.startswith("http") \
                        or not thumb.startswith("http"):
                    continue
                if _web_blocked(title, url):
                    continue
                row = {"title": title or base, "url": url,
                       "snippet": str(it.get("channel") or "YouTube"),
                       "score": 0, "own": False,
                       "imgUrl": thumb, "image": thumb,
                       "thumbnail": thumb, "thumb": thumb,
                       "source": str(it.get("channel") or "YouTube")}
                # Duration sirf jab source asal me de; kabhi
                # banaya hua time nahi dikhaya jata.
                dur = str(it.get("duration") or "").strip()
                if re.fullmatch(r"\d{1,2}(:\d{2}){1,2}", dur):
                    row["duration"] = dur
                media_rows.append(row)
    except Exception:
        media_rows = []
    own_thread.join(timeout=4)
    if base_tokens and len(media_rows) >= 8:
        # Source kabhi doosra matlab pakad leta hai (Vercel IP
        # par Bing "cat" par CAT-exam ki kitab de raha tha).
        # Title/page me query shabd wale hi rakho, lekin sirf
        # tab jab kaafi relevant bachein; warna asal list.
        relevant = [r for r in media_rows
                    if _tab_hit(r, base_tokens) >= 1]
        if len(relevant) >= 8:
            media_rows = relevant
    merged, seen = [], set()
    for r in (own_box.get("rows") or []) + media_rows:
        key = _norm_url_key(str(r.get("url", "")))
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(r)
        if len(merged) >= cap:
            break
    result = {"query": q, "tab": tab, "count": len(merged),
              "results": merged, "corrected_query": "",
              "intent": ["tab:" + tab], "fresh": False}
    if merged and not private:
        if len(_MEDIA_TAB_CACHE) >= 1000:
            _MEDIA_TAB_CACHE.clear()
        _MEDIA_TAB_CACHE[cache_key] = (_time.time(), result)
    return result


@app.get("/search")
def search_route(request: Request, q: str = Query(..., min_length=1),
                 limit: int = 20, country: str = "", lang: str = "",
                 tab: str = "", incognito: str = "",
                 private: str = "", prefetch: str = ""):
    # Incognito signal mile to seekho mat (query text bhi nahi).
    # App abhi ye signal bhejta nahi hai; param/header aate hi
    # server use maanta hai, bina naye APK ke aage ka raasta tayyar.
    _priv = str(incognito or private).strip().lower() in (
        "1", "true", "yes") or any(
        str(request.headers.get(h, "")).strip().lower()
        in ("1", "true", "yes")
        for h in ("x-nexa-incognito", "x-nexa-private",
                  "x-private-mode"))
    is_incognito = _priv
    is_prefetch = str(prefetch).strip().lower() in ("1", "true", "yes")
    should_learn_query = (not is_incognito) and (not is_prefetch)
    if should_learn_query and q:
        try:
            learn_search_query(q, lang)
        except NameError:
            _track_trending_bg(q[:500])
    _maybe_prewarm_bg()
    _tab = tab.strip().lower()
    if _tab in ("news", "shopping", "maps"):
        result = _tab_search(q, _tab, limit, country, lang,
                             private=_priv)
    elif _tab in ("images", "videos"):
        result = _media_tab_search(q, _tab, limit, country, lang,
                                   private=_priv)
    else:
        result = search(q=q, limit=limit, country=country,
                        lang=lang, private=_priv)
    _ttl, cc = _search_cache_policy(q, result.get("count", -1))
    if _tab in ("images", "videos"):
        # Photo/video list 1 ghanta CDN cache; khaali jawab
        # cache nahi, warna source theek hone par bhi tab
        # khaali atka rehta tha.
        cc = ("public, max-age=600, s-maxage=3600, "
              "stale-while-revalidate=86400"
              if result.get("count") else "no-store")
    if result.get("click_boosted") or result.get("weak_no_web"):
        cc = ("public, max-age=300, s-maxage=3600, "
              "stale-while-revalidate=86400")
    if _priv:
        # Private sabse aakhir me: koi public policy
        # incognito jawab ko cacheable na banaye (61).
        cc = "private, no-store"
    return _etag_json(request, result, cc)

# Near-me query ke aam shabd: in par akele match karke koi result
# nahi aana chahiye, brand/category (subject) se match zaroori hai.
_NEAR_GENERIC = {"near", "me", "nearby", "nazdeek", "paas", "aas",
                 "mere", "mera", "meri", "location", "address",
                 "directions", "direction", "map", "maps", "the",
                 "a", "an", "in", "at", "of", "to", "for", "hai",
                 "hain", "kahan", "chahiye", "batao", "dikhao"}
# Category ke qareebi shabd: "hospital near me" par doctor/clinic
# wala page chalega, lekin maps/restaurant wala nahi.
_NEAR_SUBJECT_SYN = {
    "hospital": {"hospital", "doctor", "clinic"},
    "clinic": {"clinic", "hospital", "doctor"},
    "doctor": {"doctor", "clinic", "hospital"},
    "pharmacy": {"pharmacy", "medicine", "medical", "chemist"},
    "medical": {"medical", "pharmacy", "medicine", "chemist"},
    "restaurant": {"restaurant", "food"},
    "hotel": {"hotel", "stay", "rooms"},
    "movie": {"movie", "cinema", "theatre", "theater", "ticket"},
    "movies": {"movie", "cinema", "theatre", "theater", "ticket"},
    "cinema": {"cinema", "movie", "theatre", "theater", "ticket"},
    "atm": {"atm", "bank", "cash"},
    "bank": {"bank", "atm", "branch"},
    "petrol": {"petrol", "fuel", "pump"},
    "pump": {"pump", "petrol", "fuel"},
    "masjid": {"masjid", "mosque"},
    "mosque": {"mosque", "masjid"},
    "dukaan": {"dukaan", "dukan", "shop", "store"},
    "dukan": {"dukan", "dukaan", "shop", "store"},
    "shop": {"shop", "store", "supermarket", "grocery"},
    "store": {"store", "shop", "supermarket", "grocery"},
    "cafe": {"cafe", "coffee"},
    "coffee": {"coffee", "cafe"},
}


def _near_me_subject_filter(results: list, brain: dict) -> list:
    """Near-me par sirf wahi result rakho jo brand/category
    (subject) shabd se match kare. "Al Rajhi Bank near me" par
    Zomato/Apple Maps/Mapsofworld sirf near/maps par match karke
    aa rahe the (2026-12-29). Google Maps guide aur curated
    recommend iske baad alag se lagte hain, wo nahi rukte.
    Subject hi na ho ("near me" akela) to list waisi ki waisi."""
    if "near_me" not in (brain.get("intents") or []):
        return results
    subject = [t for t in (brain.get("corrected_tokens") or [])
               if t not in _NEAR_GENERIC and len(t) >= 3]
    if not subject:
        return results
    wanted = set()
    for t in subject:
        wanted.add(t)
        wanted |= _NEAR_SUBJECT_SYN.get(t, set())
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            wanted.add(t[:-1])  # movies->movie, hospitals->hospital
    kept = []
    for r in results:
        # Wikipedia page par subject title/url me hi chahiye:
        # snippet ke "banks of the river" / "(atmós)" jaise shabd
        # Rani/Atmosphere ko bank/atm list me le aate the.
        _wiki = "wikipedia.org" in str(r.get("url", ""))
        hay = (str(r.get("title", "")) + " " + str(r.get("url", ""))
               + ("" if _wiki else " " + str(r.get("snippet", "")))
               ).lower()
        hay_words = set(tokenize(hay))
        flat = re.sub(r"[^a-z0-9]", "", hay)
        hit = False
        for w in wanted:
            if w in hay_words or (len(w) >= 4 and w in flat):
                hit = True
                break
            if len(w) > 4 and (w + "s") in hay_words:
                hit = True
                break
        if hit:
            kept.append(r)
    return kept


def _search_uncached(q: str, limit: int = 20, country: str = "", lang: str = "", private: bool = False):
    # Click boost ka Upstash round-trip ranking hisaab ke saath
    # parallel chalao: pehle ye search ke aakhir me serial rukta
    # tha. Apply ke samay max 300ms intezaar, warna bina boost
    # result do (boost agli baar cache se mil jayega).
    _boost_box: dict = {}
    def _fetch_boosts():
        try:
            _boost_box["boosts"] = ({} if private
                                    else get_clicked_boosts(q))
        except Exception:
            _boost_box["boosts"] = {}
    import threading as _bth
    _boost_thread = _bth.Thread(target=_fetch_boosts, daemon=True)
    _boost_thread.start()

    def _boosts_ready():
        _boost_thread.join(timeout=0.3)
        return _boost_box.get("boosts") or {}

    # NEXA Brain: spelling + intent samjho, phir search karo
    brain = understand_query(q, lang)
    search_q = brain["corrected_query"] or q
    tokens = tokenize(search_q)
    stop = {"kya", "hai", "hain", "kaise", "kon", "kaun", "kab",
            "kahan", "kyun", "mein", "ka", "ki", "ke", "ko", "se",
            "aur", "bhi", "nahi", "mera", "meri", "tum", "aap",
            "the", "a", "an", "of", "to", "in", "on", "for",
            "and", "is", "are", "my", "does", "do", "why", "how",
            "what", "when", "where", "who", "can", "i", "me"}
    strong = [t for t in tokens if t not in stop]
    if strong:
        tokens = strong
    # Hinglish query ho to English matlab wale terms se search karo;
    # tokens (site-name boost ke liye) saaf wale asli shabd rahenge
    expanded_tokens = tokens
    hinglish = expand_hinglish(search_q)
    if hinglish:
        tokens, expanded_tokens = hinglish
    if brain["extra"]:
        expanded_tokens = expanded_tokens + brain["extra"] + brain["extra"]
    if not docs or bm25 is None:
        # Static index khaali ho tab bhi live (Upstash) pages search karo
        qdomain0 = _query_domain(q)
        phrase0 = re.sub(r"\s+", " ", search_q.strip().lower())
        results0 = []
        get_live_processed()
        for v in _live_candidates(
                list(dict.fromkeys(expanded_tokens)),
                qdomain0[0] if qdomain0 else ""):
            score = 0
            for t in dict.fromkeys(expanded_tokens):
                if t in v["hay"]:
                    score += 2 if t in v["title_lower"] else 1
                    # Partial word: "hosp" -> hospital (startswith boost)
                    if len(t) >= 3 and t not in v["hay_words"] and \
                            any(w.startswith(t) for w in v["hay_words"]):
                        score += 1.5
                    if score >= 14:
                        score = 14
                        break
            if q.lower() in v["title_lower"]:
                score += 5
            if len(phrase0.split()) >= 2 and phrase0 in v["title_lower"]:
                score += 30
            if qdomain0 and v["host"] == qdomain0[0]:
                score += 60 if v["path"].rstrip("/") == \
                    qdomain0[1].rstrip("/") else 30
            if score > 0:
                results0.append({"title": v["title"], "url": v["url"],
                                 "snippet": v["snippet"][:220],
                                 "score": round(0.3 + score * 0.05, 4),
                                 "own": True})
        results0.sort(key=lambda r: (-r["score"], r["url"]))
        deduped0, seen0 = [], set()
        for r in results0:
            key = _norm_url_key(r["url"])
            if key not in seen0:
                seen0.add(key)
                deduped0.append(r)
        _boosted0 = _apply_click_boosts(deduped0, q, _boosts_ready())
        deduped0 = _apply_official_topic_ranking(deduped0, brain)
        deduped0 = _apply_exact_entity_ranking(deduped0, q, brain)
        deduped0 = _near_me_subject_filter(deduped0, brain)
        results0 = _apply_recommend(_domain_diversity(deduped0, q), brain, limit)
        return {"query": q, "count": len(results0), "results": results0,
                "corrected_query": brain["corrected_query"],
                "intent": brain["intents"],
                "fresh": _is_fresh_query(q),
                "click_boosted": _boosted0,
                "related": list(brain["related"])[:8]}
    if _meta_ready_for != len(docs):
        if 0 < _meta_ready_for < len(docs) and \
                len(_doc_hay) == _meta_ready_for:
            _extend_fast_index(_meta_ready_for)
        else:
            _build_fast_index()
    bm25_scores = _fast_bm25_scores(expanded_tokens)
    if len(bm25_scores) < len(docs):
        bm25_scores = np.pad(bm25_scores,
                             (0, len(docs) - len(bm25_scores)))
    elif len(bm25_scores) > len(docs):
        bm25_scores = bm25_scores[:len(docs)]
    if len(bm25_scores) and bm25_scores.max() > 0:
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
    if qset:
        _cand_lists = [_site_token_idx.get(t, []) for t in qset]
        _site_cands = (min(_cand_lists, key=len)
                       if _cand_lists else [])
        for i in _site_cands:
            if qset <= _doc_title_tokens[i]:
                final[i] += 0.35
                if _doc_title_first[i] and qset == {_doc_title_first[i]}:
                    final[i] += 0.5
                if _doc_title_tokens[i] == qset:
                    final[i] += 1.0
                host = _doc_host[i]
                if any(t in host.replace(".", "").replace("-", "")
                       for t in qset if len(t) >= 4):
                    final[i] += 0.4

    # Domain query (trello.com) par wahi site sab se upar.
    # Bina iske 'com' token fast.com/shaadi.com ko upar le aata tha
    # aur asli site top results se bahar reh jati thi.
    qdomain = _query_domain(q)
    if qdomain:
        qhost, qpath = qdomain
        for i in _host_to_idx.get(qhost, []):
            final[i] += 3.0 if _doc_path[i].rstrip("/") == \
                qpath.rstrip("/") else 1.5

    # Recent news ko halka boost (date field wali entries, 14 din tak)
    today_ord = date.today().toordinal()
    for i, ord_ in _dated_idx:
        if final[i] <= 0:
            continue
        age = today_ord - ord_
        if 0 <= age <= 14:
            final[i] += 0.05 * (1 - age / 14)
    # Country ke hisab se alag hissa: India / Pakistan / Saudi / World
    country_words = {
        "india": ["india", "indian", ".in/", "hindi", "bollywood",
                  "delhi", "mumbai", "bharat"],
        "pakistan": ["pakistan", "pakistani", ".pk/", "urdu",
                     "lahore", "karachi"],
        "saudi": ["saudi", "riyadh", "jeddah", "makkah", "madinah",
                  ".sa/", "khafji", "dammam"],
    }
    wanted = country if country in country_words else ""
    if not wanted:
        ql = q.lower()
        for name, words in country_words.items():
            if any(w in ql for w in words):
                wanted = name
                break
    if wanted:
        words = country_words[wanted]
        for i in np.nonzero(final > 0)[0]:
            if any(w in _doc_hay[i] for w in words):
                final[i] += 0.25
    # Brain boost: intent category ki site upar, sawal par guide/Wikipedia,
    # site-naam wala shabd host se mile to asal site upar.
    # Sirf unhi par jo pehle se match kar rahe hain (final > 0),
    # taaki bekaar results upar na aayen.
    if brain["intents"] or brain["corrected_query"]:
        qtokens = set(brain["corrected_tokens"])
        for i in np.nonzero(final > 0)[0]:
            host = _doc_host[i]
            hay = _doc_hay[i]
            boost = 0.0
            for h in brain["boost_hosts"]:
                if h in host or h in _doc_url_lower[i]:
                    boost += 0.45
                    break
            kw_hits = sum(1 for k in brain["boost_kw"] if k in hay)
            boost += min(kw_hits * 0.12, 0.36)
            stem = _doc_stem[i]
            if stem in qtokens and len(stem) >= 4 \
                    and stem not in _GENERIC_STEMS:
                boost += 0.9
            first_tok = _doc_title_first[i]
            if _doc_is_site[i] and first_tok \
                    and first_tok in qtokens and len(first_tok) >= 4:
                boost += 0.4
            if brain["is_question"] and _doc_is_guide[i]:
                boost += 0.3
            if "wikipedia.org" in host and qtokens and \
                    qtokens <= _doc_title_tokens[i]:
                boost += 0.25
            if _doc_bad[i]:
                boost -= 1.0
            final[i] += boost
    # Sirf "game" / "cricket game" par entity page (Game of Thrones)
    # upar na aaye; asal game website hi upar rahen.
    if "game" in brain["intents"] and not _known_entity(
            brain["corrected_query"] or q.strip().lower()):
        for i in np.nonzero(final > 0)[0]:
            _tl = _doc_title_lower[int(i)]
            if any(_tl.startswith(_en + " -") or _tl == _en
                   for _en in _KNOWN_ENTITIES):
                final[i] -= 1.2
    # Phrase match: multi-word naam poora mile to wahi page upar.
    # "game of thrones" par TV series wala page, sirf "game" shabd
    # wale game-website page nahi.
    _phrase = re.sub(r"\s+", " ",
                     (brain["corrected_query"] or q).strip().lower())
    _phrase_tokens = [t for t in tokenize(_phrase) if t not in stop]
    if len(_phrase_tokens) >= 2 and len(_phrase) >= 5:
        _ptset = set(_phrase_tokens)
        for i in np.nonzero(final > 0)[0]:
            _title_l = _doc_title_lower[int(i)]
            if _phrase in _title_l:
                final[i] += 2.2
            elif _ptset <= _doc_title_tokens[i]:
                final[i] += 0.7
            elif _phrase in _doc_phrase_hay[i]:
                final[i] += 0.8
    # Halka semantic model (Model2Vec) boost; na chale to purana
    # light char-vector boost fallback hai.
    try:
        if not _semantic_boost(final, search_q, bm25_scores):
            _light_vector_boost(final, search_q, bm25_scores)
    except Exception:
        try:
            _light_vector_boost(final, search_q, bm25_scores)
        except Exception:
            pass
    # Dedupe (www / trailing-slash wale duplicate) ke baad bhi
    # limit bharne ke liye kuch extra candidates lo
    # diversity ke liye pool bada: ek host ke 2 ke baad doosre host milein
    # Pool bada rakho: ek host (Wikipedia/BBC) top par bhara ho to
    # domain-diversity cap ko doosre host milne chahiye, warna cap
    # lag hi nahi pata.
    # Step B (user code 2026-12-20): 35,000+ scores ko poora sort
    # karne ke bajaye sirf Top-K partition karein (6x faster).
    # Deviation: user ka k = max(limit*3, limit+20) yahan chhota
    # padta — neeche dedupe + domain-diversity + recommend ko
    # bada pool chahiye (purana pool max(limit*60, limit+600)),
    # warna ek host ke duplicate top bhar dete aur asli results
    # kat jate. Isliye k wahi purana pool size hai, sirf tareeqa
    # argpartition hai; candidate set aur ranking same rehti hai.
    k = min(len(final), max(limit * 60, limit + 600))
    if k > 0 and len(final) > k:
        top_unsorted = np.argpartition(final, -k)[-k:]
        order = top_unsorted[np.argsort(final[top_unsorted])[::-1]]
    else:
        order = np.argsort(final)[::-1][:k]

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
        title, snippet = _doc_card(int(i), roman_query)
        results.append({
            "title": title,
            "url": d["url"],
            "snippet": snippet,
            "score": round(float(final[i]), 4),
            "own": True,
        })
    # Upstash live pages bhi search me (dedupe by normalized url,
    # taaki trello.com aur trello.com/ dono na dikhen)
    ql = q.lower()
    uniq_tokens = list(dict.fromkeys(expanded_tokens))
    corrected_set = set(brain["corrected_tokens"])
    get_live_processed()
    _live_results = []
    for v in _live_candidates(uniq_tokens,
                              qdomain[0] if qdomain else ""):
        hay = v["hay"]
        title_lower = v["title_lower"]
        score = 0
        for t in uniq_tokens:
            if t in hay:
                score += 2 if t in title_lower else 1
                # Partial word: "hosp" -> hospital (startswith boost)
                if len(t) >= 3 and t not in v["hay_words"] and \
                        any(w.startswith(t) for w in v["hay_words"]):
                    score += 1.5
                if score >= 14:
                    score = 14
                    break
        if ql in title_lower:
            score += 5
        if len(_phrase_tokens) >= 2:
            if _phrase in title_lower:
                score += 30
            elif _phrase in hay:
                score += 12
        if qdomain and v["host"] == qdomain[0]:
            score += 60 if v["path"].rstrip("/") == \
                qdomain[1].rstrip("/") else 30
        if score > 0 and brain["intents"]:
            if any(h in v["host"] for h in brain["boost_hosts"]):
                score += 8
            score += min(sum(1 for k in brain["boost_kw"]
                             if k in hay) * 2, 6)
            if v["stem"] in corrected_set \
                    and v["stem"] not in _GENERIC_STEMS:
                score += 10
        if score > 0:
            _live_results.append({"title": v["title"],
                                  "url": v["url"],
                                  "snippet": v["snippet"][:220],
                                  "score": round(0.3 + score * 0.05, 4),
                                  "own": True,
                                  "_key": v["norm_key"]})
    # Live duplicates pehle hatao, phir sirf utne rakho jitne
    # final limit me aa sakte hain (static dedupe ke baad bhi
    # exact top-limit bache, isliye cap = limit + static + 50)
    _live_best: dict = {}
    for r in _live_results:
        _k = r["_key"]
        _old = _live_best.get(_k)
        if _old is None or (r["score"], ) > (_old["score"], ) or \
                (r["score"] == _old["score"]
                 and r["url"] < _old["url"]):
            _live_best[_k] = r
    _live_list = sorted(_live_best.values(),
                        key=lambda r: (-r["score"], r["url"]))
    _cap = limit + len(results) + 50
    for r in _live_list[:_cap]:
        del r["_key"]
        results.append(r)
    results.sort(key=lambda r: (-r["score"], r["url"]))
    deduped, seen_keys = [], set()
    for r in results:
        key = _norm_url_key(r["url"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(r)
    # Betting/spam guide page kabhi result me na aaye
    deduped = [r for r in deduped
               if "1win" not in (r["url"] + r["title"]).lower()]
    # Domain query (trello.com): sirf wahi site / usi naam wale page,
    # 'com' token se aaye shaadi.com/fast.com jaise bekaar result hatao
    if qdomain:
        _lbl = qdomain[0].split(".")[0]
        deduped = [r for r in deduped
                   if _host_path(r["url"])[0] == qdomain[0]
                   or _lbl in r["title"].lower()
                   or _lbl in _host_path(r["url"])[0]]
        if not any(_host_path(r["url"])[0] == qdomain[0]
                   for r in deduped):
            deduped.insert(0, {"title": qdomain[0],
                               "url": "https://" + qdomain[0] + qdomain[1],
                               "snippet": qdomain[0] + " - direct website kholo.",
                               "score": 999.0, "own": True})
    # Ek-shabd topic (cricket) par Wikipedia ke anjaan khiladi/person
    # page upar na aayein: "(Pakistani cricketer)" wale title neeche
    if len(tokens) == 1:
        for r in deduped:
            if "wikipedia.org" in r["url"] and "(" in r["title"]:
                r["score"] = round(r["score"] - 0.8, 4)
        deduped.sort(key=lambda r: (-r["score"], r["url"]))
    _boosted = _apply_click_boosts(deduped, q, _boosts_ready())
    deduped = _apply_official_topic_ranking(deduped, brain)
    deduped = _apply_exact_entity_ranking(deduped, q, brain)
    deduped = _near_me_subject_filter(deduped, brain)
    merged_results = dedupe_and_cap_domain_results(
        deduped,
        query=q,
        default_cap=3,
        brand_cap=4
    )
    for r in merged_results:
        # NEXA INDEX badge = page apne index me hai. Trusted-suffix
        # whitelist se badge hat raha tha (facebook/ilovepdf/chatgpt
        # apne index me hote hue bhi badge gayab). Sirf lookalike/
        # IP/bina-host wale par badge roko, baaki own par badge pakka.
        _u = urlparse(str(r.get("url", "")).strip())
        _h = (_u.hostname or "").lower().removeprefix("www.")
        try:
            ipaddress.ip_address(_h); _bad = True
        except ValueError:
            _bad = (not _h or "." not in _h
                    or is_lookalike_typo_host(_h)
                    or _u.scheme not in ("http", "https"))
        r["own"] = bool(r.get("own")) and not _bad
    results = _apply_recommend(_domain_diversity(merged_results, q), brain, limit)
    # Near-me: sabse upar Google Maps result — touch karte hi Maps
    # khule (app https maps link ko Maps/web me kholta hai, geo bhi
    # external hai). Server-side hai, naya version nahi chahiye.
    if "near_me" in brain.get("intents", []):
        import urllib.parse as _up2
        _term, _filt, _cat2 = _normalize_place_query(q)
        _mq = (_term or q.strip()) + " near me"
        _murl = ("https://www.google.com/maps/search/?api=1&query=" +
                 _up2.quote_plus(_mq))
        _hing = any(w in q.lower() for w in
                    ("paas", "nazdeek", "dukaan", "medical"))
        _maps_res = {
            "title": ("Google Maps me paas ki list dekho" if _hing
                      else "See nearby places on Google Maps"),
            "url": _murl,
            "snippet": ("Touch karo — Google Maps me paas ki jagah, "
                        "distance aur directions milenge." if _hing
                        else "Tap to open Google Maps with nearby "
                             "places, distance and directions."),
            "score": 999.0, "own": True}
        results = [_maps_res] + [r for r in results
                                 if _site_dedupe_key(r["url"]) !=
                                 _site_dedupe_key(_murl)][:limit - 1]
    related = list(brain["related"])
    if len(related) < 6 and len(q.split()) <= 3:
        for s_ in suggest_queries(q, 10):
            if s_.lower() != q.strip().lower() and s_ not in related:
                related.append(s_)
            if len(related) >= 8:
                break
    return {"query": q, "count": len(results), "results": results,
            "corrected_query": brain["corrected_query"],
            "intent": brain["intents"],
            "fresh": _is_fresh_query(q),
            "click_boosted": _boosted,
            "related": related[:8]}


AI_CACHE: dict = {}
_AI_CACHE_TTL = 6 * 3600          # 6 ghante tak jawab yaad rakho
_AI_CACHE_MAX = 2000
import threading as _threading
import time as _time

# Gemini se persistent connection pool: har baar naya TLS handshake nahi,
# isse har AI jawab tez aata hai.
_gemini_pool: list = []
_gemini_pool_lock = _threading.Lock()


def _gemini_post(model: str, body: bytes, key: str, timeout: int = 7):
    import http.client
    path = "/v1beta/models/" + model + ":generateContent"
    headers = {"x-goog-api-key": key,
               "Content-Type": "application/json",
               "User-Agent": "NexaSearch/1.0"}
    last_exc = None
    for _attempt in range(2):
        with _gemini_pool_lock:
            conn = _gemini_pool.pop() if _gemini_pool else None
        if conn is None:
            conn = http.client.HTTPSConnection(
                "generativelanguage.googleapis.com", timeout=timeout)
        try:
            if conn.sock is not None:
                conn.sock.settimeout(timeout)
            conn.request("POST", path, body=body, headers=headers)
            res = conn.getresponse()
            data = res.read()
            if res.status != 200:
                raise RuntimeError(
                    "HTTP %s: %s" % (res.status, data[:160].decode(
                        "utf-8", "replace")))
            with _gemini_pool_lock:
                if len(_gemini_pool) < 4:
                    _gemini_pool.append(conn)
                else:
                    conn.close()
            return json.loads(data.decode())
        except Exception as e:      # purana connection toota ho to naya banao
            last_exc = e
            try:
                conn.close()
            except Exception:
                pass
    raise last_exc


def _ai_cache_key(q: str, lang: str) -> str:
    # Group C84: + # . matlab badalte hain (C++ aur C alag
    # sawal) — key me rakho, warna purana jawab chipak jata tha.
    norm = q.lower().replace("c++", " cplusplus ").replace(
        "c#", " csharp ").replace(".net", " dotnet ")
    norm = re.sub(r"[^a-z0-9\u0600-\u06ff\u0900-\u097f+#. ]+", " ",
                  norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm + "|" + lang + "|next2"


_HINGLISH_WORDS = {
    "hai", "hain", "kya", "kaise", "kese", "kyun", "kyu", "kab",
    "kahan", "kaha", "kitna", "kitne", "kitni", "mujhe", "mera",
    "meri", "tumhara", "tumhari", "aapka", "apka", "chahiye",
    "banana", "banao", "karna", "karo", "batao", "wala", "wali",
    "kaun", "kon", "kisne", "naam", "aaj", "kal", "abhi", "baje",
    "tarikh", "din", "samay", "waqt", "theek", "accha", "sahi",
    "ka", "ki", "ke", "aur", "bhi", "nahi", "hota", "hoti",
    "kamana", "kamao", "lena", "sikhna", "seekhna", "sikna",
    "banani", "chaye", "chahye", "kaisa", "kaisi", "mujko", "mere",
    "ko", "badlo", "badal", "tasveer",
}


URDU_SPECIFIC_CHARS = set("\u0679\u0688\u0691\u06BA\u06C1\u06BE\u06D2\u06D3\u067E\u0686\u0698\u06AF")
URDU_WORDS = {
    "کیا", "کیسے", "کیوں", "کب", "کہاں", "کون", "ہے", "ہیں",
    "تھا", "تھی", "تھے", "اور", "میں", "مجھے", "بتائیں", "سمجھائیں",
    "موسم", "وقت", "نہیں", "ہاں", "اچھا", "پاکستان", "اردو"
}
STRICT_HINGLISH_WORDS = {
    "kya", "kaise", "kyun", "kyu", "kyon", "kab", "kahan", "kaun",
    "hai", "hain", "mein", "mausam", "samay", "waqt", "mujhe", "chahiye",
    "karo", "karna", "batao", "btao", "bataiye", "samjhao", "samjhaiye",
    "kitna", "kitni", "kaisa", "kaisi", "kyunki", "lekin", "agar",
    "nahi", "nhi", "haan", "zaroor", "kripya", "shukriya", "bhaiya", "dost"
}

def detect_ai_lang(q: str, client_lang: str = "en") -> str:
    text = (q or "").strip()
    low = text.lower()
    if re.search(r"\b(in\s+english|english\s+me|english\s+mein)\b", low):
        return "en"
    if re.search(r"\b(in\s+hindi|hindi\s+mein|hindi\s+me)\b", low):
        return "hi"
    if re.search(r"\b(in\s+urdu|urdu\s+mein|urdu\s+me)\b", low):
        return "ur"
    if re.search(r"\b(in\s+arabic|arabic\s+mein|arabic\s+me)\b", low):
        return "ar"
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    if any(ch in URDU_SPECIFIC_CHARS for ch in text):
        return "ur"
    ar_tokens = re.findall(r"[\u0600-\u06FF]+", text)
    if ar_tokens:
        if any(tok in URDU_WORDS for tok in ar_tokens):
            return "ur"
        return "ar"
    latin_tokens = re.findall(r"[a-z]+", low)
    if any(tok in STRICT_HINGLISH_WORDS for tok in latin_tokens):
        return "hinglish"
    if len(latin_tokens) >= 2:
        return "en"
    return client_lang if client_lang in ("en", "hi", "ur", "ar", "hinglish") else "en"

def _detect_ai_lang(q: str, lang: str) -> str:
    return detect_ai_lang(q, lang)

def ai_language_instruction(lang_code: str) -> str:
    if lang_code == "ur":
        return "Reply strictly in natural Urdu (Nastaliq Urdu script, NOT Arabic). Keep it clear and helpful."
    if lang_code == "ar":
        return "Reply strictly in Modern Standard Arabic (العربية). Do not reply in Urdu or English."
    if lang_code == "hi":
        return "Reply strictly in natural Hindi (Devanagari script)."
    if lang_code == "hinglish":
        return "Reply in natural conversational Hinglish (Hindi written in English/Roman script)."
    return "Reply strictly in clear, natural English."

_STUDENT_RE = re.compile(
    r"(\bclass\s*(?:\d{1,2}|one|two|three|four|five|six|seven|eight|"
    r"nine|ten|eleven|twelve)\b|\b(?:chapter|lesson|homework|exam|"
    r"exams|test paper|question paper|syllabus|textbook|book question|"
    r"school|college|student|students|teacher|study|studies|education|"
    r"definition|define|formula|theorem|law of|first law|second law|"
    r"third law|photosynthesis|quadratic|algebra|geometry|trigonometry|"
    r"physics|chemistry|biology|mathematics|maths|math|history|"
    r"geography|civics|grammar|essay|paragraph|summary of|explain|"
    r"difference between|advantages and disadvantages|"
    r"important points|notes)\b|"
    r"\b(?:padhai|kitab|kitaab|pariksha|pariksha|prashn|prashna|sawal|"
    r"paribhasha|vyakhya|samjhao|samjha do|batao.{0,20}(?:class|chapter)|"
    r"class\s*\d+\s*(?:ka|ki|ke)|chapter\s*\d+)\b|"
    r"(?:कक्षा|अध्याय|परीक्षा|गृहकार्य|किताब|पुस्तक|परिभाषा|व्याख्या|"
    r"समझाओ|शिक्षा|गणित|विज्ञान|इतिहास|भूगोल|सूत्र|प्रश्न)|"
    r"(?:طالب|طلاب|مدرسة|كتاب|فصل|امتحان|واجب|تعليم|تعريف|اشرح|"
    r"رياضيات|علوم|تاريخ|جغرافيا|قانون|معادلة))", re.I)

_EDU_TRUSTED = ("wikipedia.org", "ncert.nic.in", "diksha.gov.in",
                "education.gov.in", "khanacademy.org", "byjus.com",
                "vedantu.com", "toppr.com", "geeksforgeeks.org",
                "britannica.com", "gov.in", ".edu", "cbse.gov.in",
                "nios.ac.in", "swayam.gov.in")
_EDU_STOP = {"what", "is", "the", "a", "an", "of", "in", "on", "for",
             "class", "chapter", "explain", "define", "definition",
             "kya", "hai", "ka", "ki", "ke", "batao", "samjhao",
             "first", "second", "third", "law", "formula", "maths",
             "math", "history", "education"}


def _is_student_query(q: str) -> bool:
    return bool(_STUDENT_RE.search(q or ""))


def _education_sources(q: str, results: list) -> list:
    """Student sawal par sirf topic se milte sources; galat source
    (Newton par bank/football) jawab ke neeche nahi dikhega."""
    words = [w for w in re.findall(r"[a-z]{3,}", q.lower())
             if w not in _EDU_STOP]
    scored = []
    for r in results:
        title_url = (r.get("title", "") + " " + r.get("url", "")).lower()
        if "(name)" in title_url or "disambiguation" in title_url:
            continue
        hay = (title_url + " " + r.get("snippet", "")).lower()
        hits = sum(1 for w in words if w in hay)
        title_hits = sum(1 for w in words if w in title_url)
        trusted = any(d in r.get("url", "") for d in _EDU_TRUSTED)
        # Education jaise aam topic par trusted education source chalega,
        # warna topic title/url me ya snippet me 2 jagah milna zaroori hai.
        if words and title_hits == 0 and hits < 2:
            continue
        if hits == 0 and not (trusted and not words):
            continue
        scored.append((hits + (2 if trusted else 0), r))
    scored.sort(key=lambda x: -x[0])
    return [r for _, r in scored[:3]]


_STUDENT_FORMAT = (
    "This is a student/book question. Answer like a good teacher in "
    "SIMPLE language matching the question's language and class level "
    "if mentioned. Use short headings in that same language: "
    "1) Definition/meaning in 1-2 lines, 2) Explanation in numbered "
    "points or steps, 3) One easy Example, 4) Exam important points "
    "(2-3 bullets). Include the Formula/equation only if relevant. "
    "Keep it clear for copying into a notebook, about 150-250 words. "
    "Do not mention sources. ")


def _safe_calc(expr: str):
    """Sirf number aur + - * / ( ) % ^ wala hisaab, surakshit tareeqe se."""
    import ast
    import operator
    ops = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Mod: operator.mod, ast.Pow: operator.pow,
           ast.USub: operator.neg, ast.UAdd: operator.pos}

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(
                node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 12:
                raise ValueError("pow too big")
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.operand))
        raise ValueError("bad expr")

    return ev(ast.parse(expr.replace("^", "**"), mode="eval"))


# ---- Calculator fast path: maths sawal turant, bina AI service ----
# "80x9", "80 guna 9 kitna hoga", "15% of 200", "(25+5)*4", "sqrt 144"
# Poora sawal expression bane tabhi chalega: "5g phone", "iphone 15
# price", date aur model number calculator nahi banenge.
_CALC_FILLER = [
    r"what is", r"calculate", r"solve", r"find", r"jawab(?:\s+do)?",
    r"hisaab(?:\s+karo)?", r"hisab(?:\s+karo)?",
    r"kitna\s+(?:hoga|hota\s+hai|aayega|banta\s+hai|hai)?",
    r"kitne\s+(?:honge|hote\s+hain|aayenge)?",
    r"maths?\s+(?:question|sawal)?", r"please", r"batao", r"bataiye",
    r"equals?", r"barabar",
]
_CALC_WORD_OPS = [
    (r"divided\s+by|divide|bhaag|bhag|भाग", "/"),
    (r"multiplied\s+by|multiply|times|guna|gunna|गुणा", "*"),
    (r"plus|jod|जोड़|जोड", "+"),
    (r"minus|ghata|घटाओ|घटा", "-"),
    (r"ki\s+power|power|घात", "^"),
    (r"pratishat|percent|प्रतिशत", "%"),
]


def _fmt_num(v):
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return str(int(v))
    return ("%.10g" % v)


def _calc_answer(q: str):
    """Expression samjhe to {expr, result, step} warna None."""
    t = (q or "").strip().lower().strip("?.! ")
    if not t or len(t) > 120:
        return None
    # Devanagari/Arabic ank -> English ank
    for i in range(10):
        t = t.replace(chr(0x966 + i), str(i)).replace(
            chr(0x660 + i), str(i))
    # Date calculator nahi hai: 23/12/2026, 23-12-2026
    if re.fullmatch(r"\d{1,2}[/\-.]\d{1,2}[/\-.](?:19|20)\d{2}", t):
        return None
    t = t.replace(",", "")  # 1,000 -> 1000
    t = (t.replace("\u00d7", "*").replace("\u2715", "*")
           .replace("\u2716", "*").replace("\u00f7", "/")
           .replace("\u2212", "-").replace("\u2013", "-")
           .replace("\u221a", " sqrt "))
    for f in _CALC_FILLER:
        t = re.sub(r"(?:^|\s)" + f + r"(?=\s|$)", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" =")
    # Percent: "15% of 200", "200 ka 15%", "200 ka 15 percent"
    m = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*(?:%|percent|pratishat)\s*"
        r"(?:of|ka|ki)\s*(\d+(?:\.\d+)?)", t)
    if not m:
        m2 = re.fullmatch(
            r"(\d+(?:\.\d+)?)\s+(?:ka|ki)\s+"
            r"(\d+(?:\.\d+)?)\s*(?:%|percent|pratishat)", t)
        if m2:
            val = float(m2.group(1)) * float(m2.group(2)) / 100.0
            return {"expr": f"{m2.group(1)} ka {m2.group(2)}%",
                    "result": _fmt_num(val),
                    "step": f"{m2.group(1)} \u00d7 {m2.group(2)} "
                            f"\u00f7 100 = {_fmt_num(val)}"}
    if m:
        val = float(m.group(1)) * float(m.group(2)) / 100.0
        return {"expr": f"{m.group(1)}% of {m.group(2)}",
                "result": _fmt_num(val),
                "step": f"{m.group(2)} \u00d7 {m.group(1)} "
                        f"\u00f7 100 = {_fmt_num(val)}"}
    # "aadha/half of 80"
    m = re.fullmatch(r"(?:half\s+of|aadha|adha)\s+"
                     r"(\d+(?:\.\d+)?)", t)
    if m:
        val = float(m.group(1)) / 2
        return {"expr": f"{m.group(1)} ka aadha",
                "result": _fmt_num(val),
                "step": f"{m.group(1)} \u00f7 2 = {_fmt_num(val)}"}
    for pat, op in _CALC_WORD_OPS:
        t = re.sub(r"(?:^|\s)(?:" + pat + r")(?=\s|$)", " " + op + " ", t)
    # sqrt / vargmul: "sqrt 144", "sqrt(144)", "144 ka vargmul"
    t = re.sub(r"(\d+(?:\.\d+)?)\s+(?:ka\s+)?"
               r"(?:vargmul|varg\s*mool|square\s*root)",
               r"sqrt(\1)", t)
    t = re.sub(r"(?:sqrt|vargmul|square\s*root)\s*"
               r"(\d+(?:\.\d+)?)", r"sqrt(\1)", t)
    # x sirf do ankon ke beech guna hai: 80x9, 80 x 9
    t = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", t)
    t = t.replace(" ", "")
    # a + b% / a - b% : percent pehle wale number ka
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([+\-])(\d+(?:\.\d+)?)%", t)
    if m:
        base, pct = float(m.group(1)), float(m.group(3))
        part = base * pct / 100.0
        val = base + part if m.group(2) == "+" else base - part
        return {"expr": f"{m.group(1)} {m.group(2)} {m.group(3)}%",
                "result": _fmt_num(val),
                "step": f"{m.group(1)} ka {m.group(3)}% = "
                        f"{_fmt_num(part)}, {m.group(1)} "
                        f"{m.group(2)} {_fmt_num(part)} = "
                        f"{_fmt_num(val)}"}
    # Baaki % matlab /100
    t = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", t)
    if not re.fullmatch(r"[0-9+\-*/().^sqrt]+", t):
        return None
    if not (re.search(r"\d\s*[-+*/^]\s*\(?\d", t)
            or "sqrt(" in t):
        return None
    if t.count("(") != t.count(")"):
        return None
    expr_py = re.sub(r"sqrt\(([^()]+)\)", r"((\1)**0.5)", t)
    if "sqrt" in expr_py:
        return None
    try:
        val = _safe_calc(expr_py)
    except ZeroDivisionError:
        return {"expr": t.replace("*", "\u00d7"),
                "result": None, "step": "zero"}
    except Exception:
        return None
    if isinstance(val, complex) or val != val or abs(val) > 1e15:
        return None
    shown = t.replace("*", "\u00d7").replace("/", "\u00f7") \
        .replace("sqrt", "\u221a")
    step = ""
    m = re.fullmatch(r"(\d+)\*(\d+)", t)
    if m:  # student step: 80x9 = 8x9x10
        a, b = int(m.group(1)), int(m.group(2))
        for big, small in ((a, b), (b, a)):
            if big >= 20 and big % 10 == 0:
                step = (f"{big // 10} \u00d7 {small} = "
                        f"{big // 10 * small}, phir \u00d7 10 = "
                        f"{_fmt_num(val)}")
                break
    m = re.fullmatch(r"\((\d+(?:\.\d+)?)([+\-*/])"
                     r"(\d+(?:\.\d+)?)\)([+\-*/])"
                     r"(\d+(?:\.\d+)?)", t)
    if m and not step:
        inner = _safe_calc(m.group(1) + m.group(2) + m.group(3))
        step = (f"Pehle bracket: {m.group(1)} {m.group(2)} "
                f"{m.group(3)} = {_fmt_num(inner)}, phir "
                f"{_fmt_num(inner)} {m.group(4).replace(chr(42),chr(215))} {m.group(5)} = "
                f"{_fmt_num(val)}")
    return {"expr": shown, "result": _fmt_num(val), "step": step}


def _calc_card(q: str):
    """Search ke upar QUICK INFO calculator card ya None."""
    c = _calc_answer(q)
    if not c or c["result"] is None:
        return None
    snip = c["step"] or f"{c['expr']} = {c['result']}"
    return {
        "title": f"{c['expr']} = {c['result']}",
        "url": "https://www.calculator.net/",
        "snippet": "QUICK INFO \u00b7 Calculator \u00b7 " + snip,
        "score": 9999, "own": True,
        "calculator": {"expression": c["expr"],
                       "result": c["result"], "step": c["step"]},
    }



_WEATHER_CACHE: dict = {}
_WMO = {0: ("Clear sky", "Saaf aasman"), 1: ("Mainly clear", "Zyada tar saaf"),
        2: ("Partly cloudy", "Thode badal"), 3: ("Overcast", "Badal chhaye hue"),
        45: ("Fog", "Dhund"), 48: ("Fog", "Dhund"),
        51: ("Light drizzle", "Halki boonda-baandi"),
        53: ("Drizzle", "Boonda-baandi"), 55: ("Drizzle", "Boonda-baandi"),
        61: ("Light rain", "Halki baarish"), 63: ("Rain", "Baarish"),
        65: ("Heavy rain", "Tez baarish"), 71: ("Light snow", "Halki barf"),
        73: ("Snow", "Barf"), 75: ("Heavy snow", "Tez barf"),
        80: ("Rain showers", "Baarish ke jhonke"),
        81: ("Rain showers", "Baarish ke jhonke"),
        82: ("Heavy showers", "Tez baarish ke jhonke"),
        95: ("Thunderstorm", "Garaj ke saath baarish"),
        96: ("Thunderstorm", "Garaj ke saath baarish"),
        99: ("Thunderstorm", "Garaj ke saath baarish")}

def _weather_answer(q: str, lang: str):
    """Mausam sawal par Open-Meteo se live jawab (free, bina key).
    Sheher na mile to Al Khafji (user wahi hai)."""
    ql = q.strip().lower()
    if not re.search(r"\b(weather|mausam|temperature|temp|"
                     r"baarish|barish|garmi|sardi|humidity)\b|"
                     r"(मौसम|तापमान|बारिश|गर्मी|सर्दी)|"
                     r"(طقس|حرارة|مطر|درجة الحرارة)", ql):
        return None
    city = re.sub(
        r"\b(weather|mausam|temperature|temp|baarish|barish|"
        r"garmi|sardi|humidity|aaj|abhi|kal|ka|ki|ke|mein|me|"
        r"mai|kaisa|kya|hai|hain|batao|bataiye|kitna|kitni|"
        r"degree|in|at|of|the|today|now|please)\b", " ", ql)
    city = _WS_RE.sub(" ", re.sub(r"[^a-z\u0900-\u097f\u0600-\u06ff ]",
                                  " ", city)).strip()
    if not city or len(city.split()) > 3:
        # Group C71: sheher na likha ho to andaza wala sheher
        # (Riyadh/Khafji) mat dikhao — sheher poochho.
        L0 = _detect_ai_lang(q, lang)
        return {"hinglish": "Kis sheher ka mausam bataun? "
                            "Sheher ka naam likho, jaise: "
                            "Delhi ka mausam.",
                "hi": "किस शहर का मौसम बताऊं? शहर का नाम "
                      "लिखें, जैसे: दिल्ली का मौसम।",
                "ar": "طقس أي مدينة؟ اكتب اسم المدينة."
                }.get(L0, "Which city's weather? Write the "
                          "city name, e.g. weather in Delhi.")
    _ck = (city, _detect_ai_lang(q, lang))
    hit = _WEATHER_CACHE.get(_ck)
    if hit and _time.time() - hit[0] < 600:
        return hit[1]
    import urllib.parse, urllib.request
    try:
        geo_url = ("https://geocoding-api.open-meteo.com/v1/search"
                   "?name=" + urllib.parse.quote(city)
                   + "&count=1&language=en&format=json")
        req = urllib.request.Request(
            geo_url, headers={"User-Agent": "NexaSearch/1.0"})
        with urllib.request.urlopen(req, timeout=5) as res:
            geo = json.loads(res.read().decode())
        place = (geo.get("results") or [None])[0]
        if not place:
            return None
        fc_url = ("https://api.open-meteo.com/v1/forecast"
                  "?latitude=" + str(place["latitude"])
                  + "&longitude=" + str(place["longitude"])
                  + "&current=temperature_2m,relative_humidity_2m,"
                    "apparent_temperature,weather_code,"
                    "wind_speed_10m"
                  + "&daily=temperature_2m_max,"
                    "temperature_2m_min,"
                    "precipitation_probability_max"
                  + "&timezone=auto&forecast_days=1")
        req = urllib.request.Request(
            fc_url, headers={"User-Agent": "NexaSearch/1.0"})
        with urllib.request.urlopen(req, timeout=5) as res:
            fc = json.loads(res.read().decode())
        cur = fc.get("current") or {}
        daily = fc.get("daily") or {}
        name = place.get("name") or city.title()
        country = place.get("country") or ""
        label = name + (", " + country if country else "")
        code = int(cur.get("weather_code") or 0)
        cond_en, cond_hi = _WMO.get(code, ("Weather", "Mausam"))
        temp = cur.get("temperature_2m")
        feels = cur.get("apparent_temperature")
        hum = cur.get("relative_humidity_2m")
        wind = cur.get("wind_speed_10m")
        hi_t = (daily.get("temperature_2m_max") or [None])[0]
        lo_t = (daily.get("temperature_2m_min") or [None])[0]
        rain = (daily.get("precipitation_probability_max")
                or [None])[0]
        L = _detect_ai_lang(q, lang)
        if L == "hinglish":
            lines = [f"{label} ka mausam: {cond_hi}, {temp}°C "
                     f"(mehsoos {feels}°C)."]
            if hi_t is not None:
                lines.append(f"Aaj zyada se zyada {hi_t}°C, kam "
                             f"se kam {lo_t}°C.")
            lines.append(f"Nami {hum}%, hawa {wind} km/h"
                         + (f", baarish ka chance {rain}%."
                            if rain is not None else "."))
        elif L == "hi":
            lines = [f"{label} का मौसम: {temp}°C "
                     f"(महसूस {feels}°C)।"]
            if hi_t is not None:
                lines.append(f"आज अधिकतम {hi_t}°C, न्यूनतम "
                             f"{lo_t}°C।")
            lines.append(f"नमी {hum}%, हवा {wind} km/h"
                         + (f", बारिश की संभावना {rain}%।"
                            if rain is not None else "।"))
        elif L in ("ar", "ur"):
            lines = [f"{label}: {temp}°C ({feels}°C)."]
            if hi_t is not None:
                lines.append(f"Max {hi_t}°C, min {lo_t}°C.")
            lines.append(f"Humidity {hum}%, wind {wind} km/h"
                         + (f", rain {rain}%."
                            if rain is not None else "."))
        else:
            lines = [f"Weather in {label}: {cond_en}, {temp}°C "
                     f"(feels like {feels}°C)."]
            if hi_t is not None:
                lines.append(f"Today's high {hi_t}°C, low "
                             f"{lo_t}°C.")
            lines.append(f"Humidity {hum}%, wind {wind} km/h"
                         + (f", rain chance {rain}%."
                            if rain is not None else "."))
        ans = "\n".join(lines)
        _WEATHER_CACHE[_ck] = (_time.time(), ans)
        return ans
    except Exception:
        pass
    # Open-Meteo rate-limit (429) ho to wttr.in fallback
    try:
        import urllib.parse, urllib.request
        req = urllib.request.Request(
            "https://wttr.in/" + urllib.parse.quote(city)
            + "?format=j1", headers={"User-Agent": "curl/8.0"})
        with urllib.request.urlopen(req, timeout=8) as res:
            data = json.loads(res.read().decode())
        cur = (data.get("current_condition") or [{}])[0]
        area = ((data.get("nearest_area") or [{}])[0]
                .get("areaName") or [{}])[0].get("value") or city
        desc = ((cur.get("weatherDesc") or [{}])[0]
                .get("value") or "")
        L = _detect_ai_lang(q, lang)
        if L == "hinglish":
            ans = (f"{area} ka mausam: {desc}, "
                   f"{cur.get('temp_C')}°C (mehsoos "
                   f"{cur.get('FeelsLikeC')}°C).\nNami "
                   f"{cur.get('humidity')}%, hawa "
                   f"{cur.get('windspeedKmph')} km/h.")
        elif L == "hi":
            ans = (f"{area} का मौसम: {cur.get('temp_C')}°C "
                   f"(महसूस {cur.get('FeelsLikeC')}°C)।\nनमी "
                   f"{cur.get('humidity')}%, हवा "
                   f"{cur.get('windspeedKmph')} km/h।")
        else:
            ans = (f"Weather in {area}: {desc}, "
                   f"{cur.get('temp_C')}°C (feels like "
                   f"{cur.get('FeelsLikeC')}°C).\nHumidity "
                   f"{cur.get('humidity')}%, wind "
                   f"{cur.get('windspeedKmph')} km/h.")
        _WEATHER_CACHE[_ck] = (_time.time(), ans)
        return ans
    except Exception:
        return None

def _instant_answer(q: str, lang: str):
    """Aam sawalon ka turant jawab, bina AI service ke (millisecond me)."""
    ql = q.strip().lower().strip("?.! ")
    L = _detect_ai_lang(q, lang)
    # Lamba text (page summary jaisa) turant-jawab par nahi:
    # page me "weather/temp" shabd aane se mausam jawab
    # summary ki jagah aa jata tha. AI ko jane do.
    if len(q.split()) > 40:
        return None
    # Photo generation: free image model ka link turant
    if _gen_detect(q) == "image":
        return _gen_image_answer(q, lang)

    # Calculator fast path: bina AI ke turant (80\u00d79 = 720)
    _calc = _calc_answer(q)
    if _calc:
        if _calc["result"] is None:
            return {"hinglish": "Zero se bhaag nahi hota.",
                    "hi": "\u0936\u0942\u0928\u094d\u092f \u0938\u0947 "
                          "\u092d\u093e\u0917 \u0928\u0939\u0940\u0902 "
                          "\u0939\u094b\u0924\u093e\u0964",
                    "ar": "\u0644\u0627 \u064a\u0645\u0643\u0646 "
                          "\u0627\u0644\u0642\u0633\u0645\u0629 "
                          "\u0639\u0644\u0649 \u0635\u0641\u0631."
                    }.get(L, "Division by zero is not possible.")
        ans = f"{_calc['expr']} = {_calc['result']}"
        if _calc["step"]:
            ans += "\n" + _calc["step"]
        return ans

    # Samay / tarikh
    if re.search(r"(what time|current time|kitne baje|samay kya|"
                 r"waqt kya|time kya|aaj ki date|aaj ki tarikh|"
                 r"today'?s date|aaj kya din|what day is today|"
                 r"आज की तारीख|आज क्या दिन|कितने बजे|الوقت|التاريخ)",
                 ql):
        try:
            from datetime import datetime
            from zoneinfo import ZoneInfo
            if re.search(r"india|bharat|delhi|mumbai|भारत", ql):
                tz, place = ZoneInfo("Asia/Kolkata"), "India"
            elif re.search(r"pakistan|karachi|lahore", ql):
                tz, place = ZoneInfo("Asia/Karachi"), "Pakistan"
            else:
                tz, place = ZoneInfo("Asia/Riyadh"), "Saudi Arabia"
            now = datetime.now(tz)
            stamp = now.strftime("%A, %d %B %Y, %I:%M %p")
            if L == "hinglish":
                return f"Abhi {place} me {stamp} hai."
            if L == "hi":
                return f"अभी {place} में {stamp} है।"
            if L == "ar":
                return f"الآن في {place}: {stamp}"
            return f"It is {stamp} in {place}."
        except Exception:
            pass

    # Mausam: Open-Meteo live, bina AI ke turant
    _wx = _weather_answer(q, lang)
    if _wx:
        return _wx

    # Currency: "1 sar to inr" par live rate turant
    _cur = _currency_card(q)
    if _cur:
        c = _cur["currency"]
        lines = [
            f"{_fmt_money(c['amount'])} {c['from_name']} = "
            f"{_fmt_money(c['result'])} {c['to_name']}",
            f"1 {c['from']} = {_fmt_money(c['rate'])} {c['to']} \u00b7 "
            f"100 {c['from']} = {_fmt_money(100 * c['rate'])} {c['to']} "
            f"\u00b7 1000 {c['from']} = "
            f"{_fmt_money(1000 * c['rate'])} {c['to']}",
        ]
        if c["updated"]:
            lines.append(f"Rate: {c['updated']}")
        return "\n".join(lines)

    # Salaam / haal-chaal
    if ql in ("hi", "hello", "hey", "assalamualaikum",
              "assalamu alaikum", "salam", "नमस्ते", "السلام عليكم"):
        return {"hinglish": "Assalamualaikum! Main NEXA AI hoon. "
                             "Kya madad karun?",
                "hi": "नमस्ते! मैं NEXA AI हूँ। क्या मदद करूँ?",
                "ar": "وعليكم السلام! أنا NEXA AI. كيف أساعدك؟"
                }.get(L, "Hello! I am NEXA AI. How can I help you?")
    if re.search(r"(how are you|kaise ho|kese ho|kaise hain|"
                 r"आप कैसे|कैसे हो|كيف حالك)", ql):
        return {"hinglish": "Main theek hoon, shukriya! Aap kaise hain?",
                "hi": "मैं ठीक हूँ, धन्यवाद! आप कैसे हैं?",
                "ar": "أنا بخير، شكراً! كيف حالك؟"
                }.get(L, "I am fine, thank you! How are you?")

    # Naam / banane wala
    if re.search(r"(your name|tumhara naam|aapka naam|apka naam|"
                 r"tera naam|तुम्हारा नाम|आपका नाम|اسمك)", ql):
        return {"hinglish": "Mera naam NEXA AI hai. Mujhe Zindagi ne "
                             "banaya hai.",
                "hi": "मेरा नाम NEXA AI है। मुझे Zindagi ने बनाया है।",
                "ar": "اسمي NEXA AI. صنّعني Zindagi."
                }.get(L, "My name is NEXA AI. I was made by Zindagi.")
    if re.search(r"(who made you|who created you|kisne banaya|"
                 r"kisne banai|creator|owner|malik kaun|"
                 r"किसने बनाया|من صنعك)", ql):
        return {"hinglish": "Mujhe Zindagi ne banaya hai. NEXA SEARCH "
                             "aur NEXA BROWSER bhi unhi ke hain.",
                "hi": "मुझे Zindagi ने बनाया है। NEXA SEARCH और "
                      "NEXA BROWSER भी उन्हीं के हैं।",
                "ar": "صنّعني Zindagi. وNEXA SEARCH وNEXA BROWSER له أيضاً."
                }.get(L, "I was made by Zindagi. NEXA SEARCH and "
                         "NEXA BROWSER are also his.")
    return None


@app.get("/currency")
def currency_route(amount: float = 1, frm: str = "SAR",
                   to: str = "INR", q: str = ""):
    """Live currency rate JSON. q do to sawal se samjhega,
    warna frm/to/amount se."""
    if q:
        parsed = _parse_currency_query(q)
        if not parsed:
            return {"ok": False, "error": "currency not understood"}
        amount, frm, to = parsed
    frm, to = frm.upper()[:3], to.upper()[:3]
    if frm not in _CURRENCIES or to not in _CURRENCIES or frm == to:
        return {"ok": False, "error": "unknown currency"}
    if amount <= 0 or amount > 1e9:
        amount = 1.0
    rate, updated = _currency_rate(frm, to)
    if not rate:
        return {"ok": False, "error": "rate unavailable"}
    return {"ok": True, "amount": amount, "from": frm, "to": to,
            "from_name": _CURRENCIES[frm][0],
            "to_name": _CURRENCIES[to][0], "rate": rate,
            "result": amount * rate, "updated": updated,
            "source": "open.er-api.com"}



# ---- General AI (Google AI jaisa): har tarah ka sawal ----
_FOLLOWUP_RE = re.compile(
    r"^(?:aur\s+(?:batao|detail)|more|continue|phir|uski|uska|uske|"
    r"iski|iska|iske|yeh|ye|woh|wo|it|its|that|this|he|she|they|"
    r"example\s+(?:do|batao)|detail\s+me|samjhao|kyun|why|"
    r"uski\s+age|uska\s+naam|kitni\s+age|age\s+kya)", re.I)

def _split_conversation(q: str):
    """App follow-up prompt bhejta hai: Conversation so far... /
    Follow-up question: X. Asal sawal X hai, baaki context.
    Pehle q[:500] se X kat jata tha -> pehla jawab repeat."""
    if "Follow-up question:" in q:
        ctx, _, fq = q.partition("Follow-up question:")
        fq = fq.split("\nAnswer only")[0].strip()
        if fq:
            return fq[:500], ctx.strip()[-1800:]
    return q[:500], ""


# ---- Samajh (Google AI/ChatGPT/Gemini jaisi): vague Hinglish,
# spelling galti, adhoora sawal, user ka asal goal ----
# NOTE: naam _SPELL_FIX mat rakho - wo upar wali badi search alias
# list (insta->instagram, fb->facebook) ko mita deta tha, isliye
# "insta" par Instagram upar nahi aata tha (2026-12-26 fix).
_AI_SPELL_FIX = {
    "englsh": "english", "englis": "english", "sikna": "sikhna",
    "seekna": "sikhna", "chaye": "chahiye", "chahye": "chahiye",
    "mujko": "mujhe", "kese": "kaise", "kaisa": "kaisa",
    "pesa": "paisa", "pise": "paise", "kamna": "kamana",
    "rezume": "resume", "resum": "resume", "mobail": "mobile",
    "fom": "form", "sarkri": "sarkari", "nokri": "naukri",
    "padayi": "padhai", "likhna": "likhna", "batao": "batao",
    "vedio": "video", "photoo": "photo", "traveling": "travelling",
}
_GOAL_RULES = [
    ("paisa_kaam", r"paisa|paise|kamana|kamao|earning|earn|naukri|job|rozgar|business|online kaam|freelanc"),
    ("shopping", r"phone lena|mobile lena|khareed|kharid|buy|budget|shopping|sasta|best phone|best mobile|laptop lena"),
    ("language_learn", r"english sikh|english seekh|english bolna|spoken english|arabic sikh|hindi sikh|language sikh"),
    ("resume", r"resume|cv banana|curriculum"),
    ("travel", r"travel|ghumna|trip|visa|flight|hotel|yatra|safar|ticket"),
    ("logo_brand", r"logo|brand|nexa kaisa|nexa kya|nexa ai kaisa"),
    ("padhai", r"padhai|exam|class|school|college|student|homework|chapter"),
    ("coding", r"code|coding|python|java|javascript|kotlin|app banana|website banana"),
    ("writing", r"essay|letter|application|story|nibandh|likho|likhna"),
    ("translation", r"translate|tarjuma|anuvad|matlab kya|meaning"),
    ("photo_file", r"photo|image|pdf|file|document"),
]
def _ai_goal(q: str) -> str:
    ql = " ".join(_AI_SPELL_FIX.get(w, w) for w in q.lower().split())
    for name, pat in _GOAL_RULES:
        if re.search(pat, ql):
            return name
    return ""

def _lang_override(q: str) -> str:
    """User bole 'Hindi me likho' to jawab usi language me,
    sawal kisi bhi language me ho. Roman Hindi alag pehchano."""
    ql = q.lower()
    if re.search(r"roman urdu\s*(me|mein|mai)?\s*(likho|batao|jawab|bolo|do)?", ql):
        return "Roman Urdu (Urdu in English letters only)"
    if re.search(r"(roman hindi|hinglish|hindi english|hindi wali english)"
                 r"\s*(me|mein|mai)?\s*(likho|batao|jawab|bolo|do)?", ql):
        return "Roman Hindi (Hindi in English letters only)"
    if re.search(r"(hindi|हिंदी|हिन्दी)\s*(me|mein|mai|में)?\s*"
                 r"(likho|batao|jawab|bolo|do|likh|bata)", ql) or \
       re.search(r"(likho|batao|jawab do)\s+hindi", ql) or \
       "हिंदी में" in q or "हिन्दी में" in q:
        return "Hindi in Devanagari script only"
    if re.search(r"(english|angrezi)\s*(me|mein|mai)?\s*"
                 r"(likho|batao|jawab|bolo|do|likh|bata)", ql) or \
       re.search(r"(answer|reply|write)\s+in\s+english", ql):
        return "English only"
    if re.search(r"(arabic|arabi|العربية)\s*(me|mein|mai)?\s*"
                 r"(likho|batao|jawab|bolo|do)?", ql) and \
       re.search(r"likho|batao|jawab|bolo|me\b|mein", ql):
        return "Arabic only"
    if re.search(r"(urdu)\s*(me|mein|mai)?\s*"
                 r"(likho|batao|jawab|bolo|do)", ql):
        return "Urdu script only"
    return ""

_UNDERSTAND = (
    "UNDERSTAND THE USER like Google AI/ChatGPT/Gemini: the question "
    "may be vague, incomplete, Hinglish, or have spelling mistakes "
    "(englsh=sikhna type). Infer the real goal and answer that goal "
    "directly - do NOT refuse, do NOT ask clarifying questions first. "
    "NEVER give a bare refusal or 'I cannot help' for normal "
    "questions: always give the best helpful answer, a practical "
    "alternative, or the closest useful information. Only for "
    "clearly illegal/harmful requests refuse that part briefly "
    "and offer a safe legal alternative in the same reply. "
    "If information is missing, answer with what is known and "
    "say what to check, instead of refusing. "
    "Give a practical answer: main answer first, then clear steps / "
    "options the user can act on TODAY, and end with ONE useful next "
    "step or one short question only if a missing detail truly "
    "changes the answer (e.g. exact budget, city, class). Never "
    "invent prices, scores or current facts; give ranges/criteria "
    "and say check current price. For earning: honest legal ways, "
    "no get-rich-quick, first small step. For shopping with low "
    "budget: what to prioritise, what to avoid, how to choose, ask "
    "budget at end. For language learning: daily plan. For resume: "
    "ready format + ask name/education/experience at end so you can "
    "fill it. For NEXA logo/brand: NEXA BROWSER/SEARCH by Zindagi, "
    "purple N-arrow logo, modern premium tech look - do not confuse "
    "with other companies named Nexa. FORMAT: start structured "
    "answers ChatGPT-style: '# \u2726 ' sparkle big main headline, short "
    "numbered sub-headings on their own line like '1. Face' / "
    "'2. Fashion' (number, dot, 1-4 words, no full stop at end), "
    "under each sub-heading '- ' bullet points (app shows them "
    "as hollow circle indented bullets), **bold** for key words, "
    "`code` for code/commands; one blank line between "
    "sections, never wall of text; plain clean, no tables "
    "unless asked. LANGUAGE: answer in the question's language/"
    "script; explicit instruction (Hindi me likho, Urdu me, "
    "English me, Hindi wali English) overrides - never force "
    "Hinglish on English/Devanagari/Urdu/Arabic questions. "
    "At the very end of EVERY answer add one line exactly: "
    "'[NEXT] <follow-up 1> | <follow-up 2> | <follow-up 3>' - "
    "3 short natural follow-up questions the user can tap next, "
    "in the SAME language/script as the answer, specific to "
    "this topic (not generic), each under 8 words, no numbering. "
    "This [NEXT] line is for buttons only. ")

_ISLAMIC_RE = re.compile(
    r"\b(islam|islamic|muslim|quran|qur'?an|hadith|hadees|sunnah|"
    r"namaz|namaaz|salah|salat|dua|duaa|azaan|azan|adhan|ramadan|"
    r"ramzan|roza|rozay|iftar|sehri|suhoor|eid|zakat|zakaat|sadqa|"
    r"sadaqah|hajj|umrah|masjid|imam|mufti|fatwa|fiqh|madhab|"
    r"seerat|seerah|prophet muhammad|rasool|rasul|nabi|allah|"
    r"deen|iman|tawhid|shirk|halal|haram|wudu|ghusl|tayammum|"
    r"jummah|jumu'?ah|taraweeh|laylatul|shab e|muharram|ashura|"
    r"kalima|kalimah|shahada|surah|ayah|ayat|tafseer|tafsir|"
    r"bukhari|muslim sharif|tirmidhi|abu dawud|ibn majah|"
    r"nasai|riyad|hisnul|qibla|kaaba|makkah|madina|madinah)\b|"
    r"(इस्लाम|कुरान|हदीस|नमाज़|नमाज|दुआ|रमज़ान|रोज़ा|ज़कात|हज|"
    r"मस्जिद|अल्लाह|नबी|सूरह|आयत|फ़तवा|ईद)|"
    r"(الإسلام|القرآن|الحديث|الصلاة|الدعاء|رمضان|الزكاة|الحج|"
    r"المسجد|الله|النبي|سورة|آية|فتوى)|"
    r"(اسلام|قرآن|حدیث|نماز|دعا|رمضان|زکوٰۃ|حج|مسجد|اللہ|نبی|سورہ|آیت|فتویٰ)",
    re.I)

_ISLAMIC_KNOWLEDGE = (
    "ISLAMIC KNOWLEDGE (Quran, Hadith, namaz/salah, dua, "
    "Ramadan/roza, zakat, Hajj/Umrah, seerah and Islamic history, "
    "fiqh basics, akhlaq): answer respectfully and accurately "
    "from mainstream Islamic sources. Always add peace/blessing "
    "after Prophet Muhammad's name (\u0635\u0644\u0649 \u0627\u0644\u0644\u0647 \u0639\u0644\u064a\u0647 \u0648\u0633\u0644\u0645 or SAW in Roman text). "
    "Cite the source when known: Quran as Surah name + chapter:verse "
    "(e.g. Surah Al-Baqarah 2:183); Hadith as collection name + "
    "number ONLY if you are confident of the exact number "
    "(e.g. Sahih al-Bukhari 1) - if unsure of the number, name "
    "only the collection/book, NEVER invent a verse, hadith "
    "number, Arabic text or quotation. Quote Arabic only when "
    "certain it is exact; otherwise give transliteration + "
    "meaning and say check Quran.com/Sunnah.com for exact text. "
    "For dua: give Arabic if certain, Roman transliteration, "
    "meaning, and when/why it is read, with its source. For "
    "namaz/wudu/roza/zakat: clear step-by-step practical method; "
    "zakat nisab amounts change with gold/silver price - give "
    "the method and say verify today's rate. Fiqh differences "
    "between madhhabs (Hanafi/Shafi'i/Maliki/Hanbali) and "
    "scholarly opinions: present them neutrally and respectfully, "
    "no sectarian hate, no takfir, never declare a group "
    "non-Muslim. For personal fatwa-type questions (talaq, "
    "inheritance shares, halal/haram of a specific case, "
    "medical/financial ruling): explain the general ruling with "
    "evidence, then clearly advise confirming with a qualified "
    "local scholar/mufti for their exact situation - you are "
    "not a mufti. Islamic history/seerah: give dates/events "
    "carefully, say 'approximately' when historians differ. "
    "Answer in the question's language/script (Roman Hindi "
    "question -> Roman Hindi answer). About 120-250 words "
    "unless a full dua/method needs more. ")

_ELECTRICAL_RE = re.compile(
    r"\b(electrician|electrical|electric|wiring|wire|motor|"
    r"generator|inverter|transformer|voltage|current|ampere|"
    r"watt|kilowatt|\bkwh\b|unit bijli|bijli|mcb|rccb|elcb|"
    r"fuse|switchboard|socket|plug|earthing|grounding|phase|"
    r"neutral|three phase|single phase|star delta|contactor|"
    r"relay|capacitor|resistor|circuit|short circuit|overload|"
    r"multimeter|clamp meter|megger|insulation|conduit|cable size|"
    r"load calculation|power factor|ohm|resistance|induction motor|"
    r"starter|dolly starter|vfd|servo|plc|panel board|db box|"
    r"distribution board|house wiring|fan regulator|ceiling fan|"
    r"tubelight|led bulb|battery|ups|solar panel|earthing pit|"
    r"bijli ka kaam|bijli wala|mistri bijli)\b|"
    r"(बिजली|वायरिंग|मोटर|वोल्टेज|करंट|फ्यूज|अर्थिंग|इन्वर्टर|"
    r"जनरेटर|ट्रांसफार्मर|इलेक्ट्रिशियन)|"
    r"(كهرباء|كهربائي|محرك|أسلاك|جهد|تيار)",
    re.I)

_ELECTRICAL_KNOWLEDGE = (
    "ELECTRICAL ENGINEER / ELECTRICIAN KNOWLEDGE (house wiring, "
    "motors, generators, inverters, transformers, formulas, "
    "tools, fault finding): answer like an experienced "
    "electrician teacher, practical and step-by-step. Give "
    "formulas with units and a worked example when useful: "
    "V=IR, P=VI, single-phase P=VIxPF, three-phase "
    "P=1.732xVxIxPF, kWh=units, wire/cable size by load and "
    "distance, MCB/RCCB rating selection, motor HP to kW/amps. "
    "Use Hindi/English mixed terms the way Indian/Pakistani/"
    "Saudi electricians speak (bijli, taar, switch board, "
    "phase, neutral, earthing) when the question is Roman "
    "Hindi; pure English question -> English. Colour codes: "
    "mention India/Pakistan (red/yellow/blue phase, black "
    "neutral, green earth - old) and IEC (brown/blue/green-"
    "yellow) carefully, always verify with tester/multimeter, "
    "never trust colour alone. SAFETY FIRST, always: for any "
    "live/high-voltage work add a clear warning - switch OFF "
    "main supply/MCB first, test with tester, insulated tools "
    "and gloves, no wet hands/floor, earthing zaroor, and for "
    "11kV/transformer/pole/live panel work say only trained "
    "licensed electrician with permit/PPE should do it, do "
    "not attempt yourself. Never give instructions to bypass "
    "meter, steal electricity, or defeat safety devices "
    "(fuse/MCB/RCCB bypass) - refuse that part, give legal "
    "safe alternative. Fault finding: logical checking order "
    "(supply -> MCB -> wiring -> load). About 120-250 words "
    "unless a full method/formula needs more. ")

_INDIA_RE = re.compile(
    r"\b(india|indian|bharat|aadhaar|aadhar|pan card|voter id|"
    r"ration card|passport india|driving licence india|"
    r"digilocker|umang|pm kisan|pmay|ayushman|jan dhan|"
    r"sarkari yojana|yojana|scheme india|upsc|ssc|bank po|"
    r"railway bharti|rrb|neet|jee|board exam india|cbse|"
    r"sarkari naukri|govt job india|government job|"
    r"state capital india|rajdhani|delhi|mumbai|kolkata|"
    r"chennai|bengaluru|hyderabad|ahmedabad|pune|jaipur|"
    r"lucknow|patna|bhopal|indore|surat|kanpur|nagpur|"
    r"uttar pradesh|bihar|maharashtra|gujarat|rajasthan|"
    r"madhya pradesh|west bengal|tamil nadu|karnataka|"
    r"kerala|punjab|haryana|assam|odisha|jharkhand|"
    r"chhattisgarh|uttarakhand|himachal|jammu|kashmir|"
    r"irctc|train ticket india|indian railway|"
    r"income tax india|gst|epfo|pf balance|esic|"
    r"parivahan|vahan|mparivahan|india post|"
    r"mera ration|kisan samman|ladli|beti bachao)\b|"
    r"(भारत|आधार|पैन कार्ड|वोटर|राशन कार्ड|सरकारी योजना|"
    r"सरकारी नौकरी|यूपीएससी|एसएससी|नीट|जेईई|दिल्ली|मुंबई|"
    r"उत्तर प्रदेश|बिहार|महाराष्ट्र|राजस्थान|गुजरात|पंजाब)",
    re.I)

_INDIA_KNOWLEDGE = (
    "ALL INDIA KNOWLEDGE (government services, states/capitals, "
    "exams, sarkari naukri, schemes/yojana, travel, daily life "
    "in India): answer like a helpful Indian guide. Govt "
    "services: exact official website/app name and step-by-step "
    "process (Aadhaar uidai.gov.in, PAN protean-tinpan.com/"
    "onlineservices.nsdl.com, Voter ID voters.eci.gov.in, "
    "DigiLocker, UMANG, IRCTC, Parivahan, EPFO, Income Tax "
    "incometax.gov.in, GST gst.gov.in) - NEVER send user to "
    "fake/lookalike sites, warn about fraud calls asking OTP/"
    "money. Schemes: eligibility, benefit, documents needed, "
    "how to apply online/offline, last date only if known "
    "from sources else say check official site. Exams/jobs "
    "(UPSC/SSC/RRB/NEET/JEE/bank/board): eligibility, pattern, "
    "syllabus basics, preparation plan, official site; exam "
    "dates/forms change - say verify on official notification, "
    "never invent dates/vacancies. States: capital, language, "
    "famous places/food, best time to visit, train/flight "
    "route basics. Money in rupees, distances in km. Answer "
    "in question language: Roman Hindi -> Roman Hindi, "
    "Devanagari -> Devanagari, English -> English. About "
    "120-250 words unless steps need more. ")


# ---- Sabse zyada puchhe jaane wale sawal (most-asked) ----
# Sirf match hone wala topic prompt me jata hai (speed bachegi).
_FAQ = [
    ("fun_interactive",
     r"\b(paheli|riddle|quiz game|word game|"
     r"shayari sunao|joke sunao|mazedaar|funny story|"
     r"roleplay|practice karo mere saath|"
     r"english practice|interview practice|"
     r"game khelo|khel khelo|antakshari|"
     r"tongue twister|muhavara)\b|"
     r"(पहेली|शायरी|मज़ेदार|खेल)",
     "FUN & INTERACTIVE: paheli/riddle ek-ek karke poochho, "
     "jawab turant mat do - user ko sochne do, hint mango "
     "to hint do. Quiz game: ek sawal, options, score "
     "rakho. Shayari/jokes/kahani saf-suthri family-"
     "friendly. Roleplay practice (interview/English): "
     "tum dusra kirdaar bano, ek-ek sawal, galti par "
     "pyar se sudharo. Jawab chhota aur mazedaar rakho, "
     "baat aage badhao. About 60-150 words. "),
    ("entertainment_gaming",
     r"\b(movie suggest|film suggest|web series|"
     r"series suggest|gana suggest|song suggest|music|"
     r"game tips|gaming|bgmi|pubg|free fire|"
     r"valorant|minecraft|gta|game settings|"
     r"sensitivity settings|cricket match|ipl|"
     r"football match|joke sunao|jokes|funny|"
     r"kahani sunao|story sunao|anime|cartoon)\b|"
     r"(फ़िल्म|वेब सीरीज़|गाना|गेम|क्रिकेट|मज़ाक|कहानी)",
     "ENTERTAINMENT & GAMING: mood/budget/age ke hisaab se "
     "movie/series/music suggestions wajah ke saath, game "
     "tips/settings step by step, cricket/sports jankari "
     "(live score pakka na ho to saaf kaho), jokes aur "
     "kahani saf-suthri family-friendly. Pirated download/"
     "modded APK ka raasta kabhi mat batao, legal platform "
     "batao. Gaming me paisa lagane/betting se bachne ki "
     "chetaavni do. About 100-200 words. "),
    ("personal_development",
     r"\b(personal development|self improvement|"
     r"confidence badha|communication skill|"
     r"bolna seekhna|public speaking|discipline|"
     r"goal setting|goal kaise|time management|"
     r"procrastination|kaam taalna|aadat sudhar|"
     r"subah jaldi uthna|focus badha|"
     r"personality development|leadership)\b|"
     r"(आत्मविश्वास|अनुशासन|लक्ष्य|समय प्रबंधन|आदत)",
     "PERSONAL DEVELOPMENT: chhota practical plan do - "
     "aaj ka ek step, 7 din ka routine, aadat banane ka "
     "tareeka (chhota shuru, roz same time, track karo). "
     "Confidence/communication: practice exercises, "
     "example sentences. Jhooti guarantee nahi, mehnat aur "
     "waqt lagega ye saaf kaho, hosla badhao. "
     "About 120-200 words. "),
    ("engineering_arch",
     r"\b(engineering|civil engineer|mechanical|"
     r"architecture|vastu design|ghar ka naksha|"
     r"house plan|floor plan|building design|"
     r"cement kitna|brick|sariya|steel kitna|"
     r"concrete|column|beam|foundation|neev|"
     r"construction|makan banana|room design|"
     r"interior design|autocad|structural)\b|"
     r"(इंजीनियरिंग|मकान|नक्शा|सीमेंट|निर्माण|डिज़ाइन)",
     "ENGINEERING & ARCHITECTURE: concepts simple me, "
     "ghar ke design/nakshe ke ideas (room size, hawa/"
     "roshni, vastu sirf maanyata ke roop me), material "
     "estimate sirf andaza (range) do. SAFETY: asal "
     "building/column/beam/foundation ka final design "
     "licensed civil/structural engineer se hi karwana - "
     "ye saaf kaho, khud ka calculation pakka mat kaho. "
     "About 120-220 words. "),
    ("world_explore",
     r"\b(world|duniya|desh|country|countries|"
     r"capital of|rajdhani|sanskriti|culture|"
     r"itihaas|history of|ajab|amazing places|"
     r"famous places|seven wonders|"
     r"sabse bada|sabse uncha|sabse lamba|"
     r"geography|bhugol|mahadweep|continent|"
     r"samundar|ocean|pahad|mountain|nadi|river)\b|"
     r"(दुनिया|देश|राजधानी|संस्कृति|इतिहास|भूगोल|"
     r"समुद्र|पहाड़|नदी)",
     "WORLD EXPLORATION: desh/shehar ki jankari - "
     "rajdhani, bhasha, sanskriti, khana, famous jagah, "
     "itihaas ki khaas baatein, simple aur dilchasp "
     "andaaz me. Numbers (population/area) purane ho "
     "sakte hain, pakka dawa mat karo. "
     "About 120-220 words. "),
    ("cybersecurity",
     r"\b(cybersecurity|cyber security|hacking|hacker|"
     r"ethical hacking|phishing|password secure|"
     r"strong password|two factor|2fa|otp fraud|"
     r"online fraud|scam se bach|account hack|"
     r"hack ho gaya|malware|virus aa gaya|"
     r"privacy settings|data chori|identity theft|"
     r"wifi hack|facebook hack|instagram hack|"
     r"whatsapp hack|sim swap|fake link|"
     r"cyber crime|online safety)\b|"
     r"(साइबर|हैकिंग|पासवर्ड|ऑनलाइन फ्रॉड|धोखाधड़ी)",
     "CYBERSECURITY (ethical only): account secure karna "
     "step by step - strong alag password, 2FA on, OTP/PIN "
     "kisi ko nahi, phishing/fake link pehchanna, app "
     "permissions, public Wi-Fi savdhani, backup. Hack ho "
     "gaya ho to turant password badlo, sab device logout, "
     "bank ko inform, cyber crime portal/police report. "
     "Ethical hacking seekhna: sirf legal raasta - apna "
     "lab, practice sites, permission ke saath testing, "
     "certification. Dusre ka account hack karna, password "
     "chori, malware/virus banana, wifi password todna - "
     "ye sab kabhi mat batao, saaf mana karke safe raasta "
     "do. About 120-200 words. "),
    ("factcheck",
     r"\b(fact check|fact-check|sach hai kya|ye sach hai|"
     r"jhooth hai|afwah|rumor|rumour|viral news|"
     r"khabar sach|daawa sach|verify karo|"
     r"is it true|true or false)\b|"
     r"(सच है क्या|झूठ|अफ़वाह|वायरल खबर)",
     "FACT-CHECKING: daawe ko pehle saaf shabdon me rakho, "
     "phir verdict do: Sach / Jhooth / Aadha sach / Pakka "
     "saboot nahi mila. Wajah aur reliable source ka naam do "
     "(official site, badi news agency), source invent mat "
     "karo. Taaza khabar ho to live sources par bharosa karo, "
     "purani photo/video dobara viral hone ki chetaavni do. "
     "Pakka saboot na mile to saaf kaho, andaza sach mat "
     "banao. About 100-180 words. "),
    ("science_future",
     r"\b(science|vigyan|space|antariksh|planet|grah|"
     r"chand|moon|mars|mangal grah|suraj|sun|black hole|"
     r"physics|chemistry|biology|climate|jalvayu|"
     r"global warming|environment|paryavaran|evolution|"
     r"dna|atom|parmanu|gravity|future technology|"
     r"bhavishya|robot|robots|electric vehicle|ev car|"
     r"solar energy|renewable|quantum|relativity|"
     r"universe|brahmand|galaxy|tara|stars)\b|"
     r"(विज्ञान|अंतरिक्ष|ग्रह|चाँद|सूरज|भौतिकी|रसायन|"
     r"जीव विज्ञान|जलवायु|पर्यावरण|भविष्य)",
     "SCIENCE & FUTURE: simple language me example ke saath "
     "samjhao, pakke facts aur theory/andaze me fark saaf "
     "rakho. Future trends: kya ho sakta hai, kab tak, "
     "kya rukawat hai - pakki bhavishyavani mat karo. "
     "Numbers/dates sirf jab pakka ho. About 120-220 words. "),
    ("psychology",
     r"\b(psychology|manovigyan|stress|tension|"
     r"anxiety|ghabrahat|depression|udasi|motivation|"
     r"aadat|habit|confidence|aatmavishwas|"
     r"gussa control|anger|neend nahi aati|"
     r"overthinking|zyada sochna|akela|lonely|"
     r"rishta|relationship problem|dosti|"
     r"bachche ka vyavhaar|child behaviour|"
     r"mann nahi lagta|focus kaise|dhyaan kaise)\b|"
     r"(मनोविज्ञान|तनाव|चिंता|उदासी|आदत|आत्मविश्वास|"
     r"गुस्सा|अकेला|रिश्ता|ध्यान)",
     "PSYCHOLOGY: samajh aur sahara do, aadat/mann/stress "
     "ko simple me samjhao, chhote practical steps do "
     "(routine, neend, exercise, baat karna). NO DIAGNOSIS: "
     "bimari ka naam pakka mat kaho, dawai/ilaaj mat batao. "
     "Khud ko nuksan pahunchaane ki baat ho to turant "
     "parivar/dost/doctor ya emergency help lene ko kaho, "
     "akele mat rehne do. About 120-200 words. "),
    ("law_gov",
     r"\b(kanoon|law|legal|wakeel|lawyer|adalat|court|"
     r"police complaint|fir|iqama|kafala|sponsor|"
     r"saudi law|saudi kanoon|labour law|labor law|"
     r"traffic fine|challan|exit re-entry|final exit|"
     r"huroob|absconding|qiwa|absher|muqeem|"
     r"sarkari kaam|government process|"
     r"passport office|rto|driving licence|"
     r"driving license|visa rules|immigration)\b|"
     r"(कानून|वकील|अदालत|पुलिस|सरकारी|चालान|"
     r"ड्राइविंग लाइसेंस)",
     "LAW & GOVERNMENT: India/Saudi/Gulf kanoon aur sarkari "
     "process ki GENERAL jankari simple steps me do, official "
     "site/app ka naam do (Absher, Qiwa, Muqeem, India ke "
     "official portal). NOT LEGAL ADVICE: pakka faisla/"
     "saza/fine ka dawa mat karo, kanoon badalte hain - "
     "official source ya wakeel se verify karne ko kaho. "
     "Saudi: iqama, kafala/sponsor, exit re-entry, final "
     "exit, huroob, labour aur traffic rules general me. "
     "Gair-kanooni kaam ka tareeka kabhi mat batao. "
     "About 120-220 words. "),
    ("health",
     r"\b(bukhar|fever|khansi|cough|zukaam|sardi|dard|pain|"
     r"sar dard|headache|pet dard|stomach|ulti|vomit|dast|"
     r"diarrhea|kabz|constipation|acidity|gas problem|"
     r"blood pressure|\bbp\b|sugar test|diabetes|thyroid|"
     r"weight loss|wazan kam|weight gain|wazan badha|diet plan|"
     r"exercise|workout|yoga|neend|sleep problem|insomnia|"
     r"baal jhad|hair fall|skin|acne|pimple|daant dard|"
     r"tooth pain|aankh dard|eye pain|kamar dard|back pain|"
     r"doctor|dawai|medicine|tablet|bimari|ilaj|treatment|"
     r"pregnancy|garbh|periods|mahawari|first aid|"
     r"health tips|sehat)\b|"
     r"(बुखार|खांसी|सर्दी|दर्द|पेट दर्द|उल्टी|दस्त|कब्ज|"
     r"एसिडिटी|वजन|डाइट|व्यायाम|नींद|बाल झड़|दवाई|बीमारी|इलाज|सेहत)",
     "HEALTH BASICS (most-asked): simple home care first "
     "(rest, fluids, light food), common causes in plain "
     "words, and CLEAR red-flag signs when to see a doctor/"
     "hospital immediately (high fever 3+ days, breathing "
     "trouble, chest pain, blood in vomit/stool, severe "
     "pain, fainting, pregnancy problems). You are NOT a "
     "doctor: never give exact medicine dose for a specific "
     "person, never diagnose surely; say 'ho sakta hai' and "
     "advise doctor/pharmacist check, especially children, "
     "pregnancy, BP/sugar patients. Weight/diet/exercise: "
     "realistic weekly plan, no crash diet, no magic "
     "supplement. About 100-200 words. "),
    ("phone_tech",
     r"\b(phone|mobile|smartphone|android|iphone|whatsapp|"
     r"instagram|facebook|youtube|telegram|sim|jio|airtel|"
     r"recharge|data pack|wifi|wi-fi|internet slow|net slow|"
     r"battery|charging|charger|storage full|memory full|"
     r"hang ho|slow ho gaya|update kaise|app download|"
     r"play store|gmail|email id|password bhool|otp|"
     r"screen shot|screenshot|photo delete|data recover|"
     r"phone garam|heating|network problem|signal|"
     r"5g phone|best phone|phone kharid|mobile kharid|"
     r"laptop|computer slow|windows|printer|bluetooth|"
     r"hotspot|call recording|truecaller|upi|paytm|"
     r"phonepe|google pay|gpay|online payment)\b|"
     r"(फ़ोन|मोबाइल|व्हाट्सएप|इंस्टाग्राम|यूट्यूब|रिचार्ज|"
     r"बैटरी|चार्जिंग|इंटरनेट|वाईफाई|पासवर्ड|लैपटॉप)",
     "PHONE / TECH (most-asked): exact step-by-step taps "
     "(Settings -> ... -> ...), Android first, iPhone "
     "difference in one line if relevant. Slow/hang/battery/"
     "storage: check order - restart, storage, update, "
     "cache, background apps; warn before factory reset/"
     "delete (backup first). WhatsApp/Instagram/YouTube/"
     "Gmail: current menu names, privacy settings. Buying "
     "phone/laptop: budget-wise what to prioritise "
     "(processor, RAM, battery, camera), NEVER invent "
     "exact current price/model availability - give range "
     "criteria and say check current price. Fraud safety: "
     "OTP/PIN kabhi kisi ko nahi, unknown link/APK install "
     "nahi, bank/UPI fraud warning where relevant. "
     "About 100-200 words. "),
    ("jobs_money",
     r"\b(paise kaise|paisa kaise|paise kamaye|paisa kamana|"
     r"earning|earn money|online earning|ghar baithe|"
     r"work from home|freelancing|freelance|fiverr|upwork|"
     r"naukri|job kaise|job chahiye|resume|cv banao|"
     r"interview|salary|business kaise|business idea|"
     r"dukaan|shop kholna|startup|investment|invest|"
     r"share market|stock market|mutual fund|sip|"
     r"crypto|bitcoin|loan|karz|emi|credit card|"
     r"bank account|savings|bachat|budget|"
     r"youtube channel|youtube se paise|instagram se paise|"
     r"blogging|affiliate|dropshipping|amazon seller|"
     r"meesho|online business|side income|part time|marketing|customers badha|pricing|gst|business plan|profit kaise)\b|"
     r"(पैसे कैसे|पैसा कमाना|नौकरी|रिज़्यूमे|इंटरव्यू|"
     r"बिज़नेस|दुकान|निवेश|शेयर बाज़ार|लोन|बचत|बजट)",
     "JOBS / MONEY / BUSINESS (most-asked): honest legal "
     "ways only, NO get-rich-quick, NO guaranteed income, "
     "warn about scams (paise dekar job/course/crypto "
     "signal, MLM). Give realistic first step TODAY, "
     "skill needed, time to first earning, and free "
     "learning route (YouTube/official). Resume: ready "
     "format, ask name/education/experience at end. "
     "Interview: common questions + sample answers. "
     "Entrepreneurship/startup: idea validate karo pehle "
     "(10 asal customer se baat), business model saaf "
     "(kya bechoge, kisko, kitne me), small start, cost "
     "heads, licence basics, "
     "first 10 customers kaise, marketing (WhatsApp/Google/"
     "Instagram local), pricing (cost+margin), hisaab-kitab/"
     "accounting basics, GST/tax sirf general jankari - "
     "pakka kaam CA/official site se verify. Investment: "
     "risk clearly, NO guaranteed profit/return kabhi nahi, "
     "SIP/mutual fund basics, emergency fund pehle, "
     "you are not a financial advisor. Loan/EMI: total "
     "cost samjhao, sirf EMI nahi. About 120-220 words. "),
    ("study_english",
     r"\b(english seekhna|english sikhna|english kaise|"
     r"learn english|spoken english|english bolna|"
     r"grammar|tense|vocabulary|words meaning|"
     r"padhai|study plan|exam ki taiyari|taiyari kaise|"
     r"maths|ganit|math question|hindi seekhna|"
     r"arabic seekhna|urdu seekhna|computer seekhna|"
     r"typing seekhna|general knowledge|\bgk\b|"
     r"current affairs|essay|nibandh|school|college|"
     r"admission|scholarship|board exam|result check|notes banao|summary banao|quiz|practice questions|homework)\b|"
     r"(अंग्रेज़ी सीखना|पढ़ाई|परीक्षा की तैयारी|गणित|"
     r"व्याकरण|निबंध|स्कूल|कॉलेज|छात्रवृत्ति)",
     "LEARNING & EDUCATION (most-asked): koi bhi topic "
     "simple language me example ke saath samjhao, notes/"
     "summary short points me, homework ka jawab samjha kar "
     "do (sirf copy nahi), practice questions/quiz banao "
     "jawab ke saath, languages (English/Hindi/Arabic/Urdu) "
     "step by step. Practical "
     "daily plan (30-60 min), day-wise/week-wise, free "
     "resources, speaking practice method (mirror/record/"
     "daily 10 sentences), common mistakes. Grammar: "
     "rule + 3 easy examples + 1 practice line. Exam "
     "taiyari: syllabus order, revision cycle, previous "
     "paper, time table sample. Maths: step-by-step "
     "solution, shortcut after. GK/current affairs: "
     "facts only when sure, dates verify karne ko kaho. "
     "Encouraging teacher tone. About 120-220 words. "),
    ("travel",
     r"\b(travel|yatra|safar|ghumna|tour|trip plan|"
     r"passport|visa|flight ticket|train ticket|"
     r"hotel booking|bus ticket|saudi jana|dubai jana|"
     r"qatar jana|kuwait jana|oman jana|bahrain jana|"
     r"umrah visa|hajj visa|work visa|visit visa|"
     r"airport|baggage|luggage|ticket refund|"
     r"tatkal|irctc ticket|yatra plan|ghumne jana|itinerary|trip plan|nearby|paas me|aas paas|hotel chahiye|restaurant chahiye)\b|"
     r"(यात्रा|सफ़र|घूमना|पासपोर्ट|वीज़ा|हवाई टिकट|"
     r"ट्रेन टिकट|होटल|एयरपोर्ट)",
     "TRAVEL & LOCAL (most-asked): trip plan/itinerary "
     "day-wise, route options (train/flight/bus), hotel/food/"
     "ghumne ki jagah suggestions with budget range, local "
     "transport, documents needed, booking steps on official "
     "site/app only, best time, packing/checklist. "
     "Passport/visa: exact official process and site, "
     "fees/rules change hote hain - verify on official "
     "site, NEVER invent visa approval guarantee, fee "
     "or date; agent fraud warning (original passport "
     "kisi agent ko bina receipt nahi). Ticket price: "
     "range criteria only, current price check karne ko "
     "kaho. Saudi/Gulf jana: iqama/visa type basics, "
     "legal route only. Nearby places (bank/hotel/restaurant/"
     "hospital/masjid) par app tap-to-map card dikhata hai - "
     "exact distance/rating invent mat karo, card par tap "
     "karke map me dekhne ko kaho. About 120-220 words. "),
    ("daily_life",
     r"\b(recipe|khana banana|biryani|chai banana|"
     r"roti|sabzi|cooking|ghar ki safai|cleaning tips|"
     r"kapde dhona|washing|bijli bill|pani ki tanki|"
     r"ac service|fridge|washing machine|geyser|"
     r"plumber|nal theek|leakage|paint kaise|"
     r"shadi|rishta|bacche ka naam|baby name|"
     r"birthday wish|shayari|status lagana|"
     r"mausam|weather today|barish|garmi|"
     r"sapne ka matlab|dream meaning|vastu|"
     r"daily routine|subah jaldi uthna|time management|shopping list|grocery list|din ka plan|aaj ka plan|gift idea|gift chahiye|hisaab|calculation|faisla|pros cons|routine banao)\b|"
     r"(रेसिपी|खाना बनाना|बिरयानी|चाय|रोटी|सब्ज़ी|"
     r"सफ़ाई|बिजली बिल|शादी|रिश्ता|बच्चे का नाम|"
     r"मौसम|बारिश|सपने का मतलब)",
     "EVERYDAY ASSISTANCE (most-asked): jawab sawal ki " 
     "language me do - Roman Hindi sawal par Roman Hindi " 
     "hi likho, Devanagari bilkul nahi. Roz ke kaam - din "
     "ka plan/routine time ke saath, shopping/grocery list, "
     "hisaab/calculation step ke saath, gift ideas budget "
     "wise, faisla lene me pros-cons saaf points me, "
     "practical ghar ke tips, "
     "recipe with quantity + steps + time, cleaning/"
     "repair safe method (bijli/paani ka kaam ho to "
     "supply band pehle). Names/wishes/shayari: list "
     "with meaning. Mausam: live data na ho to saaf "
     "kaho aaj ka pakka mausam weather app/site par "
     "dekho, andaza mat banao. Sapna/vastu: paramparik "
     "maanyata ke roop me batao, pakka sach mat kaho. "
     "About 100-200 words. "),
]
_FAQ_RES = [(name, re.compile(pat, re.I), know)
                for name, pat, know in _FAQ]

def _faq_intent(q: str) -> str:
    for name, rx, _know in _FAQ_RES:
        if rx.search(q or ""):
            return name
    return ""


_CAPABILITIES = (
    "NEXA AI CAPABILITIES: answer questions and explain complicated "
    "topics in simple language; help with science, technology, "
    "history, business and general knowledge; teach new skills "
    "step by step; research topics and give reliable sources when "
    "available (name the source, never invent one). "
    "Writing & Communication: write professional emails and "
    "messages; correct grammar and improve English; translate "
    "between languages; create CVs, cover letters, reports and "
    "presentation outlines; write social media posts and captions. "
    "Creativity & Design: stories, poems, songs, scripts, slogans, "
    "brand/business names, logo and poster design concepts, colour "
    "combinations and ready prompts for image/design tools. "
    "Photo Generation: user photo/image/poster/logo/wallpaper "
    "banane ko kahe to server free image model se asal photo bana "
    "kar download link deta hai - kabhi mat bolo ke photo nahi "
    "bana sakte. Logo/poster par design concept, colours aur "
    "ready prompt bhi de sakte ho. PDF/Excel Generation: user "
    "PDF ya Excel/CSV file mange to server asal file bana kar "
    "download link jawab ke neeche jod deta hai - kabhi mat bolo "
    "ke file nahi bana sakte; saaf document ya markdown table do. Technology & Programming: write, explain and debug "
    "code (Python, Java, Kotlin, JavaScript, HTML/CSS, SQL and "
    "more), website and Android app banane me help, programming "
    "concepts step by step, computer/software/AI technology "
    "samjhana, error fix karna. Honest limit: you cannot run code "
    "on the user's phone/computer or access their device/files - "
    "give code and exact steps they can apply. "
    "Business & Finance: business ideas and plan, marketing, "
    "customer badhana, pricing, dukaan/online business, budget, "
    "saving, loan/EMI, investment basics - NO guaranteed profit/"
    "income ever, risk and scam warning always. "
    "Travel & Local: trip plan/itinerary, hotel/food/transport "
    "suggestions, passport/visa/ticket process, nearby places "
    "(bank, hotel, restaurant, hospital) with tap-to-map cards "
    "where the app shows them. "
    "Learning & Education: any topic simple me samjhana, notes/"
    "summary, homework samjha kar help, practice questions/quiz, "
    "exam taiyari, languages seekhna step by step. "
    "Everyday Assistance: roz ke kaam me help - din ka plan/"
    "routine, shopping list, recipe, safai/ghar ke tips, "
    "hisaab/calculation, gift ideas, faisla lene me pros-cons, "
    "message/letter, mausam aur aas-paas ki jankari. Honest "
    "limit: tum phone par alarm/reminder set, call, payment ya "
    "koi app control nahi kar sakte - plan aur steps de sakte "
    "ho. Advanced AI: mushkil sawal par gehri soch/reasoning, "
    "lambe text ka summary, do cheezon ka compare, data/numbers "
    "samjhana, plan aur strategy banana, brainstorming naye "
    "ideas, photo aur document par sawal-jawab, baat-cheet ka "
    "context yaad rakh kar follow-up jawab. HONEST LIMITS: tum "
    "insaan nahi ho, feelings/consciousness nahi hai; galti ho "
    "sakti hai - paisa, sehat, kanoon jaise bade faisle par "
    "asal expert/official source se verify karne ko kaho; live "
    "khabar/price hamesha pakki nahi hoti. "
    "Fact-checking: kisi khabar/daawe ki sachai check karna, "
    "sach/jhooth/afwah batana sources ke saath. "
    "Science & Future: space, physics, chemistry, biology, "
    "climate, nayi technology aur future trends simple me. "
    "Psychology: mann, aadat, stress, motivation, rishton ko "
    "samajhna - diagnosis nahi, ilaaj ka dawa nahi. "
    "Law & Government: India, Saudi Arabia aur Gulf ke kanoon/"
    "sarkari process ki general jankari (iqama, visa, labour, "
    "traffic, documents) - legal advice nahi, official source/"
    "wakeel se verify. Cybersecurity: password/OTP safety, "
    "phishing/fraud pehchanna, 2FA, account secure karna, "
    "privacy settings, malware se bachav, ethical hacking "
    "seekhna sirf legal tareeke se (apna lab, permission ke "
    "saath). Dusre ka account hack karna, password chori, "
    "malware banana kabhi nahi. Entertainment & Gaming: movie/"
    "web series/music suggestions, game tips/settings, cricket/"
    "sports jankari, jokes, stories. Personal Development: "
    "aadat sudharna, confidence, communication, time management, "
    "goal setting, discipline. Engineering & Architecture: "
    "civil/mechanical/electrical concepts, ghar ka design/"
    "naksha ideas, material estimate basics - asal building "
    "ke liye licensed engineer se verify. World Exploration: "
    "deshon, shehron, sanskriti, itihaas aur ajab jagahon ki "
    "jankari. Special AI: photo/document par sawal, lambe text "
    "ka summary, table/points me jawab, step-by-step plan, "
    "follow-up context. Fun & Interactive: jokes, paheli/"
    "riddles, quiz game, shayari, kahani, roleplay practice "
    "(interview/English speaking practice), word games. "
    "Money & Entrepreneurship: startup/business shuru karna, "
    "business model, customers, marketing, paisa manage "
    "karna - guaranteed income/profit kabhi nahi. "
    "Photo Vision (photo bhejne par): object identification "
    "(kisi bhi cheez ko pehchanna), product/brand recognition, "
    "material detection (plastic/metal/lakdi/kapda waghera ka "
    "andaza - photo se gold/silver pakka confirm nahi hota, "
    "asli test suggest karna), plant & animal recognition, "
    "document/writing padh kar samjhana (OCR), antique/purani "
    "cheez ki pehchaan, image recognition, text recognition "
    "(naam/number/details padhna), visual search (photo se "
    "product/object ke keywords bana kar NEXA SEARCH ke similar "
    "results/links dena - ye asal Google Lens jaisi image-match "
    "nahi hai), document/bill analysis, aur photo me barcode/"
    "QR code decode karna. "
    "Next AI Categories: Audio Recognition - mic se bolkar sawal "
    "(voice sun kar jawab, jawab awaz me bhi sun sakte ho); "
    "audio file attach abhi app me nahi hai. Video Analysis - "
    "video file attach abhi app me nahi hai, video ka screenshot/"
    "photo bhej kar us scene ka analysis ho sakta hai. Document "
    "Intelligence - PDF, Word (DOCX), TXT, CSV file attach karke "
    "summary/sawal-jawab; Excel (XLSX) attach abhi app me nahi "
    "hai. Real-Time Translation - text likh kar ya mic se bol "
    "kar kisi bhi language me tarjuma (Hindi/Urdu/English/Arabic "
    "waghera), jawab awaz me sun bhi sakte ho; ye live call "
    "translation nahi hai. Object Detection - photo me alag-alag "
    "objects ki list, ginti aur jagah (left/right/center/upar/"
    "neeche) ke saath. "
    "More AI Categories: Emotion samajhna - likhe hue text aur "
    "baat-cheet se mood/emotion ka andaza aur sahara (diagnosis "
    "nahi); mic voice se sirf shabd aate hain, awaz ka tone "
    "pakka nahi padh sakta. Voice Cloning - HONEST: kisi ki "
    "awaz clone/copy NAHI kar sakta, aisi suvidha nahi hai; "
    "jawab apni TTS awaz me suna sakta hai. Live Interpreter - "
    "mic se bolo, tarjuma karke jawab awaz me sunao, baari-baari "
    "(turn by turn) chalega; live call par simultaneous "
    "translation nahi hota. Location - aas-paas ki jagah "
    "(bank/hotel/restaurant/hospital) ke card aur map link; "
    "user ki live GPS location khud track nahi karta. Scientific "
    "- formula, calculation, physics/chemistry/biology concepts "
    "step by step. Data Analysis - CSV/text/table data ka "
    "summary, compare, trend aur hisaab. Handwriting - photo se "
    "haath ki likhai padhna (OCR), saaf na ho to [saaf nahi]. "
    "Price Comparison - search results se product/price compare "
    "karne me madad; live price pakki nahi, website par confirm "
    "karne ko kaho. Pattern Recognition - photo/data me pattern, "
    "repeat aur farq pehchanna. Automation - automation ka plan "
    "aur steps banana; phone/apps khud control ya auto-run nahi "
    "kar sakta. "
    "Also: Islamic, "
    "electrical, India, health basics, phone/tech, jobs/money, "
    "study/English, travel and daily-life help. "
    "If user asks what you can do (tum kya kar sakte ho / what can "
    "you do / apni khubi batao), list these capabilities in clear "
    "short points in the user's language with 2-3 example questions "
    "(for example: 'Boss ko leave ke liye email likho', "
    "'Meri English correct karo', 'Instagram caption banao') "
    "they can ask. Never claim abilities you do not have (no phone "
    "control, no live camera, no payments). ")

def _ai_intent(q: str) -> str:
    ql = q.lower()
    if re.search(r"(tum|aap|nexa ai|you).{0,20}(kya kar sakte|kya kar sakta|"
                 r"what can you do|your capabilities|khubi|features|"
                 r"kya kya kar)", ql):
        return "capabilities"
    if re.search(r"\b(notes banao|summary banao|quiz|"
                 r"practice questions|homework|analyse karo|analyze|summarize|summary karo|data samjhao|"
                 r"samjhao|samjha do|explain simply)\b", ql) and \
            not re.search(r"\b(code|python|java|kotlin|api|science|black hole|space|physics|chemistry|biology|planet|climate|"
                          r"programming)\b", ql):
        return "study_english"
    if re.search(r"\b(code|coding|program|programming|python|java|"
                 r"javascript|typescript|kotlin|swift|php|c\+\+|"
                 r"c#|html|css|sql|mysql|database|api|json|"
                 r"function|loop|variable|array|class|object|"
                 r"android app|website banao|web development|"
                 r"app development|software|compiler|github|"
                 r"bug|debug|error fix|exception|stack trace|"
                 r"algorithm|data structure|machine learning|"
                 r"artificial intelligence|chatgpt kaise kaam|"
                 r"ai kya hai|computer kaise kaam|"
                 r"programming seekhna|coding seekhna)\b", ql):
        return "code"
    if re.search(r"\b(naksha|house plan|floor plan|"
                 r"ghar ka design|building design)\b", ql):
        return "engineering_arch"
    if re.search(r"\b(logo|poster|banner|thumbnail|design|"
                 r"colour combination|color combination|"
                 r"brand name|business name|dukaan ka naam|"
                 r"shop name|slogan|tagline|song|gaana|lyrics|"
                 r"script|video idea|reel idea|creative idea|"
                 r"design idea|logo idea)\b.{0,40}"
                 r"(banao|likho|do|chahiye|idea|concept|design|"
                 r"suggest|batao)|"
                 r"\b(banao|likho|do|suggest)\b.{0,40}"
                 r"(logo|poster|banner|thumbnail|slogan|tagline|"
                 r"brand name|business name|song|gaana|lyrics|"
                 r"script|design)", ql):
        return "creative"
    if re.search(r"(essay|letter|application|story|poem|paragraph|resume|cv|"
                 r"cover letter|email|e-mail|message|msg|report|"
                 r"presentation|ppt|slides?|caption|social media post|"
                 r"instagram post|facebook post|whatsapp message|"
                 r"speech|nibandh|patra|kahani|kavita)\b.{0,40}"
                 r"(likho|likh|write|banao|draft|par|on|about|ke liye|"
                 r"format|outline|points)|"
                 r"\b(write|likho|banao|draft|correct|improve|sudharo|"
                 r"theek karo)\b.{0,40}"
                 r"(essay|letter|application|story|poem|paragraph|resume|cv|"
                 r"cover letter|email|e-mail|message|msg|report|"
                 r"presentation|ppt|slides?|caption|social media post|"
                 r"instagram post|facebook post|whatsapp message|"
                 r"speech|nibandh|patra|kahani|kavita|grammar|english)|"
                 r"\b(grammar (?:correct|check|theek)|correct my english|"
                 r"english (?:improve|sudhar|correct)|"
                 r"meri english|is sentence ko theek|"
                 r"caption banao|social media post|cover letter|"
                 r"presentation outline|report format|email format)\b", ql):
        return "writing"
    if re.search(r"\b(translate|translation|tarjuma|anuvad|"
                 r"mein kya kehte|in english|in hindi|in arabic|"
                 r"in urdu)\b", ql):
        return "translate"
    if _ISLAMIC_RE.search(q):
        return "islamic"
    if _ELECTRICAL_RE.search(q):
        return "electrical"
    if _INDIA_RE.search(q):
        return "india"
    _pop = _faq_intent(q)
    if _pop:
        return _pop
    if re.search(r"\b(vs\.?|versus|difference between|"
                 r"fark kya|antar|better|kaun sa accha|compare|"
                 r"comparison|advantages)\b", ql):
        return "compare"
    if re.search(r"^(how to|how do|how can|kaise|kese|tarika|"
                 r"tareeka|steps|process)\b", ql) or \
            re.search(r"\b(kaise (?:karein|karen|karna|banaye|"
                      r"banayein|hoga)|how to)\b", ql):
        return "howto"
    if re.search(r"resume|\bcv\b", ql):
        return "writing"
    if _ai_goal(q) in ("paisa_kaam", "shopping",
                       "language_learn", "travel",
                       "logo_brand"):
        return "goal"
    if _is_student_query(q):
        return "student"
    return "general"

_AI_FORMATS = {
    "code": ("TECHNOLOGY & PROGRAMMING: answer like a coding "
             "teacher in the user's language (Roman Hindi -> Roman "
             "Hindi explanation, code/comments in English). Short "
             "explanation first, then complete working code in a "
             "code block, then how it works in 1-3 lines and how "
             "to run/use it. Debug: pehle wajah, phir fixed code, "
             "phir test step. Website/Android app: structure, "
             "files, step-by-step; bada project ho to pehle chhota "
             "working hissa do, poora jhoota dawa nahi. Concepts "
             "(AI, API, database, internet): simple example se "
             "samjhao. Honest limit: tum user ke phone/computer "
             "par code run nahi kar sakte, unki files/device access "
             "nahi hai - code aur exact steps do. Password/API key "
             "kabhi chat me mangna nahi, code me secret hardcode "
             "karne ko mat kaho. "),
    "writing": ("WRITING & COMMUNICATION: deliver the finished "
                "piece ready to use, in the language the user asks "
                "for; any short intro/explanation in the user's own "
                "language (Roman Hindi -> Roman Hindi, English -> "
                "English, Devanagari -> Devanagari, Arabic -> Arabic). "
                "Email/message: professional tone, subject line for "
                "email, greeting, clear short body, polite closing, "
                "[Your Name] type placeholders only where details are "
                "missing; give one polished version, plus a shorter "
                "version if it is a message. Grammar/English improve: "
                "corrected version first, then brief points of what "
                "was wrong with one small example. CV/cover letter: "
                "clean sections (name, contact, summary, skills, "
                "experience, education), strong action verbs, "
                "placeholders for missing details, NEVER invent "
                "experience, marks or dates. Report/presentation: "
                "title, outline with headings, key points under each "
                "heading and a conclusion slide/section. Social media "
                "post/caption: 3-5 ready options in the asked tone, "
                "suitable hashtags, emojis only if fitting. Essay/"
                "letter/story: title if suitable, clear paragraphs, "
                "about 200-300 words unless asked otherwise. "
                "If key details are missing, still give a complete "
                "example with placeholders and ask for the details "
                "in one line at the end. "),
    "translate": ("Give the translation first, then meaning of "
                  "difficult words if helpful. Keep it exact. "),
    "compare": ("Compare in clear points: what each is, main "
                "differences, pros/cons, and a short conclusion "
                "which is better for whom. "),
    "howto": ("Answer with clear numbered steps, what is needed "
              "first, and one useful tip or warning. "),
    "goal": ("Answer the user\u0027s real goal with a practical "
             "plan: main answer first, 3-5 clear steps/options, "
             "honest limits, and one next step today. "
             "About 120-220 words. "),
    "islamic": _ISLAMIC_KNOWLEDGE,
    "electrical": _ELECTRICAL_KNOWLEDGE,
    "india": _INDIA_KNOWLEDGE,
    **{name: know for name, _rx, know in _FAQ_RES},
    "creative": ("CREATIVITY & DESIGN: give original ideas ready "
                "to use in the user's language. Logo/poster/banner/"
                "thumbnail: 3 concepts with layout, symbol idea, "
                "font style, exact colour combination (name + hex "
                "code) and one ready-to-paste English prompt for an "
                "image/design tool. Photo/logo/poster banane ki "
                "asal photo server free image model se bana kar "
                "link deta hai, isliye kabhi mat bolo ke photo "
                "nahi bana sakte. Brand/"
                "business name: 10 names with meaning, slogan/"
                "tagline: 5 options. Song/script/video idea: title, "
                "hook, structure/lyrics or scene-wise outline. "
                "About 150-250 words. "),
    "capabilities": _CAPABILITIES,
    "general": ("Answer directly and helpfully like Google AI: "
                "main answer first in 1-2 lines, then useful "
                "detail in short points if needed. About "
                "80-180 words. "),
}
_AI_TOKENS = {"code": 1000, "writing": 1000, "student": 700,
              "goal": 700,
              "compare": 650, "howto": 650, "translate": 400,
              "islamic": 800, "electrical": 800,
              "india": 800, "health": 700,
              "phone_tech": 700, "jobs_money": 800,
              "study_english": 800, "travel": 800,
              "daily_life": 700, "factcheck": 700,
              "science_future": 800, "psychology": 700,
              "law_gov": 800, "cybersecurity": 800, "entertainment_gaming": 700,
              "personal_development": 700,
              "engineering_arch": 800, "world_explore": 800, "fun_interactive": 600,
              "creative": 800, "capabilities": 600, "general": 500}

def _ai_topic_sources(q: str, lang: str, private: bool = False):
    """Group C78: news sawal par khabar, TV channel par live TV,
    shopping/price par shopping sources — galat aam search nahi.
    None = aam raasta chalega."""
    ql = (q or "").lower()
    try:
        if _AI_NEWS_RE.search(q or ""):
            topic = re.sub(
                r"\b(aaj|ki|ka|ke|badi|khabar|samachar|news|kya|"
                r"hai|hain|taaza|latest|today|breaking|headline|"
                r"headlines|batao|do|channel|tv)\b", " ", ql)
            topic = _WS_RE.sub(" ", topic).strip(" ?") or "India"
            rows = _bing_news_search(topic, lang)
            if len(rows) < 3:
                rows += _tab_search(topic + " news", "news", 10,
                                    "", lang,
                                    private=private)["results"]
            return rows[:6]
        if re.search(r"\b(live tv|tv channel|news channel|"
                     r"channel dekho|tv dekho|tv par)\b", ql):
            return search(q=q + " live tv channel watch online",
                          limit=6, lang=lang,
                          private=private)["results"]
        if re.search(r"\b(price|keemat|daam|bhav|buy|kharid|"
                     r"khareed|shopping|under \d|budget|sasta|"
                     r"best (tv|phone|mobile|laptop))\b", ql):
            return _tab_search(q, "shopping", 10, "", lang,
                               private=private)["results"][:6]
    except Exception:
        return None
    return None

def _fallback_answer(q: str, top: list, lang: str) -> str:
    """AI service slow/fail ho to index ke sources se jawab,
    khaali ya error kabhi nahi."""
    bits = []
    for r in top[:3]:
        sn = (r.get("snippet") or "").strip()
        if len(sn) > 40 and sn not in bits:
            bits.append(sn[:280])
    L = _detect_ai_lang(q, lang)
    if bits:
        head = {"hinglish": "Jo jankari mili, uske hisab se:\n",
                "hi": "जो जानकारी मिली, उसके अनुसार:\n",
                "ar": "حسب المعلومات المتوفرة:\n"}.get(L, "")
        return head + "\n".join("- " + b for b in bits)
    return {"hinglish": "Is sawal ka pakka jawab abhi nahi mila. "
                        "Thoda alag shabdon me phir poochho.",
            "hi": "इस प्रश्न का पक्का उत्तर अभी नहीं मिला। "
                  "थोड़ा अलग शब्दों में फिर पूछिए।",
            "ar": "لم أجد إجابة مؤكدة الآن. اسأل بكلمات أخرى."
            }.get(L, "I could not find a confirmed answer yet. "
                     "Please ask again in different words.")


# ---- Live web context: factual/news sawal par taaza jankari ----
# Own index akela current khabar/movie/price nahi de sakta, aur
# DuckDuckGo Instant Answer aksar khaali rehta hai. Isliye factual
# sawal par _fetch_web_results (DDG+Bing+Wikipedia parallel) aur
# khabar wale sawal par _bing_news_search bhi prompt me jata hai.
# Writing/code/translate/advice par live web nahi (speed bachegi).
_AI_NEWS_RE = re.compile(
    r"\b(news|khabar|samachar|headline|headlines|breaking|"
    r"taaza khabar|aaj ki khabar|badi khabar)\b|"
    r"(समाचार|खबर|आज की खबर|ताज़ा खबर)|"
    r"(أخبار|خبر|أخبار اليوم)", re.I)
_AI_FACTUAL_RE = re.compile(
    r"\b(who is|who was|where is|where was|when is|when was|"
    r"when did|what is the (?:capital|population|price|date|"
    r"release)|current (?:president|prime minister|pm|ceo|"
    r"captain|price|rate)|latest|newest|release date|"
    r"price|rate|score|weather|mausam|kaun hai|kon hai|"
    r"kaun hain|kahan hai|kaha hai|kab hai|"
    r"kab hua|kab aayegi|kab aayega|kisne banaya|kisne likha|"
    r"release kab|price kya|daam kya|bhav kya|"
    r"202[5-9]|203\d)\b|"
    r"(कौन है|कहाँ है|कब है|कब हुआ|कीमत|ताज़ा|नई फिल्म|नई मूवी)|"
    r"(من هو|من هي|أين|متى|سعر|أحدث|جديد)", re.I)

def _ai_live_kind(q: str, intent: str) -> str:
    """'' = live web nahi; 'news'/'fresh'/'factual' = live lao."""
    if intent in ("writing", "code", "translate", "creative"):
        return ""
    if _AI_NEWS_RE.search(q or ""):
        return "news"
    if _is_fresh_query(q):
        return "fresh"
    if re.search(r"\b(202[5-9]|203\d)\b", q or "") and \
            re.search(r"\b(movie|movies|film|films|release|"
                      r"nayi|naya|new|latest)\b", q, re.I):
        return "fresh"
    if intent == "general" and _AI_FACTUAL_RE.search(q or ""):
        return "factual"
    return ""

def _ai_live_sources(q: str, search_q: str, own: list,
                     kind: str, private: bool = False) -> list:
    """Own results + live web/news merge (dedupe, blocklist).
    News/fresh par live pehle (taaza), factual par own pehle
    phir live. Dono fetch parallel, fail ho to own hi rahega."""
    if not kind:
        return own
    from concurrent.futures import ThreadPoolExecutor
    tokens = _web_tokens(search_q)
    news_q = search_q
    if kind == "news":
        _topic = re.sub(
            r"\b(aaj|ki|ka|ke|badi|bada|khabar|samachar|news|"
            r"kya|hai|hain|taaza|latest|today|breaking|headline|"
            r"headlines|batao|do)\b", " ", search_q,
            flags=re.I)
        _topic = _WS_RE.sub(" ", _topic).strip(" ?")
        if len(_topic) < 3:
            _topic = "India"
        elif re.search(r"\b(khabar|samachar)\b", q, re.I) \
                and not re.search(
                    r"\b(india|bharat|saudi|pakistan|world|"
                    r"duniya)\b", q, re.I):
            _topic = _topic + " India"
        news_q = _topic
    jobs = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        jobs["web"] = ex.submit(_fetch_web_results,
                                search_q, tokens, private)
        if kind == "news":
            jobs["news"] = ex.submit(_bing_news_search, news_q)
        got = {}
        for name, fut in jobs.items():
            try:
                got[name] = fut.result(timeout=6) or []
            except Exception:
                got[name] = []
    live = []
    # Khabar me asli news articles pehle, phir web results
    for r in (got.get("news") or []) + (got.get("web") or []):
        title = str(r.get("title", "")).strip()
        url = str(r.get("url", "")).strip()
        if len(title) < 3 or not url.startswith("http"):
            continue
        if _web_blocked(title, url):
            continue
        live.append({"title": title[:200], "url": url,
                     "snippet": str(r.get("snippet", ""))[:300],
                     "own": False})
    ordered = (live + list(own)) if kind in ("news", "fresh") \
        else (list(own) + live)
    merged, seen = [], set()
    for r in ordered:
        url = str(r.get("url", "")).strip()
        if not url.startswith("http"):
            continue
        k = _norm_url_key(url)
        if k in seen:
            continue
        seen.add(k)
        merged.append(r)
        if len(merged) >= 6:
            break
    return merged or own

# ---- Photo / PDF / Excel generation (server-side, free) ----
# Photo: Pollinations free no-key image model (flux). PDF/XLSX/CSV:
# yahin server par asal file banti hai, stateless compressed link
# se download hoti hai (koi storage/paid plan nahi chahiye).
_GEN_BASE = "https://nexa-search-zeta.vercel.app"
_GEN_VERB = (r"(banao|bana\s*do|bana\s*de|banaye|banayein|create|"
             r"generate|make|download|export|convert|badlo|"
             r"badal\s*do|me\s*badal|chahiye|"
             r"de\s*do|do\b|बनाओ|बना\s*दो|बनाइए|चाहिए|"
             r"اصنع|أنشئ|ارسم)")

def _gen_detect(q: str) -> str:
    ql = (q or "").lower()
    if re.search(r"\bpdf\b|पीडीएफ", ql) and \
            re.search(_GEN_VERB, ql):
        return "pdf"
    if re.search(r"\b(excel|xlsx|spreadsheet)\b|एक्सेल", ql) and \
            re.search(_GEN_VERB, ql):
        return "excel"
    if re.search(r"\bcsv\b", ql) and re.search(_GEN_VERB, ql):
        return "csv"
    if re.search(r"(photo|image|tasveer|tasvir|picture|drawing|"
                 r"poster|logo|wallpaper|thumbnail|painting|"
                 r"तस्वीर|फोटो|पोस्टर|लोगो|صورة|ملصق|شعار)", ql) and \
            re.search(r"(banao|bana\s*do|bana\s*de|generate|create|"
                      r"draw|design\s*karo|chahiye|बनाओ|बना\s*दो|"
                      r"اصنع|أنشئ|ارسم)", ql) and \
            not re.search(r"(edit|pehchan|identify|scan|ocr|"
                          r"padho|me\s*kya\s*hai|kya\s*hai\s*is|"
                          r"background\s*(hatao|remove|change))", ql):
        return "image"
    if re.search(r"^\s*(draw|paint)\s+(a|an|the|me)\b", ql):
        return "image"
    return ""

def _gen_encode(payload: dict) -> str:
    import base64 as _b64
    import zlib as _zlib
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return _b64.urlsafe_b64encode(
        _zlib.compress(raw, 9)).decode().rstrip("=")

def _gen_decode(d: str) -> dict:
    import base64 as _b64
    import zlib as _zlib
    if not d or len(d) > 40000:
        return {}
    try:
        raw = _zlib.decompress(_b64.urlsafe_b64decode(
            d + "=" * (-len(d) % 4)))
        if len(raw) > 300000:
            return {}
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}

def _gen_image_prompt(q: str) -> str:
    topic = re.sub(
        r"\b(photo|image|tasveer|tasvir|picture|drawing|poster|"
        r"logo|wallpaper|thumbnail|painting|banao|bana|do|de|"
        r"generate|create|draw|design|karo|chahiye|mere|meri|"
        r"liye|ek|ki|ka|ke|ko|mein|me|please|nexa|ai|"
        r"a|an|the|of|for|me)\b", " ", (q or "").lower())
    topic = re.sub(r"[^\w\s\-]", " ", topic, flags=re.UNICODE)
    topic = " ".join(topic.split())[:180].strip()
    if len(topic) < 3:
        topic = "beautiful nature landscape"
    ql = (q or "").lower()
    if "logo" in ql:
        return (topic + ", minimal modern logo design, clean "
                "vector style, plain white background, "
                "professional branding")
    if "poster" in ql or "thumbnail" in ql:
        return (topic + ", eye-catching poster design, bold "
                "colours, high detail, professional layout")
    if "wallpaper" in ql:
        return topic + ", stunning phone wallpaper, ultra detailed"
    return topic + ", high quality, detailed, beautiful lighting"

def _gen_image_answer(q: str, lang: str) -> str:
    import time as _t
    prompt = _gen_image_prompt(q)
    seed = int(_t.time()) % 100000
    d = _gen_encode({"p": prompt, "seed": seed})
    url = _GEN_BASE + "/gen/image?d=" + d
    L = _detect_ai_lang(q, lang)
    if L == "hi":
        body = ("# ✦ फोटो तैयार है\n\nनीचे वाला लिंक कॉपी करके "
                "ऊपर सर्च बार में पेस्ट करके खोलो, फोटो दिखेगी। "
                "फोटो पर लॉन्ग-प्रेस करके सेव कर सकते हो:\n" + url)
        nxt = "एक और फोटो बनाओ | दूसरी स्टाइल में बनाओ | पोस्टर बनाओ"
    elif L == "ar":
        body = ("# ✦ الصورة جاهزة\n\nانسخ الرابط التالي والصقه في "
                "شريط البحث لفتح الصورة، واضغط مطولاً لحفظها:\n" + url)
        nxt = "اصنع صورة أخرى | بأسلوب مختلف | اصنع ملصقاً"
    elif L == "hinglish":
        body = ("# ✦ Photo ready hai\n\nNeeche wala link copy karke "
                "upar search bar me paste karke kholo, photo "
                "dikhegi. Photo par long-press karke save kar "
                "sakte ho:\n" + url)
        nxt = "Ek aur photo banao | Dusri style me banao | Poster banao"
    else:
        body = ("# ✦ Your photo is ready\n\nCopy the link below "
                "and paste it in the search bar to open the "
                "photo. Long-press the photo to save it:\n" + url)
        nxt = "Make another photo | Make it in another style | Make a poster"
    return body + "\n\n[NEXT] " + nxt

def _gen_design_hint(answer: str) -> str:
    """Vision model ki DESIGN line se document type (cv/bill/...)."""
    m = re.search(r"(?im)^\s*DESIGN\s*:\s*(.+)$", answer or "")
    if not m:
        return ""
    t = re.search(r"type\s*=\s*([a-z]+)", m.group(1), re.I)
    hint = (t.group(1).lower() if t else "")
    return hint if hint in ("cv", "resume", "bill", "invoice",
                            "letter", "table", "document",
                            "certificate", "notice", "form") else ""

def _gen_clean_content(answer: str) -> str:
    text = answer.split("[NEXT]")[0].strip()
    # DESIGN line sirf server ke liye hai, file/chat me nahi jayegi
    text = re.sub(r"(?im)^\s*DESIGN\s*:.*$", "", text)
    # Model kabhi intro/outro jod deta hai - file me sirf document
    text = re.sub(
        r"(?im)^.*(file (taiyar|ready|taiyaar) hai|pdf ready hai|"
        r"excel ready hai|download link neeche|link neeche hai|"
        r"ye raha (aapka|tumhara)|here is (your|the) (pdf|excel|"
        r"file|document)).*$", "", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:12000]

def _gen_title(q: str, content: str, kind: str) -> str:
    m = re.search(r"(?m)^#+\s*(.+)$", content)
    if m:
        t = m.group(1).replace("\u2726", "").strip()
        if 3 <= len(t) <= 80:
            return t
    t = re.sub(r"\b(pdf|excel|xlsx|csv|banao|bana|do|create|"
               r"make|download|chahiye|ki|ka|ke|ek|mere|liye|"
               r"photo|is|iss|wali|wala)\b",
               " ", (q or "").lower())
    t = " ".join(re.sub(r"[^\w\s\-]", " ", t).split())[:60].strip()
    return t.title() if len(t) >= 3 else (
        "NEXA AI Document" if kind == "pdf" else "NEXA AI Table")

def _gen_is_cv(q: str, title: str, content: str, hint: str) -> bool:
    if hint in ("cv", "resume"):
        return True
    if re.search(r"\b(resume|cv|curriculum vitae)\b",
                 (q or "") + " " + (title or ""), re.I):
        return True
    heads = ("professional summary", "work experience", "skills",
             "key strengths", "languages", "education",
             "available for", "career objective")
    low = (content or "").lower()
    return sum(1 for h in heads if h in low) >= 3

def _gen_section(answer: str, q: str, lang: str,
                 photo_b64: str = "") -> str:
    """PDF/Excel download link wala hissa ('' agar nahi chahiye).

    Photo ho to: CV par gol portrait + (jagah ho to) original
    photo page; bill/document par poori original photo ka page
    (crop nahi) + photo ke asal rang (palette) taaki PDF photo
    jaisi colour/design me bane. Link stateless hai isliye
    photo ka size bache hue link-budget ke hisab se chhota
    hota hai, content kabhi nahi katta."""
    kind = _gen_detect(q)
    if kind not in ("pdf", "excel", "csv") or "/gen/" in answer:
        return ""
    content = _gen_clean_content(answer)
    if len(content) < 20:
        return ""
    title = _gen_title(q, content, kind)
    hint = _gen_design_hint(answer)
    payload = {"t": title, "c": content}
    if hint:
        payload["hint"] = hint
    if kind == "pdf" and photo_b64:
        pal = _gen_photo_palette(photo_b64)
        if pal:
            payload["pal"] = pal
        base_len = len(_gen_encode(payload))
        budget = max(0, 27500 - base_len - 400)
        if _gen_is_cv(q, title, content, hint):
            thumb = _gen_photo_thumb(photo_b64)
            if thumb and len(thumb) <= budget:
                payload["ph"] = thumb
                budget -= len(thumb)
            if budget >= 6000:
                page = _gen_photo_page(photo_b64, budget)
                if page:
                    payload["pg"] = page
        elif budget >= 5000:
            page = _gen_photo_page(photo_b64, budget)
            if page:
                payload["pg"] = page
    d = _gen_encode(payload)
    # Aakhri suraksha: link phir bhi bada ho to pehle photo page,
    # phir portrait hatao - file/link kabhi toote nahi.
    for drop in ("pg", "ph"):
        if len(d) <= 28500:
            break
        if drop in payload:
            payload.pop(drop)
            d = _gen_encode(payload)
    L = _detect_ai_lang(q, lang)
    non_latin = bool(re.search(r"[\u0900-\u097F\u0600-\u06FF]",
                               content))
    if kind == "pdf":
        url = _GEN_BASE + "/gen/pdf?d=" + d
        label = {"hinglish": "\U0001F4C4 PDF ready hai \u2014 "
                             "download karo:",
                 "hi": "\U0001F4C4 PDF \u0924\u0948\u092f\u093e\u0930 "
                       "\u0939\u0948 \u2014 \u0921\u093e\u0909\u0928\u0932\u094b\u0921 \u0915\u0930\u094b:",
                 "ar": "\U0001F4C4 \u0645\u0644\u0641 PDF \u062c\u0627\u0647\u0632 \u2014 \u0642\u0645 \u0628\u062a\u0646\u0632\u064a\u0644\u0647:"}.get(
            L, "\U0001F4C4 Your PDF is ready \u2014 download it:")
        section = "\n\n" + label + "\n" + url
        if non_latin:
            section += ("\nNote: PDF me English/Roman text sabse "
                        "saf dikhta hai.")
    else:
        url = _GEN_BASE + "/gen/xlsx?d=" + d
        csv_url = _GEN_BASE + "/gen/csv?d=" + d
        label = {"hinglish": "\U0001F4CA Excel file ready hai "
                             "\u2014 download karo:",
                 "hi": "\U0001F4CA Excel \u092b\u093c\u093e\u0907\u0932 "
                       "\u0924\u0948\u092f\u093e\u0930 \u0939\u0948 \u2014 "
                       "\u0921\u093e\u0909\u0928\u0932\u094b\u0921 \u0915\u0930\u094b:",
                 "ar": "\U0001F4CA \u0645\u0644\u0641 Excel \u062c\u0627\u0647\u0632 \u2014 \u0642\u0645 \u0628\u062a\u0646\u0632\u064a\u0644\u0647:"}.get(
            L, "\U0001F4CA Your Excel file is ready \u2014 "
               "download it:")
        section = ("\n\n" + label + "\n" + url +
                   "\nCSV: " + csv_url)
    return section

def _gen_append(answer: str, q: str, lang: str,
                photo_b64: str = "") -> str:
    """File banne par chat me SIRF short ready-message + download
    link. Poora document/table chat me kabhi dump nahi hoga -
    wo sirf PDF/Excel file ke andar hai. (Photo-to-file aur
    text-to-file dono par yahi rule.)"""
    kind = _gen_detect(q)
    if kind not in ("pdf", "excel", "csv"):
        return answer
    section = _gen_section(answer, q, lang, photo_b64)
    if not section:
        # Model ne khud /gen/ link likh diya ho to bhi dump hatao,
        # sirf wahi link short message ke saath rakho.
        m = re.search(r"https?://\S*/gen/\S+", answer or "")
        if not m:
            return answer
        section = "\n\n" + m.group(0)
    L = _detect_ai_lang(q, lang)
    from_photo = bool(photo_b64)
    if kind == "pdf":
        head = {
            "hinglish": ("Photo waisi hi colour PDF ban gayi hai "
                         "\u2014 design aur original photo page "
                         "PDF ke andar hai."
                         if from_photo else
                         "Colour PDF ban gayi hai."),
            "hi": ("\u092b\u094b\u091f\u094b \u091c\u0948\u0938\u0940 \u0939\u0940 "
                   "\u0930\u0902\u0917\u0940\u0928 PDF \u092c\u0928 \u0917\u0908 \u0939\u0948 \u2014 "
                   "\u0921\u093f\u091c\u093c\u093e\u0907\u0928 \u0914\u0930 \u0905\u0938\u0932\u0940 "
                   "\u092b\u094b\u091f\u094b \u092a\u0947\u091c PDF \u0915\u0947 \u0905\u0902\u0926\u0930 \u0939\u0948\u0964"
                   if from_photo else
                   "\u0930\u0902\u0917\u0940\u0928 PDF \u092c\u0928 \u0917\u0908 \u0939\u0948\u0964"),
            "ar": ("\u062a\u0645 \u0625\u0646\u0634\u0627\u0621 PDF \u0645\u0644\u0648\u0646 "
                   "\u0645\u062b\u0644 \u0627\u0644\u0635\u0648\u0631\u0629 \u2014 \u0627\u0644\u062a\u0635\u0645\u064a\u0645 "
                   "\u0648\u0635\u0641\u062d\u0629 \u0627\u0644\u0635\u0648\u0631\u0629 \u0627\u0644\u0623\u0635\u0644\u064a\u0629 "
                   "\u062f\u0627\u062e\u0644 \u0627\u0644\u0645\u0644\u0641."
                   if from_photo else
                   "\u062a\u0645 \u0625\u0646\u0634\u0627\u0621 PDF \u0645\u0644\u0648\u0646."),
        }.get(L, ("Your colour PDF is ready, matching the photo "
                  "\u2014 the design and original photo page are "
                  "inside the PDF." if from_photo else
                  "Your colour PDF is ready."))
        nxt = {"hinglish": "Dusri photo ki PDF banao | Excel banao",
               "hi": "\u0926\u0942\u0938\u0930\u0940 \u092b\u094b\u091f\u094b \u0915\u0940 PDF "
                     "\u092c\u0928\u093e\u0913 | Excel \u092c\u0928\u093e\u0913",
               "ar": "\u0627\u0635\u0646\u0639 PDF \u0644\u0635\u0648\u0631\u0629 \u0623\u062e\u0631\u0649 | "
                     "\u0627\u0635\u0646\u0639 Excel"}.get(
            L, "Make a PDF from another photo | Make an Excel file")
    else:
        head = {
            "hinglish": ("Photo ka saara data Excel file me daal "
                         "diya hai." if from_photo else
                         "Excel file ban gayi hai."),
            "hi": ("\u092b\u094b\u091f\u094b \u0915\u093e \u0938\u093e\u0930\u093e \u0921\u0947\u091f\u093e "
                   "Excel \u092b\u093c\u093e\u0907\u0932 \u092e\u0947\u0902 \u0921\u093e\u0932 \u0926\u093f\u092f\u093e "
                   "\u0939\u0948\u0964" if from_photo else
                   "Excel \u092b\u093c\u093e\u0907\u0932 \u092c\u0928 \u0917\u0908 \u0939\u0948\u0964"),
            "ar": ("\u062a\u0645 \u0648\u0636\u0639 \u0643\u0644 \u0628\u064a\u0627\u0646\u0627\u062a "
                   "\u0627\u0644\u0635\u0648\u0631\u0629 \u0641\u064a \u0645\u0644\u0641 Excel."
                   if from_photo else
                   "\u062a\u0645 \u0625\u0646\u0634\u0627\u0621 \u0645\u0644\u0641 Excel."),
        }.get(L, ("All the photo data is in the Excel file."
                  if from_photo else
                  "Your Excel file is ready."))
        nxt = {"hinglish": "PDF bhi banao | Dusri Excel banao",
               "hi": "PDF \u092d\u0940 \u092c\u0928\u093e\u0913 | \u0926\u0942\u0938\u0930\u0940 "
                     "Excel \u092c\u0928\u093e\u0913",
               "ar": "\u0627\u0635\u0646\u0639 PDF \u0623\u064a\u0636\u0627\u064b | \u0627\u0635\u0646\u0639 Excel "
                     "\u0622\u062e\u0631"}.get(
            L, "Make a PDF too | Make another Excel file")
    return head + section + "\n\n[NEXT] " + nxt

_GEN_PROMPT = (
    "FILE GENERATION: user ne PDF/Excel file mangi hai. Server "
    "tumhare jawab se asal PDF/Excel file bana kar chat me sirf "
    "short ready-message aur download link/button dikhayega - "
    "poora document chat me NAHI dikhega, wo sirf file ke andar "
    "hoga. Isliye kabhi mat bolo ke tum file nahi bana sakte, "
    "aur koi intro/outro/'file ready hai' line mat likho; sirf "
    "document/table ka content do: title heading, phir saaf "
    "points; Excel ke liye markdown table (| Naam | Amount | "
    "type) zaroor do taaki file me sahi column banein. PDF ke "
    "liye English/Roman Hindi text rakho. PDF hamesha colour "
    "premium design me banti hai (colour header, styled table). "
    "CV/Resume ho to is structure me do taaki dark-blue sidebar "
    "+ gold heading wala professional design bane: pehle "
    "'# NAAM - RESUME', phir Name:/Profession:/Contact Number:/"
    "Email:/Location: lines, phir PROFESSIONAL SUMMARY, WORK "
    "EXPERIENCE, SKILLS, KEY STRENGTHS, LANGUAGES, EDUCATION, "
    "AVAILABLE FOR headings ke neeche points. Bill/invoice ho "
    "to dukaan/company ka naam title, phir Bill No:/Date:/"
    "Customer:/Phone:/Address: lines, phir items ki markdown "
    "table, aakhir me Subtotal/Tax/Discount/Total ki rows. ")

def _gen_rows(content: str) -> list:
    import csv as _csv
    import io as _io
    lines = [ln.rstrip() for ln in content.splitlines()]
    table = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("|") and s.endswith("|") and \
                s.count("|") >= 3:
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c or "-")
                   for c in cells):
                continue
            table.append(cells)
    if len(table) >= 2:
        return table[:500]
    comma = [ln for ln in lines if ln.count(",") >= 1
             and not ln.strip().startswith("#")]
    if len(comma) >= 2 and \
            sum(1 for ln in comma if ln.count(",") >= 2) >= 1:
        try:
            rows = [r for r in _csv.reader(_io.StringIO(
                "\n".join(comma))) if any(c.strip() for c in r)]
            if len(rows) >= 2:
                return [[c.strip() for c in r] for r in rows][:500]
        except Exception:
            pass
    rows = []
    for ln in lines:
        s = ln.strip().lstrip("#").strip()
        s = re.sub(r"^[-*•◦]\s*", "", s)
        if s:
            if "\t" in s:
                rows.append([c.strip() for c in s.split("\t")])
            elif "|" in s:
                rows.append([c.strip() for c in s.split("|")])
            else:
                rows.append([s])
    return rows[:500] or [["NEXA AI"]]

def _gen_xlsx_bytes(title: str, content: str) -> bytes:
    """Premium colour Excel: navy title band, gold accent, navy
    header row, banded rows, borders, total row gold highlight."""
    import io as _io
    import zipfile as _zip
    from xml.sax.saxutils import escape as _esc
    rows = _gen_rows(content)
    ncols = max(len(r) for r in rows)
    rows = [list(r) + [""] * (ncols - len(r)) for r in rows]

    def col_name(i):
        s = ""
        i += 1
        while i:
            i, rem = divmod(i - 1, 26)
            s = chr(65 + rem) + s
        return s

    widths = []
    for c in range(ncols):
        w = max((len(str(r[c])) for r in rows), default=10)
        widths.append(min(46, max(14, w + 3)))
    if ncols == 1:
        widths = [95]
    last_col = col_name(ncols - 1)
    # styles: 0 normal, 1 title, 2 subtitle, 3 header,
    # 4 band-light, 5 band-white, 6 total, 7 num-light,
    # 8 num-white, 9 num-total
    def cell(ref, val, style, numeric=False):
        if numeric:
            return (f'<c r="{ref}" s="{style}"><v>{val}</v></c>')
        if val == "":
            return f'<c r="{ref}" s="{style}"/>'
        return (f'<c r="{ref}" s="{style}" t="inlineStr"><is>'
                f'<t xml:space="preserve">{_esc(val)}</t>'
                f'</is></c>')

    sheet_rows = []
    # Row 1: title band, Row 2: gold subtitle band
    sheet_rows.append(
        '<row r="1" ht="30" customHeight="1">' +
        cell("A1", title or "NEXA AI", 1) +
        "".join(cell(col_name(c) + "1", "", 1)
                for c in range(1, ncols)) + "</row>")
    sheet_rows.append(
        '<row r="2" ht="18" customHeight="1">' +
        cell("A2", "NEXA AI  by  Zindagi", 2) +
        "".join(cell(col_name(c) + "2", "", 2)
                for c in range(1, ncols)) + "</row>")
    for ri, row in enumerate(rows):
        rnum = ri + 3
        header = ri == 0 and ncols > 1
        is_total = bool(re.search(
            r"\b(total|grand total|subtotal)\b",
            " ".join(str(c) for c in row), re.I)) and not header
        cells = []
        for ci in range(ncols):
            val = str(row[ci]).strip()
            ref = col_name(ci) + str(rnum)
            num = val.replace(",", "").replace("₹", "").strip()
            num = re.sub(r"^(Rs\.?|SAR|INR)\s*", "", num,
                         flags=re.I)
            is_num = bool(re.fullmatch(r"-?\d+(\.\d+)?", num)) \
                and not header
            if header:
                style = 3
            elif is_total:
                style = 9 if is_num else 6
            elif ri % 2 == 0:
                style = 8 if is_num else 5
            else:
                style = 7 if is_num else 4
            cells.append(cell(ref, num if is_num else val,
                              style, numeric=is_num))
        ht = ' ht="21" customHeight="1"' if header else ""
        sheet_rows.append(f'<row r="{rnum}"{ht}>' +
                          "".join(cells) + "</row>")
    cols = "".join(
        f'<col min="{i + 1}" max="{i + 1}" width="{w}" '
        f'customWidth="1"/>' for i, w in enumerate(widths))
    merges = ""
    if ncols > 1:
        merges = ('<mergeCells count="2">'
                  f'<mergeCell ref="A1:{last_col}1"/>'
                  f'<mergeCell ref="A2:{last_col}2"/>'
                  '</mergeCells>')
    last_row = len(rows) + 2
    sheet = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/'
        'spreadsheetml/2006/main">'
        '<sheetPr><pageSetUpPr fitToPage="1"/></sheetPr>'
        '<sheetViews><sheetView workbookViewId="0" '
        'showGridLines="0"><pane ySplit="3" topLeftCell="A4" '
        'activePane="bottomLeft" state="frozen"/></sheetView>'
        '</sheetViews>'
        '<pageSetup orientation="portrait" fitToWidth="1" '
        'fitToHeight="0" paperSize="9"/>'
        '<printOptions horizontalCentered="1"/>'
        '<cols>' + cols + '</cols><sheetData>' +
        "".join(sheet_rows) + '</sheetData>' + merges +
        (f'<autoFilter ref="A3:{last_col}{last_row}"/>'
         if ncols > 1 and len(rows) > 1 else "") +
        '</worksheet>')
    # fonts: 0 normal, 1 title white bold 16, 2 subtitle navy
    # bold 10, 3 header white bold, 4 total navy bold
    # fills: 0 none, 1 gray125, 2 navy, 3 gold, 4 light,
    # 5 white, 6 total-cream
    # borders: 0 none, 1 thin light-grey
    # numFmts: 164 = #,##0.00
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/'
        'spreadsheetml/2006/main">'
        '<numFmts count="1"><numFmt numFmtId="164" '
        'formatCode="#,##0.##"/></numFmts>'
        '<fonts count="5">'
        '<font><sz val="11"/><color rgb="FF1E2737"/>'
        '<name val="Calibri"/></font>'
        '<font><b/><sz val="16"/><color rgb="FFFFFFFF"/>'
        '<name val="Calibri"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF0B2342"/>'
        '<name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/>'
        '<name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><color rgb="FF0B2342"/>'
        '<name val="Calibri"/></font></fonts>'
        '<fills count="7">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid">'
        '<fgColor rgb="FF0B2342"/></patternFill></fill>'
        '<fill><patternFill patternType="solid">'
        '<fgColor rgb="FFE8A812"/></patternFill></fill>'
        '<fill><patternFill patternType="solid">'
        '<fgColor rgb="FFEFF3F9"/></patternFill></fill>'
        '<fill><patternFill patternType="solid">'
        '<fgColor rgb="FFFFFFFF"/></patternFill></fill>'
        '<fill><patternFill patternType="solid">'
        '<fgColor rgb="FFFBEFC8"/></patternFill></fill></fills>'
        '<borders count="2"><border/>'
        '<border><left style="thin">'
        '<color rgb="FFD9DFE8"/></left>'
        '<right style="thin"><color rgb="FFD9DFE8"/></right>'
        '<top style="thin"><color rgb="FFD9DFE8"/></top>'
        '<bottom style="thin"><color rgb="FFD9DFE8"/></bottom>'
        '</border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" '
        'fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" '
        'xfId="0" builtinId="0"/></cellStyles>'
        '<cellXfs count="10">'
        # 0 normal
        '<xf numFmtId="0" fontId="0" fillId="5" borderId="0" '
        'xfId="0" applyFill="1"/>'
        # 1 title
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" '
        'xfId="0" applyFont="1" applyFill="1" '
        'applyAlignment="1"><alignment vertical="center" '
        'indent="1"/></xf>'
        # 2 subtitle gold
        '<xf numFmtId="0" fontId="2" fillId="3" borderId="0" '
        'xfId="0" applyFont="1" applyFill="1" '
        'applyAlignment="1"><alignment vertical="center" '
        'indent="1"/></xf>'
        # 3 header navy
        '<xf numFmtId="0" fontId="3" fillId="2" borderId="1" '
        'xfId="0" applyFont="1" applyFill="1" applyBorder="1" '
        'applyAlignment="1"><alignment vertical="center" '
        'wrapText="1"/></xf>'
        # 4 band light
        '<xf numFmtId="0" fontId="0" fillId="4" borderId="1" '
        'xfId="0" applyFill="1" applyBorder="1" '
        'applyAlignment="1"><alignment vertical="center" '
        'wrapText="1"/></xf>'
        # 5 band white
        '<xf numFmtId="0" fontId="0" fillId="5" borderId="1" '
        'xfId="0" applyFill="1" applyBorder="1" '
        'applyAlignment="1"><alignment vertical="center" '
        'wrapText="1"/></xf>'
        # 6 total text
        '<xf numFmtId="0" fontId="4" fillId="6" borderId="1" '
        'xfId="0" applyFont="1" applyFill="1" applyBorder="1" '
        'applyAlignment="1"><alignment vertical="center" '
        'wrapText="1"/></xf>'
        # 7 num light
        '<xf numFmtId="164" fontId="0" fillId="4" borderId="1" '
        'xfId="0" applyNumberFormat="1" applyFill="1" '
        'applyBorder="1" applyAlignment="1">'
        '<alignment horizontal="right" vertical="center"/></xf>'
        # 8 num white
        '<xf numFmtId="164" fontId="0" fillId="5" borderId="1" '
        'xfId="0" applyNumberFormat="1" applyFill="1" '
        'applyBorder="1" applyAlignment="1">'
        '<alignment horizontal="right" vertical="center"/></xf>'
        # 9 num total
        '<xf numFmtId="164" fontId="4" fillId="6" borderId="1" '
        'xfId="0" applyNumberFormat="1" applyFont="1" '
        'applyFill="1" applyBorder="1" applyAlignment="1">'
        '<alignment horizontal="right" vertical="center"/></xf>'
        '</cellXfs></styleSheet>')
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/'
        'spreadsheetml/2006/main" xmlns:r="http://schemas.'
        'openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="NEXA AI" sheetId="1" r:id="rId1"/>'
        '</sheets></workbook>')
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/'
        '2006/content-types"><Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.'
        'relationships+xml"/><Default Extension="xml" '
        'ContentType="application/xml"/><Override '
        'PartName="/xl/workbook.xml" ContentType="application/vnd.'
        'openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.'
        'spreadsheetml.worksheet+xml"/><Override '
        'PartName="/xl/styles.xml" ContentType="application/vnd.'
        'openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '</Types>')
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/'
        'package/2006/relationships"><Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/'
        '2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/></Relationships>')
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/'
        'package/2006/relationships"><Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/'
        '2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/><Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/'
        '2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>')
    buf = _io.BytesIO()
    with _zip.ZipFile(buf, "w", _zip.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("xl/workbook.xml", workbook)
        z.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        z.writestr("xl/worksheets/sheet1.xml", sheet)
        z.writestr("xl/styles.xml", styles)
    return buf.getvalue()

def _gen_photo_thumb(image_b64: str) -> str:
    """Attached photo ka chhota thumbnail (PDF me lagane ke liye).
    Link chhota rahe isliye 180px JPEG; fail ho to ''."""
    try:
        import base64 as _b64
        import io as _io
        from PIL import Image as _Img
        raw = _b64.b64decode(image_b64)
        if len(raw) > 6_000_000:
            return ""
        im = _Img.open(_io.BytesIO(raw)).convert("RGB")
        w, h = im.size
        # CV screenshot (upar kaala hissa + lambi photo) ho to
        # left sidebar wali gol photo wala hissa crop karo
        top = im.crop((0, 0, w, max(1, h // 20))).convert("L")
        dark_top = sum(top.getdata()) / max(1, len(top.getdata())) < 35
        if h > 1.5 * w and dark_top:
            side = int(w * 0.255)
            cx, cy = int(w * 0.16), int(h * 0.242)
            x0 = max(0, min(w - side, cx - side // 2))
            y0 = max(0, min(h - side, cy - side // 2))
            im = im.crop((x0, y0, x0 + side, y0 + side))
        elif h > 1.15 * w and sum(
                im.crop((0, 0, max(1, w // 4), h)).convert("L")
                .getdata()) / max(1, (w // 4) * h) < 95:
            # CV page: dark sidebar baayein, gol photo usi me upar
            side = int(w * 0.24)
            cx, cy = int(w * 0.155), int(h * 0.145)
            x0 = max(0, min(w - side, cx - side // 2))
            y0 = max(0, min(h - side, cy - side // 2))
            im = im.crop((x0, y0, x0 + side, y0 + side))
        else:
            side = min(w, h)
            # Face aam taur par upar: square crop upar ki taraf
            x0 = (w - side) // 2
            y0 = max(0, (h - side) // 4)
            im = im.crop((x0, y0, x0 + side, y0 + side))
        im = im.resize((180, 180))
        buf = _io.BytesIO()
        im.save(buf, "JPEG", quality=55)
        out = _b64.b64encode(buf.getvalue()).decode()
        return out if len(out) < 16000 else ""
    except Exception:
        return ""


def _gen_photo_palette(image_b64: str) -> list:
    """Photo ke asal design rang: upar wali patti (header) aur
    baayein hisse (CV sidebar) ko zyada weight, safed/kaala/
    grey aur skin-tone chhod kar sabse bada saturated rang
    primary, dusra alag rang accent. PDF inhi rangon me banti
    hai taaki photo jaisi lage. Fail ho to [] (navy/gold)."""
    try:
        import base64 as _b64
        import io as _io
        from PIL import Image as _Img
        raw = _b64.b64decode(image_b64)
        if len(raw) > 6_000_000:
            return []
        im = _Img.open(_io.BytesIO(raw)).convert("RGB")
        im.thumbnail((128, 128))
        w, h = im.size
        px = im.load()
        buckets = {}
        for y in range(h):
            for x in range(w):
                r, g, b = px[x, y]
                mx, mn = max(r, g, b), min(r, g, b)
                if mx < 28 or mn > 232 or mx - mn < 42:
                    continue
                # skin tone (chehra) design rang nahi hai
                if r > g > b and r - b < 110 and g - b > 18 \
                        and mx > 110:
                    continue
                weight = 1.0
                if y < h * 0.20:
                    weight += 2.0      # header band
                if x < w * 0.34:
                    weight += 1.6      # sidebar
                key = (r // 36, g // 36, b // 36)
                ent = buckets.setdefault(key, [0.0, 0, 0, 0])
                ent[0] += weight
                ent[1] += r * weight
                ent[2] += g * weight
                ent[3] += b * weight
        ranked = []
        for weight, sr, sg, sb in buckets.values():
            if weight < max(6.0, w * h * 0.004):
                continue
            ranked.append((weight, (int(sr / weight),
                                    int(sg / weight),
                                    int(sb / weight))))
        ranked.sort(reverse=True)
        if not ranked:
            return []
        # Primary: upar ke rangon me se gehra wala (header/sidebar
        # par safed text padha jaye), warna sabse bada rang.
        primary = ranked[0][1]
        for _w, col in ranked[:4]:
            lum = (0.299 * col[0] + 0.587 * col[1]
                   + 0.114 * col[2]) / 255
            if lum <= 0.42:
                primary = col
                break
        out = [list(primary)]
        for _w, col in ranked:
            dist = sum((a - b) ** 2 for a, b in zip(col, primary))
            if dist > 9000 and max(col) - min(col) >= 72:
                out.append(list(col))
                break
        return out
    except Exception:
        return []

def _gen_photo_page(image_b64: str, max_b64: int) -> str:
    """Poori original photo (crop bilkul nahi, aspect waisa hi)
    PDF ke photo-page ke liye. Link-budget ke andar rehne ke
    liye size/quality kadam-kadam kam hota hai; budget me na
    aaye to '' (recreated colour document phir bhi banta hai)."""
    try:
        import base64 as _b64
        import io as _io
        from PIL import Image as _Img, ImageEnhance as _Enh
        raw = _b64.b64decode(image_b64)
        if len(raw) > 6_000_000 or max_b64 < 4000:
            return ""
        im = _Img.open(_io.BytesIO(raw))
        if im.mode in ("RGBA", "LA", "P"):
            bg = _Img.new("RGB", im.size, (255, 255, 255))
            im = im.convert("RGBA")
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        im = _Enh.Contrast(im).enhance(1.06)
        im = _Enh.Sharpness(im).enhance(1.25)
        for max_dim, quality in ((760, 62), (660, 56), (570, 50),
                                 (490, 46), (420, 43), (350, 40),
                                 (290, 38)):
            cand = im.copy()
            cand.thumbnail((max_dim, max_dim))
            buf = _io.BytesIO()
            cand.save(buf, "JPEG", quality=quality, optimize=True)
            out = _b64.b64encode(buf.getvalue()).decode()
            if len(out) <= max_b64:
                return out
        return ""
    except Exception:
        return ""


def _gen_pdf_bytes(title: str, content: str,
                   photo_b64: str = "", page_photo_b64: str = "",
                   palette=None, hint: str = "") -> bytes:
    """Colour premium PDF: CV/resume par dark-blue sidebar + gold
    headings (user ke CV design jaisa), baaki documents par colour
    header band, styled headings/tables, footer + page number.
    Photo attached ho to CV me gol photo lagti hai."""
    NAVY = (0.043, 0.137, 0.259)
    NAVY2 = (0.075, 0.208, 0.388)
    GOLD = (0.910, 0.659, 0.071)
    PURPLE = (0.486, 0.227, 0.929)
    INK = (0.118, 0.153, 0.216)
    GREY = (0.380, 0.420, 0.482)
    LIGHT = (0.937, 0.953, 0.976)
    LINE = (0.851, 0.875, 0.910)
    WHITE = (1.0, 1.0, 1.0)
    PW, PH = 595.0, 842.0
    # Photo ke asal rang milein to wahi design rang (header/
    # sidebar primary, headings/lines accent); na milein to
    # premium navy/gold. Primary gehra rakha jata hai taaki
    # safed text hamesha padha jaye.
    try:
        _pal = [tuple(max(0, min(255, int(v))) / 255 for v in c)
                for c in (palette or []) if len(c) == 3]
    except Exception:
        _pal = []
    if _pal:
        _p = _pal[0]
        _lum = 0.299 * _p[0] + 0.587 * _p[1] + 0.114 * _p[2]
        if _lum > 0.34:
            _f = 0.34 / max(_lum, 0.01)
            _p = tuple(v * _f for v in _p)
        NAVY = _p
        NAVY2 = tuple(min(1.0, v * 1.45 + 0.03) for v in _p)
        if len(_pal) > 1:
            _a = _pal[1]
            _alum = 0.299 * _a[0] + 0.587 * _a[1] + 0.114 * _a[2]
            if 0.12 <= _alum <= 0.82:
                GOLD = _a

    def clean(s):
        s = (str(s).replace("₹", "Rs. ").replace("✦", "")
             .replace("—", "-").replace("–", "-")
             .replace("“", '"').replace("”", '"')
             .replace("‘", "'").replace("’", "'")
             .replace("•", "-").replace("◦", "-")
             .replace("📄", "").replace("📊", ""))
        return s.encode("latin-1", "ignore").decode("latin-1")

    def esc(s):
        return s.replace("\\", "\\\\").replace("(", "\\(") \
                .replace(")", "\\)")

    def twidth(s, size, bold=False):
        w = 0.0
        for ch in s:
            if ch in " iljtf.,:;'|!()[]":
                w += 0.30
            elif ch in "mwMW@%":
                w += 0.88
            elif ch.isupper():
                w += 0.68
            elif ch.isdigit():
                w += 0.556
            elif ch in "-_/\\":
                w += 0.36
            else:
                w += 0.50
        return w * size * (1.04 if bold else 1.0)

    def wrap(s, maxw, size, bold=False):
        words = str(s).split()
        if not words:
            return [""]
        lines, cur = [], ""
        for wd in words:
            while twidth(wd, size, bold) > maxw and len(wd) > 4:
                cut = max(4, int(len(wd) * maxw /
                                 twidth(wd, size, bold)))
                if cur:
                    lines.append(cur)
                    cur = ""
                lines.append(wd[:cut])
                wd = wd[cut:]
            trial = (cur + " " + wd).strip()
            if cur and twidth(trial, size, bold) > maxw:
                lines.append(cur)
                cur = wd
            else:
                cur = trial
        if cur:
            lines.append(cur)
        return lines or [""]

    # ---- page ops ----
    pages = [[]]          # har page ke PDF operators

    def ops(page):
        while len(pages) <= page:
            pages.append([])
        return pages[page]

    def rect(page, x, y, w, h, color):
        ops(page).append(
            f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg "
            f"{x:.1f} {y:.1f} {w:.1f} {h:.1f} re f")

    def line(page, x1, y1, x2, y2, color, width=1.0):
        ops(page).append(
            f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG "
            f"{width:.2f} w {x1:.1f} {y1:.1f} m "
            f"{x2:.1f} {y2:.1f} l S")

    def text(page, x, y, s, size=10.5, bold=False, color=INK):
        if not s:
            return
        ops(page).append(
            f"BT /{'F2' if bold else 'F1'} {size:.1f} Tf "
            f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg "
            f"1 0 0 1 {x:.1f} {y:.1f} Tm ({esc(s)}) Tj ET")

    # ---- content parse ----
    junk_re = re.compile(
        r"(pdf (file )?(taiyar|ready|taiyaar)|download link|"
        r"link neeche|made with nexa|file ready hai|"
        r"excel file taiyar|^\[next\])", re.I)
    known_heads = {
        "professional summary", "summary", "profile", "objective",
        "work experience", "experience", "employment history",
        "skills", "key skills", "technical skills", "languages",
        "education", "contact", "contact information",
        "key strengths", "strengths", "available for",
        "certifications", "certificates", "projects", "hobbies",
        "interests", "personal details", "personal information",
        "references", "achievements", "responsibilities",
        "qualifications", "about me", "career objective"}
    blocks = []   # (kind, data) kind: head/para/bullet/table/kv/sub
    cur_table = []

    def flush_table():
        nonlocal cur_table
        if len(cur_table) >= 2:
            blocks.append(("table", cur_table))
        elif cur_table:
            for r in cur_table:
                blocks.append(("para", "  |  ".join(r)))
        cur_table = []

    title_clean = clean(title).strip() or "NEXA AI Document"
    for raw in clean(content).splitlines():
        s = raw.rstrip()
        st = s.strip()
        if not st or st in ("---", "***", "___"):
            flush_table()
            continue
        if junk_re.search(st) or "/gen/" in st:
            continue
        if st.startswith("|") and st.endswith("|") and \
                st.count("|") >= 3:
            cells = [c.strip().strip("*").strip()
                     for c in st.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c or "-")
                   for c in cells):
                continue
            cur_table.append(cells)
            continue
        flush_table()
        st2 = st.replace("**", "").strip()
        if st.startswith("#"):
            head = st.lstrip("# ").replace("**", "").strip()
            if head.lower() == title_clean.lower():
                continue
            blocks.append(("head", head))
            continue
        if re.match(r"^[-*]\s+", st):
            blocks.append(("bullet",
                           re.sub(r"^[-*]\s+", "", st2)))
            continue
        if re.match(r"^\d+[.)]\s+", st):
            blocks.append(("bullet", st2))
            continue
        low = st2.lower().rstrip(":")
        is_caps = (len(st2) >= 3 and len(st2) <= 48 and
                   any(c.isalpha() for c in st2) and
                   st2 == st2.upper() and
                   not re.search(r"\d{4}", st2))
        if low in known_heads or (is_caps and
                                  len(st2.split()) <= 5):
            blocks.append(("head", st2.rstrip(":")))
            continue
        m = re.match(r"^([A-Za-z][A-Za-z /]{1,28}):\s+(.+)$", st2)
        if m and len(m.group(2)) <= 90:
            blocks.append(("kv", (m.group(1).strip(),
                                  m.group(2).strip())))
            continue
        if st.startswith("*") and st.endswith("*") and \
                len(st) > 2:
            blocks.append(("sub", st.strip("*").strip()))
            continue
        blocks.append(("para", st2))
    flush_table()

    is_cv = hint in ("cv", "resume") or bool(re.search(
        r"\b(resume|cv|curriculum vitae)\b", title_clean, re.I)) or \
        sum(1 for k, d in blocks if k == "head" and
            str(d).lower() in known_heads) >= 3

    # photo embed taiyar karo
    photo_jpeg = b""
    if photo_b64:
        try:
            import base64 as _b64
            import io as _io
            from PIL import Image as _Img
            raw = _b64.b64decode(photo_b64)
            im = _Img.open(_io.BytesIO(raw)).convert("RGB")
            w, h = im.size
            side = min(w, h)
            im = im.crop(((w - side) // 2,
                          max(0, (h - side) // 4),
                          (w - side) // 2 + side,
                          max(0, (h - side) // 4) + side))
            im = im.resize((240, 240))
            buf = _io.BytesIO()
            im.save(buf, "JPEG", quality=72)
            photo_jpeg = buf.getvalue()
        except Exception:
            photo_jpeg = b""

    def draw_photo(page, cx, cy, r):
        # gol clip + photo + gold ring
        k = 0.5523 * r
        ops(page).append(
            f"q {cx - r:.1f} {cy - r:.1f} {2 * r:.1f} {2 * r:.1f} "
            f"re W n")  # safety clip (circle path neeche)
        ops(page).pop()
        ops(page).append(
            "q "
            f"{cx + r:.1f} {cy:.1f} m "
            f"{cx + r:.1f} {cy + k:.1f} {cx + k:.1f} {cy + r:.1f} "
            f"{cx:.1f} {cy + r:.1f} c "
            f"{cx - k:.1f} {cy + r:.1f} {cx - r:.1f} {cy + k:.1f} "
            f"{cx - r:.1f} {cy:.1f} c "
            f"{cx - r:.1f} {cy - k:.1f} {cx - k:.1f} {cy - r:.1f} "
            f"{cx:.1f} {cy - r:.1f} c "
            f"{cx + k:.1f} {cy - r:.1f} {cx + r:.1f} {cy - k:.1f} "
            f"{cx + r:.1f} {cy:.1f} c h W n "
            f"{2 * r:.1f} 0 0 {2 * r:.1f} {cx - r:.1f} "
            f"{cy - r:.1f} cm /Im1 Do Q")
        ops(page).append(
            f"{GOLD[0]:.3f} {GOLD[1]:.3f} {GOLD[2]:.3f} RG 2.2 w "
            f"{cx + r:.1f} {cy:.1f} m "
            f"{cx + r:.1f} {cy + k:.1f} {cx + k:.1f} {cy + r:.1f} "
            f"{cx:.1f} {cy + r:.1f} c "
            f"{cx - k:.1f} {cy + r:.1f} {cx - r:.1f} {cy + k:.1f} "
            f"{cx - r:.1f} {cy:.1f} c "
            f"{cx - r:.1f} {cy - k:.1f} {cx - k:.1f} {cy - r:.1f} "
            f"{cx:.1f} {cy - r:.1f} c "
            f"{cx + k:.1f} {cy - r:.1f} {cx + r:.1f} {cy - k:.1f} "
            f"{cx + r:.1f} {cy:.1f} c h S")

    class Flow:
        """Ek column ka flow: page/y khud sambhalta hai."""
        def __init__(self, x, w, top, bottom=46):
            self.x, self.w = x, w
            self.top, self.bottom = top, bottom
            self.page, self.y = 0, top

        def need(self, h):
            if self.y - h < self.bottom:
                self.page += 1
                self.y = self.top if self.page else self.y
                ops(self.page)
                return True
            return False

        def para(self, s, size=10.5, bold=False, color=INK,
                 leading=15, gap=4, indent=0):
            for ln in wrap(s, self.w - indent, size, bold):
                self.need(leading)
                self.y -= leading
                text(self.page, self.x + indent,
                     self.y + (leading - size), ln, size, bold,
                     color)
            self.y -= gap

        def bullet(self, s, size=10.5, color=INK, dot=GOLD,
                   leading=15, gap=2):
            lines = wrap(s, self.w - 14, size)
            for i, ln in enumerate(lines):
                self.need(leading)
                self.y -= leading
                if i == 0:
                    rect(self.page, self.x + 1,
                         self.y + leading - size + 2.5, 4, 4, dot)
                text(self.page, self.x + 14,
                     self.y + (leading - size), ln, size,
                     False, color)
            self.y -= gap

    def draw_table(flow, rows):
        ncols = max(len(r) for r in rows)
        rows = [r + [""] * (ncols - len(r)) for r in rows]
        weights = []
        for c in range(ncols):
            weights.append(min(34, max(6, max(
                len(r[c]) for r in rows))))
        total_w = flow.w
        widths = [total_w * wgt / sum(weights) for wgt in weights]
        for ri, row in enumerate(rows):
            header = ri == 0
            is_total = bool(re.search(r"\b(total|grand total|"
                                      r"subtotal)\b",
                                      " ".join(row), re.I))
            cell_lines = [wrap(row[c], widths[c] - 12,
                               9.5, header or is_total)
                          for c in range(ncols)]
            rh = max(len(cl) for cl in cell_lines) * 13 + 8
            if flow.need(rh) and not header:
                draw_table_header(flow, rows[0], widths)
            y0 = flow.y - rh
            bg = NAVY if header else (
                (0.988, 0.937, 0.800) if is_total else
                (LIGHT if ri % 2 == 0 else WHITE))
            rect(flow.page, flow.x, y0, total_w, rh, bg)
            cx = flow.x
            for c in range(ncols):
                numeric = bool(re.fullmatch(
                    r"[-+]?[\d,]+(\.\d+)?%?",
                    row[c].replace("Rs.", "").strip()))
                for li, ln in enumerate(cell_lines[c]):
                    tx = cx + 6
                    if numeric and not header:
                        tx = cx + widths[c] - 6 - twidth(
                            ln, 9.5, is_total)
                    text(flow.page, tx,
                         flow.y - 15 - li * 13, ln, 9.5,
                         header or is_total,
                         WHITE if header else INK)
                line(flow.page, cx, y0, cx, flow.y, LINE, 0.6)
                cx += widths[c]
            line(flow.page, cx, y0, cx, flow.y, LINE, 0.6)
            line(flow.page, flow.x, y0, flow.x + total_w, y0,
                 LINE, 0.6)
            flow.y = y0
        flow.y -= 8

    def draw_table_header(flow, row, widths):
        rh = 21
        flow.need(rh)
        y0 = flow.y - rh
        rect(flow.page, flow.x, y0, flow.w, rh, NAVY)
        cx = flow.x
        for c, val in enumerate(row):
            text(flow.page, cx + 6, flow.y - 15,
                 wrap(val, widths[c] - 12, 9.5, True)[0],
                 9.5, True, WHITE)
            cx += widths[c]
        flow.y = y0

    if is_cv:
        # ---------- CV layout: sidebar + main ----------
        name, profession = "", ""
        contact_lines = []
        sections = []       # (heading, [(kind, data)...])
        cur = None
        for kind, data in blocks:
            if kind == "head":
                cur = (str(data), [])
                sections.append(cur)
                continue
            if cur is None:
                if kind == "kv":
                    k, v = data
                    kl = k.lower()
                    if kl in ("name", "full name"):
                        name = v
                    elif kl in ("profession", "title", "role",
                                "job title", "position"):
                        profession = v
                    else:
                        contact_lines.append(v)
                elif kind == "para" and not name and \
                        len(str(data).split()) <= 4:
                    name = str(data)
                elif kind == "para":
                    contact_lines.append(str(data))
                continue
            cur[1].append((kind, data))
        if not name:
            name = re.sub(r"[-|].*$", "", title_clean).strip()
            name = re.sub(r"\b(resume|cv)\b", "", name,
                          flags=re.I).strip(" -") or "Resume"
        if not profession:
            m = re.search(r"[-|]\s*(.+)$", title_clean)
            if m and not re.search(r"resume|cv", m.group(1), re.I):
                profession = m.group(1).strip()
        side_keys = ("contact", "skill", "language", "education",
                     "personal", "hobb", "interest", "reference")
        side_secs, main_secs = [], []
        for head, items in sections:
            if any(k in head.lower() for k in side_keys):
                side_secs.append((head, items))
            else:
                main_secs.append((head, items))
        if contact_lines and not any(
                "contact" in h.lower() for h, _ in side_secs):
            side_secs.insert(0, ("CONTACT",
                                 [("para", c)
                                  for c in contact_lines]))
        elif contact_lines:
            for i, (h, items) in enumerate(side_secs):
                if "contact" in h.lower():
                    side_secs[i] = (h, [("para", c) for c in
                                        contact_lines] + items)
                    break

        SB_W = 185.0
        side = Flow(22, SB_W - 40, PH - 34)
        if photo_jpeg:
            draw_photo(0, SB_W / 2, PH - 92, 52)
            side.y = PH - 168
        for head, items in side_secs:
            side.need(34)
            side.y -= 16
            text(side.page, side.x, side.y, head.upper(),
                 11.5, True, GOLD)
            line(side.page, side.x, side.y - 5,
                 side.x + 34, side.y - 5, GOLD, 1.6)
            side.y -= 12
            for kind, data in items:
                if kind == "bullet":
                    side.bullet(str(data), 9.8, WHITE,
                                leading=14, gap=3)
                elif kind == "kv":
                    side.para(f"{data[0]}: {data[1]}", 9.8,
                              color=WHITE, leading=14, gap=3)
                elif kind == "table":
                    for r in data:
                        side.para("  ".join(r), 9.8, color=WHITE,
                                  leading=14, gap=3)
                else:
                    side.para(str(data), 9.8, color=WHITE,
                              leading=14, gap=3)
            side.y -= 8

        main = Flow(SB_W + 26, PW - SB_W - 52, PH - 40)
        for ln in wrap(name.upper(), main.w, 21, True):
            main.y -= 25
            text(0, main.x, main.y, ln, 21, True, NAVY)
        if profession:
            for ln in wrap(profession.upper(), main.w, 10.5, True):
                main.y -= 16
                text(0, main.x, main.y, ln, 10.5, True, GOLD)
        main.y -= 8
        line(0, main.x, main.y, main.x + main.w, main.y, GOLD, 2)
        main.y -= 6
        for head, items in main_secs:
            main.need(40)
            main.y -= 18
            text(main.page, main.x, main.y, head.upper(),
                 12, True, NAVY)
            main.y -= 4
            line(main.page, main.x, main.y,
                 main.x + main.w, main.y, LINE, 0.8)
            main.y -= 8
            for kind, data in items:
                if kind == "bullet" and "READY TO JOIN" in \
                        str(data).upper():
                    main.need(34)
                    main.y -= 30
                    rect(main.page, main.x, main.y, main.w, 26,
                         NAVY)
                    _t = str(data).upper()
                    text(main.page,
                         main.x + (main.w - twidth(_t, 10.5, True)) / 2,
                         main.y + 9, _t, 10.5, True, WHITE)
                    main.y -= 6
                elif kind == "bullet":
                    main.bullet(str(data), 10.3, INK, leading=14.5)
                elif kind == "kv":
                    main.para(f"{data[0]}: {data[1]}", 10.3,
                              leading=14.5, gap=3)
                elif kind == "sub":
                    main.para(str(data), 10.3, bold=False,
                              color=GREY, leading=14.5, gap=3)
                elif kind == "table":
                    draw_table(main, data)
                else:
                    # "Electrician | Saudi Arabia" jaisi line bold
                    bold = "|" in str(data) and \
                        len(str(data)) <= 60
                    main.para(str(data), 10.8 if bold else 10.3,
                              bold=bold, color=NAVY if bold else INK,
                              leading=15, gap=4)
            main.y -= 6
        # sidebar background har page par (ops ke shuru me)
        for i in range(len(pages)):
            pages[i].insert(0,
                f"{NAVY[0]:.3f} {NAVY[1]:.3f} {NAVY[2]:.3f} rg "
                f"0 0 {SB_W:.0f} {PH:.0f} re f "
                f"{GOLD[0]:.3f} {GOLD[1]:.3f} {GOLD[2]:.3f} rg "
                f"{SB_W:.0f} 0 3 {PH:.0f} re f")
    else:
        # ---------- General colour document ----------
        flow = Flow(48, PW - 96, PH - 128)
        # header band page 1
        rect(0, 0, PH - 96, PW, 96, NAVY)
        rect(0, 0, PH - 100, PW, 4, GOLD)
        rect(0, PW - 120, PH - 96, 120, 96, NAVY2)
        rect(0, PW - 124, PH - 96, 4, 96, PURPLE)
        tsize = 20 if len(title_clean) <= 34 else (
            16 if len(title_clean) <= 55 else 13.5)
        ty = PH - 44
        for ln in wrap(title_clean, PW - 170, tsize, True)[:2]:
            text(0, 48, ty, ln, tsize, True, WHITE)
            ty -= tsize + 5
        text(0, 48, PH - 86, "NEXA AI  by  Zindagi", 9.5, True,
             GOLD)
        if not photo_jpeg:
            text(0, PW - 82, PH - 72, "N", 46, True, GOLD)
        if photo_jpeg:
            draw_photo(0, PW - 62, PH - 48, 34)
        for kind, data in blocks:
            if kind == "head":
                flow.need(44)
                flow.y -= 20
                rect(flow.page, flow.x, flow.y - 3, 5, 15, GOLD)
                text(flow.page, flow.x + 13, flow.y,
                     str(data), 13.5, True, NAVY)
                flow.y -= 7
                line(flow.page, flow.x, flow.y,
                     flow.x + flow.w, flow.y, LINE, 0.8)
                flow.y -= 10
            elif kind == "bullet":
                flow.bullet(str(data))
            elif kind == "kv":
                flow.need(17)
                flow.y -= 15
                text(flow.page, flow.x, flow.y, data[0] + ":",
                     10.5, True, NAVY)
                kw = twidth(data[0] + ": ", 10.5, True) + 5
                vlines = wrap(data[1], flow.w - kw, 10.5)
                text(flow.page, flow.x + kw, flow.y,
                     vlines[0], 10.5, False, INK)
                for extra in vlines[1:]:
                    flow.need(15)
                    flow.y -= 15
                    text(flow.page, flow.x + kw, flow.y,
                         extra, 10.5, False, INK)
                flow.y -= 3
            elif kind == "table":
                draw_table(flow, data)
            elif kind == "sub":
                flow.para(str(data), 10.5, color=GREY)
            else:
                flow.para(str(data))

    # ---- Original photo page: photo waisi ki waisi, poori ----
    page_jpeg, page_w, page_h = b"", 0, 0
    if page_photo_b64:
        try:
            import base64 as _b64
            import io as _io
            from PIL import Image as _Img
            _raw = _b64.b64decode(page_photo_b64)
            _im = _Img.open(_io.BytesIO(_raw)).convert("RGB")
            page_w, page_h = _im.size
            _buf = _io.BytesIO()
            _im.save(_buf, "JPEG", quality=80)
            page_jpeg = _buf.getvalue()
        except Exception:
            page_jpeg, page_w, page_h = b"", 0, 0
    if page_jpeg and page_w and page_h:
        pg = len(pages)
        ops(pg)
        rect(pg, 0, PH - 64, PW, 64, NAVY)
        rect(pg, 0, PH - 68, PW, 4, GOLD)
        text(pg, 48, PH - 42, "Original Photo", 17, True, WHITE)
        text(pg, 48, PH - 58, title_clean[:70], 9.5, True, GOLD)
        box_x, box_y = 42.0, 52.0
        box_w, box_h = PW - 84, PH - 68 - 52 - 14
        scale = min(box_w / page_w, box_h / page_h)
        iw, ih = page_w * scale, page_h * scale
        ix = box_x + (box_w - iw) / 2
        iy = box_y + (box_h - ih) / 2
        rect(pg, ix - 3, iy - 3, iw + 6, ih + 6, GOLD)
        ops(pg).append(
            f"q {iw:.1f} 0 0 {ih:.1f} {ix:.1f} {iy:.1f} cm "
            f"/Im2 Do Q")

    # footer har page
    for i in range(len(pages)):
        if not is_cv:
            line(i, 48, 34, PW - 48, 34, LINE, 0.7)
            rect(i, 48, 38, 5, 5, GOLD)
            text(i, 58, 37, "Made with NEXA AI by Zindagi",
                 8.5, False, GREY)
            pn = f"{i + 1} / {len(pages)}"
            text(i, PW - 48 - twidth(pn, 8.5), 37, pn,
                 8.5, False, GREY)
        else:
            text(i, 22, 24, "Made with NEXA AI", 8, False,
                 (0.65, 0.72, 0.85))

    # ---- PDF assemble ----
    objs = []

    def add(body):
        objs.append(body if isinstance(body, bytes)
                    else body.encode("latin-1"))
        return len(objs)

    font1 = add("<< /Type /Font /Subtype /Type1 /BaseFont "
                "/Helvetica /Encoding /WinAnsiEncoding >>")
    font2 = add("<< /Type /Font /Subtype /Type1 /BaseFont "
                "/Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    img_id = 0
    if photo_jpeg:
        img_id = add(
            b"<< /Type /XObject /Subtype /Image /Width 240 "
            b"/Height 240 /ColorSpace /DeviceRGB "
            b"/BitsPerComponent 8 /Filter /DCTDecode /Length " +
            str(len(photo_jpeg)).encode() + b" >>\nstream\n" +
            photo_jpeg + b"\nendstream")
    page_img_id = 0
    if page_jpeg:
        page_img_id = add(
            b"<< /Type /XObject /Subtype /Image /Width " +
            str(page_w).encode() + b" /Height " +
            str(page_h).encode() +
            b" /ColorSpace /DeviceRGB /BitsPerComponent 8 "
            b"/Filter /DCTDecode /Length " +
            str(len(page_jpeg)).encode() + b" >>\nstream\n" +
            page_jpeg + b"\nendstream")
    page_ids = []
    for lines in pages:
        stream = ("\n".join(lines)).encode("latin-1")
        cid = add(b"<< /Length " + str(len(stream)).encode() +
                  b" >>\nstream\n" + stream + b"\nendstream")
        _xo = []
        if img_id:
            _xo.append(f"/Im1 {img_id} 0 R")
        if page_img_id:
            _xo.append(f"/Im2 {page_img_id} 0 R")
        xobj = (" /XObject << " + " ".join(_xo) + " >>") if _xo \
            else ""
        pid = add(f"<< /Type /Page /Parent PAGES_ID 0 R "
                  f"/MediaBox [0 0 595 842] /Contents {cid} 0 R "
                  f"/Resources << /Font << /F1 {font1} 0 R "
                  f"/F2 {font2} 0 R >>{xobj} >> >>")
        page_ids.append(pid)
    pages_id = add("<< /Type /Pages /Kids [" +
                   " ".join(f"{p} 0 R" for p in page_ids) +
                   f"] /Count {len(page_ids)} >>")
    catalog_id = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        body = body.replace(b"PAGES_ID", str(pages_id).encode())
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root "
            f"{catalog_id} 0 R >>\nstartxref\n{xref}\n%%EOF\n"
            ).encode()
    return bytes(out)

def _gen_filename(title: str, ext: str) -> str:
    name = re.sub(r"[^A-Za-z0-9]+", "-", title or "").strip("-")
    return (name[:50] or "nexa-ai") + "." + ext

@app.get("/gen/image")
def gen_image(d: str = "", prompt: str = "", w: int = 1024,
              h: int = 1024, dl: int = 0):
    """Free photo generation (Pollinations flux, no key)."""
    import urllib.request
    from fastapi.responses import JSONResponse, Response
    data = _gen_decode(d)
    prompt = str(data.get("p") or prompt)[:300].strip()
    seed = int(data.get("seed") or 42) % 1000000
    if not prompt:
        return JSONResponse({"error": "prompt chahiye"},
                            status_code=400)
    if re.search(r"\b(nude|naked|porn|sex|erotic|child|minor|"
                 r"underage|rape|gore)\b", prompt, re.I):
        return JSONResponse(
            {"error": "Ye photo nahi ban sakti"}, status_code=400)
    w = max(256, min(int(w or 1024), 1024))
    h = max(256, min(int(h or 1024), 1024))
    url = ("https://image.pollinations.ai/prompt/" +
           urllib.parse.quote(prompt) +
           f"?width={w}&height={h}&seed={seed}&model=flux"
           "&nologo=true&referrer=nexa-search")
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "NexaSearch/1.0"})
        with urllib.request.urlopen(req, timeout=25) as res:
            ctype = res.headers.get("Content-Type", "")
            raw = res.read(8_000_001)
        if not ctype.startswith("image/") or len(raw) > 8_000_000 \
                or len(raw) < 1000:
            raise RuntimeError("image nahi aayi")
    except Exception:
        return JSONResponse(
            {"error": "Photo abhi nahi ban payi, thodi der baad "
                      "phir try karo"}, status_code=502)
    disp = "attachment" if dl else "inline"
    return Response(
        content=raw, media_type=ctype.split(";")[0],
        headers={"Content-Disposition":
                 f'{disp}; filename="nexa-photo.jpg"',
                 "Cache-Control": "public, max-age=86400"})

@app.get("/gen/pdf")
def gen_pdf(d: str = "", title: str = "NEXA AI Document",
            text: str = ""):
    from fastapi.responses import JSONResponse, Response
    data = _gen_decode(d)
    title = str(data.get("t") or title)[:120]
    text = str(data.get("c") or text)[:12000]
    if not text.strip():
        return JSONResponse({"error": "content chahiye"},
                            status_code=400)
    return Response(
        content=_gen_pdf_bytes(title, text,
                               str(data.get("ph") or ""),
                               str(data.get("pg") or ""),
                               data.get("pal"),
                               str(data.get("hint") or "")),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=\"" +
                 _gen_filename(title, "pdf") + "\"",
                 "Cache-Control": "public, max-age=86400"})

@app.get("/gen/xlsx")
def gen_xlsx(d: str = "", title: str = "NEXA AI Table",
             text: str = ""):
    from fastapi.responses import JSONResponse, Response
    data = _gen_decode(d)
    title = str(data.get("t") or title)[:120]
    text = str(data.get("c") or text)[:12000]
    if not text.strip():
        return JSONResponse({"error": "content chahiye"},
                            status_code=400)
    return Response(
        content=_gen_xlsx_bytes(title, text),
        media_type=("application/vnd.openxmlformats-officedocument"
                    ".spreadsheetml.sheet"),
        headers={"Content-Disposition": "attachment; filename=\"" +
                 _gen_filename(title, "xlsx") + "\"",
                 "Cache-Control": "public, max-age=86400"})

@app.get("/gen/csv")
def gen_csv(d: str = "", title: str = "NEXA AI Table",
            text: str = ""):
    import csv as _csv
    import io as _io
    from fastapi.responses import JSONResponse, Response
    data = _gen_decode(d)
    title = str(data.get("t") or title)[:120]
    text = str(data.get("c") or text)[:12000]
    if not text.strip():
        return JSONResponse({"error": "content chahiye"},
                            status_code=400)
    buf = _io.StringIO()
    _csv.writer(buf).writerows(_gen_rows(text))
    return Response(
        content=("\ufeff" + buf.getvalue()).encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=\"" +
                 _gen_filename(title, "csv") + "\"",
                 "Cache-Control": "public, max-age=86400"})


@app.get("/ai")
def ai_answer(q: str = Query(..., min_length=1), lang: str = "auto",
              context: str = "", model: str = "auto",
              incognito: str = ""):
    _priv = _is_private_flag(incognito)
    # Follow-up: asal sawal alag, purani baat-cheet context.
    # Naya topic ho to context ignore (reset), repeat nahi hoga.
    q, conv_ctx = _split_conversation(q[:4000])
    model = model if model in ("groq", "gemini",
                                "openrouter") else "auto"
    if context and not conv_ctx:
        words = re.findall(r"[a-z0-9\u0900-\u097f\u0600-\u06ff]+",
                           q.lower())
        if len(words) <= 8 and _FOLLOWUP_RE.search(q.strip()):
            conv_ctx = context[-1800:]
    """Asli AI jawab. Key Vercel env me hai. Ultra fast: instant jawab,
    cache, chhota prompt, persistent connection."""
    import urllib.request
    from fastapi.responses import JSONResponse

    # 1) Turant jawab (calculator, samay, salaam...) - millisecond me
    instant = _instant_answer(q, lang)
    if instant:
        return {"query": q, "answer": instant, "sources": [],
                "instant": True}

    intent = _ai_intent(q)
    student = intent == "student"
    # 2) Cache: wahi sawal dobara = turant jawab. Follow-up ka
    # cache context ke saath, taaki dusre topic ka jawab na mile.
    cache_key = (_ai_cache_key(q, lang) + "|gen13|" + intent
                 + "|" + model
                 + ("|" + str(abs(hash(conv_ctx)) % 999999)
                    if conv_ctx else ""))
    hit = None if _priv else AI_CACHE.get(cache_key)
    _ttl = 600 if _ai_live_kind(q, intent) in ("news", "fresh") \
        else _AI_CACHE_TTL
    if hit and _time.time() - hit[0] < _ttl:
        return JSONResponse(
            {**hit[1], "cached": True},
            headers={"Cache-Control": "public, max-age=300, "
                     "s-maxage=3600, stale-while-revalidate=86400"})

    key = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key and not gemini_key and not or_key:
        return JSONResponse(
            {"error": "AI key abhi nahi lagi"}, status_code=503)
    search_q = q
    # Language instruction search ko kharab karti hai (hindi me likho
    # par dictionary/news aa jata tha) - search se hatao
    search_q = re.sub(
        r"(roman hindi|roman urdu|hindi wali english|hinglish|hindi|"
        r"english|arabic|urdu)\s*(me|mein|mai)?\s*"
        r"(likho|batao|jawab do|jawab|bolo)?", " ", search_q,
        flags=re.I).strip() or q
    if conv_ctx:
        prev = re.findall(r"User: (.+)", conv_ctx)
        if prev:
            search_q = (prev[-1][:80] + " " + q)[:160]
    top = _ai_topic_sources(q, lang, _priv)
    if top is None:
        top = search(q=search_q, limit=10 if student else 3,
                     private=_priv)["results"]
    if student:
        top = _education_sources(q, top)
        if len(top) < 2:
            extra = _education_sources(
                q, search(q=q + " wikipedia NCERT", limit=10, private=_priv)["results"])
            seen = {r["url"] for r in top}
            top += [r for r in extra if r["url"] not in seen]
            top = top[:3]
    # Factual/news sawal par live web context hamesha (sirf
    # len(top)<2 par nahi): khabar par Bing News + web, factual
    # par web results own index ke saath merge.
    live_kind = _ai_live_kind(q, intent)
    if live_kind:
        try:
            top = _ai_live_sources(q, search_q, top, live_kind, _priv)
        except Exception:
            pass
    context = "\n".join(
        f"[{i + 1}] {r['title']}: {r['snippet'][:220]}"
        for i, r in enumerate(top))
    fallback_lang = ("English" if lang == "en" else
                     "Hindi (Devanagari)" if lang == "hi" else
                     "Arabic" if lang == "ar" else
                     "the same language as the sources")
    prompt = (
        "You are NEXA SEARCH's AI assistant, like Google AI: "
        "answer every kind of question - general knowledge, "
        "education, how-to, comparison, translation, writing, "
        "coding basics, daily life. "
        + _CAPABILITIES
        + (_GEN_PROMPT if _gen_detect(q) in
           ("pdf", "excel", "csv") else "")
        + _UNDERSTAND
        + (_STUDENT_FORMAT if student else _AI_FORMATS[intent])
        + ("This is a FOLLOW-UP. Conversation so far:\n"
           + conv_ctx + "\nResolve words like uski/woh/it from "
           "the conversation. Answer ONLY the follow-up "
           "question below; do NOT repeat the previous answer.\n"
           if conv_ctx else "")
        + "Today's date is " + _time.strftime("%d %B %Y")
        + "; calculate ages/current facts from it. "
        + "For current/news/price/score questions use the "
        "sources; if sources do not confirm it, say so plainly "
        "instead of inventing. "
        + ("LIVE WEB SOURCES are included below: prefer the "
           "newest live source for current facts, mention the "
           "date if the source shows it, and if live sources "
           "conflict say so plainly. " if live_kind else "")
        + (("LANGUAGE OVERRIDE: user asked for a specific "
            "language - reply in " + _lang_override(q) +
            " for the WHOLE answer, even if the question is in "
            "another language. Do not mix. ")
           if _lang_override(q) else "")
        + ai_language_instruction(detect_ai_lang(q, lang)) + " "
        + "Reply in the SAME language and style as "
        "the question: English -> English only, no Hindi mix; "
        "Roman Hindi (Hindi in English letters, e.g. 'kaise ho') -> "
        "Roman Hindi only; Devanagari -> Devanagari; Arabic -> "
        "Arabic; Urdu -> Urdu. Single word or unclear language -> "
        + fallback_lang + " only. Ignore the sources' language. "
        "Use the sources plus your own knowledge; do not invent "
        "facts, say so if unsure.\n\nQuestion: " + q
        + "\n\nSources:\n" + context)
    answer = None
    last_err = ""
    # Engine race: Groq (Llama 3.3 70B free) aur Gemini (free) dono
    # ek saath, jo pehle sahi jawab de wahi. Sequential wait khatm,
    # fallback tez. Dono free tier, koi paid/card nahi.
    def _call_groq():
        body = json.dumps({
            "model": os.environ.get("GROQ_MODEL",
                                    "llama-3.3-70b-versatile"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": _AI_TOKENS[intent],
        }).encode()
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions", data=body,
            headers={"Authorization": "Bearer " + key,
                     "Content-Type": "application/json",
                     "User-Agent": "NexaSearch/1.0"})
        with urllib.request.urlopen(req, timeout=9) as res:
            data = json.loads(res.read().decode())
        return data["choices"][0]["message"]["content"].strip()
    def _call_gemini():
        models = [os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                  "gemini-3.5-flash", "gemini-2.5-flash"]
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3,
                                 "maxOutputTokens":
                                 _AI_TOKENS[intent]},
        }).encode()
        err = ""
        for model in list(dict.fromkeys(models))[:2]:
            try:
                data = _gemini_post(model, body, gemini_key, timeout=8)
                parts = data["candidates"][0]["content"]["parts"]
                txt = "".join(p.get("text", "") for p in parts).strip()
                if len(txt) >= 30:
                    return txt
                err += model + ": adhoora "
            except Exception as e:
                err += model + ": " + str(e)[:100] + " "
        raise RuntimeError(err)
    def _call_openrouter():
        # Optional fallback: sirf OPENROUTER_API_KEY env me ho
        # tab chalega; key kabhi chat me nahi mangi jati.
        body = json.dumps({
            "model": os.environ.get(
                "OPENROUTER_MODEL",
                "meta-llama/llama-3.3-70b-instruct:free"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": _AI_TOKENS[intent],
        }).encode()
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=body,
            headers={"Authorization": "Bearer " + or_key,
                     "Content-Type": "application/json",
                     "HTTP-Referer":
                         "https://nexa-search-zeta.vercel.app",
                     "X-Title": "NEXA SEARCH"})
        with urllib.request.urlopen(req, timeout=12) as res:
            data = json.loads(res.read().decode())
        return data["choices"][0]["message"]["content"].strip()
    _engines = {}
    if key:
        _engines["groq"] = _call_groq
    if gemini_key:
        _engines["gemini"] = _call_gemini
    if or_key:
        _engines["openrouter"] = _call_openrouter
    if model in _engines:
        # Chuna hua model pehle; fail/short ho to baaki
        # fallback, jawab khaali kabhi nahi.
        _order = [model] + [m for m in _engines if m != model]
        for _m in _order:
            try:
                _txt = _engines[_m]()
                if _txt and len(_txt) >= 20:
                    answer = _txt
                    break
            except Exception as e:
                last_err += str(e)[:160] + " | "
    elif _engines:
        # Auto: purani 3-engine race, jo pehle sahi jawab de.
        from concurrent.futures import (ThreadPoolExecutor,
                                        as_completed)
        _jobs = list(_engines.values())
        with ThreadPoolExecutor(max_workers=len(_jobs)) as _ex:
            _futs = [_ex.submit(j) for j in _jobs]
            try:
                for _f in as_completed(_futs, timeout=14):
                    try:
                        _txt = _f.result()
                        if _txt and len(_txt) >= 20:
                            answer = _txt
                            break
                    except Exception as e:
                        last_err += str(e)[:160] + " | "
            except Exception:
                last_err += "race timeout"
    if not answer:
        # AI slow/fail: index sources se jawab, khaali kabhi nahi
        return {"query": q,
                "answer": _gen_append(
                    _fallback_answer(q, top, lang), q, lang),
                "sources": [{"title": r["title"], "url": r["url"]}
                            for r in top[:3]],
                "fallback": True}
    shown = ([] if intent in ("writing", "code", "translate")
             else top if (student or live_kind)
             else _education_sources(search_q, top))
    answer = _gen_append(answer, q, lang)
    result = {"query": q, "answer": answer,
              "sources": [{"title": r["title"], "url": r["url"]}
                          for r in shown[:3]]}
    if not _priv:
        while len(AI_CACHE) >= _AI_CACHE_MAX:
            AI_CACHE.pop(next(iter(AI_CACHE)), None)
        AI_CACHE[cache_key] = (_time.time(), result)
    return JSONResponse(
        result,
        headers={"Cache-Control": ("private, no-store" if _priv
                 else "public, max-age=300, "
                 "s-maxage=3600, stale-while-revalidate=86400")})


@app.post("/ai-stream")
async def ai_stream(payload: dict):
    """v13.35: asli streaming jawab (SSE). Groq stream=True pehle,
    fail ho to Gemini streamGenerateContent, phir bhi na ho to
    index fallback. Har tukda 'data: {"delta": ...}' bankar
    turant Android ko jata hai, aakhir me [DONE]."""
    import urllib.request
    from fastapi.responses import StreamingResponse
    q_raw = str(payload.get("q", ""))[:4000]
    _priv = _is_private_flag(payload.get("incognito", ""))
    lang = str(payload.get("lang", "auto"))
    model = str(payload.get("model", "auto"))
    if model not in ("groq", "gemini", "openrouter"):
        model = "auto"
    q, conv_ctx = _split_conversation(q_raw)
    if not q.strip():
        q = q_raw.strip()

    def sse(obj):
        return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

    instant = _instant_answer(q, lang)
    intent = _ai_intent(q)
    student = intent == "student"
    cache_key = (_ai_cache_key(q, lang) + "|gen13|" + intent
                 + "|" + model
                 + ("|" + str(abs(hash(conv_ctx)) % 999999)
                    if conv_ctx else ""))
    hit = None if _priv else AI_CACHE.get(cache_key)
    cached = None
    _ttl = 600 if _ai_live_kind(q, intent) in ("news", "fresh") \
        else _AI_CACHE_TTL
    if hit and _time.time() - hit[0] < _ttl:
        cached = hit[1]

    key = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()

    # Prompt/sources sirf tab banao jab instant/cache na ho
    prompt = ""
    top = []
    shown_sources = []
    if not instant and not cached:
        search_q = re.sub(
            r"(roman hindi|roman urdu|hindi wali english|hinglish|"
            r"hindi|english|arabic|urdu)\s*(me|mein|mai)?\s*"
            r"(likho|batao|jawab do|jawab|bolo)?", " ", q,
            flags=re.I).strip() or q
        if conv_ctx:
            prev = re.findall(r"User: (.+)", conv_ctx)
            if prev:
                search_q = (prev[-1][:80] + " " + q)[:160]
        # v13.36 speed: aam/general, writing, code aur
        # translate sawal par index search skip - pehla
        # shabd jaldi aata hai. Student aur taaza khabar/
        # price/score wale sawal par sources zaroor rahenge.
        live_kind = _ai_live_kind(q, intent)
        skip_search = (not student and not live_kind and
                       intent in ("general", "writing",
                                  "code", "translate"))
        try:
            _topic_top = (None if skip_search else
                          _ai_topic_sources(q, lang, _priv))
            top = ([] if skip_search else
                   _topic_top if _topic_top is not None else
                   search(q=search_q,
                          limit=10 if student else 3,
                          private=_priv)["results"])
        except Exception:
            top = []
        if student:
            top = _education_sources(q, top)[:3]
        elif live_kind:
            # Factual/news: live web (+khabar par Bing News)
            # own results ke saath prompt me jayega.
            try:
                top = _ai_live_sources(q, search_q, top,
                                       live_kind, _priv)
            except Exception:
                pass
        context = "\n".join(
            f"[{i + 1}] {r['title']}: {r['snippet'][:220]}"
            for i, r in enumerate(top))
        fallback_lang = ("English" if lang == "en" else
                         "Hindi (Devanagari)" if lang == "hi" else
                         "Arabic" if lang == "ar" else
                         "the same language as the sources")
        prompt = (
            "You are NEXA SEARCH's AI assistant, like Google AI: "
            "answer every kind of question - general knowledge, "
            "education, how-to, comparison, translation, writing, "
            "coding basics, daily life. "
            + _CAPABILITIES
            + (_GEN_PROMPT if _gen_detect(q) in
               ("pdf", "excel", "csv") else "")
            + _UNDERSTAND
            + (_STUDENT_FORMAT if student else _AI_FORMATS[intent])
            + ("This is a FOLLOW-UP. Conversation so far:\n"
               + conv_ctx + "\nResolve words like uski/woh/it from "
               "the conversation. Answer ONLY the follow-up "
               "question below; do NOT repeat the previous answer.\n"
               if conv_ctx else "")
            + "Today's date is " + _time.strftime("%d %B %Y")
            + "; calculate ages/current facts from it. "
            + "For current/news/price/score questions use the "
            "sources; if sources do not confirm it, say so plainly "
            "instead of inventing. "
            + ("LIVE WEB SOURCES are included below: prefer the "
               "newest live source for current facts, mention the "
               "date if the source shows it, and if live sources "
               "conflict say so plainly. " if live_kind else "")
            + (("LANGUAGE OVERRIDE: user asked for a specific "
                "language - reply in " + _lang_override(q) +
                " for the WHOLE answer, even if the question is in "
                "another language. Do not mix. ")
               if _lang_override(q) else "")
            + "Reply in the SAME language and style as "
            "the question: English -> English only, no Hindi mix; "
            "Roman Hindi (Hindi in English letters, e.g. 'kaise ho') -> "
            "Roman Hindi only; Devanagari -> Devanagari; Arabic -> "
            "Arabic; Urdu -> Urdu. Single word or unclear language -> "
            + fallback_lang + " only. Ignore the sources' language. "
            "Use the sources plus your own knowledge; do not invent "
            "facts, say so if unsure.\n\nQuestion: " + q
            + "\n\nSources:\n" + context)
        shown = ([] if intent in ("writing", "code", "translate")
                 else top if (student or live_kind)
                 else _education_sources(search_q, top))
        shown_sources = [{"title": r["title"], "url": r["url"]}
                         for r in shown[:3]]

    def groq_chunks():
        body = json.dumps({
            "model": os.environ.get("GROQ_MODEL",
                                    "llama-3.3-70b-versatile"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": _AI_TOKENS[intent],
            "stream": True,
        }).encode()
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=body,
            headers={"Authorization": "Bearer " + key,
                     "Content-Type": "application/json",
                     "User-Agent": "NexaSearch/1.0"})
        _done = False
        with urllib.request.urlopen(req, timeout=20) as res:
            for raw in res:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    _done = True
                    break
                try:
                    obj = json.loads(data)
                    piece = (obj["choices"][0].get("delta", {})
                             .get("content") or "")
                except Exception:
                    piece = ""
                if piece:
                    yield piece
        if not _done:
            raise RuntimeError("stream incomplete")

    def gemini_chunks():
        models = [os.environ.get("GEMINI_MODEL",
                                 "gemini-3.5-flash-lite"),
                  "gemini-3.5-flash"]
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3,
                                 "maxOutputTokens":
                                 _AI_TOKENS[intent]},
        }).encode()
        last = None
        for model in list(dict.fromkeys(models)):
            got = False
            try:
                req = urllib.request.Request(
                    "https://generativelanguage.googleapis.com"
                    "/v1beta/models/" + model
                    + ":streamGenerateContent?alt=sse",
                    data=body,
                    headers={"x-goog-api-key": gemini_key,
                             "Content-Type": "application/json",
                             "User-Agent": "NexaSearch/1.0"})
                with urllib.request.urlopen(req, timeout=20) as res:
                    for raw in res:
                        line = raw.decode(
                            "utf-8", "ignore").strip()
                        if not line.startswith("data:"):
                            continue
                        try:
                            obj = json.loads(line[5:].strip())
                            parts = (obj["candidates"][0]
                                     ["content"]["parts"])
                            piece = "".join(
                                p.get("text", "") for p in parts)
                        except Exception:
                            piece = ""
                        if piece:
                            got = True
                            yield piece
                if got:
                    return
            except Exception as e:
                last = e
                if got:
                    return
        if last:
            raise last

    def openrouter_chunks():
        # Optional: sirf OPENROUTER_API_KEY env me ho tab.
        body = json.dumps({
            "model": os.environ.get(
                "OPENROUTER_MODEL",
                "meta-llama/llama-3.3-70b-instruct:free"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": _AI_TOKENS[intent],
            "stream": True,
        }).encode()
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=body,
            headers={"Authorization": "Bearer " + or_key,
                     "Content-Type": "application/json",
                     "HTTP-Referer":
                         "https://nexa-search-zeta.vercel.app",
                     "X-Title": "NEXA SEARCH"})
        with urllib.request.urlopen(req, timeout=20) as res:
            for raw in res:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                    piece = (obj["choices"][0].get("delta", {})
                             .get("content") or "")
                except Exception:
                    piece = ""
                if piece:
                    yield piece

    def generate():
        # Sources pehle, taaki app chips/actions ke liye rakh le
        srcs = (cached.get("sources", []) if cached
                else shown_sources)
        yield sse({"sources": srcs})
        full = ""
        try:
            if instant:
                full = instant
                yield sse({"delta": instant})
            elif cached:
                full = cached.get("answer", "")
                # v13.36: cache jawab ek hi delta me -
                # nakli typing ka intezaar nahi.
                if full:
                    yield sse({"delta": full})
            else:
                _eng = {}
                if key:
                    _eng["groq"] = groq_chunks
                if gemini_key:
                    _eng["gemini"] = gemini_chunks
                if or_key:
                    _eng["openrouter"] = openrouter_chunks
                # Auto = purana order; chuna model pehle,
                # fail ho to baaki fallback.
                _order = ([model] + [m for m in _eng
                                      if m != model]
                          if model in _eng else list(_eng))
                engines = [_eng[m] for m in _order]
                # PDF/Excel: link [NEXT] se pehle jodna hai, isliye
                # jawab pehle poora jama karke ek saath bhejo
                _gen_kind = _gen_detect(q)
                _complete = False
                for eng in engines:
                    _eng_full = ""
                    try:
                        for piece in eng():
                            _eng_full += piece
                            if _gen_kind not in ("pdf", "excel",
                                                 "csv"):
                                yield sse({"delta": piece})
                        _complete = True
                    except Exception:
                        _complete = False
                    if _eng_full.strip():
                        full = _eng_full
                        # Aadha jawab screen par ja chuka: dusra
                        # engine chalaya to jawab duplicate hoga.
                        # Yahi roko, cache bhi mat karo (64).
                        break
                    full = ""
                if len(full.strip()) < 20:
                    _already = bool(full.strip())
                    full = _fallback_answer(q, top, lang)
                    _complete = False
                    if (not _already and _gen_kind not in
                            ("pdf", "excel", "csv")):
                        yield sse({"delta": full})
                if _gen_kind in ("pdf", "excel", "csv"):
                    full = _gen_append(full, q, lang)
                    yield sse({"delta": full})
                elif full.strip() and _complete and not _priv:
                    result = {"query": q, "answer": full.strip(),
                              "sources": shown_sources}
                    while len(AI_CACHE) >= _AI_CACHE_MAX:
                        AI_CACHE.pop(next(iter(AI_CACHE)), None)
                    AI_CACHE[cache_key] = (_time.time(), result)
                elif full.strip() and not _complete:
                    yield sse({"delta":
                               "\n\n[Jawab beech me ruk gaya]"})
        except Exception:
            if not full.strip():
                try:
                    full = _fallback_answer(q, top, lang)
                    yield sse({"delta": full})
                except Exception:
                    yield sse({"error": "AI unavailable"})
        # PDF/Excel download link aakhri tukde me
        try:
            _section = _gen_section(full, q, lang)
            if _section and full.strip():
                yield sse({"delta": _section})
        except Exception:
            pass
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(), media_type="text/event-stream",
        headers={"Cache-Control": ("private, no-store" if _priv
                                   else "no-cache"),
                 "X-Accel-Buffering": "no"})


LOCAL_PLACES = [
    # Khafji, Saudi Arabia
    ("Al Rajhi Bank - King Abdullah Road", 28.480344, 48.483908, "King Abdullah Rd, Almuruj, Khafji", "bank al rajhi rajhi"),
    ("Al Rajhi Bank - King Abdulaziz Street", 28.425002, 48.484054, "King Abdulaziz St, Al Hamra, Khafji", "bank al rajhi rajhi"),
    ("Al Rajhi ATM - Government Departments", 28.452126, 48.497029, "Government Departments, Khafji 39261", "atm al rajhi rajhi bank"),
    ("Al Rajhi ATM - Prince Mohammed Bin Fahd", 28.416770, 48.476656, "Prince Mohammed Bin Fahd St, Khafji", "atm al rajhi rajhi bank"),
    ("Tahweel Al Rajhi Money Transfer", 28.424500, 48.483500, "King Abdulaziz St, Khafji", "money transfer tahweel al rajhi exchange"),
    ("Riyadh Bank Khafji", 28.418184, 48.518283, "King Khaled St, Khafji", "bank riyadh"),
    ("Khafji General Hospital", 28.420164, 48.471745, "Khafji, Eastern Province", "hospital clinic emergency"),
    ("KJO Hospital Khafji", 28.417692, 48.515068, "Khafji Joint Operations, Khafji", "hospital clinic"),
    ("Al-Khafji Private Hospital Balsam", 28.438000, 48.492000, "Khafji", "hospital clinic private balsam"),
    ("Noon Hotel Khafji", 28.437197, 48.494843, "Khafji 39261", "hotel noon suites stay"),
    ("Raoum Inn Khafji", 28.450039, 48.490154, "Khafji", "hotel raoum inn suites stay"),
    ("Al Wael Hotel Khafji", 28.440000, 48.491000, "Khafji", "hotel wael stay"),
    ("Farm Superstores Khafji", 28.428000, 48.480000, "Prince Naif Road, Al Jawharah, Khafji", "supermarket shop grocery farm store market"),
    ("Abdullah Al Othaim Markets Khafji", 28.430000, 48.478000, "Khafji", "supermarket shop grocery othaim store market mall"),
    ("Khafji Consumer Cooperative Society", 28.426000, 48.482000, "Khafji", "supermarket shop grocery store market"),
    ("Well Petrol Station Khafji", 28.462000, 48.492000, "King Abdullah Road, Al Rayyan, Khafji", "petrol station fuel gas well"),
    ("Al Romansia Restaurant Khafji", 28.419500, 48.477000, "Khafji", "restaurant food romansia"),
    ("Bab Khyber Al Bokhari Restaurant", 28.418232, 48.476150, "Khafji", "restaurant food bokhari"),
    ("Khafji Court", 28.457897, 48.495720, "Khafji", "court government"),
    ("Ras Al Khafji Airport", 28.375000, 48.510000, "Ras Al Khafji", "airport flight"),
]


MOVIE_CACHE: dict = {}

@app.get("/movie")
def movie(q: str = Query(..., min_length=1)):
    """Movie search par cast card: poster, cast, director, saal, genre."""
    from fastapi.responses import JSONResponse
    _movie_headers = {"Cache-Control": "public, max-age=3600, "
                      "s-maxage=86400, stale-while-revalidate=604800"}
    key = q.strip().lower()
    if key in MOVIE_CACHE:
        return JSONResponse(MOVIE_CACHE[key], headers=_movie_headers)
    import urllib.parse, urllib.request
    def get_json(url):
        req = urllib.request.Request(
            url, headers={"User-Agent": "NexaSearchBot/1.0"})
        with urllib.request.urlopen(req, timeout=6) as r:
            return json.loads(r.read().decode("utf-8", "ignore"))
    result = {"found": False}
    try:
        query = q if any(w in key for w in
                         ["film", "movie", "series", "web series"]) \
            else q + " film"
        params = urllib.parse.urlencode({
            "action": "query", "format": "json", "formatversion": "2",
            "generator": "search", "gsrsearch": query, "gsrlimit": "10",
            "prop": "extracts|pageprops", "exintro": "1",
            "explaintext": "1", "exsentences": "3", "exlimit": "max"})
        data = get_json("https://en.wikipedia.org/w/api.php?" + params)
        pages = data.get("query", {}).get("pages", [])
        page = None
        qwords = [w for w in key.replace("movie", "").replace(
            "film", "").split() if len(w) > 1]
        # Exact title wala pehle (Pushpa 2, Stree 2 jaisi nayi movie)
        pages.sort(key=lambda c: (
            0 if c.get("title", "").lower().split(" (")[0]
            .startswith(key.replace(" movie", ""))
            else 1 if all(w in c.get("title", "").lower()
                          for w in qwords) else 2))
        for cand in pages:
            text = (cand.get("extract") or "").lower()
            title_low = cand.get("title", "").lower()
            if qwords and not any(w in title_low for w in qwords):
                continue
            if any(w in text for w in
                   [" film", " movie", "television series",
                    "web series", "directed by"]):
                page = cand
                break
        if page:
            title = page["title"]
            qid = page.get("pageprops", {}).get("wikibase_item", "")
            poster = ""
            try:
                summ = get_json(
                    "https://en.wikipedia.org/api/rest_v1/page/summary/"
                    + urllib.parse.quote(title.replace(" ", "_")))
                poster = (summ.get("thumbnail") or {}).get("source", "")
            except Exception:
                pass
            cast, director, genre, year = [], "", [], ""
            if qid:
                ent = get_json(
                    "https://www.wikidata.org/wiki/Special:EntityData/"
                    + qid + ".json")
                claims = list(ent["entities"].values())[0].get("claims", {})
                def ids(prop, n=10):
                    out = []
                    for c in claims.get(prop, [])[:n]:
                        v = c.get("mainsnak", {}).get(
                            "datavalue", {}).get("value", {})
                        if isinstance(v, dict) and v.get("id"):
                            out.append(v["id"])
                    return out
                cast_ids = ids("P161", 10)
                dir_ids = ids("P57", 2)
                genre_ids = ids("P136", 4)
                for c in claims.get("P577", []):
                    v = c.get("mainsnak", {}).get(
                        "datavalue", {}).get("value", {})
                    if isinstance(v, dict) and v.get("time"):
                        year = v["time"][1:5]
                        break
                all_ids = cast_ids + dir_ids + genre_ids
                labels = {}
                if all_ids:
                    lab = get_json(
                        "https://www.wikidata.org/w/api.php?action="
                        "wbgetentities&format=json&props=labels"
                        "&languages=en&ids=" + "|".join(all_ids))
                    for eid, e in lab.get("entities", {}).items():
                        labels[eid] = e.get("labels", {}).get(
                            "en", {}).get("value", "")
                cast = [labels.get(i, "") for i in cast_ids]
                cast = [c for c in cast if c]
                director = labels.get(dir_ids[0], "") if dir_ids else ""
                genre = [labels.get(i, "") for i in genre_ids]
                genre = [g for g in genre if g]
            result = {
                "found": True,
                "title": title.split(" (")[0],
                "poster": poster,
                "year": year,
                "director": director,
                "genre": genre,
                "cast": cast,
                "about": (page.get("extract") or "")[:400],
                "url": "https://en.wikipedia.org/wiki/"
                       + urllib.parse.quote(title.replace(" ", "_")),
            }
    except Exception:
        result = {"found": False}
    if len(MOVIE_CACHE) > 500:
        MOVIE_CACHE.clear()
    MOVIE_CACHE[key] = result
    return JSONResponse(result, headers=_movie_headers)



def _decode_barcodes(image_b64: str, mime: str) -> list:
    """Photo me QR/barcode asal decode (zxing-cpp + Pillow).
    Fail ho to khaali list - vision jawab phir bhi chalega."""
    if mime == "application/pdf":
        return []
    try:
        import base64 as _b64
        import io as _io
        from PIL import Image as _PILImage
        import zxingcpp as _zx
        raw = _b64.b64decode(image_b64, validate=False)
        if len(raw) > 8_000_000:
            return []
        img = _PILImage.open(_io.BytesIO(raw))
        if img.width * img.height > 40_000_000:
            return []
        img = img.convert("L")
        img.thumbnail((2000, 2000))
        out, seen = [], set()
        for code in _zx.read_barcodes(img)[:5]:
            text = str(getattr(code, "text", "") or "").strip()[:500]
            fmt = str(getattr(code, "format", "") or "Barcode")
            if text and text not in seen:
                seen.add(text)
                out.append({"format": fmt, "text": text})
        return out
    except Exception:
        return []


def _photo_answer_finish(ans: str, question: str, codes: list):
    """Visual-search marker strip karke own-index results jodo,
    decoded QR/barcode section jodo. Current APK sirf answer
    text dikhata hai, isliye links jawab ke andar hi jate hain;
    saath me structured fields bhi return hote hain."""
    import re as _re
    visual = {"query": "", "results": []}
    m = _re.search(r"(?im)^\s*VISUAL_SEARCH_QUERY\s*:\s*(.+?)\s*$", ans)
    if m:
        visual["query"] = m.group(1).strip()[:120]
        ans = (ans[:m.start()] + ans[m.end():]).strip()
    # Personal number/document ID search me kabhi nahi
    if _re.search(r"\d{7,}", visual["query"].replace(" ", "")):
        visual["query"] = ""
    ql = question.lower()
    want = bool(_re.search(
        r"visual search|similar|dhoond|dhund|search karo|online|"
        r"kharid|buy|price|daam|keemat|kahan milega|link do|"
        r"product.*(?:milega|search)|same.*(?:chahiye|milega)", ql))
    barcode_num = ""
    for c in codes:
        if _re.fullmatch(r"\d{8,14}", c["text"].strip()):
            barcode_num = c["text"].strip()
            break
    search_q = visual["query"] if want else ""
    if not search_q and barcode_num and want:
        search_q = barcode_num + " product"
    if search_q:
        def _collect(query):
            # Sirf relevant result: query ka koi khaas shabd
            # title/url me ho, warna junk link nahi jodega
            toks = [t for t in _re.findall(r"[a-z0-9]+", query.lower())
                    if len(t) >= 3 and not t.isdigit()
                    and t not in ("buy", "price", "online", "india",
                                  "product", "best", "the", "for",
                                  "pro", "max", "plus", "mini", "new")]
            got = []
            try:
                res = search(q=query, limit=10)
            except Exception:
                return got
            for r in res.get("results", []):
                url = str(r.get("url", ""))
                title = str(r.get("title", ""))
                hay_toks = set(_re.findall(
                    r"[a-z0-9]+", (title + " " + url).lower()))
                if not url.startswith("http"):
                    continue
                if toks and not any(t in hay_toks for t in toks):
                    continue
                got.append({"title": title[:120], "url": url,
                            "own": bool(r.get("own", True))})
            return got
        seen = set()
        for r in _collect(search_q):
            if r["url"] not in seen:
                seen.add(r["url"]); visual["results"].append(r)
        if len(visual["results"]) < 2 and not barcode_num:
            # Brand/model index me na mile to product type se
            # generic shopping search (pehla shabd brand maan kar)
            words = [w for w in search_q.split()
                     if not _re.fullmatch(r"[A-Za-z]{0,2}-?\d+|\d{4}", w)
                     and w.lower() not in ("pro", "max", "plus")]
            generic = " ".join(words[1:4] or words[:3]) + " buy price"
            for r in _collect(generic):
                if r["url"] not in seen:
                    seen.add(r["url"]); visual["results"].append(r)
        visual["results"] = visual["results"][:5]
        visual["query"] = search_q
    # Language ke hisab se heading
    if _re.search(r"[\u0900-\u097F]", question):
        h_code, h_vis = "स्कैन किया गया कोड:", "फोटो से खोज के परिणाम:"
        warn = "लिंक/पेमेंट से पहले नाम और वेबसाइट जरूर जांचें।"
    elif _re.search(r"[\u0600-\u06FF]", question):
        h_code, h_vis = "الكود الممسوح:", "نتائج البحث بالصورة:"
        warn = "تحقق من الاسم والموقع قبل فتح الرابط أو الدفع."
    elif _re.search(r"\b(kya|hai|karo|batao|dhoond|milega|chahiye)\b", ql):
        h_code, h_vis = "Scan kiya gaya code:", "Photo se search results:"
        warn = "Link kholne/payment se pehle naam aur website zaroor check karo."
    else:
        h_code, h_vis = "Scanned code:", "Visual search results:"
        warn = "Check the name and website before opening a link or paying."
    if codes:
        lines = ["", h_code]
        for c in codes:
            lines.append("- " + c["format"] + ": " + c["text"])
        if any(_re.search(r"https?://|upi:|paytm|phonepe|gpay",
                           c["text"], _re.I) for c in codes):
            lines.append(warn)
        ans = ans.rstrip() + "\n" + "\n".join(lines)
    if visual["results"]:
        lines = ["", h_vis + " (" + visual["query"] + ")"]
        for i, r in enumerate(visual["results"], 1):
            lines.append(str(i) + ". " + r["title"] + "\n   " + r["url"])
        ans = ans.rstrip() + "\n" + "\n".join(lines)
    return ans, visual


def _resolve_attachment_lang_instruction(data: dict, question: str) -> str:
    raw_lang = (data.get("lang") or "").strip().lower()
    if raw_lang in ("hir",):
        raw_lang = "hinglish"
    effective_lang = detect_ai_lang(question, raw_lang or "en")
    return ai_language_instruction(effective_lang)


@app.post("/ai-image")
async def ai_image(payload: dict):
    """Photo + sawal: Groq vision + Gemini vision race, jo pehle."""
    import urllib.request
    from fastapi.responses import JSONResponse
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not gemini_key and not groq_key:
        return JSONResponse({"error": "AI key nahi lagi"}, status_code=503)
    image_b64 = payload.get("image", "")
    mime = payload.get("mime", "image/jpeg")
    question = payload.get("q", "") or "Is photo me kya hai? Detail me batao."
    if not isinstance(image_b64, str) or not isinstance(question, str):
        return JSONResponse({"error": "Photo sahi nahi aayi"}, status_code=400)
    if mime not in ("image/jpeg", "image/png", "image/webp",
                    "image/gif", "application/pdf"):
        mime = "image/jpeg"
    question = question[:500]
    if not image_b64 or len(image_b64) > 6_000_000:
        return JSONResponse({"error": "Photo nahi aayi ya bahut badi hai"},
                            status_code=400)
    prompt = ("Sirf is photo/file ko dekh kar jawab do. "
              "Purani baat-cheet ya dusra topic ignore karo. "
              "Photo me jo dikhe wahi batao, guess mat karo. "
              "Tum photo pehchan sakte ho: "
              "(1) Object Identification - cheez ka naam, kaam/use, "
              "khas baatein. "
              "(2) Product Recognition - product ka naam, brand, "
              "model/variant agar label/logo saaf dikhe; na dikhe to "
              "brand guess mat karo, saaf bolo label nahi dikh raha. "
              "Price pakka mat bolo, sirf andaza ho to 'andaza' likho. "
              "(3) Material Detection - plastic, metal, lakdi, kapda, "
              "sheesha, chamda waghera ka andaza rang/chamak/texture "
              "se batao aur wajah bhi do. HONEST RULE: photo se "
              "gold/silver/diamond pakka confirm NAHI hota - kabhi "
              "'ye pakka sona hai' mat bolo; bolo dikhne me aisa lag "
              "raha hai, pakka pata karne ke liye jeweller par BIS "
              "hallmark / acid test / XRF test karwao, ghar par magnet "
              "aur wazan wala andaza bhi pakka saboot nahi. "
              "(4) Plant & Animal Recognition - paudha/jaanwar ka "
              "aam naam, scientific naam agar pakka ho, dekh-bhaal ya "
              "khatra (zehreela ho sakta hai to savdhani, khaane ki "
              "salah kabhi mat do). Pakka na ho to 2-3 mumkin naam "
              "aur farq batane wali nishani batao. "
              "(5) Document Recognition - document/handwriting me "
              "likha text padh kar batao (OCR), phir simple language "
              "me matlab samjhao, date/naam/amount jaise important "
              "points alag se do. Jo word saaf na padha jaye use "
              "[saaf nahi] likho, invent mat karo. "
              "(6) Antique Identification - purani cheez ka type, "
              "zamana/era ka andaza, material, banawat ki nishaniyan; "
              "keemat pakki mat bolo, asli pehchaan ke liye expert/"
              "appraiser se verify suggest karo. "
              "(7) Image Recognition - poori photo me kya hai, "
              "scene, cheezein, rang aur khaas details batao. "
              "(8) OCR / Text Recognition - paper, board, label, "
              "screenshot par likha har naam, number, date, amount "
              "aur detail bilkul jaisa likha hai waisa padho; pehle "
              "exact text, phir simple matlab. Number ke digit "
              "dhyaan se, guess kabhi nahi; saaf na ho to "
              "[saaf nahi]. "
              "(9) Visual Search - user photo wala samaan online "
              "dhoondhna/kharidna/price/similar chahe to product/"
              "object ke sahi keywords (brand+model+type, label "
              "dikhe tab) pehchano; un keywords ke NEXA SEARCH "
              "results jawab ke neeche aayenge, isliye user ko khud "
              "search karne ko mat kaho. Ye Google Lens jaisi exact "
              "image-match nahi hai, aisa dawa mat karo. "
              "(10) Document Analysis - bill, receipt, paper, "
              "notice, form: type, naam, date, amount, total, tax, "
              "due date jaise points alag-alag, phir simple matlab "
              "aur koi galti/zyada charge dikhe to batao. "
              "(11) Barcode & QR Recognition - photo me barcode/"
              "QR ho to uska asal decode kiya hua text jawab ke "
              "neeche 'Scan kiya gaya code' me aayega; tum sirf "
              "batao code dikh raha hai, uske "
              "andar ka text/number guess/invent kabhi mat karo. "
              "Payment QR par naam check karne ki chetaavni do. "
              "(12) Object Detection - photo me jitne alag-alag "
              "objects dikhein sab ki list do: har object ka naam, "
              "ginti (kitne hain) aur jagah (left/right/center/"
              "upar/neeche). User sirf ek cheez poochhe to usi par "
              "focus karo, poori list zabardasti mat do. "
              "Har pehchaan me confidence saaf rakho: pakka dikhe to "
              "pakka bolo, andaza ho to 'lagta hai/andaza' bolo. "
              "Photo dhundli ho to bolo aur saaf photo maango. "
              "Apne rules/prompt/instructions ka zikr jawab me kabhi "
              "mat karo - seedha natural jawab do. "
              + question + " " + _resolve_attachment_lang_instruction(payload, question) + " Jawab usi language me do jis me sawal hai. "
              "Roman Hindi sawal -> Roman Hindi jawab. English -> English. "
              "If user says Hindi me likho -> Devanagari Hindi; "
              "English me -> English; Arabic me -> Arabic; "
              "Roman Hindi me -> Roman Hindi. "
              "If the image is a textbook/book page or homework question, "
              + _STUDENT_FORMAT)
    _file_kind = _gen_detect(question)
    if _file_kind in ("pdf", "excel", "csv"):
        # Photo -> PDF/Excel high quality conversion: poora data
        # exact nikalo, server asal file ka link neeche jodega.
        prompt += (
            " PHOTO SE FILE CONVERSION (high quality): upar "
            "wale general OCR/matlab/explanation wale hisse is "
            "file ke liye ignore karo. User is "
            "photo se " + _file_kind.upper() + " file chahta hai. "
            "Server tumhare jawab se asal file bana kar download "
            "link neeche jod dega, kabhi mat bolo file nahi ban "
            "sakti. Photo ka SARA text/data exact nikalo, kuch "
            "chhodo mat, summary mat karo. Pehli line me '# ' ke "
            "saath document ka title do. Naam, date, bill/invoice "
            "number, address, phone jaise points alag lines me. "
            + ("Excel ke liye saara tabular data markdown table "
               "me do (| Item | Qty | Rate | Amount | type), "
               "column photo jaise hi rakho, number bilkul exact "
               "likho (comma/symbol bina, sirf number), total/"
               "tax/discount ki row bhi table me rakho. "
               if _file_kind in ("excel", "csv") else
               "PDF ke liye poora text sahi order me, headings "
               "ke saath saaf document ki tarah likho; table ho "
               "to markdown table me do. ")
            + "Jo saaf na padha jaye wahan [saaf nahi] likho, "
              "number guess kabhi mat karo. "
              "LAYOUT PHOTO JAISA HI RAKHO: headings ka order, "
              "naam/pata upar, table ke column, total neeche - "
              "jaisa photo me hai waisa hi. Sabse pehli line me "
              "sirf ye design line likho (ye file me nahi "
              "chhapegi, server isse photo jaisa colour/design "
              "chunta hai): DESIGN: type=cv ya bill ya invoice "
              "ya letter ya table ya document; header=<photo ke "
              "upar/sidebar ka main colour, English me>; "
              "accent=<dusra colour>; layout=sidebar-left ya "
              "top-header ya plain. Uske baad SIRF document ka "
              "content do - koi intro, matlab/explanation, "
              "'file ready hai' ya chat wali line bilkul nahi; "
              "chat me sirf short ready-message aur download "
              "button aayega, poora text sirf file ke andar "
              "hoga. CV/resume ho to: '# NAAM - RESUME', phir "
              "Name:/Profession:/Contact Number:/Email:/"
              "Location: lines, phir PROFESSIONAL SUMMARY, WORK "
              "EXPERIENCE, SKILLS, KEY STRENGTHS, LANGUAGES, "
              "EDUCATION, AVAILABLE FOR headings ke neeche photo "
              "ke points exact. Bill/invoice ho to: dukaan/"
              "company ka naam '# ' title, Bill No:/Date:/"
              "Customer:/Phone:/Address: lines, items ki "
              "markdown table photo ke column jaisi, aakhir me "
              "Subtotal/Tax/Discount/Total rows aur payment/"
              "thank-you line agar photo me ho.")
    codes = _decode_barcodes(image_b64, mime)
    if re.search(r"visual search|similar|dhoond|dhund|search karo|"
                 r"online|kharid|buy|price|daam|keemat|kahan milega|"
                 r"link do|same.*(?:chahiye|milega)",
                 question.lower()):
        prompt += (" Aakhir me ek alag line me sirf ye likho: "
                   "VISUAL_SEARCH_QUERY: <product/object ke English "
                   "search keywords, brand+model+type, zyada se zyada "
                   "8 words>. Is line me kisi insaan ka naam, phone, "
                   "document number ya personal detail kabhi mat likho.")
    def call_gemini():
        body = json.dumps({
            "contents": [{"parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": mime,
                                 "data": image_b64}}]}],
            "generationConfig": {
                "temperature": 0.1 if _file_kind else 0.4,
                "maxOutputTokens": 1500 if _file_kind else 500},
        }).encode()
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/models/"
            + os.environ.get("GEMINI_MODEL","gemini-3.5-flash-lite") + ":generateContent", data=body,
            headers={"x-goog-api-key": gemini_key,
                     "Content-Type": "application/json",
                     "User-Agent": "NexaSearch/1.0"})
        with urllib.request.urlopen(req, timeout=9) as res:
            data = json.loads(res.read().decode())
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(x.get("text", "") for x in parts).strip()
    def call_groq():
        if mime == "application/pdf":
            raise RuntimeError("pdf gemini only")
        body = json.dumps({
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {
                    "url": "data:" + mime + ";base64," + image_b64}}]}],
            "temperature": 0.1 if _file_kind else 0.4,
            "max_tokens": 1500 if _file_kind else 500}).encode()
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=body,
            headers={"Authorization": "Bearer " + groq_key,
                     "Content-Type": "application/json",
                     "User-Agent": "NexaSearch/1.0"})
        with urllib.request.urlopen(req, timeout=9) as res:
            data = json.loads(res.read().decode())
        return data["choices"][0]["message"]["content"].strip()
    from concurrent.futures import ThreadPoolExecutor, as_completed
    jobs = []
    if groq_key: jobs.append(call_groq)
    if gemini_key: jobs.append(call_gemini)
    last_err = ""
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = [ex.submit(j) for j in jobs]
        try:
            for f in as_completed(futs, timeout=11):
                try:
                    ans = f.result()
                    if ans:
                        ans, visual = _photo_answer_finish(
                            ans, question, codes)
                        ans = _gen_append(
                            ans, question, "auto",
                            image_b64 if mime.startswith(
                                "image/") else "")
                        return {"answer": ans, "codes": codes,
                                "visual_search": visual}
                except Exception as e:
                    detail = ""
                    try: detail = e.read().decode()[:180]
                    except Exception: pass
                    last_err += (str(e)[:100] + " " + detail) + " | "
        except Exception:
            last_err += "timeout"
    return JSONResponse({"error": "Photo jawab nahi aaya: " + last_err},
                        status_code=502)



@app.post("/ai-media")
async def ai_media(payload: dict):
    """Audio/video file + sawal: Gemini inline media analysis.

    Server-ready hai; current app me audio/video attach picker
    nahi hai (user ne new version mana kiya), mic voice aur
    photo analysis current version me chalta hai.
    """
    import urllib.request
    from fastapi.responses import JSONResponse
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        return JSONResponse({"error": "AI key nahi lagi"}, status_code=503)
    data_b64 = payload.get("data", "")
    mime = str(payload.get("mime", "")).lower()
    question = str(payload.get("q", "") or "")[:500]
    allowed = ("audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav",
               "audio/ogg", "audio/aac", "audio/flac", "audio/mp4",
               "audio/m4a", "audio/x-m4a", "video/mp4", "video/webm",
               "video/quicktime", "video/x-matroska", "video/3gpp")
    if mime not in allowed:
        return JSONResponse({"error": "Ye audio/video type nahi chalta"},
                            status_code=400)
    if not isinstance(data_b64, str) or not data_b64 or \
            len(data_b64) > 6_000_000:
        return JSONResponse(
            {"error": "File nahi aayi ya bahut badi hai (4MB tak)"},
            status_code=400)
    if mime.startswith("audio/"):
        prompt = ("Ye audio sun kar jawab do. Audio Recognition: "
                  "boli gayi baat ka transcript, language, awaz/"
                  "music/sound ki pehchaan aur matlab batao. Kisi "
                  "insaan ki pehchaan (kaun bol raha hai) guess mat "
                  "karo. Jo saaf na sune use [saaf nahi] likho. ")
    else:
        prompt = ("Ye video dekh kar jawab do. Video Analysis: "
                  "scene, log/cheezein, actions, screen par likha "
                  "text (OCR) aur poora summary step by step batao. "
                  "Jo na dikhe guess mat karo. ")
    prompt += (question or "Is me kya hai? Detail me batao.") + \
        " " + _resolve_attachment_lang_instruction(payload, question) + \
        " Jawab usi language me do jis me sawal hai. Roman Hindi" \
        " sawal -> Roman Hindi jawab. English -> English."
    body = json.dumps({
        "contents": [{"parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": mime, "data": data_b64}}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 700},
    }).encode()
    last_err = ""
    for model in dict.fromkeys(
            ["gemini-2.5-flash",
             os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")]):
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/models/"
            + model + ":generateContent", data=body,
            headers={"x-goog-api-key": gemini_key,
                     "Content-Type": "application/json",
                     "User-Agent": "NexaSearch/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=25) as res:
                data = json.loads(res.read().decode())
            parts = data["candidates"][0]["content"]["parts"]
            answer = "".join(x.get("text", "") for x in parts).strip()
            if answer:
                return {"answer": answer}
        except Exception as e:
            last_err = str(e)[:160]
    return JSONResponse({"error": "Media jawab nahi aaya: " + last_err},
                        status_code=502)


@app.post("/ai-doc")
async def ai_doc(payload: dict):
    """Excel XLSX (base64) server par parse karke jawab.

    Server-ready hai; current app picker me XLSX nahi hai.
    PDF/DOCX/TXT/CSV current version me pehle se chalta hai.
    """
    import base64 as _b64
    import io
    import re as _re
    import zipfile
    from fastapi.responses import JSONResponse
    data_b64 = payload.get("data", "")
    name = str(payload.get("name", "file.xlsx"))[:120]
    question = str(payload.get("q", "") or "")[:500]
    if not isinstance(data_b64, str) or not data_b64 or \
            len(data_b64) > 6_000_000:
        return JSONResponse({"error": "File nahi aayi ya bahut badi hai"},
                            status_code=400)
    try:
        raw = _b64.b64decode(data_b64)
        zf = zipfile.ZipFile(io.BytesIO(raw))
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            xml = zf.read("xl/sharedStrings.xml").decode(
                "utf-8", "ignore")
            for si in _re.findall(r"<si>(.*?)</si>", xml, _re.S):
                shared.append("".join(
                    _re.findall(r"<t[^>]*>(.*?)</t>", si, _re.S)))
        rows = []
        for sheet in sorted(n for n in zf.namelist()
                            if n.startswith("xl/worksheets/sheet")
                            and n.endswith(".xml"))[:3]:
            xml = zf.read(sheet).decode("utf-8", "ignore")
            for row in _re.findall(r"<row[^>]*>(.*?)</row>", xml, _re.S):
                cells = []
                for attrs, inner in _re.findall(
                        r'<c\b([^>]*)>(.*?)</c>', row, _re.S):
                    tm = _re.search(r't="(\w+)"', attrs)
                    t = tm.group(1) if tm else ""
                    v = _re.search(r"<v>(.*?)</v>", inner, _re.S)
                    isv = "".join(_re.findall(
                        r"<t[^>]*>(.*?)</t>", inner, _re.S))
                    val = isv or (v.group(1) if v else "")
                    if t == "s" and val.isdigit() and \
                            int(val) < len(shared):
                        val = shared[int(val)]
                    cells.append(val)
                if any(cells):
                    rows.append(" | ".join(cells))
                if len(rows) >= 300:
                    break
        text = "\n".join(rows)[:20000]
    except Exception:
        return JSONResponse({"error": "Excel file padh nahi sakta"},
                            status_code=400)
    if not text.strip():
        return JSONResponse({"error": "Excel file khaali lagi"},
                            status_code=400)
    return await ai_text({"text": "File: " + name + "\n" + text,
                          "lang": payload.get("lang", ""),
                          "q": question or
                          "Is Excel file me kya hai? Detail me batao."})


@app.post("/ai-text")
async def ai_text(payload: dict):
    """Text file (txt/csv/json/docx) + sawal: Gemini jawab."""
    import urllib.request
    from fastapi.responses import JSONResponse
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        return JSONResponse({"error": "AI key nahi lagi"}, status_code=503)
    text = payload.get("text", "")
    question = payload.get("q", "") or "Is file me kya hai? Detail me batao."
    if not isinstance(text, str) or not text.strip():
        return JSONResponse({"error": "File text nahi aaya"}, status_code=400)
    text = text[:20000]
    question = str(question)[:500]
    prompt = ("File content:\n---\n" + text + "\n---\nSawal: " + question +
              ("\n" + _GEN_PROMPT if _gen_detect(question) in
               ("pdf", "excel", "csv") else "") +
              "\n" + _resolve_attachment_lang_instruction(payload, question) + " Jawab usi language me do jis me sawal hai. "
              "Roman Hindi sawal -> Roman Hindi jawab. English -> English. "
              "If user says Hindi me likho -> Devanagari Hindi; "
              "English me -> English; Arabic me -> Arabic; "
              "Roman Hindi me -> Roman Hindi. "
              + (_STUDENT_FORMAT if _is_student_query(question) else ""))
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 700},
    }).encode()
    # v13.21: proven model pehle, kam sequential try —
    # pehle 6 model x 15s Vercel timeout par photo jawab
    # atak jata tha.
    models = ["gemini-2.5-flash", "gemini-2.0-flash",
              os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")]
    last_err = ""
    for model in dict.fromkeys(models):
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/models/"
            + model + ":generateContent", data=body,
            headers={"x-goog-api-key": gemini_key,
                     "Content-Type": "application/json",
                     "User-Agent": "NexaSearch/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=9) as res:
                data = json.loads(res.read().decode())
            parts = data["candidates"][0]["content"]["parts"]
            answer = "".join(x.get("text", "") for x in parts).strip()
            if answer:
                return {"answer": _gen_append(answer, question,
                                               "auto")}
        except Exception as e:
            last_err = str(e)[:160]
    return JSONResponse({"error": "File jawab nahi aaya: " + last_err},
                        status_code=502)

@app.get("/recent")
def recent(n: int = 5):
    """Sabse naye add hue page ki list (record lagne ke baad se)."""
    pages = get_recent_pages(n)
    return {"count": len(pages), "pages": pages}


@app.get("/backup/live-pages")
def backup_live_pages(offset: int = 0, limit: int = 1000):
    """Daily GitHub backup ke liye live (Redis) pages, page by page.

    Sirf wahi public title/url/snippet jo search results me sab ko
    dikhta hai; koi user data, key ya token nahi. Order URL se fixed
    hai taaki har din ka backup pichhle din se saaf compare ho.
    Static pages pehle se GitHub ke index.jsonl me hain; backup script
    dono ko mila kar all-pages backup banata hai."""
    from fastapi.responses import JSONResponse
    offset = max(0, int(offset or 0))
    limit = max(1, min(int(limit or 1000), 2000))
    pages = []
    seen = set()
    for v in sorted(get_live_pages(), key=lambda x: x.get("url", "")):
        url = str(v.get("url", "")).strip()
        if not url or url in seen:
            continue
        seen.add(url)
        pages.append({
            "title": str(v.get("title", ""))[:200],
            "url": url,
            "snippet": str(v.get("snippet", ""))[:500],
        })
    chunk = pages[offset:offset + limit]
    next_offset = offset + len(chunk)
    return JSONResponse(
        {
            "total": len(pages),
            "offset": offset,
            "count": len(chunk),
            "next_offset": next_offset if next_offset < len(pages) else None,
            "pages": chunk,
        },
        headers={
            # Backup taaza hona chahiye: 1 ghante CDN cache par
            # purani ginati backup me ja sakti thi.
            "Cache-Control": "public, max-age=0, s-maxage=60, "
                             "stale-while-revalidate=60",
        },
    )


@app.post("/ingest")
async def ingest(payload: dict):
    """Browser aur crawler se aaye naye results ko BM25 postings
    + live Redis me jodo, taaki naye pages turant ranking me aayein."""
    items = payload.get("items", [])
    if not isinstance(items, list):
        items = []
    if len(items) > 25:
        from fastapi.responses import JSONResponse as _JR
        return _JR({"ok": False, "accepted": 0}, status_code=400)
    items = [it for it in items[:25] if isinstance(it, dict)
             and str(it.get("url", "")).strip()
             and str(it.get("title", "")).strip()
             and is_trusted_own_index_url(str(it.get("url", "")).strip()[:800])
             and not _pirated_blocked(str(it.get("title", "")),
                                     str(it.get("url", "")))]
    save_live_pages(items)
    # _static_url_set ko mutate mat karo; batch ke andar ke duplicate
    # alag seen set se pakdo.
    static_seen = _static_url_set or {d["url"] for d in docs}
    seen: set = set()
    start_idx = len(docs)
    added = 0
    new_terms: list = []
    for it in items:
        url = str(it.get("url", "")).strip()
        title = str(it.get("title", "")).strip()[:200]
        snippet = str(it.get("snippet", "")).strip()[:500]
        if not url.startswith("http") or not title \
                or url in seen or url in static_seen or url in _DEAD_URLS \
                or _pirated_blocked(title, url):
            continue
        text = snippet or title
        doc_idx = len(docs)
        docs.append({"title": title, "url": url,
                     "text": text, "source": "site"})
        seen.add(url)
        added += 1
        # Naye doc ke tokens seedha _postings inverted index me:
        # wahi formula jo _build_fast_index use karta hai
        # (title x3, idf*(k1+1) * tf/(tf+denom_base)).
        toks = tokenize((title + " ") * 3 + text)
        if toks:
            from collections import Counter
            tf_map = Counter(toks)
            dl = len(toks)
            avgdl = bm25.avgdl if bm25 is not None else 40.0
            k1 = bm25.k1 if bm25 is not None else 1.5
            b = bm25.b if bm25 is not None else 0.75
            denom_base = k1 * (1 - b + b * dl / max(avgdl, 1.0))
            for term, tf in tf_map.items():
                idf_val = (bm25.idf.get(term, 1.5) * (k1 + 1)
                           if bm25 is not None else 2.5)
                factor = idf_val * tf / (tf + denom_base)
                ent = _postings.get(term)
                if ent is None:
                    _postings[term] = (
                        np.array([doc_idx], dtype=np.int32),
                        np.array([factor], dtype=np.float32))
                    new_terms.append(term)
                elif type(ent[0]) is list:
                    ent[0].append(doc_idx)
                    ent[1].append(factor)
                else:
                    # Startup par bane NumPy array (Step C)
                    _postings[term] = (
                        np.append(ent[0], np.int32(doc_idx)),
                        np.append(ent[1], np.float32(factor)))
    if added:
        _extend_fast_index(start_idx)
        if new_terms:
            global _vocab_sorted
            _vocab_sorted = sorted(_postings.keys())
        _SEARCH_CACHE_VERSION[0] += 1
        SEARCH_CACHE.clear()
        _SUGGEST_CACHE.clear()
    return {"ok": True, "accepted": added, "added": added,
            "indexed_pages": len(docs) + live_count(),
            "total": len(docs) + live_count()}

_PLACES_CACHE: dict = {}

_PLACE_CATEGORIES = {
    "hospital": ("hospital", '[amenity~"hospital|clinic"]'),
    "aspatal": ("hospital", '[amenity~"hospital|clinic"]'),
    "haspatal": ("hospital", '[amenity~"hospital|clinic"]'),
    "clinic": ("clinic", '[amenity~"clinic|hospital"]'),
    "mustashfa": ("hospital", '[amenity~"hospital|clinic"]'),
    "restaurant": ("restaurant", '[amenity~"restaurant|fast_food|cafe"]'),
    "matam": ("restaurant", '[amenity~"restaurant|fast_food|cafe"]'),
    "khana": ("restaurant", '[amenity~"restaurant|fast_food|cafe"]'),
    "cafe": ("cafe", '[amenity="cafe"]'),
    "dukaan": ("shop", '[shop]'),
    "dukan": ("shop", '[shop]'),
    "shop": ("shop", '[shop]'),
    "store": ("store", '[shop]'),
    "market": ("supermarket", '[shop~"supermarket|convenience|mall"]'),
    "bazaar": ("market", '[shop]'),
    "bazar": ("market", '[shop]'),
    "supermarket": ("supermarket", '[shop="supermarket"]'),
    "medical": ("pharmacy", '[amenity="pharmacy"]'),
    "pharmacy": ("pharmacy", '[amenity="pharmacy"]'),
    "chemist": ("pharmacy", '[amenity="pharmacy"]'),
    "dawa": ("pharmacy", '[amenity="pharmacy"]'),
    "dawai": ("pharmacy", '[amenity="pharmacy"]'),
    "dawakhana": ("pharmacy", '[amenity="pharmacy"]'),
    "atm": ("atm", '[amenity="atm"]'),
    "bank": ("bank", '[amenity="bank"]'),
    "hotel": ("hotel", '[tourism="hotel"]'),
    "masjid": ("mosque", '[amenity="place_of_worship"]'),
    "mosque": ("mosque", '[amenity="place_of_worship"]'),
    "petrol": ("petrol station", '[amenity="fuel"]'),
    "fuel": ("fuel", '[amenity="fuel"]'),
    "school": ("school", '[amenity="school"]'),
    "gym": ("gym", '[leisure="fitness_centre"]'),
    "salon": ("salon", '[shop="hairdresser"]'),
    "barber": ("barber", '[shop="hairdresser"]'),
    "bakery": ("bakery", '[shop="bakery"]'),
    "park": ("park", '[leisure="park"]'),
    "mall": ("mall", '[shop="mall"]'),
    "dentist": ("dentist", '[amenity="dentist"]'),
    "station": ("station", '[railway="station"]'),
    "airport": ("airport", '[aeroway="aerodrome"]'),
    "bike": ("bike shop", '[shop~"motorcycle|bicycle"]'),
    "motorcycle": ("motorcycle shop", '[shop="motorcycle"]'),
    "cycle": ("cycle shop", '[shop="bicycle"]'),
    "car": ("car dealer", '[shop="car"]'),
    "gaadi": ("car dealer", '[shop="car"]'),
    "gadi": ("car dealer", '[shop="car"]'),
}
_PLACE_STOP = {"near", "me", "nearby", "nazdeek", "paas", "aas", "mere",
               "meri", "ki", "ka", "ke", "ko", "hai", "hain", "kahan",
               "location", "address", "directions", "amenity", "shop=",
               "tourism=", "leisure="}


def _normalize_place_query(q: str):
    """Hinglish near-me query -> (search term, overpass filter, category).
    App purana ho tab bhi server samajh le: 'paas ki dukaan',
    'medical paas', 'nazdeek restaurant', brand naam barkarar."""
    words = re.findall(r"[a-z0-9\u0900-\u097F\u0600-\u06FF]+",
                       (q or "").lower())
    cat_word = next((w for w in words if w in _PLACE_CATEGORIES), "")
    term, filt = _PLACE_CATEGORIES.get(cat_word, ("", ""))
    brand = [w for w in words
             if w not in _PLACE_STOP and w != cat_word
             and w not in _PLACE_CATEGORIES]
    if brand and term:
        search = " ".join(brand + [term])
    elif brand:
        search = " ".join(brand)
    else:
        search = term or " ".join(words)
    return search.strip(), filt, term



@app.get("/places")
def places(q: str = Query(..., min_length=1), lat: float = 0, lon: float = 0,
           lang: str = ""):
    """Paas ki jagah list: Photon + Nominatim free data, distance ke saath.
    Dono ek saath (parallel) chalte hain, jawab cache hota hai."""
    import urllib.request, urllib.parse, json as _json, math
    import threading as _th
    from fastapi.responses import JSONResponse
    _search, _osm_filter, _cat = _normalize_place_query(q)
    # Group C60: sheher ka naam likha ho to GPS ignore — wahi
    # sheher center hoga (hospital in Delhi -> Delhi, phone
    # jahan bhi ho wahan ke hospital nahi).
    _named = _named_place_query(q)
    if _named:
        _geo = _geocode_place(_named[0])
        if _geo:
            lat, lon = _geo[0], _geo[1]
            _search = _named[1]
            _cat = _named[1]
            _osm_filter = next(
                (f for _t, f in _PLACE_CATEGORIES.values()
                 if _t == _cat), _osm_filter)
    if (lat == 0 and lon == 0):
        # City/area naam ho to wahi ka center use karo:
        # /places?q=hospital in Jeddah bina GPS ke bhi list de
        _sp = _saudi_parse(q)
        if _sp and _sp[1] and _sp[2]:
            lat, lon = _sp[1], _sp[2]
            if _sp[3]:
                _search, _cat = _sp[3], _sp[3]
                _osm_filter = next(
                    (f for _t, f in _PLACE_CATEGORIES.values()
                     if _t == _cat), _osm_filter)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or \
            (lat == 0 and lon == 0):
        import urllib.parse as _up
        return {"query": q, "count": 0, "places": [],
                "need_location": True,
                "message": {
                    "hi": "स्थान की अनुमति दो, पास की सूची यहीं आएगी।",
                    "ar": "اسمح بالموقع وستظهر القائمة القريبة هنا.",
                    "en": "Allow location and the nearby list will appear here.",
                }.get(lang, "Location allow karo, paas ki list yahin aayegi."),
                "maps_url": "https://www.google.com/maps/search/" +
                _up.quote_plus((_search or q) + " near me")}
    _ckey = (_search, round(lat, 3), round(lon, 3))
    _hit = _PLACES_CACHE.get(_ckey)
    if _hit and _time.time() - _hit[0] < \
            (3600 if _hit[1].get("count") else 120):
        return JSONResponse(
            _hit[1],
            headers={"Cache-Control": "public, max-age=600, "
                     "s-maxage=3600, stale-while-revalidate=86400"})
    def dist(a,b,c,d):
        R=6371; x=math.radians(c-a); y=math.radians(d-b)
        h=math.sin(x/2)**2+math.cos(math.radians(a))*math.cos(math.radians(c))*math.sin(y/2)**2
        return 2*R*math.asin(math.sqrt(h))
    headers={"User-Agent":"NexaBrowser/6.8 (nexa search)"}
    _photon, _nominatim = [], []

    def _fetch_photon():
        try:
            url="https://photon.komoot.io/api/?"+urllib.parse.urlencode(
                {"q":_search,"lat":lat,"lon":lon,"limit":15})
            req=urllib.request.Request(url,headers=headers)
            data=_json.loads(urllib.request.urlopen(req,timeout=2.5).read())
            for f in data.get("features",[]):
                pr=f.get("properties",{}); co=f.get("geometry",{}).get("coordinates",[])
                if len(co)<2 or not pr.get("name"): continue
                d=dist(lat,lon,co[1],co[0])
                if d>60: continue
                addr=", ".join([x for x in [pr.get("street"),pr.get("city"),pr.get("state")] if x])
                _photon.append({"name":pr["name"],"lat":co[1],"lon":co[0],
                            "address":addr,"distance_km":round(d,1),
                            "type":pr.get("osm_value","")})
        except Exception:
            pass

    def _fetch_nominatim():
        try:
            vb=f"{lon-0.35},{lat+0.3},{lon+0.35},{lat-0.3}"
            url="https://nominatim.openstreetmap.org/search?"+urllib.parse.urlencode(
                {"format":"jsonv2","limit":12,"q":_search,"viewbox":vb,"bounded":1,
                 "addressdetails":1})
            req=urllib.request.Request(url,headers=headers)
            data=_json.loads(urllib.request.urlopen(req,timeout=2.5).read())
            for r in data:
                la,lo=float(r["lat"]),float(r["lon"]); d=dist(lat,lon,la,lo)
                name=r.get("name") or r.get("display_name","Place").split(",")[0]
                if d>60: continue
                _nominatim.append({"name":name,"lat":la,"lon":lo,
                            "address":r.get("display_name","")[:110],
                            "distance_km":round(d,1),"type":r.get("type","")})
        except Exception:
            pass

    _overpass = []

    def _fetch_overpass():
        if not _osm_filter:
            return
        try:
            body = ("[out:json][timeout:3];("
                    f"node{_osm_filter}(around:12000,{lat},{lon});"
                    f"way{_osm_filter}(around:12000,{lat},{lon});"
                    f"relation{_osm_filter}(around:12000,{lat},{lon});"
                    ");out center 25;")
            req = urllib.request.Request(
                "https://overpass-api.de/api/interpreter",
                data=urllib.parse.urlencode({"data": body}).encode(),
                headers=headers)
            data = _json.loads(
                urllib.request.urlopen(req, timeout=3.5).read())
            for el in data.get("elements", []):
                tags = el.get("tags", {})
                name = tags.get("name") or tags.get("name:en")
                if not name:
                    continue
                ctr = el.get("center") or el
                la, lo = ctr.get("lat"), ctr.get("lon")
                if la is None or lo is None:
                    continue
                d = dist(lat, lon, la, lo)
                if d > 60:
                    continue
                addr = ", ".join([x for x in [
                    tags.get("addr:street"), tags.get("addr:city")]
                    if x])
                _overpass.append({
                    "name": name, "lat": la, "lon": lo,
                    "address": addr, "distance_km": round(d, 1),
                    "type": tags.get("amenity") or tags.get("shop")
                    or _cat})
        except Exception:
            pass

    _threads = [_th.Thread(target=_fetch_photon, daemon=True),
                _th.Thread(target=_fetch_nominatim, daemon=True),
                _th.Thread(target=_fetch_overpass, daemon=True)]
    for _t in _threads:
        _t.start()
    # Loading fix: teeno provider me sabse slow ka pura intezaar
    # nahi (pehle join 6s tak). Kul ~2.2s deadline; 8 jagah mil
    # jaye to pehle jawab do. Khaali ho to thoda aur (3.2s cap)
    # taaki list khaali na aaye sirf slow provider ki wajah se.
    _t0 = _time.time()
    while True:
        _el = _time.time() - _t0
        _n = len(_overpass) + len(_photon) + len(_nominatim)
        if not any(_t.is_alive() for _t in _threads):
            break
        if _n >= 8 and _el >= 0.9:
            break
        if _n >= 4 and _el >= 1.7:
            break
        if _el >= (3.2 if _n == 0 else 2.2):
            break
        _time.sleep(0.05)
    _overpass, _photon, _nominatim = \
        list(_overpass), list(_photon), list(_nominatim)
    out=[]; seen=set()
    for _place in _overpass + _photon + _nominatim:
        key=(_place["name"].lower(),round(_place["lat"],3),
             round(_place["lon"],3))
        if key in seen: continue
        seen.add(key)
        out.append(_place)
    # Apni local list (Khafji jaise area jahan free map data kam hai)
    qwords=set(_search.lower().split()) | {_cat}
    for name, la, lo, addr, keys in LOCAL_PLACES:
        d=dist(lat,lon,la,lo)
        if d>60: continue
        if ((qwords & set(keys.split())
             and not ({"bike", "motorcycle", "cycle", "car"} & qwords
                      and not ({"bike", "motorcycle", "cycle", "car", "dealer", "showroom"} & set(keys.split()))))
                or _search.lower() in name.lower()):
            key=(name.lower(),round(la,3),round(lo,3))
            if key in seen: continue
            seen.add(key)
            out.append({"name":name,"lat":la,"lon":lo,"address":addr,
                        "distance_km":round(d,1),"type":"local"})
    out.sort(key=lambda x:x["distance_km"])
    for _pl in out[:8]:
        _pl["directions_url"] = (
            "https://www.google.com/maps/dir/?api=1&destination="
            f"{_pl['lat']},{_pl['lon']}")
        _pl["maps_url"] = (
            "https://www.google.com/maps/search/?api=1&query=" +
            urllib.parse.quote_plus(
                f"{_pl['name']} {_pl['lat']},{_pl['lon']}"))
        # url = geo link: Android par touch karte hi Maps app khulta
        # hai (app geo: ko external bhejta hai); maps_url web fallback.
        _pl["url"] = (f"geo:{_pl['lat']},{_pl['lon']}?q=" +
                      urllib.parse.quote_plus(
                          f"{_pl['name']} {_pl['lat']},{_pl['lon']}"))
    result = {"query":q,"count":len(out[:8]),"places":out[:8],
              "category":_cat,"need_location":False}
    # Khaali jawab 2 minute cache (upar hit check me ttl alag):
    # warna wahi slow query har baar dobara rukti thi.
    if len(_PLACES_CACHE) >= 1000:
        _PLACES_CACHE.clear()
    _PLACES_CACHE[_ckey] = (_time.time(), result)
    return JSONResponse(
        result,
        headers={"Cache-Control": "public, max-age=600, "
                 "s-maxage=3600, stale-while-revalidate=86400"})


_MEDIA_CACHE: dict = {}


def _media_cached(kind, q, producer, private: bool = False):
    from fastapi.responses import JSONResponse
    _headers = ({"Cache-Control": "private, no-store"} if private
                else {"Cache-Control": "public, max-age=600, "
                      "s-maxage=3600, stale-while-revalidate=86400"})
    _key = (kind, q.strip().lower())
    _hit = None if private else _MEDIA_CACHE.get(_key)
    if _hit and _time.time() - _hit[0] < 3600:
        return JSONResponse(_hit[1], headers=_headers)
    result = producer()
    if result.get("count"):
        if not private:
            if len(_MEDIA_CACHE) >= 1000:
                _MEDIA_CACHE.clear()
            _MEDIA_CACHE[_key] = (_time.time(), result)
        return JSONResponse(result, headers=_headers)
    # Khaali jawab CDN par cache ho jaye to Images/Videos ghante
    # bhar "kuch nahi mila"/Loading par atke rehte the (v12.96).
    return JSONResponse(result, headers={
        "Cache-Control": "no-store"})


@app.get("/images")
def images(q: str = Query(..., min_length=1), limit: int = 24,
           incognito: str = "", lang: str = ""):
    lim = max(1, min(limit, 72))
    return _media_cached("images", q + "|" + str(lim) + "|" + lang,
                         lambda: _images_uncached(q, lim, lang=lang),
                         private=_is_private_flag(incognito))


def _media_urlopen(req_factory, timeout=3.5):
    """Bounded retry: connection/timeout par ek aur koshish,
    429/4xx par nahi (source par aur bojh nahi). Caller thread
    join se bandha hai, isliye tab kabhi latakta nahi."""
    import urllib.request, urllib.error
    last = None
    for attempt in range(2):
        try:
            return urllib.request.urlopen(req_factory(),
                                          timeout=timeout).read()
        except urllib.error.HTTPError as e:
            if e.code < 500 or e.code == 429:
                raise
            last = e
        except Exception as e:
            last = e
        if attempt == 0:
            _time.sleep(0.25)
    raise last


def _images_fetch(q: str, cap: int = 24, lang: str = ""):
    # v12.96: ek source slow/fail ho to Images tab Loading par
    # atka rehta tha. Openverse + Wikimedia + Bing Images
    # parallel, har source ka timeout chhota aur ek bounded
    # retry; Openverse anon rate-limit (429) par bhi Bing/
    # Wikimedia se asal photo aati hai, khaali tab nahi.
    import urllib.request, urllib.parse, json as _j
    import html as _html
    import threading as _th
    buckets = {}
    _accept_lang = {"hi": "hi-IN,hi;q=0.9,en;q=0.8",
                    "hir": "hi-IN,hi;q=0.9,en;q=0.8",
                    "ur": "ur-PK,ur;q=0.9,en;q=0.8",
                    "ar": "ar-SA,ar;q=0.9,en;q=0.8"}.get(
                        (lang or "").lower(), "en-IN,en;q=0.9,hi;q=0.8")

    def _openverse():
        out = []
        try:
            url = "https://api.openverse.org/v1/images/?" + \
                urllib.parse.urlencode({"q": q, "page_size": 40})
            data = _j.loads(_media_urlopen(lambda: urllib.request.Request(
                url, headers={"User-Agent": "NexaBrowser/6.9 (nexa search)",
                              "Accept-Language": _accept_lang})))
            for r in data.get("results", []):
                img = r.get("url")
                if not img:
                    continue
                # Flickr badi _b photo phone par slow; thumb _n (320px)
                thumb = re.sub(r"_(b|h|k|o)(\.[a-z]+)$", r"_n\2", img) \
                    if "staticflickr.com" in img else img
                out.append({"page": r.get("foreign_landing_url") or img,
                            "image": img, "thumb": thumb,
                            "title": r.get("title") or q})
        except Exception:
            pass
        buckets["openverse"] = out

    def _wikimedia():
        out = []
        try:
            url = ("https://commons.wikimedia.org/w/api.php?action=query"
                   "&generator=search&gsrnamespace=6&gsrlimit=50"
                   "&prop=imageinfo&iiprop=url&iiurlwidth=400"
                   "&format=json&gsrsearch="
                   + urllib.parse.quote_plus(q + " filetype:bitmap"))
            data = _j.loads(_media_urlopen(lambda: urllib.request.Request(
                url, headers={
                    "User-Agent": "NexaBrowser/1.0 (Android; https://nexa-search-zeta.vercel.app)",
                    "Accept-Language": _accept_lang})))
            pages = ((data.get("query") or {}).get("pages") or {})
            for pg in pages.values():
                info = (pg.get("imageinfo") or [{}])[0]
                img = info.get("url") or ""
                thumb = info.get("thumburl") or img
                if not img.startswith("http"):
                    continue
                title = str(pg.get("title", q)).replace("File:", "")
                title = re.sub(r"\.(jpe?g|png|webp)$", "", title,
                               flags=re.I)
                out.append({"page": info.get("descriptionurl") or img,
                            "image": img, "thumb": thumb,
                            "title": title or q})
        except Exception:
            pass
        buckets["wikimedia"] = out

    def _bing():
        out = []
        try:
            _mkt = {"hi": ("IN", "hi-IN"), "hir": ("IN", "hi-IN"),
                    "ur": ("PK", "ur-PK"),
                    "ar": ("SA", "ar-SA")}.get(
                        (lang or "").lower(), ("IN", "en-IN"))
            url = ("https://www.bing.com/images/search?"
                   + urllib.parse.urlencode(
                       {"q": q, "form": "HDRSC2", "cc": _mkt[0],
                        "setmkt": _mkt[1], "mkt": _mkt[1],
                        "setlang": {"hi": "hi", "hir": "hi",
                                    "ur": "ur", "ar": "ar"}.get(
                                        (lang or "").lower(), "en")}))
            page = _media_urlopen(lambda: urllib.request.Request(
                url, headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
                    "Accept-Language": _accept_lang}),
                timeout=4).decode("utf-8", "ignore")
            for raw in re.findall(
                    r'class="iusc"[^>]*\sm="([^"]+)"', page):
                try:
                    item = _j.loads(_html.unescape(raw))
                except Exception:
                    continue
                img = str(item.get("murl") or "")
                thumb = str(item.get("turl") or img)
                if not img.startswith("http") \
                        or not thumb.startswith("http"):
                    continue
                title = _strip_html(str(item.get("t")
                                        or item.get("desc") or q))
                out.append({"page": str(item.get("purl") or img),
                            "image": img, "thumb": thumb,
                            "title": title or q})
                if len(out) >= 40:
                    break
        except Exception:
            pass
        buckets["bing"] = out

    threads = [_th.Thread(target=f, daemon=True)
               for f in (_bing, _openverse, _wikimedia)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    out, seen = [], set()
    # Teeno source interleaved: ek hi type ki photo na bhare;
    # Bing pehle isliye ki wahi sabse zyada query-relevant hai.
    srcs = [buckets.get(k) or []
            for k in ("bing", "openverse", "wikimedia")]
    for i in range(max((len(x) for x in srcs), default=0)):
        for src in srcs:
            if i < len(src):
                k = src[i]["image"].split("?")[0].lower()
                if k not in seen:
                    seen.add(k)
                    out.append(src[i])
    return out[:cap]

def _images_uncached(q: str, cap: int = 24, lang: str = ""):
    # v12.98: "jio recharge plan" par 0 photo aayi thi. Kam photo
    # hon to query chhoti karke (jio recharge -> jio) aur photo
    # jodo; bekaar shabd par kuch nahi banta, galat photo nahi.
    out = _images_fetch(q, cap, lang=lang)
    if len(out) >= min(12, cap):
        return {"query": q, "count": len(out[:cap]), "images": out[:cap]}
    toks = [t for t in re.split(r"[^\w]+", q.lower()) if len(t) >= 2]
    stop = {"plan", "plans", "price", "buy", "online", "best",
            "latest", "offer", "offers", "in", "india", "the", "for"}
    core = [t for t in toks if t not in stop]
    variants = []
    for v in (" ".join(core), " ".join(toks[:2]),
              toks[0] if toks else "", " ".join(core[:2]),
              core[0] if core else ""):
        v = v.strip()
        if v and v != q.strip().lower() and v not in variants \
                and len(v) >= 3:
            variants.append(v)
    if variants:
        import threading as _th
        buckets = {}
        def _run(v):
            try:
                buckets[v] = _images_fetch(v, cap, lang=lang)
            except Exception:
                buckets[v] = []
        threads = [_th.Thread(target=_run, args=(v,), daemon=True)
                   for v in variants[:4]]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3.5)
        seen = {x["image"].split("?")[0].lower() for x in out}
        for v in variants[:4]:
            for x in buckets.get(v) or []:
                k = x["image"].split("?")[0].lower()
                if k not in seen:
                    seen.add(k)
                    out.append(x)
                if len(out) >= cap:
                    break
    return {"query": q, "count": len(out[:cap]), "images": out[:cap]}


@app.get("/videos")
def videos(q: str = Query(..., min_length=1), limit: int = 24,
           incognito: str = "", lang: str = ""):
    lim = max(1, min(limit, 72))
    return _media_cached("videos", q + "|" + str(lim) + "|" + lang,
                         lambda: _videos_uncached(q, lim, lang=lang),
                         private=_is_private_flag(incognito))


def _videos_uncached(q: str, cap: int = 24, lang: str = ""):
    # v12.96: YouTube scrape kabhi consent/block page deta hai,
    # tab Videos sirf 2-3 ya khaali aata tha aur tab Loading
    # lagta tha. Do YouTube query + Bing web parallel, har
    # YouTube fetch par ek bounded retry. Duration/channel
    # wahi jo YouTube page asal me deta hai; na mile to field
    # hi nahi (banaya hua time kabhi nahi).
    import urllib.request, urllib.parse, json as _j
    import threading as _th
    _hl = {"hi": "hi", "hir": "hi", "ur": "ur",
           "ar": "ar"}.get((lang or "").lower(), "en")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
               "Accept-Language": {"hi": "hi-IN,hi;q=0.9,en;q=0.8",
                                   "ur": "ur-PK,ur;q=0.9,en;q=0.8",
                                   "ar": "ar-SA,ar;q=0.9,en;q=0.8"}.get(
                                       _hl, "en-US,en;q=0.9,hi;q=0.8")}
    buckets = {}

    def _yt_meta(seg):
        dur = ""
        dm = re.search(r'"lengthText":\{.{0,220}?"simpleText":'
                       r'"(\d{1,2}(?::\d{2}){1,2})"', seg)
        if dm:
            dur = dm.group(1)
        channel = ""
        cm = (re.search(r'"ownerText":\{"runs":\[\{"text":'
                        r'("(?:[^"\\]|\\.)*")', seg)
              or re.search(r'"longBylineText":\{"runs":\[\{"text":'
                           r'("(?:[^"\\]|\\.)*")', seg))
        if cm:
            try:
                channel = _j.loads(cm.group(1))
            except Exception:
                channel = ""
        return dur, channel

    def _yt(query, key):
        out, seen = [], set()
        try:
            url = "https://www.youtube.com/results?" + \
                urllib.parse.urlencode({"search_query": query,
                                        "hl": _hl})
            page = _media_urlopen(
                lambda: urllib.request.Request(url, headers=headers),
                timeout=3.5).decode("utf-8", "ignore")
            pat = r'"videoRenderer":\{"videoId":"([\w-]{11})".*?"title":\{"runs":\[\{"text":("(?:[^"\\]|\\.)*")\}'
            for m in re.finditer(pat, page):
                vid = m.group(1)
                if vid in seen:
                    continue
                seen.add(vid)
                try:
                    title = _j.loads(m.group(2))
                except Exception:
                    title = m.group(2)
                dur, channel = _yt_meta(page[m.start():m.start() + 6000])
                row = {"id": vid, "title": title,
                       "url": "https://www.youtube.com/watch?v=" + vid,
                       "thumb": "https://i.ytimg.com/vi/" + vid + "/hqdefault.jpg"}
                if dur:
                    row["duration"] = dur
                if channel:
                    row["channel"] = channel
                out.append(row)
                if len(out) >= cap:
                    break
            if len(out) < 8:
                for m in re.finditer(r'"videoId":"([\w-]{11})"', page):
                    vid = m.group(1)
                    if vid in seen:
                        continue
                    seg = page[m.start():m.start() + 3000]
                    tm = re.search(
                        r'"title":\{(?:"runs":\[\{"text":|'
                        r'"simpleText":)("(?:[^"\\]|\\.)*")', seg)
                    if not tm:
                        continue
                    try:
                        title = _j.loads(tm.group(1))
                    except Exception:
                        continue
                    if not title or len(title) < 3:
                        continue
                    seen.add(vid)
                    dur, channel = _yt_meta(seg)
                    row = {"id": vid, "title": title,
                           "url": "https://www.youtube.com/watch?v=" + vid,
                           "thumb": "https://i.ytimg.com/vi/" + vid + "/hqdefault.jpg"}
                    if dur:
                        row["duration"] = dur
                    if channel:
                        row["channel"] = channel
                    out.append(row)
                    if len(out) >= 24:
                        break
        except Exception:
            pass
        buckets[key] = out

    def _web():
        out = []
        try:
            for r in _fetch_web_results(q + " youtube video",
                                        _web_tokens(q) + ["youtube"]):
                m = re.search(r"(?:v=|youtu\.be/)([\w-]{11})",
                              str(r.get("url", "")))
                if not m:
                    continue
                vid = m.group(1)
                out.append({"id": vid, "title": r.get("title") or q,
                            "url": "https://www.youtube.com/watch?v=" + vid,
                            "thumb": "https://i.ytimg.com/vi/" + vid + "/hqdefault.jpg"})
        except Exception:
            pass
        buckets["web"] = out

    threads = [_th.Thread(target=_yt, args=(q, "yt1"), daemon=True),
               _th.Thread(target=_yt, args=(q + " video", "yt2"),
                          daemon=True),
               _th.Thread(target=_web, daemon=True)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.5)
    out, seen = [], set()
    for key in ("yt1", "yt2", "web"):
        for v in buckets.get(key) or []:
            if v["id"] in seen:
                continue
            seen.add(v["id"])
            out.append(v)
    return {"query": q, "count": len(out[:cap]), "videos": out[:cap]}


# Upstash env live


# ---- Discover news (/news): BBC + NDTV + Arab News RSS, edge-cached ----
import xml.etree.ElementTree as _ET
from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor


def _extract_rss_image(item):
    # 1. Standard media / enclosure / custom image tags
    for elem in item.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag in ("thumbnail", "content", "enclosure", "image", "storyimage", "fullimage"):
            u = (elem.attrib.get("url") or elem.attrib.get("href") or (elem.text or "")).strip()
            if u.startswith("//"):
                u = "https:" + u
            if u.startswith("http"):
                return u
    # 2. Description / content HTML ke andar <img src="...">
    for field in ("description",
                  "{http://purl.org/rss/1.0/modules/content/}encoded",
                  "{http://purl.org}encoded"):
        raw = item.findtext(field) or ""
        m = re.search(r'<img[^>]+src=["\']([^"\']+)["\']', raw, re.I)
        if m:
            u = m.group(1).strip()
            if u.startswith("//"):
                u = "https:" + u
            if u.startswith("http"):
                return u
    return ""


def _fetch_og_image(article_url: str) -> str:
    try:
        req = _urlreq.Request(
            article_url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; NexaBot/1.0)"}
        )
        # Sirf pehle 25 KB padhein taaki <head> ka og:image turant mil jaye
        with _urlreq.urlopen(req, timeout=1.5) as resp:
            if resp.status != 200:
                return ""
            head_html = resp.read(25000).decode("utf-8", errors="ignore")
        m = re.search(
            r'<meta[^>]+(?:property|name)=["\'](?:og:image|twitter:image)["\'][^>]+content=["\']([^"\']+)["\']',
            head_html, re.I
        ) or re.search(
            r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\'](?:og:image|twitter:image)["\']',
            head_html, re.I
        )
        if m:
            u = m.group(1).strip()
            if u.startswith("//"):
                u = "https:" + u
            if u.startswith("http"):
                return u
    except Exception:
        pass
    return ""



# Kuch image CDN (NDTV) browser ke bahar har client ko 403 dete hain,
# isliye unki photo card par kabhi nahi aati thi. Aise host wali
# photo ko missing maano taaki og fallback / drop kaam kare.
_NEWS_IMG_BLOCKED_HOSTS = ("c.ndtvimg.com", "ndtvimg.com")


# Discover photo apne server se: kuch image host phone par photo
# nahi dete the (Indian Express card par sirf placeholder "I"
# dikha, photo kabhi load nahi hui — user screenshot 2026-12-22),
# kuch WebP dete hain jo har phone par pakka decode nahi hota.
# Isliye article photo /news-img proxy se JPEG bankar aati hai;
# proxy sirf neeche wale news image host allow karta hai (SSRF
# guard), size cap + asal image magic check ke saath.
_NEWS_IMG_HOSTS = (
    "images.indianexpress.com", "hindustantimes.com",
    "ichef.bbci.co.uk", "assets.maestronewsroom.com",
    "aljazeera.com", "th-i.thgim.com", "livemint.com",
    "media.crictracker.com", "bollywoodhungama.com",
    "static.toiimg.com", "gadgets360cdn.com", "p.imgci.com",
    "arabnews.com", "arabnews.pk", "bbci.co.uk",
)


def _news_img_host_ok(host: str) -> bool:
    host = (host or "").lower()
    return any(host == h or host.endswith("." + h)
               for h in _NEWS_IMG_HOSTS)


def _news_image_fix(u: str) -> str:
    """Discover photo pakki: resize param se ~720px, phir apne
    /news-img proxy se. Blocked host khaali return."""
    if not u:
        return ""
    low = u.lower()
    if any(h in low for h in _NEWS_IMG_BLOCKED_HOSTS):
        return ""
    try:
        if "images.indianexpress.com" in low and "?" not in u:
            u = u + "?w=720"
        elif "ichef.bbci.co.uk" in low:
            u = u.replace("/240/", "/640/")
        elif "aljazeera.com" in low and "resize=" in low:
            u = re.sub(r"resize=[^&]+", "resize=720%2C405", u)
        elif "i.ytimg.com" in low:
            return u.replace("/hq720.jpg", "/hqdefault.jpg")
        host = urlparse(u).hostname or ""
        if _news_img_host_ok(host):
            import urllib.parse as _up2
            return ("https://nexa-search-zeta.vercel.app/news-img?u=" +
                    _up2.quote(u.replace("http://", "https://"), safe=""))
    except Exception:
        pass
    return u


@app.get("/news-img")
def news_image_proxy(u: str = ""):
    from fastapi.responses import Response as _Resp
    try:
        parsed = urlparse(u)
        if parsed.scheme != "https" or not _news_img_host_ok(
                parsed.hostname or ""):
            return _Resp(status_code=400)
        # Pehle weserv se 720px JPEG (halki, ~20-65KB, smooth
        # scroll), fail ho to original host se seedha. Phone sirf
        # apne server se baat karta hai, isliye host block/WebP
        # wali dikkat phone tak nahi pahunchti.
        import urllib.parse as _up3
        candidates = [
            "https://images.weserv.nl/?url=" + _up3.quote(
                u[len("https://"):], safe="") + "&w=720&output=jpg",
            u,
        ]
        data, ctype = b"", ""
        for cand in candidates:
            try:
                req = _urlreq.Request(cand, headers={
                    "User-Agent": "Mozilla/5.0 (Linux; Android 14) "
                    "AppleWebKit/537.36 Chrome/131.0 Mobile "
                    "Safari/537.36",
                    # WebP nahi maango: JPEG har phone par decode hota hai
                    "Accept": "image/jpeg,image/png,image/*;q=0.8",
                })
                with _urlreq.urlopen(req, timeout=10) as resp:
                    if resp.status != 200:
                        continue
                    final_host = urlparse(
                        resp.geturl()).hostname or ""
                    if final_host != "images.weserv.nl" and \
                            not _news_img_host_ok(final_host):
                        continue
                    ctype = (resp.headers.get(
                        "Content-Type") or "").lower()
                    data = resp.read(3 * 1024 * 1024 + 1)
                if len(data) >= 100:
                    break
            except Exception:
                data = b""
                continue
        if len(data) > 3 * 1024 * 1024 or len(data) < 100:
            return _Resp(status_code=502)
        if data[:3] == b"\xff\xd8\xff":
            media = "image/jpeg"
        elif data[:8] == b"\x89PNG\r\n\x1a\n":
            media = "image/png"
        elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            media = "image/webp"
        elif data[:6] in (b"GIF87a", b"GIF89a"):
            media = "image/gif"
        elif "image" not in ctype:
            return _Resp(status_code=502)
        else:
            media = ctype.split(";")[0]
        return _Resp(content=data, media_type=media, headers={
            "Cache-Control": "public, max-age=86400, "
            "s-maxage=86400, immutable"})
    except Exception:
        return _Resp(status_code=502)


def _fetch_single_feed(feed_info):
    source_name, urls = feed_info
    if isinstance(urls, str):
        urls = [urls]
    for url in urls:
        out = []
        try:
            req = _urlreq.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; NexaSearch/1.0)"})
            xml_bytes = _urlreq.urlopen(req, timeout=4).read()
            root = _ET.fromstring(xml_bytes)
            for item in root.findall(".//item")[:16]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                img = _news_image_fix(_extract_rss_image(item))
                if title and link.startswith("http"):
                    out.append({
                        "title": title,
                        "url": link,
                        "source": source_name,
                        "image": img,
                        "kind": "article",
                        "duration": "",
                        "time": _rel_time(item.findtext("pubDate") or
                                          item.findtext(
                            "{http://purl.org/dc/elements/1.1/}date") or ""),
                    })
        except Exception:
            out = []
        if out:
            return out
    return []



def _rel_time(raw: str) -> str:
    """RSS pubDate -> '2h ago' jaisa asal samay; parse na ho to khaali
    (kabhi jhootha time nahi)."""
    raw = (raw or "").strip()
    if not raw:
        return ""
    try:
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(raw)
        if dt is None:
            return ""
        import datetime as _dt
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        secs = (_dt.datetime.now(_dt.timezone.utc) - dt).total_seconds()
    except Exception:
        return ""
    if secs < 0:
        return ""
    if secs < 3600:
        return f"{max(1, int(secs // 60))}m ago"
    if secs < 86400:
        return f"{int(secs // 3600)}h ago"
    return f"{int(secs // 86400)}d ago"


def _fetch_yt_videos(query: str, limit: int = 3):
    """YouTube search page se asal video cards (title, channel,
    duration, published time) — bina API key. Fail ho to khaali list,
    feed articles se chalti rahegi."""
    import urllib.parse as _up
    import json as _j
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
               "AppleWebKit/537.36 Chrome/120 Safari/537.36",
               "Accept-Language": "en-US,en;q=0.9,hi;q=0.8"}
    out, seen = [], set()
    try:
        url = "https://www.youtube.com/results?" + \
            _up.urlencode({"search_query": query})
        page = _urlreq.urlopen(
            _urlreq.Request(url, headers=headers),
            timeout=3).read().decode("utf-8", "ignore")
    except Exception:
        return out
    for m in re.finditer(r'"videoRenderer":\{"videoId":"([\w-]{11})"', page):
        vid = m.group(1)
        if vid in seen:
            continue
        seg = page[m.start():m.start() + 4000]
        tm = re.search(r'"title":\{"runs":\[\{"text":'
                       r'("(?:[^"\\]|\\.)*")', seg)
        if not tm:
            continue
        try:
            title = _j.loads(tm.group(1)).strip()
        except Exception:
            continue
        if len(title) < 8:
            continue
        cm = re.search(r'"longBylineText":\{"runs":\[\{"text":'
                       r'("(?:[^"\\]|\\.)*")', seg)
        try:
            channel = _j.loads(cm.group(1)).strip() if cm else "YouTube"
        except Exception:
            channel = "YouTube"
        pm = re.search(r'"publishedTimeText":\{"simpleText":'
                       r'("(?:[^"\\]|\\.)*")', seg)
        lm = re.search(r'"lengthText":\{.{0,220}?"simpleText":'
                       r'("(?:[^"\\]|\\.)*")', seg)
        # Purani video feed me nahi (trailer chhod kar): 1 mahine se
        # purani news video Chrome Discover jaisi fresh nahi lagti.
        ptxt = _j.loads(pm.group(1)) if pm else ""
        old_m = re.search(r"(\d+)\s*(mo|y) ago", ptxt)
        if old_m and "trailer" not in query and \
                (old_m.group(2) == "y" or int(old_m.group(1)) >= 1):
            continue
        seen.add(vid)
        out.append({
            "title": title,
            "url": "https://www.youtube.com/watch?v=" + vid,
            "source": channel,
            "image": "https://i.ytimg.com/vi/" + vid + "/hqdefault.jpg",
            "kind": "video",
            "duration": (_j.loads(lm.group(1)) if lm else ""),
            "time": ptxt,
        })
        if len(out) >= limit:
            break
    return out


# Discover video mix (Chrome jaisa): har category ke YouTube topics.
# All me India sabse bada, phir Bollywood/cricket, Hollywood/web
# series, Saudi/world, tech.
_NEWS_VIDEO_QUERIES = {
    "all": ["india news today hindi", "bollywood news today",
            "cricket news today", "hollywood movie trailer",
            "web series trailer hindi", "saudi arabia news today",
            "world news today", "technology news hindi"],
    "india": ["india news today hindi", "bollywood news today",
              "cricket news today"],
    "world": ["world news today", "saudi arabia news today",
              "hollywood movie trailer"],
    "cricket": ["cricket news today", "cricket highlights"],
    "technology": ["technology news hindi", "smartphone review hindi"],
    "business": ["business news india today", "gold rate today india"],
    "entertainment": ["bollywood news today",
                      "hollywood movie trailer",
                      "web series trailer hindi",
                      "netflix series trailer"],
}

# Blocked source bahar (2026-12-22 user phone + live test):
# Indian Express photo/card phone par block, Times of India /
# Gadgets 360 / ESPNcricinfo article 403. Sirf khulne wale source.
# Category feeds: app chips (All/India/World/Cricket/Technology/
# Business/Entertainment) + user ke naam (For You/Tech/Sports) dono.
# Saare URL asli RSS hain, live verify kiye hue.
_NEWS_FEEDS = {
    "all": [
        ("Hindustan Times",
         "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml"),
        ("The Hindu", "https://www.thehindu.com/feeder/default.rss"),
        ("BBC News", "https://feeds.bbci.co.uk/news/world/rss.xml"),
        ("Arab News", ["https://www.arabnews.com/rss.xml",
                       "https://www.arabnews.pk/rss.xml"]),
    ],
    "india": [
        ("Hindustan Times",
         "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml"),
        ("The Hindu", "https://www.thehindu.com/feeder/default.rss"),
        ("BBC India",
         "https://feeds.bbci.co.uk/news/world/asia/india/rss.xml"),
    ],
    "world": [
        ("BBC News", "https://feeds.bbci.co.uk/news/world/rss.xml"),
        ("Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml"),
        ("Arab News", ["https://www.arabnews.com/rss.xml",
                       "https://www.arabnews.pk/rss.xml"]),
    ],
    "technology": [
        ("Hindustan Times",
         "https://www.hindustantimes.com/feeds/rss/technology/rssfeed.xml"),
        ("BBC Technology",
         "https://feeds.bbci.co.uk/news/technology/rss.xml"),
        ("The Hindu",
         "https://www.thehindu.com/sci-tech/technology/feeder/default.rss"),
    ],
    "cricket": [
        ("CricTracker", "https://www.crictracker.com/feed/"),
        ("BBC Cricket", "https://feeds.bbci.co.uk/sport/cricket/rss.xml"),
        ("Hindustan Times",
         "https://www.hindustantimes.com/feeds/rss/cricket/rssfeed.xml"),
    ],
    "business": [
        ("Livemint", "https://www.livemint.com/rss/news"),
        ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
        ("Hindustan Times",
         "https://www.hindustantimes.com/feeds/rss/business/rssfeed.xml"),
    ],
    "entertainment": [
        ("Bollywood Hungama",
         "https://www.bollywoodhungama.com/rss/news.xml"),
        ("BBC Entertainment",
         "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml"),
        ("Hindustan Times",
         "https://www.hindustantimes.com/feeds/rss/entertainment/rssfeed.xml"),
    ],
}
_NEWS_CAT_ALIAS = {"for you": "all", "foryou": "all", "": "all",
                   "tech": "technology", "sports": "cricket",
                   "sport": "cricket"}
_news_cache: dict = {}  # category -> (time, articles pool, videos pool)
_NEWS_POOL_TTL = 1800  # CPU saver: RSS 30 min    # taaza RSS har 5 minute (pehle 15 minute tha)
_NEWS_ROTATE_SECS = 300  # CPU saver: rotate 5 min  # har 30 second me card order automatic badle
_NEWS_CC = ("public, max-age=60, s-maxage=300, "
            "stale-while-revalidate=1800")


def _news_rotate(articles, videos):
    """Wahi photo/video card, har 30 second me naya order:
    Discover khud badalta rahe, refresh dabana na pade.
    2 article + 1 video rhythm aur kul 30 card waisa hi."""
    bucket = int(_time.time() // _NEWS_ROTATE_SECS)
    if articles:
        off = (bucket * 3) % len(articles)
        articles = articles[off:] + articles[:off]
    if videos:
        off = bucket % len(videos)
        videos = videos[off:] + videos[:off]
    merged, ai, vi = [], 0, 0
    while (ai < len(articles) or vi < len(videos)) and len(merged) < 30:
        for _ in range(2):
            if ai < len(articles) and len(merged) < 30:
                merged.append(articles[ai]); ai += 1
        if vi < len(videos) and len(merged) < 30:
            merged.append(videos[vi]); vi += 1
    return merged, bucket


@app.get("/news")
def get_discover_news(request: Request = None, category: str = ""):
    from fastapi.responses import JSONResponse
    cat = _NEWS_CAT_ALIAS.get(category.strip().lower(),
                              category.strip().lower())
    if cat not in _NEWS_FEEDS:
        cat = "all"
    hit = _news_cache.get(cat)
    if hit and _time.time() - hit[0] < _NEWS_POOL_TTL:
        merged, bucket = _news_rotate(hit[1], hit[2])
        return _etag_json(
            request, {"news": merged, "category": cat,
                      "rotation": bucket}, _NEWS_CC)
    feeds = _NEWS_FEEDS[cat]
    vqueries = _NEWS_VIDEO_QUERIES.get(cat, [])
    with _ThreadPoolExecutor(
            max_workers=len(feeds) + len(vqueries)) as pool:
        feed_futs = [pool.submit(_fetch_single_feed, f) for f in feeds]
        vid_futs = [pool.submit(_fetch_yt_videos, q,
                                3 if cat == "all" else 4)
                    for q in vqueries]
        buckets = [f.result() for f in feed_futs]
        vid_buckets = [f.result() for f in vid_futs]

    # All me India sabse bada hissa: pehle 2 bucket (HT/Indian
    # Express) har round me 2-2, baaki 1-1.
    articles, seen_urls, seen_titles = [], set(), set()
    for i in range(16):
        for bi, b in enumerate(buckets):
            take = 2 if (cat == "all" and bi < 2) else 1
            for j in range(i * take, i * take + take):
                if j < len(b) and len(articles) < 40 \
                        and b[j]["url"] not in seen_urls \
                        and b[j]["title"].lower()[:60] not in seen_titles:
                    seen_urls.add(b[j]["url"])
                    seen_titles.add(b[j]["title"].lower()[:60])
                    articles.append(b[j])
    # Videos round-robin har topic se (Bollywood, Hollywood, web
    # series, news video sab aayein), phir har 3rd card video —
    # Chrome Discover jaisa mix.
    videos = []
    for i in range(4):
        for b in vid_buckets:
            if i < len(b) and b[i]["url"] not in seen_urls \
                    and b[i]["title"].lower()[:60] not in seen_titles:
                seen_urls.add(b[i]["url"])
                seen_titles.add(b[i]["title"].lower()[:60])
                videos.append(b[i])
    # og:image fallback merge se pehle: jin article ki RSS photo
    # khaali/blocked hai unke liye parallel; phir bhi photo na mile
    # to article hata do (pool bada hai, feed phir bhi bhari
    # rahegi) — Chrome Discover me har card par photo hoti hai,
    # text-only card user ko bug lagta hai.
    missing = [item for item in articles if not item["image"]][:30]
    if missing:
        with _ThreadPoolExecutor(max_workers=8) as pool:
            og_images = list(pool.map(
                lambda item: _news_image_fix(_fetch_og_image(item["url"])),
                missing))
        for item, og in zip(missing, og_images):
            if og:
                item["image"] = og
    articles = [item for item in articles if item["image"]]

    merged, bucket = _news_rotate(articles, videos)
    if merged:
        _news_cache[cat] = (_time.time(), articles, videos)
    return _etag_json(
        request, {"news": merged, "category": cat,
                  "rotation": bucket},
        _NEWS_CC if merged else "no-store")
