#!/usr/bin/env python3
"""Tayyar index cache banao: index.jsonl -> index_cache.pkl.gz.

Cold start par server tokenize + BM25 + postings ka poora hisaab
dobara karne ki jagah ye tayyar postings load karta hai, isliye
pehli search jaldi khulti hai. Cache me index.jsonl ka sha256
hai: index badle to server cache ko khud ignore karke tez build
chalata hai (ranking wahi), isliye ye script chalana bhool jao
to bhi search galat nahi hogi, sirf pehli search thodi slow.

Chalao: python3 build_index_cache.py
Roz ke backup (backup_live_pages.py) ke saath ye khud bhi chalta
hai. Formula app.py ke _build_bm25_fast jaisa hi hai.
"""
import gzip
import hashlib
import json
import os
import pickle
import re
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_FILE = os.path.join(HERE, "index.jsonl")
CACHE_FILE = os.path.join(HERE, "index_cache.pkl.gz")
_TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06ff\u0900-\u097f]+")


def tokenize(text):
    return _TOKEN_RE.findall(text.lower())


def main():
    with open(INDEX_FILE, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    docs = []
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                docs.append(json.loads(line))
            except Exception:
                pass
    if not docs:
        print("index.jsonl khaali hai, cache nahi bana")
        return 1
    k1, b, epsilon = 1.5, 0.75, 0.25
    vocab, df, doc_len = {}, [], []
    rows_t, rows_d, rows_f = [], [], []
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
    avgdl = sum(doc_len) / n
    terms = [None] * len(vocab)
    for term, tid in vocab.items():
        terms[tid] = term
    dfa = np.array(df, dtype=np.float64)
    idf_arr = np.log(n - dfa + 0.5) - np.log(dfa + 0.5)
    if len(idf_arr):
        idf_arr = np.where(idf_arr < 0,
                           epsilon * float(idf_arr.mean()), idf_arr)
    idf = {terms[i]: float(idf_arr[i]) for i in range(len(terms))}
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
    state = {
        "version": 1,
        "index_sha256": sha,
        "docs": docs,
        "terms": terms,
        "idx": doc_s,
        "fac": fac_s,
        "off": off,
        "idf": idf,
        "avgdl": avgdl,
    }
    tmp = CACHE_FILE + ".tmp"
    with gzip.open(tmp, "wb", compresslevel=6) as f:
        pickle.dump(state, f, protocol=5)
    os.replace(tmp, CACHE_FILE)
    print(f"index cache ready: {len(docs)} pages, "
          f"{len(terms)} terms, "
          f"{os.path.getsize(CACHE_FILE) // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
