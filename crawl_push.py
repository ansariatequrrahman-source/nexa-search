"""NEXA crawler: seed pages se links, title+snippet index me.
bs4 nahi hai, regex parser. Ingest + index.jsonl dono.
"""
import json, re, urllib.request, urllib.parse
SEEDS=[
 "https://en.wikipedia.org/wiki/India",
 "https://en.wikipedia.org/wiki/Pakistan",
 "https://en.wikipedia.org/wiki/Saudi_Arabia",
 "https://en.wikipedia.org/wiki/Cricket",
 "https://en.wikipedia.org/wiki/Islam",
 "https://en.wikipedia.org/wiki/Artificial_intelligence",
 "https://en.wikipedia.org/wiki/Bollywood",
 "https://en.wikipedia.org/wiki/Android_(operating_system)",
]
visited=set(); queue=list(SEEDS); collected=[]
while queue and len(collected)<120:
    url=queue.pop(0)
    if url in visited: continue
    visited.add(url)
    try:
        req=urllib.request.Request(url,headers={"User-Agent":"NexaBot/1.0"})
        html=urllib.request.urlopen(req,timeout=8).read().decode("utf-8","ignore")
        m=re.search(r"<title>(.*?)</title>",html,re.S)
        title=re.sub(r"\s+"," ",m.group(1)).replace(" - Wikipedia","").strip() if m else url
        paras=[re.sub(r"<[^>]+>"," ",p) for p in re.findall(r"<p[^>]*>(.*?)</p>",html,re.S)]
        paras=[re.sub(r"\s+"," ",p).strip() for p in paras if len(p.strip())>60]
        snippet=paras[0][:200] if paras else title
        if title and snippet:
            collected.append({"title":title,"url":url,"snippet":snippet})
        for href in re.findall(r'href="(/wiki/[^"#]+)"',html):
            if ":" in href: continue
            full="https://en.wikipedia.org"+href
            if full not in visited and len(queue)<400:
                queue.append(full)
    except Exception:
        pass
print("collected",len(collected))
# index.jsonl me permanent
docs=[];seen=set()
for line in open("index.jsonl",encoding="utf-8"):
    d=json.loads(line);docs.append(d);seen.add(d["url"])
added=0
for it in collected:
    if it["url"] in seen: continue
    docs.append({"title":it["title"],"url":it["url"],"text":it["snippet"],"source":"wikipedia"})
    seen.add(it["url"]);added+=1
with open("index.jsonl","w",encoding="utf-8") as f:
    for d in docs:f.write(json.dumps(d,ensure_ascii=False)+"\n")
print("index added",added,"total",len(docs))
# server ingest bhi
try:
    data=json.dumps({"items":collected[:15]}).encode()
    req=urllib.request.Request("https://nexa-search-zeta.vercel.app/ingest",
        data=data,headers={"Content-Type":"application/json"},method="POST")
    print("ingest",urllib.request.urlopen(req,timeout=30).read().decode()[:120])
except Exception as e:
    print("ingest skip",e)
