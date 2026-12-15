"""
NEXA SEARCH index badhao - Wikipedia API se naye pages.

Istemaal: python3 grow_index.py
- English + Urdu + Hindi + Arabic Wikipedia
- Pehle se index me maujood URLs skip, title+URL dedupe
- Har page ka text 3000 chars cap (index halka rahe)
- index.jsonl me append hota hai, purane pages nahi chhute
"""
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = {"User-Agent": "NexaSearchBot/1.0 (+https://nexa.search)"}
TEXT_CAP = 3000
# Har language se zyada se zyada itne naye pages
QUOTA = {"en": 900, "ur": 350, "hi": 500, "ar": 250}

# English categories (categorymembers)
EN_CATEGORIES = [
    ("Category:Pakistani cricketers", 110),
    ("Category:Indian cricketers", 110),
    ("Category:Hindi film actors", 70),
    ("Category:Hindi film actresses", 50),
    ("Category:Hindi films", 60),
    ("Category:Cities in Pakistan", 60),
    ("Category:Cities in Saudi Arabia", 40),
    ("Category:Islamic history", 50),
    ("Category:Prophets in Islam", 30),
    ("Category:Android (operating system)", 30),
    ("Category:Smartphones", 40),
    ("Category:Artificial intelligence", 40),
    ("Category:Diseases and disorders", 50),
    ("Category:Pakistani cuisine", 30),
    ("Category:Indian cuisine", 40),
    ("Category:Arab cuisine", 30),
    ("Category:History of Pakistan", 40),
    ("Category:History of India", 40),
    ("Category:History of Saudi Arabia", 30),
]

# English search seeds (generator=search, har seed ~35 results)
EN_SEARCH = [
    "cricket world cup", "Pakistan cricket team", "India cricket team",
    "Bollywood film", "Shah Rukh Khan film", "Salman Khan film",
    "Quran surah", "Ramadan fasting", "Hajj pilgrimage", "Islamic prophet",
    "Saudi Arabia city", "Riyadh Jeddah", "Pakistan city Punjab",
    "India city Uttar Pradesh", "Android phone", "smartphone camera",
    "artificial intelligence chatbot", "YouTube WhatsApp Instagram",
    "diabetes symptoms treatment", "blood pressure heart disease",
    "weight loss exercise diet", "vitamin deficiency",
    "job interview career", "online earning freelancing",
    "biryani recipe", "Pakistani food recipe", "Arabic food dish",
    "Mughal Empire history", "British India history", "Ottoman Empire",
    "solar system planet", "human body organ", "computer internet",
    "electric car battery", "gold price investment", "bank loan interest",
    "visa travel passport", "university education exam",
    "football world cup", "Urdu poetry poet", "Hindi language",
]

# Urdu seeds (ur.wikipedia opensearch)
UR_SEEDS = [
    "کرکٹ", "پاکستان", "لاہور", "کراچی", "اسلام آباد", "پنجاب", "سندھ",
    "خیبر پختونخوا", "بلوچستان", "اردو", "شاعری", "اقبال", "قائد اعظم",
    "اسلام", "قرآن", "رمضان", "حج", "مسجد", "محمد", "صحابہ",
    "بالی وڈ", "فلم", "اداکار", "گانا", "بھارت", "دہلی", "ممبئی",
    "سعودی عرب", "ریاض", "جدہ", "مکہ", "مدینہ", "برج خلیفہ", "دبئی",
    "بریانی", "کھانا", "چائے", "موبائل", "انٹرنیٹ", "کمپیوٹر",
    "صحت", "بیماری", "دوائی", "ورزش", "تعلیم", "یونیورسٹی",
    "تاریخ", "مغل", "انگریز", "آزادی", "جنگ", "دریا", "پہاڑ",
    "موسم", "بارش", "سورج", "چاند", "زمین", "سائنس", "کھیل",
    "فٹ بال", "ہاکی", "معیشت", "کاروبار", "ملازمت", "سونا",
]

# Hindi seeds (hi.wikipedia opensearch)
HI_SEEDS = [
    "क्रिकेट", "भारत", "दिल्ली", "मुंबई", "उत्तर प्रदेश", "बिहार",
    "राजस्थान", "मध्य प्रदेश", "गुजरात", "पंजाब", "हरियाणा", "केरल",
    "बॉलीवुड", "फिल्म", "अभिनेता", "शाहरुख खान", "सलमान खान",
    "हिंदी", "कविता", "साहित्य", "इतिहास", "मुगल", "अंग्रेज",
    "स्वतंत्रता", "गांधी", "नेहरू", "मोबाइल", "इंटरनेट", "कंप्यूटर",
    "स्वास्थ्य", "बीमारी", "दवाई", "व्यायाम", "योग", "शिक्षा",
    "विश्वविद्यालय", "परीक्षा", "खाना", "बिरयानी", "चाय", "मिठाई",
    "नदी", "पहाड़", "मौसम", "बारिश", "सूर्य", "चंद्रमा", "पृथ्वी",
    "विज्ञान", "अंतरिक्ष", "खेल", "फुटबॉल", "हॉकी", "अर्थव्यवस्था",
    "व्यापार", "नौकरी", "सोना", "पाकिस्तान", "इस्लाम", "मस्जिद",
    "त्योहार", "दीवाली", "होली", "ईद", "रामायण", "महाभारत",
]

# Arabic seeds (ar.wikipedia opensearch)
AR_SEEDS = [
    "السعودية", "الرياض", "جدة", "مكة", "المدينة المنورة", "الدمام",
    "الإسلام", "القرآن", "رمضان", "الحج", "مسجد", "محمد", "الصحابة",
    "باكستان", "الهند", "دبي", "الإمارات", "قطر", "الكويت", "عمان",
    "البحرين", "مصر", "الأردن", "العراق", "سوريا", "اليمن", "تركيا",
    "كرة القدم", "كريكت", "طعام", "أرز", "قهوة", "تمر", "صحة",
    "مرض", "دواء", "رياضة", "تعليم", "جامعة", "تاريخ", "اقتصاد",
    "تجارة", "نفط", "ذهب", "هاتف", "إنترنت", "حاسوب", "ذكاء اصطناعي",
    "الشمس", "القمر", "الأرض", "فضاء", "نهر", "جبل", "صحراء",
    "اللغة العربية", "شعر", "أدب", "فيلم", "موسيقى",
]


def api(lang: str, params: dict) -> dict:
    params = {**params, "format": "json", "formatversion": "2"}
    url = (f"https://{lang}.wikipedia.org/w/api.php?"
           + urllib.parse.urlencode(params))
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as res:
        return json.loads(res.read().decode("utf-8", "ignore"))


def page_url(lang: str, title: str) -> str:
    return (f"https://{lang}.wikipedia.org/wiki/"
            + urllib.parse.quote(title.replace(" ", "_")))


def collect_candidates() -> dict[str, list[str]]:
    """lang -> candidate titles (order preserved, deduped)."""
    cand: dict[str, list[str]] = {k: [] for k in QUOTA}
    seen: dict[str, set] = {k: set() for k in QUOTA}

    def add(lang, titles):
        for t in titles:
            t = t.strip()
            if t and t not in seen[lang] and ":" not in t.split("(")[0]:
                seen[lang].add(t)
                cand[lang].append(t)

    for cat, limit in EN_CATEGORIES:
        try:
            d = api("en", {"action": "query", "list": "categorymembers",
                           "cmtitle": cat, "cmtype": "page",
                           "cmlimit": str(limit)})
            add("en", [m["title"] for m in d["query"]["categorymembers"]])
        except Exception as e:
            print(f"category fail {cat}: {e}")
        time.sleep(0.15)

    for seed in EN_SEARCH:
        try:
            d = api("en", {"action": "query", "generator": "search",
                           "gsrsearch": seed, "gsrlimit": "35",
                           "gsrnamespace": "0", "prop": "info"})
            add("en", [p["title"] for p in d["query"]["pages"]])
        except Exception as e:
            print(f"search fail {seed}: {e}")
        time.sleep(0.15)

    for lang, seeds in (("ur", UR_SEEDS), ("hi", HI_SEEDS), ("ar", AR_SEEDS)):
        for seed in seeds:
            try:
                d = api(lang, {"action": "opensearch", "search": seed,
                               "limit": "20", "namespace": "0"})
                add(lang, d[1])
            except Exception as e:
                print(f"opensearch fail {lang} {seed}: {e}")
            time.sleep(0.15)

    for lang in QUOTA:
        print(f"candidates {lang}: {len(cand[lang])}")
    return cand


def fetch_extracts(lang: str, titles: list[str]) -> list[dict]:
    """Ek batch (20 titles) ka saaf text lao."""
    d = api(lang, {
        "action": "query", "prop": "extracts|pageprops",
        "explaintext": "1", "exintro": "1", "exlimit": "max",
        "ppprop": "disambiguation", "redirects": "1",
        "titles": "|".join(titles),
    })
    out = []
    for p in d.get("query", {}).get("pages", []):
        if p.get("missing") or "disambiguation" in p.get("pageprops", {}):
            continue
        text = re.sub(r"\s+", " ", p.get("extract", "")).strip()
        if len(text) < 200:
            continue
        out.append({"title": p["title"], "url": page_url(lang, p["title"]),
                    "text": text[:TEXT_CAP]})
    return out


def main() -> None:
    existing_urls, existing_titles = set(), set()
    with open("index.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                existing_urls.add(d["url"])
                existing_titles.add(d["title"].lower())
    print(f"purana index: {len(existing_urls)} pages")

    cand = collect_candidates()

    # Quota tak titles chuno, existing skip
    jobs = []  # (lang, [titles batch])
    for lang, quota in QUOTA.items():
        picked = []
        for t in cand[lang]:
            if page_url(lang, t) in existing_urls:
                continue
            if lang == "en" and t.lower() in existing_titles:
                continue
            picked.append(t)
            if len(picked) >= quota + 120:  # kuch extra, short pages skip honge
                break
        for i in range(0, len(picked), 20):
            jobs.append((lang, picked[i:i + 20]))
        print(f"{lang}: {len(picked)} titles crawl honge")

    new_docs, counts = [], {k: 0 for k in QUOTA}
    got_urls = set(existing_urls)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch_extracts, lang, batch): lang
                   for lang, batch in jobs}
        for fut in as_completed(futures):
            lang = futures[fut]
            try:
                docs = fut.result()
            except Exception as e:
                print(f"batch fail {lang}: {e}")
                continue
            for doc in docs:
                if counts[lang] >= QUOTA[lang]:
                    continue
                if doc["url"] in got_urls:
                    continue
                if lang == "en" and doc["title"].lower() in existing_titles:
                    continue
                got_urls.add(doc["url"])
                existing_titles.add(doc["title"].lower())
                new_docs.append(doc)
                counts[lang] += 1

    print("naye pages:", counts, "kul", len(new_docs))
    with open("index.jsonl", "a", encoding="utf-8") as out:
        for doc in new_docs:
            out.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"ho gaya: index ab {len(existing_urls) + len(new_docs)} pages")


if __name__ == "__main__":
    main()
