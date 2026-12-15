#!/usr/bin/env python3
"""NEXA SEARCH: RSS news + mashhoor websites index me jodo.

Roz chalane ke liye banaya hai: purani entries skip hoti hain,
sirf nayi news judti hai. News entries me date field hota hai,
app.py recent news ko halka boost deta hai.
Purani news entries waqt ke saath purani hoti jayengi - mahine me
ek baar 60 din se purani news entries saaf karna behtar hai.

Istemaal: python3 grow_news.py
"""
import html
import json
import os
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "index.jsonl")
UA = "NexaSearchBot/1.0 (+https://nexa-search-zeta.vercel.app)"
TEXT_CAP = 3000
PER_FEED = 30

FEEDS = [
    ("BBC Urdu", "https://feeds.bbci.co.uk/urdu/rss.xml"),
    ("BBC Hindi", "https://feeds.bbci.co.uk/hindi/rss.xml"),
    ("BBC World", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("BBC Cricket", "https://feeds.bbci.co.uk/sport/cricket/rss.xml"),
    ("Dawn", "https://www.dawn.com/feeds/home"),
    ("Geo News", "https://www.geo.tv/rss/1/1"),
    ("Jang", "https://jang.com.pk/rss/1/1"),
    ("Express Tribune", "https://tribune.com.pk/feed/home"),
    ("ARY News", "https://arynews.tv/feed/"),
    ("Samaa TV", "https://www.samaa.tv/feed"),
    ("NDTV", "https://feeds.feedburner.com/ndtvnews-top-stories"),
    ("Times of India",
     "https://timesofindia.indiatimes.com/rssfeedstopstories.cms"),
    ("Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml"),
    ("Arab News", "https://www.arabnews.com/rss.xml"),
    ("Saudi Gazette", "https://saudigazette.com.sa/rssFeed/1"),
    ("ESPNcricinfo",
     "https://www.espncricinfo.com/rss/content/story/feeds/0.xml"),
    ("Bollywood Hungama", "https://www.bollywoodhungama.com/feed/"),
    # India - sabse zyada hissa (user India se hai)
    ("Indian Express", "https://indianexpress.com/feed/"),
    ("Hindustan Times",
     "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml"),
    ("The Hindu",
     "https://www.thehindu.com/news/national/feeder/default.rss"),
    ("Aaj Tak", "https://www.aajtak.in/rssfeeds/?id=home"),
    ("ABP News", "https://www.abplive.com/home/feed"),
    ("Dainik Jagran", "https://www.jagran.com/rss/news/national.xml"),
    ("Amar Ujala", "https://www.amarujala.com/rss/breaking-news.xml"),
    ("Zee News Hindi", "https://zeenews.india.com/hindi/rss.xml"),
    ("NDTV Hindi", "https://ndtv.in/rss"),
    ("India TV", "https://www.indiatv.in/rssnews/topstory.xml"),
    ("Firstpost",
     "https://www.firstpost.com/commonfeeds/v1/mfp/rss/india.xml"),
    ("News18 Hindi",
     "https://hindi.news18.com/commonfeeds/v1/hin/rss/nation.xml"),
]

# (title, url, description) - site-name search par sahi site upar aaye
SITES = [
    ("YouTube", "https://www.youtube.com/",
     "YouTube videos, music, movies, shorts, live streams dekho aur "
     "upload karo. Duniya ki sab se badi video website."),
    ("WhatsApp", "https://www.whatsapp.com/",
     "WhatsApp messaging app - free chat, voice call, video call, "
     "status. WhatsApp Web aur download."),
    ("Facebook", "https://www.facebook.com/",
     "Facebook social network - doston se judo, photos, videos, "
     "reels aur groups."),
    ("Instagram", "https://www.instagram.com/",
     "Instagram photos, reels, stories aur videos. Follow karo "
     "apne pasandeeda logon ko."),
    ("ChatGPT", "https://chatgpt.com/",
     "ChatGPT AI chatbot by OpenAI - sawal jawab, likhna, coding "
     "aur madad ke liye artificial intelligence."),
    ("Google", "https://www.google.com/",
     "Google search engine - web par kuch bhi dhoondo."),
    ("Amazon", "https://www.amazon.com/",
     "Amazon online shopping - electronics, kapde, books aur "
     "har cheez ghar baithe kharido."),
    ("Daraz Pakistan", "https://www.daraz.pk/",
     "Daraz.pk Pakistan online shopping - mobile, fashion, "
     "electronics, sale aur deals."),
    ("Flipkart", "https://www.flipkart.com/",
     "Flipkart India online shopping - mobile, fashion, "
     "electronics aur Big Billion Days sale."),
    ("Cricbuzz", "https://www.cricbuzz.com/",
     "Cricbuzz live cricket score, ball by ball commentary, "
     "schedule, news aur rankings."),
    ("ESPNcricinfo", "https://www.espncricinfo.com/",
     "ESPNcricinfo cricket news, live scores, match reports, "
     "stats aur analysis."),
    ("Geo News", "https://www.geo.tv/",
     "Geo News Pakistan ki taza khabrein, live TV, cricket, "
     "siyasat aur showbiz news."),
    ("Dawn News", "https://www.dawn.com/",
     "Dawn Pakistan English newspaper - latest news, opinion, "
     "business aur sport."),
    ("BBC Urdu", "https://www.bbc.com/urdu",
     "BBC Urdu khabrein - Pakistan, duniya, khel aur science "
     "ki taza tareen news Urdu me."),
    ("BBC Hindi", "https://www.bbc.com/hindi",
     "BBC Hindi samachar - Bharat aur duniya ki taza khabrein "
     "Hindi me."),
    ("Wikipedia Urdu", "https://ur.wikipedia.org/",
     "Urdu Wikipedia - muft encyclopedia, har mozua par maloomat "
     "Urdu zuban me."),
    ("Wikipedia Hindi", "https://hi.wikipedia.org/",
     "Hindi Wikipedia - muft vishvkosh, har vishay par jankari "
     "Hindi me."),
    ("Wikipedia Arabic", "https://ar.wikipedia.org/",
     "Arabic Wikipedia - mawsu'a hurra bil lugha al arabiya."),
    ("Quran.com", "https://quran.com/",
     "Quran Majeed online padho - Arabic text, Urdu aur English "
     "tarjuma, tafseer aur tilawat audio."),
    ("IslamQA", "https://islamqa.info/",
     "IslamQA Islamic sawal jawab - Quran aur Sunnat ki roshni "
     "me fatwa aur rehnumai."),
    ("Rozee.pk Jobs", "https://www.rozee.pk/",
     "Rozee.pk Pakistan jobs - nokri dhoondo, CV banao, "
     "companies me apply karo."),
    ("Bayt Jobs", "https://www.bayt.com/",
     "Bayt.com Middle East jobs - Saudi Arabia, UAE, Qatar me "
     "nokri aur careers."),
    ("Absher Saudi", "https://www.absher.sa/",
     "Absher Saudi government services - iqama, visa, driving "
     "license, appointments online."),
    ("Saudi Ministry of Interior", "https://www.moi.gov.sa/",
     "Saudi Arabia Ministry of Interior - government services, "
     "iqama, visa aur muqeem services."),
    ("Pakistan Government", "https://www.pakistan.gov.pk/",
     "Government of Pakistan official portal - sarkari services, "
     "CNIC, passport aur maloomat."),
    ("India Government", "https://www.india.gov.in/",
     "Government of India national portal - sarkari yojnaein, "
     "services aur jankari."),
    ("Weather", "https://www.weather.com/",
     "Weather forecast - aaj ka mausam, barish, temperature "
     "apne sheher ka haal."),
    ("Namaz Times", "https://www.islamicfinder.org/",
     "Namaz ke auqat, prayer times, azan, qibla direction aur "
     "Islamic calendar har sheher ke liye."),
    ("X Twitter", "https://x.com/",
     "X (Twitter) social media - taza khabrein, trends aur "
     "logon ki baatein."),
    ("TikTok", "https://www.tiktok.com/",
     "TikTok short videos, trends, music aur entertainment."),
    ("Netflix", "https://www.netflix.com/",
     "Netflix movies, TV shows aur web series online dekho."),
    ("Spotify", "https://open.spotify.com/",
     "Spotify music, gaane, podcasts aur playlists suno."),
    # India websites
    ("Amazon India", "https://www.amazon.in/",
     "Amazon.in India online shopping - mobile, fashion, "
     "electronics, Great Indian Festival sale."),
    ("Hotstar", "https://www.hotstar.com/",
     "Disney+ Hotstar - IPL live cricket, movies, web series "
     "aur TV shows India me dekho."),
    ("Jio", "https://www.jio.com/",
     "Jio recharge, plans, JioCinema, JioTV aur Reliance Jio "
     "services India."),
    ("Paytm", "https://paytm.com/",
     "Paytm UPI payment, recharge, bill payment, ticket booking "
     "aur online shopping India."),
    ("PhonePe", "https://www.phonepe.com/",
     "PhonePe UPI app - paise bhejo, recharge, bill payment "
     "India me."),
    ("IRCTC Train Ticket", "https://www.irctc.co.in/",
     "IRCTC Indian Railways train ticket booking, PNR status, "
     "train schedule aur seat availability."),
    ("Sarkari Result", "https://www.sarkariresult.com/",
     "Sarkari Result - sarkari naukri, govt jobs, admit card, "
     "result aur online form India."),
    ("IPL Cricket", "https://www.iplt20.com/",
     "IPL Indian Premier League cricket - live score, schedule, "
     "points table, teams CSK MI RCB KKR."),
    ("Aaj Tak News", "https://www.aajtak.in/",
     "Aaj Tak Hindi news live - Bharat ki taza khabrein, "
     "cricket, Bollywood aur rajneeti."),
    ("ABP News Hindi", "https://www.abplive.com/",
     "ABP News Hindi khabrein live TV, Bharat aur duniya ki "
     "taza news."),
    ("Dainik Jagran", "https://www.jagran.com/",
     "Dainik Jagran Hindi samachar - desh videsh ki khabrein, "
     "jyotish, cricket."),
    ("Amar Ujala", "https://www.amarujala.com/",
     "Amar Ujala Hindi news - taza khabrein, UP, Uttarakhand, "
     "cricket aur Bollywood."),
    ("Zee News", "https://zeenews.india.com/hindi",
     "Zee News Hindi live khabrein, Bharat ki badi news aur "
     "video."),
    ("Indian Express", "https://indianexpress.com/",
     "Indian Express latest India news, politics, cricket, "
     "entertainment aur opinion."),
    ("Hindustan Times", "https://www.hindustantimes.com/",
     "Hindustan Times India news, Delhi, cricket, Bollywood "
     "aur latest headlines."),
    ("NDTV News", "https://www.ndtv.com/",
     "NDTV India latest news, live TV, cricket, Bollywood aur "
     "elections."),
    ("Naukri Jobs India", "https://www.naukri.com/",
     "Naukri.com India jobs - naukri dhoondo, resume banao, "
     "companies me apply karo."),
    ("Zomato", "https://www.zomato.com/",
     "Zomato food delivery, restaurant, khana order karo "
     "India me."),
    ("Swiggy", "https://www.swiggy.com/",
     "Swiggy food delivery aur Instamart grocery India me."),
    ("BookMyShow", "https://in.bookmyshow.com/",
     "BookMyShow movie ticket booking, cinema, events aur "
     "concerts India."),
    ("MakeMyTrip", "https://www.makemytrip.com/",
     "MakeMyTrip flight, hotel, train aur holiday booking "
     "India travel."),
]


def fetch(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(2_000_000)


def clean(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def parse_feed(name: str, url: str) -> list[dict]:
    try:
        root = ET.fromstring(fetch(url))
    except Exception as e:
        print(f"  FAIL {name}: {e}")
        return []
    out = []
    for item in root.iter("item"):
        def tag(t):
            el = item.find(t)
            return clean(el.text) if el is not None and el.text else ""
        title, link, desc = tag("title"), tag("link"), tag("description")
        if not title or not link.startswith("http"):
            continue
        date = ""
        raw = tag("pubDate")
        if raw:
            try:
                date = parsedate_to_datetime(raw).date().isoformat()
            except Exception:
                pass
        text = (desc or title)[:TEXT_CAP]
        out.append({"title": f"{title} - {name}", "url": link,
                    "text": f"{name} news. {text}",
                    "date": date, "source": name})
        if len(out) >= PER_FEED:
            break
    print(f"  {name}: {len(out)}")
    return out


def main() -> None:
    existing, seen_urls, seen_titles = [], set(), set()
    if os.path.exists(INDEX):
        with open(INDEX, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    existing.append(d)
                    seen_urls.add(d["url"].rstrip("/"))
                    seen_titles.add(d["title"].lower())
    print(f"Purana index: {len(existing)} pages")

    candidates: list[dict] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for rows in ex.map(lambda f: parse_feed(*f), FEEDS):
            candidates.extend(rows)
    for title, url, desc in SITES:
        candidates.append({"title": title, "url": url,
                           "text": desc[:TEXT_CAP], "source": "site"})

    added, by_source = [], {}
    for d in candidates:
        key_u, key_t = d["url"].rstrip("/"), d["title"].lower()
        if key_u in seen_urls or key_t in seen_titles:
            continue
        if len(d["text"]) < 30:
            continue
        seen_urls.add(key_u)
        seen_titles.add(key_t)
        added.append(d)
        by_source[d.get("source", "?")] = \
            by_source.get(d.get("source", "?"), 0) + 1

    all_docs = existing + added
    tmp = INDEX + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    size = os.path.getsize(tmp)
    if size > 15_000_000:
        os.remove(tmp)
        sys.exit(f"Index 15MB se bada ({size}) - push nahi kiya")
    os.replace(tmp, INDEX)
    print(f"Naye jode: {len(added)} {by_source}")
    print(f"Kul: {len(all_docs)} pages, {size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
