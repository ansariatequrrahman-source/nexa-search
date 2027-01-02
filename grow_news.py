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
    # Batch 2026-12-18 (sab feeds live test karke jode): India sabse zyada
    ("Economic Times India",
     "https://economictimes.indiatimes.com/rssfeedstopstories.cms"),
    ("Livemint India", "https://www.livemint.com/rss/news"),
    ("India Today", "https://www.indiatoday.in/rss/home"),
    ("Scroll India",
     "https://feeds.feedburner.com/ScrollinArticles.rss"),
    ("Gadgets 360 India",
     "https://feeds.feedburner.com/gadgets360-latest"),
    # Pakistan
    ("Business Recorder Pakistan",
     "https://www.brecorder.com/feeds/latest-news"),
    # Saudi / Arab
    ("BBC Arabic", "https://feeds.bbci.co.uk/arabic/rss.xml"),
    # World: tech, paisa, health, khel, science
    ("BBC Technology",
     "https://feeds.bbci.co.uk/news/technology/rss.xml"),
    ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("BBC Health", "https://feeds.bbci.co.uk/news/health/rss.xml"),
    ("BBC Sport", "https://feeds.bbci.co.uk/sport/rss.xml"),
    ("TechCrunch", "https://techcrunch.com/feed/"),
    ("The Verge", "https://www.theverge.com/rss/index.xml"),
    ("NASA News", "https://www.nasa.gov/rss/dyn/breaking_news.rss"),
    ("WHO Health News",
     "https://www.who.int/rss-feeds/news-english.xml"),
    ("UN News",
     "https://news.un.org/feed/subscribe/en/news/all/rss.xml"),
    # Batch 2026-12-21 (sab feeds live test karke jode): India sabse zyada
    ("CNBC TV18 India",
     "https://www.cnbctv18.com/commonfeeds/v1/cne/rss/india.xml"),
    ("Times Now India",
     "https://www.timesnownews.com/feeds/gns-en-india.xml"),
    ("Sportstar India",
     "https://sportstar.thehindu.com/feeder/default.rss"),
    ("Pinkvilla India", "https://www.pinkvilla.com/rss.xml"),
    ("DNA India", "https://www.dnaindia.com/feeds/india.xml"),
    ("Zee News India English",
     "https://zeenews.india.com/rss/india-national-news.xml"),
    ("NDTV Profit India",
     "https://feeds.feedburner.com/ndtvprofit-latest"),
    ("The Hindu Business India",
     "https://www.thehindu.com/business/feeder/default.rss"),
    ("The Hindu Sport India",
     "https://www.thehindu.com/sport/feeder/default.rss"),
    ("Indian Express Technology India",
     "https://indianexpress.com/section/technology/feed/"),
    ("Indian Express Sports India",
     "https://indianexpress.com/section/sports/feed/"),
    ("Indian Express Entertainment India",
     "https://indianexpress.com/section/entertainment/feed/"),
    ("Hindustan Times Cricket India",
     "https://www.hindustantimes.com/feeds/rss/cricket/rssfeed.xml"),
    ("Times of India Cricket India",
     "https://timesofindia.indiatimes.com/rssfeeds/4719161.cms"),
    ("Times of India Business India",
     "https://timesofindia.indiatimes.com/rssfeeds/1898055.cms"),
    ("Livemint Markets India", "https://www.livemint.com/rss/markets"),
    ("Economic Times Markets India",
     "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
    ("BBC Hindi India",
     "https://feeds.bbci.co.uk/hindi/india/rss.xml"),
    # Pakistan
    ("The News Pakistan", "https://www.thenews.com.pk/rss/1/1"),
    ("Dawn Pakistan Business", "https://www.dawn.com/feeds/business"),
    ("Dawn Pakistan Sport", "https://www.dawn.com/feeds/sport"),
    ("BBC Urdu Pakistan",
     "https://feeds.bbci.co.uk/urdu/pakistan/rss.xml"),
    # World: science, tech, games
    ("ScienceDaily", "https://www.sciencedaily.com/rss/all.xml"),
    ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/index"),
    ("MIT Technology Review", "https://www.technologyreview.com/feed/"),
    ("IGN Games", "https://feeds.feedburner.com/ign/all"),
    # Batch 2027-01-02 (sab feeds live test karke jode): India sabse zyada
    ("Indian Express Education India",
     "https://indianexpress.com/section/education/feed/"),
    ("Indian Express Business India",
     "https://indianexpress.com/section/business/feed/"),
    ("Indian Express Lifestyle India",
     "https://indianexpress.com/section/lifestyle/feed/"),
    ("Indian Express Delhi India",
     "https://indianexpress.com/section/cities/delhi/feed/"),
    ("Indian Express Mumbai India",
     "https://indianexpress.com/section/cities/mumbai/feed/"),
    ("The Hindu International India",
     "https://www.thehindu.com/news/international/feeder/default.rss"),
    ("The Hindu Entertainment India",
     "https://www.thehindu.com/entertainment/feeder/default.rss"),
    ("The Hindu SciTech India",
     "https://www.thehindu.com/sci-tech/feeder/default.rss"),
    ("The Hindu Education India",
     "https://www.thehindu.com/education/feeder/default.rss"),
    ("Hindustan Times Entertainment India",
     "https://www.hindustantimes.com/feeds/rss/entertainment/rssfeed.xml"),
    ("Hindustan Times Business India",
     "https://www.hindustantimes.com/feeds/rss/business/rssfeed.xml"),
    ("Livemint Technology India", "https://www.livemint.com/rss/technology"),
    ("Livemint Companies India", "https://www.livemint.com/rss/companies"),
    # Pakistan
    ("Geo Pakistan Sport", "https://www.geo.tv/rss/1/2"),
    ("Dawn Pakistan Pakistan", "https://www.dawn.com/feeds/pakistan"),
    # World: tech, khabar
    ("Guardian World", "https://www.theguardian.com/world/rss"),
    ("Android Authority Tech", "https://www.androidauthority.com/feed/"),
    ("XDA Tech", "https://www.xda-developers.com/feed/"),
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
    # Sabse zyada use hone wali websites (2026-12-15, user request)
    ("Gmail", "https://mail.google.com/",
     "Gmail email - Google mail login, inbox, email bhejo aur padho."),
    ("Google Maps", "https://maps.google.com/",
     "Google Maps - rasta, direction, location, nazdeek restaurant hotel dhoondo."),
    ("Google Translate", "https://translate.google.com/",
     "Google Translate - Hindi English Urdu Arabic tarjuma, translation online."),
    ("Google Drive", "https://drive.google.com/",
     "Google Drive cloud storage - files, photos, documents online rakho."),
    ("Telegram", "https://telegram.org/",
     "Telegram messaging app - channels, groups, free chat aur files."),
    ("Snapchat", "https://www.snapchat.com/",
     "Snapchat photos, stories, filters aur doston se chat."),
    ("LinkedIn", "https://www.linkedin.com/",
     "LinkedIn jobs, professional network, naukri aur career."),
    ("Gemini AI", "https://gemini.google.com/",
     "Google Gemini AI chatbot - sawal jawab, likhna aur madad."),
    ("Meesho", "https://www.meesho.com/",
     "Meesho India sasti online shopping - kapde, saree, ghar ka saaman kam daam me."),
    ("Myntra", "https://www.myntra.com/",
     "Myntra fashion shopping India - kapde, shoes, brands sale."),
    ("Ajio", "https://www.ajio.com/",
     "Ajio fashion shopping India - kapde, shoes, offers."),
    ("Blinkit", "https://blinkit.com/",
     "Blinkit grocery delivery 10 minute me - kirana, sabzi, doodh India."),
    ("Zepto", "https://www.zeptonow.com/",
     "Zepto grocery delivery jaldi - kirana aur khana India."),
    ("BigBasket", "https://www.bigbasket.com/",
     "BigBasket online grocery India - kirana, sabzi, phal ghar baithe."),
    ("Ola Cabs", "https://www.olacabs.com/",
     "Ola cab booking India - taxi, auto, bike ride."),
    ("Uber India", "https://www.uber.com/in/en/",
     "Uber cab booking India - taxi ride, auto, moto."),
    ("Rapido", "https://www.rapido.bike/",
     "Rapido bike taxi aur auto booking India sasti ride."),
    ("Airtel", "https://www.airtel.in/",
     "Airtel recharge, plans, broadband, DTH India."),
    ("Vi Vodafone Idea", "https://www.myvi.in/",
     "Vi recharge, plans, Vodafone Idea India mobile."),
    ("BSNL", "https://www.bsnl.co.in/",
     "BSNL recharge, plans, broadband India sarkari telecom."),
    ("SBI Bank", "https://www.onlinesbi.sbi/",
     "State Bank of India SBI net banking, account, balance check."),
    ("HDFC Bank", "https://www.hdfcbank.com/",
     "HDFC Bank net banking, account, credit card, loan India."),
    ("ICICI Bank", "https://www.icicibank.com/",
     "ICICI Bank net banking, account, card, loan India."),
    ("PNB Bank", "https://www.pnbindia.in/",
     "Punjab National Bank PNB net banking account India."),
    ("Google Pay", "https://pay.google.com/",
     "Google Pay GPay UPI payment, paise bhejo India."),
    ("BHIM UPI", "https://www.bhimupi.org.in/",
     "BHIM UPI app - paise bhejo, payment karo India."),
    ("Aadhaar UIDAI", "https://uidai.gov.in/",
     "Aadhaar card download, update, status check UIDAI India."),
    ("DigiLocker", "https://www.digilocker.gov.in/",
     "DigiLocker sarkari documents online - Aadhaar, PAN, driving license."),
    ("Income Tax India", "https://www.incometax.gov.in/",
     "Income tax return ITR file karo, refund status India."),
    ("EPFO PF", "https://www.epfindia.gov.in/",
     "EPFO PF balance check, UAN login, provident fund India."),
    ("LIC India", "https://licindia.in/",
     "LIC policy, premium payment, jeevan bima India."),
    ("PM Kisan", "https://pmkisan.gov.in/",
     "PM Kisan samman nidhi status, kisan yojna India."),
    ("Ration Card", "https://nfsa.gov.in/",
     "Ration card list, NFSA, muft rashan status India."),
    ("Voter ID", "https://voters.eci.gov.in/",
     "Voter ID card apply, voter list me naam check India election."),
    ("Passport Seva", "https://www.passportindia.gov.in/",
     "Passport apply, appointment, status India passport seva."),
    ("Driving License Parivahan", "https://parivahan.gov.in/",
     "Driving license apply, RC status, challan check Parivahan India."),
    ("Indian Railways", "https://indianrail.gov.in/",
     "Indian Railways train time table, PNR status, seat availability."),
    ("Where is My Train", "https://whereismytrain.in/",
     "Train kahan hai live status, running train location India."),
    ("RedBus", "https://www.redbus.in/",
     "RedBus bus ticket booking India online."),
    ("Goibibo", "https://www.goibibo.com/",
     "Goibibo flight, hotel, train booking India travel."),
    ("OYO Rooms", "https://www.oyorooms.com/",
     "OYO hotel rooms booking India saste hotel."),
    ("JustDial", "https://www.justdial.com/",
     "JustDial nazdeek dukaan, restaurant, services ka number India."),
    ("IndiaMART", "https://www.indiamart.com/",
     "IndiaMART wholesale business, supplier, product kharido India."),
    ("OLX India", "https://www.olx.in/",
     "OLX purani bike, car, mobile kharido becho India."),
    ("Quikr", "https://www.quikr.com/",
     "Quikr purana saaman kharido becho, jobs, ghar India."),
    ("99acres", "https://www.99acres.com/",
     "99acres ghar, plot, flat kharido kiraye par India property."),
    ("MagicBricks", "https://www.magicbricks.com/",
     "MagicBricks property, ghar, flat, plot India."),
    ("Shaadi.com", "https://www.shaadi.com/",
     "Shaadi.com rishta, marriage, dulhan dulha dhoondo India."),
    ("Jeevansathi", "https://www.jeevansathi.com/",
     "Jeevansathi rishta marriage India Hindu Muslim rishtay."),
    ("Gaana", "https://gaana.com/",
     "Gaana Hindi gaane, Bollywood music online suno."),
    ("JioSaavn", "https://www.jiosaavn.com/",
     "JioSaavn gaane, music, podcasts Hindi English suno."),
    ("Wynk Music", "https://wynk.in/",
     "Wynk Music gaane suno Hindi Bollywood."),
    ("MX Player", "https://www.mxplayer.in/",
     "MX Player web series, movies, videos free dekho India."),
    ("SonyLIV", "https://www.sonyliv.com/",
     "SonyLIV cricket, KBC, web series, movies dekho."),
    ("Zee5", "https://www.zee5.com/",
     "Zee5 movies, web series, TV shows Hindi dekho."),
    ("Prime Video", "https://www.primevideo.com/",
     "Amazon Prime Video movies, web series dekho."),
    ("Cricbuzz Hindi", "https://www.cricbuzz.com/cricket-match/live-scores",
     "Live cricket score aaj ka match, India Pakistan match score."),
    ("Dream11", "https://www.dream11.com/",
     "Dream11 fantasy cricket team banao IPL match."),
    ("My11Circle", "https://www.my11circle.com/",
     "My11Circle fantasy cricket IPL team."),
    ("Free Fire", "https://ff.garena.com/",
     "Garena Free Fire game download, diamond, redeem code."),
    ("BGMI PUBG", "https://www.battlegroundsmobileindia.com/",
     "BGMI Battlegrounds Mobile India PUBG game download."),
    ("Khan Academy", "https://www.khanacademy.org/",
     "Khan Academy free padhai maths science school students."),
    ("Unacademy", "https://unacademy.com/",
     "Unacademy online padhai UPSC SSC bank exam taiyari."),
    ("Physics Wallah", "https://www.pw.live/",
     "Physics Wallah PW NEET JEE padhai online classes."),
    ("Byjus", "https://byjus.com/",
     "Byjus online learning school padhai classes."),
    ("Testbook", "https://testbook.com/",
     "Testbook sarkari exam taiyari SSC bank railway mock test."),
    ("Adda247", "https://www.adda247.com/",
     "Adda247 sarkari naukri exam taiyari bank SSC railway."),
    ("Freshersworld", "https://www.freshersworld.com/",
     "Freshersworld jobs naye graduates ke liye naukri India."),
    ("Indeed India Jobs", "https://in.indeed.com/",
     "Indeed jobs India naukri dhoondo apply karo."),
    ("LinkedIn Jobs", "https://www.linkedin.com/jobs/",
     "LinkedIn jobs naukri apply karo India."),
    ("Gold Rate India", "https://www.goodreturns.in/gold-rates/",
     "Aaj sone ka bhav gold rate India 22 carat 24 carat."),
    ("Petrol Price", "https://www.goodreturns.in/petrol-price.html",
     "Aaj petrol diesel ka daam India sheher wise."),
    ("Weather India IMD", "https://mausam.imd.gov.in/",
     "Aaj ka mausam, barish ka andaza IMD weather India."),
    ("AccuWeather", "https://www.accuweather.com/",
     "Mausam ka haal weather forecast temperature barish."),
    ("Zomato Order", "https://www.zomato.com/india",
     "Khana order karo online food delivery nazdeek restaurant."),
    ("Domino's Pizza India", "https://www.dominos.co.in/",
     "Dominos pizza order online India offers."),
    ("KFC India", "https://online.kfc.co.in/",
     "KFC chicken order online India."),
    ("McDonald's India", "https://www.mcdonaldsindia.com/",
     "McDonalds burger order India menu."),
    # Pakistan / Saudi popular
    ("Jazz Pakistan", "https://jazz.com.pk/",
     "Jazz Pakistan mobile packages, recharge, internet bundle."),
    ("Telenor Pakistan", "https://www.telenor.com.pk/",
     "Telenor Pakistan packages, easypaisa, internet bundle."),
    ("Zong Pakistan", "https://www.zong.com.pk/",
     "Zong Pakistan 4G packages, internet bundle."),
    ("Easypaisa", "https://easypaisa.com.pk/",
     "Easypaisa paise bhejo, bill payment Pakistan."),
    ("JazzCash", "https://www.jazzcash.com.pk/",
     "JazzCash paise bhejo, mobile account Pakistan."),
    ("NADRA Pakistan", "https://www.nadra.gov.pk/",
     "NADRA CNIC card apply, status Pakistan."),
    ("OLX Pakistan", "https://www.olx.com.pk/",
     "OLX Pakistan purani car bike mobile kharido becho."),
    ("PakWheels", "https://www.pakwheels.com/",
     "PakWheels car kharido becho Pakistan gaadi ki qeemat."),
    ("Zameen Pakistan", "https://www.zameen.com/",
     "Zameen.com Pakistan ghar plot property kharido."),
    ("Foodpanda Pakistan", "https://www.foodpanda.pk/",
     "Foodpanda khana order Pakistan food delivery."),
    ("STC Saudi", "https://www.stc.com.sa/",
     "STC Saudi mobile packages, internet, recharge."),
    ("Mobily Saudi", "https://www.mobily.com.sa/",
     "Mobily Saudi packages, internet, recharge."),
    ("Zain Saudi", "https://www.sa.zain.com/",
     "Zain Saudi packages, internet, mobile."),
    ("Noon Saudi", "https://www.noon.com/saudi-en/",
     "Noon online shopping Saudi Arabia mobile fashion."),
    ("Amazon Saudi", "https://www.amazon.sa/",
     "Amazon Saudi online shopping."),
    ("HungerStation", "https://hungerstation.com/",
     "HungerStation khana order Saudi food delivery."),
    ("Jahez", "https://www.jahez.net/",
     "Jahez food delivery Saudi khana order."),
    ("Qiwa Saudi", "https://qiwa.sa/",
     "Qiwa Saudi labour services, contract, iqama transfer."),
    ("Muqeem Saudi", "https://muqeem.sa/",
     "Muqeem iqama status, visa validity check Saudi."),
    ("Najiz Saudi", "https://najiz.sa/",
     "Najiz Saudi court services, legal."),
    ("Tawakkalna", "https://ta.sdaia.gov.sa/",
     "Tawakkalna Saudi government services app."),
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
    # Redis band ho to backup wale page dobara static me na judein
    backup_path = os.path.join(HERE, "backup", "all-pages.jsonl")
    if os.path.exists(backup_path):
        with open(backup_path, encoding="utf-8") as bf:
            for line in bf:
                if line.strip():
                    try:
                        seen_urls.add(json.loads(line)["url"].rstrip("/"))
                    except Exception:
                        pass
    # 60 din se purani news saaf
    from datetime import date, timedelta
    cutoff = (date.today() - timedelta(days=60)).isoformat()
    before = len(existing)
    existing = [d for d in existing
                if not (d.get("date") and d["date"] < cutoff)]
    print(f"Purana index: {before} pages, purani news saaf: "
          f"{before - len(existing)}")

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
    if size > 55_000_000:
        os.remove(tmp)
        sys.exit(f"Index 55MB se bada ({size}) - push nahi kiya")
    os.replace(tmp, INDEX)
    print(f"Naye jode: {len(added)} {by_source}")
    print(f"Kul: {len(all_docs)} pages, {size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
