"""NEXA SEARCH 1 lakh target: Wikipedia useful topics bulk growth.
Usage: python3 grow_big.py [max_new]
Short extracts (halka index), dedupe URL, India topics zyada.
"""
import json, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
UA={"User-Agent":"NexaSearchBot/1.0 (+https://nexa.search)"}
MAX=int(sys.argv[1]) if len(sys.argv)>1 else 3000
TOPICS={
"en":["India state city district","Indian railway station","Indian airport","Indian university college","Indian hospital","Indian bank","Indian company startup","Indian film actor actress","Indian singer musician","Indian cricketer","Indian politician minister","Indian festival temple mosque","Indian river mountain lake","Indian food dish recipe","Indian school board exam","Indian government scheme","Pakistan city district","Pakistani cricketer actor","Saudi Arabia city","Saudi company bank","Islamic history prophet","Quran surah hadith","mosque architecture","Arabic language literature","Urdu poet writer","Hindi writer poet","world country capital","world city tourism","famous monument building","river mountain ocean","animal bird species","human disease treatment","vitamin medicine health","exercise yoga fitness","smartphone mobile phone","computer software app","artificial intelligence technology","internet website company","electric vehicle car","space planet astronomy","science physics chemistry biology","mathematics formula","history empire war","football player team","cricket match tournament","Olympic sport athlete","movie film director","music song album artist","book novel author","business entrepreneur company","bank finance economy","job career profession","education university degree","travel hotel airline","food recipe cuisine","fashion clothing brand","game video game console"],
"hi":["भारत राज्य शहर","भारतीय फिल्म अभिनेता","क्रिकेट खिलाड़ी भारत","भारत त्योहार मंदिर","हिंदी कवि लेखक","भारत इतिहास राजा","भारतीय भोजन व्यंजन","भारत नदी पहाड़","शिक्षा विश्वविद्यालय भारत","स्वास्थ्य बीमारी उपचार"],
"ur":["پاکستان شہر ضلع","پاکستانی کرکٹر اداکار","اردو شاعر ادیب","اسلام تاریخ مسجد","پاکستان تاریخ","بھارت شہر فلم","کھانا ترکیب","صحت بیماری علاج","تعلیم یونیورسٹی","سعودی عرب شہر"],
"ar":["السعودية مدينة","الإسلام تاريخ مسجد","القرآن سورة","عربي شاعر أديب","الهند مدينة","باكستان مدينة","طعام وصفة","صحة مرض علاج","تعليم جامعة","كرة قدم لاعب"],
}

# Batch 2 topics (har run naye seeds ke liye list badhti rahegi)
TOPICS["en"] += ["Indian village town","Indian dam bridge highway","Indian fort palace museum","Indian dance music tradition","Indian author novel book","Indian scientist inventor","Indian freedom fighter","Indian army navy air force","Indian stock market company","Indian smartphone brand","Indian YouTuber creator","Indian wedding tradition","Pakistan village town","Pakistani singer musician","Pakistani film drama","Saudi Arabia history king","Saudi Arabia tourism hotel","Gulf country city","Bangladesh city film","Nepal city mountain","Sri Lanka city tourism","world war battle history","famous scientist inventor","famous painter artist","famous chef restaurant","car motorcycle brand","train metro transport","airline airport world","ship boat ocean","weather climate season","plant tree flower","dog cat pet animal","insect butterfly bee","fish shark whale","snake reptile frog","human body organ bone","mental health psychology","child baby parenting","pregnancy mother health","skin hair beauty care","weight diet nutrition food","gym workout muscle","running marathon sport","tennis badminton table tennis","boxing wrestling martial arts","chess board game puzzle","toy doll children game","school subject lesson","english grammar vocabulary","maths algebra geometry","physics chemistry formula","biology human anatomy","geography map country","economics money market","law court constitution","politics election government","religion festival prayer","philosophy thinker book"]


TOPICS["en"] += ["Indian state government portal","Indian district court","Indian police station","Indian railway zone division","Indian national highway","Indian port harbour","Indian tea coffee spice","Indian textile clothing","Indian jewellery gold","Indian wedding festival ritual","Indian classical dance music","Indian theatre drama","Indian comic cartoon","Indian space mission ISRO","Indian defence missile","Indian election party","Indian chief minister governor","Pakistan province government","Pakistani university college","Pakistani hospital bank","Saudi Arabia university hospital","Saudi Arabia oil company","Saudi Arabia football club","UAE Dubai Abu Dhabi","Qatar Doha Kuwait Oman Bahrain"]
TOPICS["hi"] += ["भारत सरकारी योजना","भारत परीक्षा नौकरी","भारत किसान खेती","भारत त्योहार पूजा"]
TOPICS["ur"] += ["پاکستان حکومت اسکیم","پاکستان نوکری امتحان","اسلامی دعا نماز"]
TOPICS["ar"] += ["السعودية حكومة خدمة","السعودية وظيفة تعليم","الإسلام دعاء صلاة"]

def api(lang,params):
    params={**params,"format":"json","formatversion":"2"}
    url=f"https://{lang}.wikipedia.org/w/api.php?"+urllib.parse.urlencode(params)
    req=urllib.request.Request(url,headers=UA)
    with urllib.request.urlopen(req,timeout=30) as r:
        return json.loads(r.read().decode("utf-8","ignore"))
def fetch(lang,topic):
    try:
        d=api(lang,{"action":"query","generator":"search","gsrsearch":topic,
            "gsrlimit":"50","prop":"extracts","exintro":"1","explaintext":"1",
            "exsentences":"3","exlimit":"max"})
        out=[]
        for p in d.get("query",{}).get("pages",[]):
            title=p.get("title",""); text=(p.get("extract") or "").strip()
            if not title or len(text)<60: continue
            url=f"https://{lang}.wikipedia.org/wiki/"+urllib.parse.quote(title.replace(" ","_"))
            out.append({"title":title,"url":url,"text":text[:700],"source":"wikipedia"})
        return out
    except Exception as e:
        print("skip",lang,topic,e); return []
docs=[];seen=set()
with open("index.jsonl",encoding="utf-8") as f:
    for line in f:
        d=json.loads(line);docs.append(d);seen.add(d["url"])
jobs=[(lang,t) for lang,ts in TOPICS.items() for t in ts]
added=0
with ThreadPoolExecutor(max_workers=8) as ex:
    futs=[ex.submit(fetch,l,t) for l,t in jobs]
    for fut in as_completed(futs):
        for d in fut.result():
            if added>=MAX: break
            if d["url"] in seen: continue
            seen.add(d["url"]);docs.append(d);added+=1
with open("index.jsonl","w",encoding="utf-8") as f:
    for d in docs:f.write(json.dumps(d,ensure_ascii=False)+"\n")
print("added",added,"total",len(docs))
