#!/usr/bin/env python3
"""NEXA SEARCH: logo ke kaam ke guide pages index me jodo.

Har guide: Roman Hindi + English keywords, chhota sa tareeka,
aur official website ka link. Roz chal sakta hai, purane skip hote hain.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "index.jsonl")

# (title, official url, guide text with keywords)
GUIDES = [
    ("Aadhaar Card Download Kaise Kare",
     "https://myaadhaar.uidai.gov.in/",
     "Aadhaar card download online: myAadhaar website par jao, Aadhaar "
     "number ya enrollment ID dalo, OTP aayega, PDF download karo. "
     "Password aapke naam ke pehle 4 akshar bade me aur janm saal hai. "
     "Aadhar card kho gaya ho to bhi yahi se nikalta hai."),
    ("Aadhaar Mobile Number Update / Change",
     "https://uidai.gov.in/",
     "Aadhaar me mobile number badalna hai to nazdeek Aadhaar centre "
     "jana padega, online mobile update nahi hota. Address, naam, "
     "janm tithi online myAadhaar se badal sakte hain."),
    ("PAN Card Apply Online Kaise Kare",
     "https://www.onlineservices.nsdl.com/paam/",
     "PAN card online apply: NSDL website par Form 49A bharo, Aadhaar "
     "se e-KYC karo, photo signature upload karo, fees lagbhag 107 "
     "rupaye. e-PAN email par 2 ghante me aa jata hai."),
    ("PAN Aadhaar Link Status Check",
     "https://www.incometax.gov.in/iec/foportal/",
     "PAN Aadhaar link hai ya nahi check karo income tax website par. "
     "Link nahi hai to 1000 rupaye late fee ke saath link karo, warna "
     "PAN band ho jayega."),
    ("PF Balance Check Kaise Kare",
     "https://www.epfindia.gov.in/",
     "PF balance check: EPFO website par UAN login karo, ya 9966044425 "
     "par missed call do, ya EPFOHO UAN ENG likh kar 7738299899 par SMS "
     "bhejo. PF paisa nikalna ho to online claim karo."),
    ("Train PNR Status Check",
     "https://www.indianrail.gov.in/",
     "PNR status check: ticket par likha 10 digit PNR number dalo, seat "
     "confirm hai ya waiting list pata chalega. IRCTC aur Indian "
     "Railways website dono par hota hai."),
    ("IRCTC Ticket Booking Kaise Kare",
     "https://www.irctc.co.in/",
     "Train ticket booking IRCTC par account banao, station aur date "
     "chuno, train select karo, passenger detail bharo, UPI ya card se "
     "payment karo. Tatkal ticket subah 10 baje khulta hai."),
    ("Ration Card List Me Naam Check",
     "https://nfsa.gov.in/",
     "Ration card list me apna naam dekho NFSA website par rajya, "
     "jila, block chuno. Muft rashan, gehu chawal mil raha hai ya nahi "
     "status check karo."),
    ("Voter List Me Naam Check Kare",
     "https://voters.eci.gov.in/",
     "Voter list me naam hai ya nahi check karo, naya voter ID card "
     "apply karo Form 6 se. 18 saal ke upar har Bharatiya vote de "
     "sakta hai."),
    ("Passport Apply Online Kaise Kare",
     "https://www.passportindia.gov.in/",
     "Passport banwana hai to Passport Seva website par register karo, "
     "form bharo, fees 1500 rupaye, appointment lo, seva kendra par "
     "documents le jao. Police verification ke baad passport ghar aata hai."),
    ("Driving License Apply Online",
     "https://parivahan.gov.in/",
     "Driving license: pehle learner license online test do Parivahan "
     "website par, 1 mahine baad permanent license ke liye driving test. "
     "DL kho gaya ho to duplicate bhi yahi se milta hai."),
    ("Vehicle RC / Challan Check",
     "https://parivahan.gov.in/",
     "Gaadi ka number dal kar owner ka naam, RC status, insurance aur "
     "pending challan check karo Parivahan website par."),
    ("Income Tax Return ITR File Kaise Kare",
     "https://www.incometax.gov.in/",
     "ITR file online: income tax website par login, Form 16 se salary "
     "detail, bank account pre-validate karo, e-verify Aadhaar OTP se. "
     "Refund status bhi yahi dikhta hai."),
    ("PM Kisan Status Check",
     "https://pmkisan.gov.in/",
     "PM Kisan samman nidhi ki kist aayi ya nahi: Aadhaar number ya "
     "mobile se beneficiary status check karo. Saal me 6000 rupaye "
     "3 kist me milte hain."),
    ("Ladli Behna / Mahila Yojna Status",
     "https://cmladlibahna.mp.gov.in/",
     "Ladli Behna Yojna Madhya Pradesh mahilaon ko har mahine paise. "
     "Application status aur payment list online check karo."),
    ("Sarkari Naukri Latest Jobs",
     "https://www.sarkariresult.com/",
     "Latest sarkari naukri, govt jobs 2026: SSC, railway, bank, "
     "police, army bharti ke form, admit card aur result ki jankari."),
    ("SSC Exam Form Aur Result",
     "https://ssc.gov.in/",
     "SSC CGL, CHSL, GD constable, MTS exam form, admit card, answer "
     "key aur result SSC ki official website par."),
    ("Railway RRB Bharti Form",
     "https://www.rrbcdg.gov.in/",
     "Railway bharti RRB NTPC, group D, ALP, technician ke form aur "
     "result. Indian Railways me naukri ki jankari."),
    ("Bank Exam IBPS SBI Clerk PO",
     "https://www.ibps.in/",
     "Bank naukri IBPS PO, clerk, SBI PO clerk exam form, admit card "
     "aur result ki jankari."),
    ("UP Police / Bihar Police Bharti",
     "https://uppbpb.gov.in/",
     "UP Police constable bharti, Bihar police, Delhi police ke form, "
     "physical test aur result."),
    ("Army Agniveer Bharti",
     "https://joinindianarmy.nic.in/",
     "Indian Army Agniveer bharti online form, rally, physical aur "
     "medical test ki jankari. Fauj me bharti hona hai to yahan dekho."),
    ("Board Exam Result Check",
     "https://results.gov.in/",
     "10th 12th board result UP board, Bihar board, CBSE, MP board "
     "roll number dal kar result dekho."),
    ("Scholarship Form Online",
     "https://scholarships.gov.in/",
     "National Scholarship Portal par student scholarship form bharo, "
     "status check karo. SC ST OBC minority sab ke liye."),
    ("Kisan Credit Card / Fasal Bima",
     "https://pmfby.gov.in/",
     "Pradhan Mantri Fasal Bima Yojna me fasal ka bima karo, claim "
     "status dekho. Kisan credit card se sasta loan milta hai."),
    ("Bijli Bill Check Aur Payment",
     "https://www.bharatbillpay.com/",
     "Bijli ka bill online check karo aur UPI se payment karo. "
     "Consumer number dalo, bill amount dikhega."),
    ("Mobile Recharge Best Plan",
     "https://www.jio.com/",
     "Jio Airtel Vi BSNL recharge plan: sabse sasta unlimited data "
     "plan, 28 din 84 din 1 saal wala plan compare karo."),
    ("UPI Payment Kaise Kare",
     "https://www.npci.org.in/",
     "UPI se paise bhejna: PhonePe Google Pay Paytm app me mobile "
     "number ya QR code scan karo, amount dalo, UPI PIN dalo. Paise "
     "turant pahunchte hain, koi charge nahi."),
    ("Bank Account Balance Check Missed Call",
     "https://www.onlinesbi.sbi/",
     "Bank balance check missed call number: SBI 09223766666, PNB "
     "18001802223, HDFC 18002703333 par missed call do, SMS me balance "
     "aa jayega. Mini statement bhi milta hai."),
    ("Jan Dhan Account / Zero Balance Account",
     "https://pmjdy.gov.in/",
     "Jan Dhan zero balance bank account kholo, RuPay card aur bima "
     "muft milta hai. Aadhaar se turant account khulta hai."),
    ("Mudra Loan Business Ke Liye",
     "https://www.mudra.org.in/",
     "Mudra loan chhote business ke liye 10 lakh tak bina guarantee. "
     "Dukaan, thela, kaam shuru karne ke liye bank se loan lo."),
    ("Ayushman Card 5 Lakh Ilaj Muft",
     "https://pmjay.gov.in/",
     "Ayushman Bharat card se 5 lakh tak muft ilaj sarkari aur private "
     "hospital me. Apna naam list me hai ya nahi check karo, card banao."),
    ("Namaz Ka Waqt Aaj",
     "https://www.islamicfinder.org/",
     "Aaj namaz ke auqat: Fajr, Dhuhr, Asr, Maghrib, Isha ka time "
     "apne sheher ke hisab se. Qibla direction aur Islamic calendar."),
    ("Ramadan Roza Calendar",
     "https://www.islamicfinder.org/",
     "Ramadan me sehri aur iftar ka time, roza calendar, Eid ki date."),
    ("Quran Sharif Urdu Tarjuma",
     "https://quran.com/",
     "Quran Majeed Arabic, Urdu tarjuma aur tafseer ke saath padho, "
     "tilawat suno. Har surah ka matlab samjho."),
    ("Duaein Roz Ki Masnoon Dua",
     "https://www.islamicfinder.org/",
     "Roz ki duaein: subah shaam ki dua, khana khane ki dua, sone ki "
     "dua, safar ki dua Arabic Urdu matlab ke saath."),
    ("Aaj Ka Mausam Barish Hogi Kya",
     "https://mausam.imd.gov.in/",
     "Aaj ka mausam: barish hogi kya, temperature kitna hai, kal ka "
     "mausam kaisa rahega apne sheher ka haal dekho."),
    ("Sone Ka Bhav Aaj Gold Rate",
     "https://www.goodreturns.in/gold-rates/",
     "Aaj sone ka bhav 22 carat 24 carat per gram, chandi ka rate. "
     "Shaadi ke liye sona kharidne se pehle rate dekho."),
    ("Petrol Diesel Daam Aaj",
     "https://www.goodreturns.in/petrol-price.html",
     "Aaj petrol aur diesel ka daam apne sheher me, kal badhega ya "
     "ghatega."),
    ("Cricket Live Score Aaj Ka Match",
     "https://www.cricbuzz.com/",
     "Aaj ka cricket match live score, India ka match, IPL score, "
     "ball by ball commentary aur points table."),
    ("IPL Schedule Points Table",
     "https://www.iplt20.com/",
     "IPL match schedule, points table, orange cap purple cap, CSK MI "
     "RCB KKR team ki position."),
    ("Biryani Recipe Ghar Par",
     "https://www.tarladalal.com/",
     "Chicken biryani, mutton biryani ghar par banane ki asaan recipe "
     "Hindi me, masale aur tareeka step by step."),
    ("Weight Loss Kaise Kare",
     "https://www.healthline.com/",
     "Wazan kam karne ka tareeka: khana peena, exercise, pet ki charbi "
     "kam karo bina dawa ke. Diet chart Hindi me."),
    ("Diabetes Sugar Control",
     "https://www.diabetes.org/",
     "Sugar ki bimari diabetes control: kya khaye kya na khaye, sugar "
     "level kitna hona chahiye, dawa aur parhez."),
    ("BP High Blood Pressure",
     "https://www.heart.org/",
     "High BP control kaise kare, namak kam karo, BP kitna normal hai, "
     "sir dard aur chakkar ka ilaj."),
    ("Bukhar Ka Ilaj Ghar Par",
     "https://www.mayoclinic.org/",
     "Bukhar aaye to kya kare, paracetamol kab le, doctor ko kab "
     "dikhaye. Baccho ke bukhar ka ilaj."),
    ("Mobile Slow Hai Kya Kare",
     "https://support.google.com/android/",
     "Phone slow chal raha hai, hang hota hai, storage full hai to "
     "cache saaf karo, faltu app hatao, phone fast karo."),
    ("WhatsApp Backup / Chat Restore",
     "https://faq.whatsapp.com/",
     "WhatsApp chat backup Google Drive par lo, naya phone me purani "
     "chat wapas lao. WhatsApp hack se bachao two step verification."),
    ("Instagram Followers Badhaye",
     "https://help.instagram.com/",
     "Instagram par followers badhane ke tareeke, reel viral kaise "
     "kare, account private public karna."),
    ("YouTube Channel Paise Kamaye",
     "https://support.google.com/youtube/",
     "YouTube se paise kamana: 1000 subscriber 4000 ghante watch time, "
     "monetization on karo, AdSense se earning."),
    ("Online Paise Kamaye Ghar Baithe",
     "https://www.upwork.com/",
     "Ghar baithe online earning: freelancing, video banana, app "
     "banana, data entry kaam. Sachi jankari, dhokhe se bacho."),
    ("English Seekhe Asaan Tareeke Se",
     "https://www.duolingo.com/",
     "English bolna seekho muft me roz 10 minute practice. Hindi se "
     "English translation aur grammar."),
    ("Computer Typing Seekhe",
     "https://www.typingclub.com/",
     "Computer typing speed badhao, Hindi English typing test, sarkari "
     "naukri ke liye typing practice."),
    ("Resume CV Kaise Banaye",
     "https://www.canva.com/resumes/",
     "Naukri ke liye resume CV banao muft me, format aur sample. "
     "Interview me kya puche jata hai taiyari karo."),
    ("Interview Taiyari Sawal Jawab",
     "https://www.indeed.com/career-advice/",
     "Job interview me aam sawal: apne baare me batao, salary kitni "
     "chahiye. Taiyari kaise kare."),
    ("Saudi Iqama Status Check",
     "https://muqeem.sa/",
     "Saudi iqama expiry date check, visa validity, muqeem status "
     "online dekho. Absher se iqama renew hota hai."),
    ("Saudi Visa Check / Exit Re-entry",
     "https://www.absher.sa/",
     "Saudi exit re-entry visa check, final exit status, Absher par "
     "visa ki jankari dekho."),
    ("Pakistan CNIC Status Check",
     "https://www.nadra.gov.pk/",
     "NADRA CNIC card ban raha hai ya tayyar hai status check karo, "
     "naya CNIC apply karo."),
    ("Ehsaas / BISP Program Pakistan",
     "https://www.bisp.gov.pk/",
     "Benazir Income Support Programme BISP ke paise check karo, "
     "8171 par CNIC bhejo eligibility pata karo."),
    ("Bijli Bill Pakistan Check",
     "https://www.lesco.gov.pk/",
     "Pakistan bijli bill online check karo reference number se, "
     "LESCO FESCO MEPCO sab company ke bill."),
    ("Sui Gas Bill Pakistan",
     "https://www.sngpl.com.pk/",
     "Sui gas bill online check aur payment Pakistan."),
    ("Currency Rate Riyal Dollar Rupee",
     "https://www.xe.com/",
     "Saudi riyal ka rate aaj, dollar ka rate, rupee me kitna milega. "
     "Paise bhejne se pehle exchange rate dekho."),
    ("Paise Bheje Saudi Se India",
     "https://www.westernunion.com/",
     "Saudi Arabia se India Pakistan paise bhejna: Western Union, "
     "bank transfer, rate aur fees compare karo."),
    ("Flight Ticket Sasta Kaise Mile",
     "https://www.makemytrip.com/",
     "Sasti flight ticket booking tips: pehle book karo, sahi din "
     "chuno, India Saudi Pakistan flight ke daam."),
    ("Hotel Booking Sasta Room",
     "https://www.oyorooms.com/",
     "Sasta hotel room booking apne sheher me, OYO aur dusre hotel "
     "compare karo."),
    ("Ghar Kiraye Par Dhoondo",
     "https://www.99acres.com/",
     "Kiraye ka ghar, 1BHK 2BHK flat, room rent apne area me dhoondo."),
    ("Purani Bike Car Kharide",
     "https://www.olx.in/",
     "Second hand bike car kharidne se pehle kagaz check karo, RC "
     "transfer kaise hota hai, sahi daam pata karo."),
    ("Shaadi Ke Liye Rishta",
     "https://www.shaadi.com/",
     "Shaadi ke liye rishta dhoondo, profile banao, apne mazhab aur "
     "sheher ke rishte dekho."),
    ("Baccho Ki Padhai Class 1-12",
     "https://www.khanacademy.org/",
     "School ke baccho ke liye muft padhai maths science English "
     "Hindi me, class wise video lesson."),
    ("NEET JEE Taiyari",
     "https://www.pw.live/",
     "NEET doctor banne aur JEE engineer banne ki taiyari, syllabus, "
     "mock test aur classes."),
    ("UPSC IAS Taiyari Kaise Kare",
     "https://upsc.gov.in/",
     "IAS officer banne ki taiyari UPSC civil services exam, syllabus, "
     "kitabein aur form ki date."),
    ("Horoscope Aaj Ka Rashifal",
     "https://www.astrosage.com/",
     "Aaj ka rashifal mesh vrishabh mithun kark singh kanya tula "
     "vrishchik dhanu makar kumbh meen bhavishya."),
    ("Panchang Shubh Muhurat",
     "https://www.drikpanchang.com/",
     "Aaj ka panchang, shubh muhurat, shaadi vivah ke muhurat, "
     "tyohar ki date."),
    ("Loan EMI Calculator",
     "https://www.bankbazaar.com/",
     "Home loan car loan personal loan ki EMI kitni hogi calculator "
     "se hisab lagao, byaj dar compare karo."),
    ("SIP Mutual Fund Investment",
     "https://groww.in/",
     "SIP me har mahine 500 rupaye lagao, mutual fund se paisa badhao, "
     "share market me nivesh ki shuruaat."),
    ("Share Market Seekhe",
     "https://zerodha.com/varsity/",
     "Share bazaar seekho muft me, Demat account kholo, share kharidna "
     "bechna kaise hota hai."),
    ("Kisan Mausam Fasal Salah",
     "https://mausam.imd.gov.in/",
     "Kisano ke liye mausam ki jankari, fasal me khad dawai kab dale, "
     "mandi bhav aaj ka."),
    ("Mandi Bhav Aaj Ka",
     "https://agmarknet.gov.in/",
     "Aaj mandi me gehu dhan sarso sabzi ka bhav, kis mandi me sabse "
     "zyada daam mila."),
]


def main() -> None:
    existing = []
    seen = set()
    if os.path.exists(INDEX):
        with open(INDEX, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                existing.append(d)
                seen.add(d["url"])
    added = 0
    for i, (title, url, text) in enumerate(GUIDES):
        guide_url = url + ("&" if "?" in url else "?") + f"nexa-guide={i}"
        if guide_url in seen:
            continue
        existing.append({"title": title, "url": guide_url,
                         "text": title + ". " + text,
                         "source": "NEXA Guide"})
        added += 1
    with open(INDEX, "w", encoding="utf-8") as f:
        for d in existing:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    size = os.path.getsize(INDEX) / 1e6
    print(f"Guide pages jode: {added}, kul {len(existing)} pages, "
          f"{size:.1f} MB")


if __name__ == "__main__":
    main()
