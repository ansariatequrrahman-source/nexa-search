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

# Batch 2026-12-16: India sabse zyada, phir Pakistan, Saudi/Arab, World
TOPICS["en"] += [
 # India: padhai, jobs, sarkari, health, paisa, safar, khana, tech, cricket
 "Uttar Pradesh district city","Maharashtra district city","Bihar district city",
 "West Bengal district city","Madhya Pradesh district city","Tamil Nadu district city",
 "Rajasthan district city","Karnataka district city","Gujarat district city",
 "Andhra Pradesh district city","Telangana district city","Kerala district city",
 "Punjab India district city","Haryana district city","Assam district city",
 "Odisha district city","Jharkhand district city","Chhattisgarh district city",
 "Uttarakhand district city","Himachal Pradesh district city","Goa town beach",
 "Jammu Kashmir city valley","Indian Institute of Technology","Indian Institute of Management",
 "National Institute of Technology India","AIIMS hospital India","Indian medical college",
 "Indian engineering college","UPSC civil services exam India","SSC exam India",
 "NEET exam India","JEE exam India","GATE exam India","Indian board examination",
 "Indian scholarship scheme student","PM Kisan scheme India","Ayushman Bharat scheme",
 "Jan Dhan Yojana India","Indian pension scheme","Indian ration card scheme",
 "Aadhaar card India","PAN card India tax","Indian passport office","Indian driving licence",
 "Indian income tax return","GST India tax","Reserve Bank of India","State Bank of India",
 "Indian mutual fund investment","Indian stock exchange NSE BSE","Indian insurance company",
 "Indian Railways train","Vande Bharat Express train","Indian metro railway city",
 "Indian highway expressway project","Indian airport terminal","Indian airline company",
 "Indian street food dish","South Indian food dosa idli","North Indian curry dish",
 "Indian sweet mithai dessert","Indian spice masala","Indian tea chai variety",
 "Indian cricket stadium","Indian Premier League team player","Ranji Trophy cricket India",
 "Indian women cricketer","Indian kabaddi player team","Indian hockey player",
 "Indian badminton player","Indian wrestler boxer","Indian Olympic medalist",
 "Bollywood film director producer","Indian television serial actor","Indian web series",
 "Indian playback singer song","Indian classical musician raga","Indian folk dance form",
 "Indian temple architecture","Indian mosque dargah","Indian gurudwara church",
 "Indian national park wildlife sanctuary","Indian tiger elephant reserve",
 "Indian river Ganga Yamuna","Indian Himalaya mountain peak","Indian monsoon climate",
 "Indian agriculture crop farming","Indian farmer irrigation","Indian dairy milk cooperative",
 "Indian IT company Bengaluru Hyderabad","Indian startup unicorn founder",
 "Indian mobile app company","Indian e-commerce company","Indian online education company",
 "Indian smartphone user internet","Indian space satellite launch","Chandrayaan Mangalyaan mission",
 # Pakistan
 "Punjab Pakistan district city","Sindh district city","Khyber Pakhtunkhwa district city",
 "Balochistan district city","Pakistani university Lahore Karachi","Pakistani hospital Karachi Lahore",
 "Pakistan cricket stadium player","Pakistan Super League team","Pakistani drama actor actress",
 "Pakistani singer song music","Pakistan railway train station","Pakistan bank finance",
 "Pakistan government scheme Ehsaas","Pakistan exam board education","Pakistani food dish recipe",
 "Pakistan mountain valley tourism","Pakistan mosque shrine","Urdu novel writer poet Pakistan",
 # Saudi / Arab / Islam
 "Riyadh Saudi Arabia district","Jeddah Saudi Arabia","Makkah Madinah Saudi Arabia",
 "Saudi Arabia Vision 2030 project","Saudi Arabia university Riyadh Jeddah",
 "Saudi Arabia hospital health","Saudi Arabia bank finance","Saudi Arabia airport airline",
 "Saudi Arabia football player club","Saudi Arabia desert tourism heritage",
 "Saudi Arabia food dish cuisine","Saudi Arabia iqama visa work","Hajj Umrah pilgrimage guide",
 "Islamic prayer dua namaz","Quran translation tafsir","Hadith collection Sahih Bukhari",
 "Prophet Muhammad biography seerah","Islamic calendar Ramadan Eid","Zakat charity Islam",
 "Arabic grammar vocabulary learning","Gulf Arab country tourism city",
 # World useful
 "artificial intelligence chatbot ChatGPT","machine learning deep learning",
 "video editing software app","photo editing app software","YouTube creator video",
 "Instagram social media app","WhatsApp messaging app","online money earning job",
 "freelancing remote work job","English speaking learning course","computer programming language",
 "web development coding tutorial","mobile app development Android","cyber security hacking safety",
 "electric car battery charging","solar panel renewable energy","human health disease symptom treatment",
 "diabetes blood pressure treatment","heart disease health care","child health vaccination",
 "weight loss diet exercise","yoga meditation mental health","world football World Cup team",
 "cricket World Cup match player","Olympic Games athlete medal","famous tourist destination world",
 "world capital city travel guide","hotel booking travel tips","airline flight travel",
 "recipe cooking food dish","baking cake bread recipe","vegetarian healthy food recipe",
]
TOPICS["hi"] += ["उत्तर प्रदेश जिला शहर","महाराष्ट्र जिला शहर","बिहार जिला शहर","राजस्थान जिला शहर",
 "भारत सरकारी नौकरी परीक्षा","भारत बैंक योजना पैसा","भारत अस्पताल स्वास्थ्य इलाज",
 "भारत रेलवे स्टेशन ट्रेन","भारत क्रिकेट स्टेडियम खिलाड़ी","हिंदी फिल्म गाना अभिनेता",
 "भारत खाना रेसिपी मिठाई","भारत मंदिर त्योहार पूजा","भारत किसान खेती फसल",
 "भारत विश्वविद्यालय कॉलेज शिक्षा","भारत मोबाइल ऐप टेक्नोलॉजी"]
TOPICS["ur"] += ["پنجاب پاکستان ضلع شہر","سندھ ضلع شہر","پاکستان کرکٹ کھلاڑی اسٹیڈیم",
 "پاکستان یونیورسٹی تعلیم","پاکستان ہسپتال صحت علاج","پاکستان بینک پیسہ",
 "پاکستان کھانا ترکیب","اردو ناول کہانی مصنف","اسلامی تاریخ خلافت","نماز دعا روزہ حج"]
TOPICS["ar"] += ["الرياض السعودية حي","جدة مكة المدينة السعودية","السعودية جامعة مستشفى",
 "السعودية بنك مال وظيفة","الحج العمرة مكة","القرآن تفسير ترجمة",
 "الحديث صحيح البخاري","رمضان عيد صلاة دعاء","طعام عربي وصفة","كرة قدم السعودية نادي"]

# Batch 2026-12-18: India sabse zyada, phir Pakistan, Saudi/Arab, World
TOPICS["en"] += [
 "Indian railway station Uttar Pradesh","Indian railway station Maharashtra",
 "Indian railway station Bihar","Indian railway station West Bengal",
 "Indian railway station Tamil Nadu","Indian railway station Rajasthan",
 "Indian town municipality","Indian village panchayat","Indian river tributary dam",
 "Indian lake reservoir waterfall","Indian mountain pass valley",
 "Indian national park tiger reserve","Indian bird sanctuary wetland",
 "Indian university private college","Indian polytechnic institute diploma",
 "Indian nursing college pharmacy","Indian law college court judge",
 "Indian agricultural university research","Indian science research institute",
 "Indian government department ministry","Indian public sector company PSU",
 "Indian cooperative bank rural","Indian microfinance loan scheme",
 "Indian women self help group scheme","Indian youth skill development scheme",
 "Indian digital payment UPI app","Indian food delivery app company",
 "Indian cab ride app company","Indian travel booking website company",
 "Indian online job portal company","Indian matrimony website company",
 "Indian real estate property portal","Indian car bike automobile company",
 "Indian textile garment industry","Indian pharmaceutical company medicine",
 "Indian steel cement industry plant","Indian port shipping logistics",
 "Indian film festival award","Indian music festival concert",
 "Indian folk art painting craft","Indian handloom saree weaving",
 "Indian street market bazaar shopping","Indian hill station tourist place",
 "Indian beach tourist destination","Indian heritage site UNESCO",
 "Indian cricket domestic tournament","Indian football club league player",
 "Indian athlete sprinter marathon","Indian chess grandmaster player",
 "Indian weightlifter wrestler medal","Indian tennis table tennis player",
 # Pakistan
 "Pakistani town tehsil district","Pakistan railway station Punjab Sindh",
 "Pakistani college school education board","Pakistan agriculture crop canal",
 "Pakistani textile industry export","Pakistan dam river Indus",
 "Pakistani folk music sufi shrine","Pakistan tourist valley Gilgit Hunza",
 "Pakistani television drama channel","Pakistan hockey squash player",
 # Saudi / Arab / Islam
 "Saudi Arabia town province region","Saudi Arabia mountain valley desert",
 "Saudi Arabia museum heritage site","Saudi Arabia railway metro transport",
 "Saudi Arabia port Red Sea city","Arab Gulf island tourism",
 "Islamic scholar imam history","Mosque famous architecture world",
 "Ramadan fasting iftar tradition","Eid festival celebration Muslim",
 # World useful
 "online education course learning platform","language translation dictionary tool",
 "photo video editing mobile app","AI image generator tool website",
 "resume CV builder job interview","personal finance saving investment",
 "home workout exercise plan","healthy recipe breakfast lunch dinner",
 "smartphone camera review technology","laptop computer buying guide",
 "internet safety password privacy","space telescope planet discovery",
]
TOPICS["hi"] += ["भारत रेलवे स्टेशन शहर","भारत पहाड़ी पर्यटन स्थल",
 "भारत राष्ट्रीय उद्यान वन्यजीव","भारत सरकारी विभाग मंत्रालय",
 "भारत डिजिटल भुगतान ऐप","भारत फिल्म महोत्सव पुरस्कार",
 "भारत लोक कला हस्तशिल्प","भारत क्रिकेट टूर्नामेंट टीम"]
TOPICS["ur"] += ["پاکستان ریلوے اسٹیشن شہر","پاکستان زراعت فصل نہر",
 "پاکستان سیاحت وادی پہاڑ","پاکستانی لوک موسیقی صوفی"]
TOPICS["ar"] += ["السعودية متحف تراث موقع","السعودية سكة حديد نقل",
 "الإسلام عالم إمام تاريخ","مسجد عمارة مشهورة عالم"]

# Batch 2026-12-20: India sabse zyada, phir Pakistan, Saudi/Arab, World
# (Wikipedia 429 ke kaaran ye topics agle run me chalenge)
TOPICS["en"] += [
 # India: padhai, jobs, sarkari, health, paisa, khana, safar, tech, cricket
 "Indian government job vacancy recruitment","Indian bank exam preparation",
 "Indian railway recruitment board exam","Indian police constable recruitment",
 "Indian army recruitment rally","Indian teacher eligibility test",
 "Indian nursing entrance exam","Indian pharmacy diploma college",
 "Indian ITI industrial training institute","Indian open university distance education",
 "Indian scholarship minority student","Indian hostel mess college life",
 "Ayushman card hospital treatment India","Indian health insurance claim",
 "Indian diabetes thyroid treatment doctor","Indian eye hospital cataract surgery",
 "Indian dental clinic treatment","Indian ayurveda yoga centre",
 "PM Awas Yojana housing India","Indian LPG gas subsidy Ujjwala",
 "Indian electricity bill payment","Indian water supply municipal corporation",
 "Indian property registration stamp duty","Indian land record bhulekh",
 "Indian court case status eCourts","Indian consumer complaint forum",
 "Indian passport seva kendra appointment","Indian visa application travel",
 "Indian train tatkal ticket booking","Indian bus transport corporation",
 "Indian hill station Uttarakhand Himachal","Indian pilgrimage yatra temple tour",
 "Indian wedding catering decoration","Indian birthday cake bakery shop",
 "Indian biryani kebab restaurant dish","Indian chaat street food vendor",
 "Indian mango fruit variety season","Indian vegetable market price mandi",
 "Indian gold jewellery design price","Indian saree lehenga fashion design",
 "Indian mobile recharge plan Jio Airtel","Indian broadband wifi internet plan",
 "Indian laptop computer shop price","Indian online course coding class",
 "Indian AI startup technology company","Indian gaming esports player team",
 "Indian cricket academy coaching","Indian IPL auction player price",
 "Indian women football hockey player","Indian para athlete Paralympics",
 "Indian film shooting location studio","Indian OTT web series actor",
 # Pakistan
 "Pakistan government job vacancy","Pakistan board exam result education",
 "Pakistan health card hospital treatment","Pakistan electricity bill payment",
 "Pakistan property plot housing society","Pakistan train ticket booking railway",
 "Pakistani biryani karahi food dish","Pakistan mobile package Jazz Zong",
 "Pakistan cricket academy player","Pakistani film cinema actor",
 # Saudi / Arab / Islam
 "Saudi Arabia work visa iqama transfer","Saudi Arabia driving licence test",
 "Saudi Arabia rent apartment Riyadh Jeddah","Saudi Arabia school admission education",
 "Saudi Arabia health insurance hospital","Saudi Arabia gold price market",
 "Saudi Arabia Hajj Umrah visa package","Islamic dua for health rizq success",
 "Quran memorization hifz learning","Arabic speaking learning course",
 # World useful
 "AI video generator editing tool","AI photo editor background remover",
 "free online translator language tool","resume builder job application tips",
 "online earning freelancing skill","healthy breakfast recipe weight loss",
 "home remedy cough cold fever","smartphone battery charging tips",
 "video editing CapCut tutorial","YouTube Shorts growth tips creator",
]
TOPICS["hi"] += ["भारत सरकारी नौकरी भर्ती","भारत बैंक परीक्षा तैयारी",
 "भारत आयुष्मान कार्ड अस्पताल","भारत पीएम आवास योजना",
 "भारत बिजली बिल भुगतान","भारत भूमि रिकॉर्ड भूलेख",
 "भारत ट्रेन तत्काल टिकट","भारत पहाड़ी पर्यटन यात्रा",
 "भारत बिरयानी खाना रेसिपी","भारत मोबाइल रिचार्ज प्लान",
 "भारत ऑनलाइन कोर्स पढ़ाई","भारत क्रिकेट अकादमी खिलाड़ी"]
TOPICS["ur"] += ["پاکستان سرکاری نوکری بھرتی","پاکستان بورڈ امتحان نتیجہ",
 "پاکستان ہیلتھ کارڈ ہسپتال","پاکستان بجلی بل ادائیگی",
 "پاکستان بریانی کھانا ترکیب","اسلامی دعا صحت رزق"]
TOPICS["ar"] += ["السعودية تأشيرة عمل إقامة","السعودية رخصة قيادة اختبار",
 "السعودية إيجار شقة الرياض","السعودية تأمين صحي مستشفى",
 "الحج العمرة تأشيرة باقة","دعاء الصحة الرزق النجاح"]

# Batch 2026-12-21: India sabse zyada, phir Pakistan, Saudi/Arab, World
# (Wikipedia 429 ke kaaran ye topics agle run me chalenge)
TOPICS["en"] += [
 # India: padhai, jobs, sarkari, health, paisa, khana, safar, tech, cricket
 "Indian district collector office","Indian municipal council nagar palika",
 "Indian panchayat village council","Indian state legislative assembly",
 "Indian high court judge","Indian consumer court complaint",
 "Indian police recruitment constable exam","Indian SSC GD constable",
 "Indian railway NTPC exam","Indian bank clerk PO exam",
 "Indian nursing GNM ANM course","Indian polytechnic diploma college",
 "Indian pharmacy BPharm college","Indian agriculture university",
 "Indian law college LLB","Indian hotel management institute",
 "Indian fashion design institute","Indian film institute Pune",
 "Indian scholarship post matric","Indian student credit card loan",
 "Indian Kisan credit card","Indian crop insurance fasal bima",
 "Indian soil health card","Indian fertiliser subsidy urea",
 "Indian cold storage warehouse","Indian dairy farming cow buffalo",
 "Indian poultry farming chicken","Indian fish farming pond",
 "Indian honey bee keeping","Indian mushroom farming",
 "Indian solar rooftop subsidy","Indian electric scooter bike",
 "Indian CNG petrol pump","Indian toll plaza FASTag",
 "Indian metro rail project city","Indian bullet train project",
 "Indian seaport cargo terminal","Indian dry port logistics",
 "Indian wedding hall banquet","Indian catering service food",
 "Indian tiffin mess service","Indian bakery cake shop",
 "Indian sweet shop mithai","Indian juice sugarcane shop",
 "Indian mobile repair shop","Indian computer institute course",
 "Indian spoken English institute","Indian typing shorthand course",
 "Indian cricket coaching academy","Indian football academy club",
 "Indian kabaddi league team","Indian kho kho game",
 # Pakistan
 "Pakistan district administration","Pakistan municipal corporation city",
 "Pakistan police recruitment","Pakistan army recruitment",
 "Pakistan nursing college","Pakistan polytechnic institute",
 "Pakistan agriculture university","Pakistan solar panel price",
 "Pakistan electric bike","Pakistan wedding hall catering",
 "Pakistan mobile repair shop","Pakistan computer institute",
 # Saudi / Arab / Islam
 "Saudi Arabia municipality baladiya","Saudi Arabia driving school",
 "Saudi Arabia car rental","Saudi Arabia hotel Makkah Madinah",
 "Saudi Arabia restaurant food delivery","Saudi Arabia pharmacy hospital",
 "Saudi Arabia mobile shop repair","Saudi Arabia money exchange remittance",
 "Islamic wedding nikah dua","Islamic baby name meaning",
 # World useful
 "AI resume builder job","AI voice generator tool",
 "free PDF converter tool online","online image compressor tool",
 "password manager safety tips","two factor authentication security",
 "healthy weight gain diet","vitamin D deficiency symptoms",
 "back pain exercise remedy","eye strain screen tips",
]
TOPICS["hi"] += ["भारत जिला कलेक्टर कार्यालय","भारत नगर पालिका परिषद",
 "भारत पुलिस भर्ती परीक्षा","भारत रेलवे एनटीपीसी परीक्षा",
 "भारत नर्सिंग कॉलेज कोर्स","भारत किसान क्रेडिट कार्ड",
 "भारत सौर ऊर्जा सब्सिडी","भारत इलेक्ट्रिक स्कूटर बाइक",
 "भारत शादी हॉल कैटरिंग","भारत मोबाइल रिपेयर दुकान"]
TOPICS["ur"] += ["پاکستان ضلعی انتظامیہ","پاکستان پولیس بھرتی",
 "پاکستان نرسنگ کالج","پاکستان سولر پینل قیمت",
 "پاکستان شادی ہال کھانا","اسلامی بچے کا نام معنی"]
TOPICS["ar"] += ["السعودية بلدية خدمات","السعودية مدرسة قيادة",
 "السعودية تأجير سيارات","السعودية فندق مكة المدينة",
 "السعودية صيدلية مستشفى","اسم طفل إسلامي معنى"]

# Batch 2026-12-24: India sabse zyada, phir Pakistan, Saudi/Arab, World
TOPICS["en"] += [
 # India: sheher/jile naye angle, padhai, jobs, sarkari, health, paisa
 "Lucknow Kanpur Agra Varanasi city","Jaipur Jodhpur Udaipur Kota city",
 "Patna Gaya Bhagalpur Muzaffarpur city","Indore Bhopal Jabalpur Gwalior city",
 "Surat Vadodara Rajkot Ahmedabad city","Pune Nagpur Nashik Aurangabad city",
 "Bengaluru Mysuru Mangaluru Hubballi city","Chennai Madurai Coimbatore Tiruchirappalli city",
 "Kolkata Howrah Durgapur Siliguri city","Hyderabad Warangal Vijayawada Visakhapatnam city",
 "Kochi Thiruvananthapuram Kozhikode Thrissur city","Ludhiana Amritsar Jalandhar Patiala city",
 "Dehradun Haridwar Rishikesh Nainital city","Shimla Manali Dharamshala Solan town",
 "Guwahati Shillong Imphal Aizawl city","Bhubaneswar Cuttack Puri Rourkela city",
 "Raipur Bilaspur Durg Bhilai city","Ranchi Jamshedpur Dhanbad Bokaro city",
 "Indian school CBSE ICSE board","Indian kindergarten preschool education",
 "Indian coaching institute JEE NEET","Indian distance education open university",
 "Indian skill training ITI course","Indian apprenticeship training scheme",
 "Indian government job vacancy recruitment","Indian Army Agniveer recruitment",
 "Indian Navy Air Force recruitment","Indian paramilitary BSF CRPF recruitment",
 "Indian teacher recruitment TET exam","Indian Anganwadi worker scheme",
 "Indian ASHA health worker","Indian primary health centre hospital",
 "Indian generic medicine Jan Aushadhi","Indian blood bank donation",
 "Indian eye hospital cataract treatment","Indian dental college hospital",
 "Indian Ayurveda Unani medicine","Indian yoga day wellness",
 "Indian post office savings scheme","Indian provident fund EPF pension",
 "Indian gratuity labour law","Indian minimum wage labour",
 "Indian GST registration business","Indian MSME Udyam registration",
 "Indian startup India scheme","Indian Mudra loan business",
 "Indian self help group women","Indian cooperative society farming",
 "Indian mandi agriculture market","Indian cold chain food storage",
 "Indian rice wheat crop variety","Indian mango banana fruit farming",
 "Indian vegetable farming onion potato","Indian spice turmeric chilli farming",
 "Indian tea garden Assam Darjeeling","Indian coffee plantation Karnataka",
 "Indian rubber coconut Kerala farming","Indian silk sericulture farming",
 "Indian highway dhaba restaurant","Indian railway catering food train",
 "Indian bus transport corporation","Indian auto rickshaw taxi service",
 "Indian ferry boat river transport","Indian cable car ropeway tourism",
 "Indian hill station tourism","Indian beach tourism Goa Kerala",
 "Indian desert tourism Rajasthan","Indian palace fort tourism",
 "Indian pilgrimage yatra temple","Indian Char Dham yatra",
 "Indian Kumbh Mela festival","Indian Durga Puja Navratri festival",
 "Indian Diwali Holi Eid festival India","Indian wedding marriage tradition",
 "Indian bride groom wedding dress","Indian mehndi haldi ceremony",
 "Indian baby name Hindu Muslim","Indian horoscope astrology panchang",
 "Indian mobile recharge prepaid plan","Indian broadband internet provider",
 "Indian DTH cable television","Indian OTT streaming platform",
 "Indian news channel Hindi English","Indian newspaper Hindi Urdu English",
 "Indian radio FM station","Indian podcast YouTube channel creator",
 "Indian gaming BGMI Free Fire player","Indian esports tournament player",
 "Indian chess grandmaster player","Indian tennis table tennis player",
 "Indian shooting archery athlete","Indian weightlifting athletics athlete",
 "Indian marathon running race","Indian cycling race tour",
 # Pakistan
 "Karachi Lahore Islamabad Rawalpindi city","Faisalabad Multan Peshawar Quetta city",
 "Hyderabad Sukkur Larkana Sindh city","Gilgit Skardu Hunza valley Pakistan",
 "Pakistan school college board exam","Pakistan government job vacancy",
 "Pakistan Ehsaas Benazir income support","Pakistan Sehat Card health",
 "Pakistan post office savings","Pakistan small business loan scheme",
 "Pakistan mango kinnow fruit farming","Pakistan cotton textile industry",
 "Pakistan bus transport Daewoo","Pakistan hill station Murree Swat tourism",
 "Pakistan wedding mehndi tradition","Pakistan mobile package Jazz Zong Telenor",
 "Pakistan news channel Urdu","Pakistan hockey squash player",
 # Saudi / Arab / Islam
 "Riyadh metro bus transport Saudi","Jeddah Corniche tourism Saudi",
 "AlUla Diriyah heritage Saudi tourism","Taif Abha Jazan Saudi city",
 "Dammam Khobar Dhahran Saudi city","Saudi Arabia school university education",
 "Saudi Arabia health insurance hospital","Saudi Arabia driving licence test",
 "Saudi Arabia rent apartment housing","Saudi Arabia remittance money transfer India Pakistan",
 "Saudi Arabia mobile package STC Mobily Zain","Saudi Arabia Ramadan iftar food",
 "Makkah Madinah hotel pilgrimage","Hajj Umrah dua guide Urdu Hindi",
 "Islamic baby name meaning Urdu","Islamic dua morning evening azkar",
 "Quran memorization children hifz","Arabic Urdu Hindi translation learning",
 # World useful
 "AI image generator photo tool","AI writing assistant tool",
 "free video editor mobile app","photo background remover online tool",
 "English speaking practice tips","interview job preparation tips",
 "resume CV format job","online course certificate learning",
 "healthy food diet chart","home workout exercise beginner",
 "smartphone camera photography tips","laptop computer buying guide",
 "electric vehicle charging station","solar inverter battery home",
 "travel packing tips flight","hotel booking cheap tips",
]
TOPICS["hi"] += ["लखनऊ कानपुर आगरा वाराणसी शहर","जयपुर जोधपुर उदयपुर शहर",
 "पटना इंदौर भोपाल सूरत शहर","भारत सरकारी नौकरी भर्ती परीक्षा",
 "भारत किसान फसल खेती","भारत अस्पताल दवाई इलाज",
 "भारत शादी मेहंदी त्योहार","भारत मोबाइल रिचार्ज इंटरनेट",
 "भारत यात्रा पहाड़ समुद्र","भारत क्रिकेट फुटबॉल खिलाड़ी"]
TOPICS["ur"] += ["کراچی لاہور اسلام آباد شہر","پاکستان سرکاری نوکری امتحان",
 "پاکستان کسان فصل کھیتی","پاکستان ہسپتال دوائی علاج",
 "پاکستان شادی مہندی تہوار","اسلامی دعا صبح شام اذکار"]
TOPICS["ar"] += ["الرياض جدة الدمام السعودية مدينة","السعودية تعليم جامعة مدرسة",
 "السعودية مستشفى تأمين صحي","السعودية سفر سياحة فندق",
 "دعاء الصباح والمساء أذكار","أسماء أطفال إسلامية معنى"]

# Batch 2026-12-27: India sabse zyada, phir Pakistan, Saudi/Arab, World
TOPICS["en"] += [
 # India: sheher/ilaqa, sarkari, padhai, health, safar, kaam
 "Lok Sabha constituency Uttar Pradesh","Lok Sabha constituency Maharashtra",
 "Lok Sabha constituency Bihar","Lok Sabha constituency West Bengal",
 "assembly constituency Uttar Pradesh","assembly constituency Rajasthan",
 "assembly constituency Madhya Pradesh","assembly constituency Tamil Nadu",
 "tehsil taluka Uttar Pradesh India","tehsil Maharashtra India district",
 "subdivision Bihar India district","municipal corporation India city council",
 "cantonment board India town","census town India population",
 "district headquarters India town","block panchayat samiti India",
 "Indian fort Rajasthan hill fort","Indian fort Maharashtra Sahyadri",
 "Indian palace Rajasthan heritage","Indian temple Tamil Nadu gopuram",
 "Indian temple Kerala festival","Indian mosque Uttar Pradesh history",
 "Indian dargah shrine pilgrimage","Indian gurudwara Punjab history",
 "university Uttar Pradesh Lucknow Kanpur","university Maharashtra Pune Mumbai",
 "university Bihar Patna college","university Rajasthan Jaipur college",
 "medical college Uttar Pradesh hospital","medical college Maharashtra hospital",
 "engineering college Karnataka Bengaluru","polytechnic college India diploma",
 "railway station Lucknow division India","railway station Mumbai division India",
 "railway station Howrah division India","railway junction India station",
 "national highway Uttar Pradesh India","expressway Maharashtra India project",
 "dam reservoir Maharashtra India","dam reservoir Madhya Pradesh India",
 "hydroelectric power plant India dam","thermal power plant India coal",
 "solar park India Rajasthan Gujarat","wind farm India Tamil Nadu",
 "iron ore mine India steel plant","coal mine India Jharkhand Chhattisgarh",
 "textile mill India Gujarat Maharashtra","sugar mill India Uttar Pradesh",
 "dairy cooperative India Gujarat milk","fishing harbour India Kerala coast",
 "tea garden Assam India estate","coffee estate Karnataka India",
 "spice plantation Kerala India","mango orchard India Uttar Pradesh",
 "Indian wedding ceremony ritual region","Indian baby name meaning Hindu Muslim",
 "Indian school board result exam","Indian competitive exam syllabus preparation",
 "Indian government job vacancy recruitment","Indian bank exam clerk officer",
 "Indian railway recruitment exam job","Indian police recruitment constable exam",
 "Indian army recruitment rally job","Indian nursing exam admission",
 # Pakistan
 "tehsil Punjab Pakistan district","tehsil Sindh Pakistan district",
 "union council Pakistan village","cantonment Pakistan city board",
 "university Punjab Pakistan Lahore","medical college Pakistan hospital",
 "railway station Pakistan junction","dam reservoir Pakistan river",
 "textile mill Pakistan Faisalabad","sugar mill Pakistan Punjab",
 "Pakistan government job vacancy exam","Pakistan board exam result",
 "fort Pakistan Punjab Sindh heritage","mosque shrine Pakistan pilgrimage",
 # Saudi / Arab / Islam
 "governorate Saudi Arabia province city","municipality Saudi Arabia city services",
 "university Saudi Arabia admission scholarship","hospital Saudi Arabia Riyadh Jeddah",
 "airport Saudi Arabia domestic flight","port Saudi Arabia Red Sea Gulf",
 "industrial city Saudi Arabia Jubail Yanbu","oasis Saudi Arabia Al Ahsa",
 "heritage village Saudi Arabia tourism","Islamic history caliphate empire",
 # World useful
 "AI chatbot assistant tool comparison","free online PDF editor tool",
 "video editing app Android creator","photo editor app portrait filter",
 "English grammar tense exercise learning","spoken English conversation practice",
 "job interview question answer preparation","freelance work online earning skill",
 "mobile photography camera setting tips","healthy diet weight loss meal",
 "home exercise workout beginner fitness","travel visa application guide country",
]
TOPICS["hi"] += ["उत्तर प्रदेश तहसील जिला शहर","महाराष्ट्र तालुका जिला शहर",
 "भारत किला महल पर्यटन","भारत बांध जलाशय नदी","भारत विश्वविद्यालय प्रवेश परीक्षा",
 "भारत सरकारी नौकरी भर्ती परीक्षा तैयारी"]
TOPICS["ur"] += ["پنجاب پاکستان تحصیل ضلع","پاکستان قلعہ ورثہ شہر",
 "پاکستان سرکاری نوکری امتحان تیاری"]
TOPICS["ar"] += ["محافظة السعودية مدينة منطقة","جامعة السعودية قبول منحة",
 "مستشفى السعودية الرياض جدة"]

# Batch 2026-12-29: India sabse zyada, phir Pakistan, Saudi/Arab, World
TOPICS["en"] += [
 # India: nadi, rail line, park, school, hospital, airport, bandargah, khana, kaam
 "river tributary Uttar Pradesh Ganga basin","river tributary Maharashtra Godavari basin",
 "river tributary Bihar Gandak Kosi","river tributary West Bengal Hooghly",
 "railway line Uttar Pradesh branch line","railway line Maharashtra Konkan",
 "railway line Bihar Jharkhand route","railway line Rajasthan desert route",
 "national park Assam Kaziranga Manas","national park Madhya Pradesh tiger reserve",
 "national park Uttarakhand Jim Corbett","wildlife sanctuary Kerala bird sanctuary",
 "Kendriya Vidyalaya school India region","Jawahar Navodaya Vidyalaya India district",
 "Industrial Training Institute ITI India trade","district hospital India Uttar Pradesh",
 "district hospital India Maharashtra","community health centre India rural",
 "regional airport UDAN India route","port Gujarat Kandla Mundra harbour",
 "port Tamil Nadu Chennai Ennore harbour","inland waterway India river cargo",
 "Indian breakfast dish region idli poha","Indian thali meal region cuisine",
 "Indian pickle chutney recipe region","Indian street snack chaat region",
 "Indian handloom saree weaving region","Indian handicraft GI tag product",
 "Indian GI tag food product region","Indian toy craft wood region",
 "Indian folk song region language","Indian folk theatre region form",
 "Indian harvest festival region Pongal Bihu","Indian new year festival region",
 "Indian monsoon crop kharif rabi season","Indian irrigation canal project region",
 "Indian groundwater well borewell farming","Indian soil type region agriculture",
 "Indian weather station cyclone coast","Indian flood drought region history",
 "Indian earthquake zone region safety","Indian landslide hill region road",
 "Indian bus depot transport corporation city","Indian metro station line city",
 "Indian smart city mission project","Indian municipal water supply city",
 "Indian waste management city project","Indian solar rooftop scheme home",
 "Indian electric bus city transport","Indian CNG PNG gas city supply",
 "Indian LPG Ujjwala scheme household","Indian digital payment UPI merchant",
 "Indian post office branch PIN code region","Indian telephone STD code city",
 "Indian vehicle registration RTO code district","Indian district pin code area",
 # Pakistan
 "river tributary Pakistan Indus basin","railway line Pakistan branch route",
 "national park Pakistan mountain wildlife","district hospital Pakistan Punjab",
 "handicraft Pakistan Sindh Balochistan craft","GI tag Pakistan product region",
 "folk song Pakistan region language","harvest festival Pakistan region",
 "irrigation canal Pakistan Punjab Sindh","metro bus station Pakistan city",
 # Saudi / Arab / Islam
 "wadi valley Saudi Arabia region","national park Saudi Arabia wildlife reserve",
 "district hospital Saudi Arabia region","handicraft Saudi Arabia heritage craft",
 "folk dance Saudi Arabia region","date palm farming Saudi Arabia oasis",
 "desert festival Saudi Arabia region","coastal city Saudi Arabia Red Sea",
 "Islamic architecture dome minaret history","Arabic calligraphy art history",
 # World useful
 "AI voice generator tool creator","AI resume builder job tool",
 "free background music video creator","online typing practice speed test",
 "maths percentage shortcut exam tips","science experiment school project",
 "first aid emergency treatment guide","blood pressure sugar health check",
 "sleep hygiene healthy routine tips","budget monthly saving money tips",
]
TOPICS["hi"] += ["भारत नदी सहायक नदी घाटी","भारत रेलवे लाइन शाखा मार्ग",
 "भारत राष्ट्रीय उद्यान वन्यजीव अभयारण्य","भारत जीआई टैग उत्पाद हस्तशिल्प",
 "भारत लोकगीत लोक नाटक क्षेत्र","भारत फसल खरीफ रबी मौसम"]
TOPICS["ur"] += ["پاکستان دریا معاون ندی","پاکستان قومی پارک جنگلی حیات",
 "پاکستان دستکاری ثقافت علاقہ"]
TOPICS["ar"] += ["وادي السعودية منطقة طبيعة","محمية السعودية حياة برية",
 "حرف يدوية السعودية تراث"]

# Batch 2026-12-31: India sabse zyada, phir Pakistan, Saudi/Arab, World
TOPICS["en"] += [
 # India: sheher/rajya hisab se kaam ki jagah, padhai, safar, khana, khel
 "hill station Himachal Pradesh town tourism","hill station Uttarakhand town tourism",
 "hill station Kerala Munnar Wayanad tourism","beach Goa Maharashtra Karnataka coast tourism",
 "waterfall Karnataka Kerala Maharashtra tourism","fort Rajasthan Madhya Pradesh heritage tourism",
 "temple Tamil Nadu Karnataka architecture pilgrimage","mosque Uttar Pradesh Delhi architecture history",
 "university Delhi Mumbai Kolkata Chennai city","medical college Maharashtra Karnataka Tamil Nadu",
 "engineering institute Pune Bengaluru Hyderabad Chennai","hospital Delhi Mumbai Bengaluru Hyderabad speciality",
 "airport Uttar Pradesh Bihar Assam regional route","railway division zone India headquarters city",
 "metro rail Delhi Mumbai Bengaluru Hyderabad line","expressway Uttar Pradesh Maharashtra Gujarat project",
 "bridge river India longest road bridge","tunnel highway India mountain road project",
 "dam reservoir Gujarat Maharashtra Karnataka irrigation","crop Punjab Haryana wheat rice farming",
 "crop Maharashtra cotton sugarcane farming","spice Kerala Karnataka plantation export",
 "tea garden Assam Darjeeling plantation","coffee plantation Karnataka Kerala Coorg",
 "IT park Bengaluru Hyderabad Pune Chennai company","startup India fintech edtech healthtech founder",
 "cricketer Uttar Pradesh Mumbai Delhi state team","football club Kolkata Kerala Goa India",
 "film industry Telugu Tamil Malayalam Kannada cinema","singer Hindi Punjabi Bengali song artist",
 "author Hindi Urdu Bengali novel writer","recipe paneer chicken egg curry home cooking",
 "recipe dosa paratha biryani regional cooking","sweet Bengal Gujarat Punjab mithai recipe",
 "festival Durga Puja Ganesh Chaturthi Onam Pongal celebration","dance Kathak Bharatanatyam Kuchipudi Odissi form",
 "yoga asana health benefit practice","ayurveda herb medicine treatment India",
 "exam UPSC SSC banking railway preparation syllabus","scholarship India student minority merit scheme",
 "government scheme women farmer student India benefit","bank account savings loan interest India guide",
 "mutual fund SIP investment India beginner guide","income tax slab deduction India salary guide",
 "passport visa travel India document guide","driving licence vehicle registration India process",
 # Pakistan
 "hill station Pakistan Murree Naran tourism","beach Karachi Gwadar Pakistan coast tourism",
 "fort Lahore Multan Pakistan heritage","university Karachi Lahore Islamabad Pakistan admission",
 "hospital Karachi Lahore Islamabad Pakistan speciality","airport Pakistan Karachi Lahore Islamabad route",
 "cricketer Pakistan Punjab Sindh team","film drama Pakistan actor actress industry",
 "singer Pakistan Urdu Punjabi song artist","recipe biryani karahi kebab Pakistan cooking",
 "crop Pakistan wheat cotton rice farming","bank loan account Pakistan finance guide",
 "exam Pakistan board matric intermediate preparation","government scheme Pakistan Ehsaas Benazir benefit",
 # Saudi / Arab / Islam
 "tourism Saudi Arabia AlUla Diriyah heritage","beach Jeddah Yanbu Saudi Arabia Red Sea",
 "university Saudi Arabia Riyadh Jeddah Dammam admission","hospital Saudi Arabia Riyadh Jeddah speciality",
 "airport Saudi Arabia Riyadh Jeddah Dammam route","football club Saudi Arabia Riyadh Jeddah player",
 "food Saudi Arabia kabsa mandi recipe","date fruit Saudi Arabia variety health",
 "visa iqama Saudi Arabia work family guide","Hajj Umrah Makkah Madinah travel guide",
 "Ramadan fasting health dua guide","Arabic learning vocabulary daily conversation",
 # World useful
 "AI image generator photo editing tool","AI video generator creator tool free",
 "video editing app mobile creator tutorial","photo editing background remove tool",
 "English grammar tense sentence practice","spoken English daily conversation practice",
 "maths multiplication division shortcut practice","science human body organ function lesson",
 "health fever cough cold home care","health stomach pain acidity treatment guide",
 "money saving budget family expense tips","online job freelancing skill earning guide",
 "resume CV job interview preparation tips","computer shortcut keyboard typing practice",
 "smartphone battery camera setting tips","internet safety password privacy guide",
]
TOPICS["hi"] += ["भारत पहाड़ी पर्यटन शहर","भारत झरना समुद्र तट पर्यटन","भारत किला मंदिर पर्यटन",
 "भारत परीक्षा तैयारी पाठ्यक्रम","भारत योजना छात्र किसान महिला","हिंदी व्याकरण वाक्य अभ्यास"]
TOPICS["ur"] += ["پاکستان پہاڑی سیاحت شہر","پاکستان قلعہ ورثہ سیاحت","پاکستان امتحان تیاری نصاب",
 "اردو گرامر جملہ مشق"]
TOPICS["ar"] += ["سياحة السعودية العلا الدرعية","شاطئ جدة ينبع السعودية","جامعة السعودية قبول دراسة",
 "طعام السعودية كبسة مندي وصفة"]

# Batch 2027-01-01: India sabse zyada, phir Pakistan, Saudi/Arab, World
TOPICS["en"] += [
 # India: zila/tehsil, school, hospital, safar, khana, khel, kaam
 "tehsil block Uttar Pradesh district administration","taluka Maharashtra district administration town",
 "subdivision Bihar district town administration","mandal Andhra Pradesh Telangana district town",
 "government school India district education officer","private school India CBSE ICSE board city",
 "ITI polytechnic diploma India admission trade","nursing paramedical college India admission course",
 "pharmacy college India BPharm DPharm admission","law college India LLB admission university",
 "agriculture college India BSc agriculture admission","veterinary college India animal hospital",
 "district court India judge advocate case","high court India bench city judge",
 "police commissionerate India city officer","fire station India city emergency service",
 "bus stand India city transport route","truck terminal India highway logistics hub",
 "cold storage India agriculture warehouse","mandi market India agriculture produce trade",
 "dairy plant India milk cooperative federation","sugar mill India cooperative factory district",
 "cotton mill India textile factory city","jute mill West Bengal industry worker",
 "steel plant India SAIL factory township","cement plant India factory district industry",
 "power plant India thermal hydro solar station","wind farm India renewable energy project",
 "solar park India Gujarat Rajasthan project","hydroelectric project India Himalaya river",
 "tribal village India culture festival craft","fishing village India coast boat harbour",
 "pottery village India clay craft artisan","weaving village India handloom artisan cluster",
 "mango variety India Alphonso Dasheri Langra","banana variety India fruit farming region",
 "vegetable market India wholesale mandi price","fruit market India wholesale trade city",
 "spice market India wholesale trade Delhi","grain market India wheat rice trade",
 "cricket academy India coaching ground city","football academy India youth training club",
 "kabaddi team India Pro Kabaddi player","kho kho India traditional sport player",
 "wrestling akhara India pehelwan training","boxing academy India coach player medal",
 "badminton academy India Hyderabad Bengaluru player","table tennis India player championship",
 "chess tournament India grandmaster championship","marathon race India city running event",
 "film studio India Mumbai Hyderabad Chennai production","television channel India Hindi news entertainment",
 "radio station India FM city frequency","newspaper India Hindi English daily edition",
 # Pakistan
 "tehsil Pakistan Punjab district administration","union council Pakistan village administration",
 "government school Pakistan district education","college Pakistan intermediate admission board",
 "district court Pakistan judge advocate","mandi market Pakistan agriculture produce",
 "dairy plant Pakistan milk company","sugar mill Pakistan factory district",
 "textile mill Pakistan Faisalabad industry","power plant Pakistan thermal hydro station",
 "fishing village Pakistan Sindh coast","mango variety Pakistan Sindh Punjab fruit",
 "cricket academy Pakistan Lahore Karachi","television channel Pakistan Urdu news drama",
 # Saudi / Arab / Islam
 "governorate Saudi Arabia province city administration","municipality Saudi Arabia city service",
 "government school Saudi Arabia education district","technical college Saudi Arabia TVTC admission",
 "industrial city Saudi Arabia Jubail Yanbu factory","logistics hub Saudi Arabia port warehouse",
 "date market Saudi Arabia Madinah Qassim trade","camel festival Saudi Arabia heritage event",
 "falconry Saudi Arabia heritage tradition","pearl diving Saudi Arabia Gulf history",
 "oasis Saudi Arabia AlAhsa AlUla farming","volcano lava field Saudi Arabia Harrat geology",
 # World useful
 "AI writing assistant tool student creator","AI translation tool language learning app",
 "free online course certificate skill learning","coding bootcamp programming career job",
 "data science machine learning career course","digital marketing social media job skill",
 "graphic design logo poster creator tool","video thumbnail title YouTube creator tips",
 "mobile photography portrait lighting tips","home cooking budget meal weekly plan",
 "baby care feeding sleep health guide","elderly care health exercise home guide",
 "dental health tooth pain treatment care","eye health vision test glasses care",
 "back pain posture exercise treatment guide","allergy asthma breathing health treatment",
]
TOPICS["hi"] += ["भारत तहसील ब्लॉक जिला प्रशासन","भारत सरकारी स्कूल जिला शिक्षा",
 "भारत आईटीआई पॉलिटेक्निक प्रवेश व्यापार","भारत जिला न्यायालय न्यायाधीश",
 "भारत मंडी बाजार कृषि व्यापार","भारत आम केला फल खेती किस्म"]
TOPICS["ur"] += ["پاکستان تحصیل یونین کونسل انتظامیہ","پاکستان سرکاری اسکول ضلع تعلیم",
 "پاکستان منڈی بازار زراعت تجارت","پاکستان آم پھل کاشت قسم"]
TOPICS["ar"] += ["محافظة السعودية بلدية خدمة مدينة","كلية تقنية السعودية قبول تدريب",
 "مدينة صناعية السعودية الجبيل ينبع","مهرجان الإبل السعودية تراث"]


# Batch 2027-01-02: India sabse zyada, phir Pakistan, Saudi/Arab, World
# (Wikipedia 429 ke kaaran ye topics agle run me chalenge)
TOPICS["en"] += [
 # India: padhai, jobs, sarkari, health, paisa, khana, safar, tech, cricket
 "open school India NIOS admission exam","skill university India vocational course admission",
 "medical entrance NEET counselling India college","engineering entrance JEE counselling India college",
 "civil services UPSC mains interview India preparation","state PSC exam India syllabus preparation",
 "banking exam IBPS SBI India preparation","railway exam RRB NTPC India preparation",
 "defence exam NDA CDS India preparation","teaching exam CTET TET India preparation",
 "scholarship India minority OBC SC ST student","education loan India student bank scheme",
 "health scheme India state government hospital","cancer hospital India treatment centre city",
 "heart hospital India cardiology centre","kidney dialysis centre India hospital",
 "maternity hospital India mother child care","mental health hospital India counselling centre",
 "blood bank India donation centre city","ambulance service India emergency helpline",
 "digital payment UPI India merchant shop","microfinance loan India self help group women",
 "small business loan India MSME scheme","export business India trade promotion council",
 "handicraft export India artisan cluster","organic farming India certification market",
 "millet farming India ragi jowar bajra","spice farming India turmeric chilli ginger",
 "tea garden Assam India worker estate","coffee estate Karnataka Kerala India plantation",
 "rubber plantation Kerala India farming","coconut farming Kerala Tamil Nadu India",
 "highway dhaba India food stop travel","railway station food plaza India catering",
 "airport lounge India terminal facility","metro station India city route map",
 "cricket stadium India floodlight pitch curator","football stadium India ISL club ground",
 "hockey stadium India turf tournament","athletics stadium India track championship",
 "swimming pool India coaching academy city","gym fitness centre India trainer workout",
 "yoga centre India meditation retreat","ayurveda hospital India panchakarma treatment",
 "film festival India cinema award jury","music festival India concert artist performance",
 "book fair India publisher author event","science exhibition India student innovation",
 "startup incubator India university innovation","coding school India programming student course",
 "AI research lab India institute technology","space research centre India ISRO facility",
 # Pakistan
 "open university Pakistan AIOU admission","medical entrance MDCAT Pakistan preparation",
 "engineering entrance ECAT Pakistan university","civil services CSS Pakistan preparation exam",
 "scholarship Pakistan student HEC scheme","education loan Pakistan student bank",
 "cancer hospital Pakistan treatment centre","heart hospital Pakistan cardiology centre",
 "blood bank Pakistan donation centre","microfinance loan Pakistan small business",
 "handicraft export Pakistan artisan","organic farming Pakistan certification",
 "tea coffee Pakistan food market","cricket stadium Pakistan pitch floodlight",
 "film festival Pakistan cinema award","startup incubator Pakistan university",
 # Saudi / Arab / Islam
 "scholarship Saudi Arabia university student","medical college Saudi Arabia admission",
 "engineering college Saudi Arabia admission","technical training Saudi Arabia institute",
 "health insurance Saudi Arabia expat worker","blood donation Saudi Arabia hospital centre",
 "small business loan Saudi Arabia Monshaat","date farming Saudi Arabia oasis irrigation",
 "coffee culture Saudi Arabia qahwa tradition","football academy Saudi Arabia youth club",
 "film festival Saudi Arabia Red Sea cinema","AI research Saudi Arabia university centre",
 # World useful
 "online exam preparation study timetable student","memory improvement study technique student",
 "public speaking confidence presentation skill","job interview English answer preparation",
 "freelancing client proposal writing skill","social media marketing small business guide",
 "photo editing mobile app tutorial creator","podcast recording editing beginner guide",
 "healthy snack recipe children lunchbox","vegetarian protein diet meal plan",
 "walking exercise weight loss daily routine","sleep improvement night routine health",
]
TOPICS["hi"] += ["भारत खुला विद्यालय प्रवेश परीक्षा","भारत चिकित्सा प्रवेश काउंसलिंग कॉलेज",
 "भारत छात्रवृत्ति छात्र योजना","भारत कैंसर अस्पताल उपचार केंद्र",
 "भारत डिजिटल भुगतान दुकान व्यापारी","भारत जैविक खेती प्रमाणन बाजार"]
TOPICS["ur"] += ["پاکستان کھلی یونیورسٹی داخلہ","پاکستان طبی داخلہ تیاری امتحان",
 "پاکستان وظیفہ طالب علم اسکیم","پاکستان کینسر ہسپتال علاج مرکز"]
TOPICS["ar"] += ["منحة السعودية جامعة طالب","كلية طب السعودية قبول دراسة",
 "تأمين صحي السعودية عامل مقيم","مهرجان فيلم السعودية سينما"]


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
# Redis band ho to backup/live wale page dobara static me na judein
import os
if os.path.exists("backup/all-pages.jsonl"):
    with open("backup/all-pages.jsonl",encoding="utf-8") as f:
        for line in f:
            try: seen.add(json.loads(line)["url"])
            except Exception: pass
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
