# NEXA SEARCH ko free online lagana

Server ko internet par lagane se Nexa Browser aur website dono
tumhare apne index se search kar sakenge. Sabse acha free option
**Hugging Face Spaces** hai (free CPU server, Docker support).

## Steps (sirf ek baar, ~10 minute)

1. https://huggingface.co par free account banao (email se).
2. Upar **New Space** dabao.
   - Space name: `nexa-search`
   - License: jo marzi
   - SDK: **Docker** chuno, template **Blank**
   - Hardware: **CPU basic (free)**
3. Space ban jaye to **Files** tab me ye files upload karo:
   - `Dockerfile`
   - `app.py`
   - `crawler.py`
   - `urls.txt`
   - `index.jsonl`
   - `requirements.txt`
4. Space khud build hoga (5-10 minute). Phir tumhara server
   is address par chalega:
   `https://<tumhara-username>-nexa-search.hf.space/search?q=pakistan+cricket`
5. Ye address mujhe bhej do — main Nexa Browser aur website ko
   tumhare apne server se jod dunga.

## Notes

- Free Space kuch der use na ho to so jata hai; pehli search par
  30-60 second me jaag jata hai. Users badhne par paid server
  ($5-20/month) par le jayenge — paisa ads se aayega, pehle nahi.
- Index bada karna ho to nayi `index.jsonl` upload kar do,
  Space khud restart ho jayega.
