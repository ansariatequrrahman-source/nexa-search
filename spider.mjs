// spider.mjs — Deep Sitemap + Page Metadata Crawler for NEXA SEARCH (Node 18+)
// Adapted from user's piece: real sitemap URLs (from each site's robots.txt),
// real ingest endpoint, dedupe vs static index.jsonl (no re-add), blocklist for
// pirated/betting/modded, robots.txt respect, rate limit, India-weighted.
// Usage: node spider.mjs [--max 150] [--dry-run]
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const INGEST_URL = "https://nexa-search-zeta.vercel.app/ingest";
const UA = "NexaSpider/1.0 (+https://nexa-search-zeta.vercel.app)";
const args = process.argv.slice(2);
const MAX = Number(args[args.indexOf("--max") + 1]) || 150;
const DRY = args.includes("--dry-run");
const CONCURRENCY = 5;

// weight = share of run; India largest among named countries.
const SITEMAPS = [
  { url: "https://indianexpress.com/news-sitemap.xml", country: "india", weight: 3 },
  { url: "https://www.hindustantimes.com/sitemap/today.xml", country: "india", weight: 3 },
  { url: "https://www.thehindu.com/sitemap/update/all.xml", country: "india", weight: 2 },
  { url: "https://www.jagran.com/news-sitemap.xml", country: "india", weight: 2 },
  { url: "https://www.dawn.com/feeds/sitemap", country: "pakistan", weight: 2 },
  { url: "https://www.arabnews.com/news-sitemap.xml", country: "saudi", weight: 2 },
  { url: "https://www.bbc.com/sitemap.xml", country: "world", weight: 2 },
  { url: "https://techcrunch.com/news-sitemap.xml", country: "world", weight: 1 },
  { url: "https://www.theverge.com/sitemaps/google_news", country: "world", weight: 1 },
];

const BLOCK = /torrent|pirat|betting|casino|1xbet|dream11|fantasy.*(money|win)|mod[- ]?apk|cracked|hack[- ]?apk|free[- ]?fire.*hack/i;

function normalizeUrl(raw) {
  try {
    const u = new URL(raw.trim().replace(/&amp;/g, "&"));
    if (!["http:", "https:"].includes(u.protocol)) return null;
    u.hash = "";
    ["utm_source","utm_medium","utm_campaign","utm_term","utm_content","ref","fbclid"]
      .forEach(p => u.searchParams.delete(p));
    u.hostname = u.hostname.replace(/^www\./, "");
    return u.toString().replace(/\/+$/, "");
  } catch { return null; }
}
const keyOf = u => (normalizeUrl(u) || u).toLowerCase();

// existing static index URLs -> never re-add
const here = path.dirname(fileURLToPath(import.meta.url));
const existing = new Set();
try {
  for (const line of fs.readFileSync(path.join(here, "index.jsonl"), "utf8").split("\n")) {
    if (!line.trim()) continue;
    try { existing.add(keyOf(JSON.parse(line).url)); } catch {}
  }
} catch {}

// robots.txt (simple Disallow prefix check for * and our UA)
const robotsCache = new Map();
async function robotsAllow(url) {
  const u = new URL(url);
  if (!robotsCache.has(u.origin)) {
    let rules = [];
    try {
      const r = await fetch(u.origin + "/robots.txt", { headers: { "User-Agent": UA } });
      if (r.ok) {
        let applies = false;
        for (const line of (await r.text()).split("\n")) {
          const m = line.match(/^\s*(user-agent|disallow)\s*:\s*(.*)$/i);
          if (!m) continue;
          if (m[1].toLowerCase() === "user-agent")
            applies = ["*", "nexaspider", "nexabot"].includes(m[2].trim().toLowerCase());
          else if (applies && m[2].trim()) rules.push(m[2].trim());
        }
      }
    } catch {}
    robotsCache.set(u.origin, rules);
  }
  return !robotsCache.get(u.origin).some(d => d !== "/" ? u.pathname.startsWith(d) : true);
}

async function fetchText(url, ms = 8000) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), ms);
  try {
    const r = await fetch(url, { signal: ctrl.signal, headers: { "User-Agent": UA } });
    if (!r.ok) return null;
    return { text: await r.text(), type: r.headers.get("content-type") || "" };
  } catch { return null; } finally { clearTimeout(t); }
}

async function extractSitemapUrls(sitemapUrl, cap, depth = 0, out = []) {
  if (depth > 2 || out.length >= cap) return out;
  const got = await fetchText(sitemapUrl, 12000);
  if (!got) return out;
  const locs = [...got.text.matchAll(/<loc[^>]*>([\s\S]*?)<\/loc>/gi)].map(m => m[1].trim());
  if (got.text.includes("<sitemapindex")) {
    for (const child of locs.slice(0, 5)) {
      if (out.length >= cap) break;
      await extractSitemapUrls(child, cap, depth + 1, out);
    }
    return out;
  }
  // spread sample across the sitemap for section variety
  const clean = locs.map(normalizeUrl).filter(Boolean);
  const step = Math.max(1, Math.floor(clean.length / Math.max(1, cap * 3)));
  for (let i = 0; i < clean.length && out.length < cap * 3; i += step) out.push(clean[i]);
  return out;
}

const decode = s => s.replace(/&amp;/g,"&").replace(/&lt;/g,"<").replace(/&gt;/g,">")
  .replace(/&quot;/g,'"').replace(/&#39;|&apos;/g,"'").replace(/<[^>]*>/g,"")
  .replace(/\s+/g," ").trim();

async function scrapePageMeta(url) {
  if (!(await robotsAllow(url))) return { skip: "robots" };
  const got = await fetchText(url, 6000);
  if (!got || !got.type.includes("text/html")) return { skip: "fetch" };
  const html = got.text.slice(0, 120_000);
  const title = decode(((html.match(/<title[^>]*>([\s\S]*?)<\/title>/i) || [])[1] || ""));
  const desc = decode(
    (html.match(/<meta[^>]+name=["']description["'][^>]+content=["']([^"']+)["']/i) || [])[1] ||
    (html.match(/<meta[^>]+content=["']([^"']+)["'][^>]+name=["']description["']/i) || [])[1] ||
    (html.match(/<meta[^>]+property=["']og:description["'][^>]+content=["']([^"']+)["']/i) || [])[1] || "");
  if (title.length < 6 || /404|not found|access denied|just a moment|captcha/i.test(title))
    return { skip: "badtitle" };
  return { item: { title: title.slice(0, 140), url, snippet: (desc || title).slice(0, 220) } };
}

async function runSpider() {
  const totalWeight = SITEMAPS.reduce((a, s) => a + s.weight, 0);
  const seen = new Set(); const candidates = [];
  let skippedExisting = 0, refused = 0;
  for (const sm of SITEMAPS) {
    const cap = Math.max(5, Math.round(MAX * sm.weight / totalWeight));
    const urls = await extractSitemapUrls(sm.url, cap);
    let taken = 0;
    for (const u of urls) {
      if (taken >= cap) break;
      const k = keyOf(u);
      if (seen.has(k)) continue;
      seen.add(k);
      if (existing.has(k)) { skippedExisting++; continue; }
      if (BLOCK.test(u)) { refused++; continue; }
      candidates.push(u); taken++;
    }
    console.log(`${sm.country} ${sm.url} -> candidates ${taken}/${cap}`);
  }
  console.log(`Discovered ${candidates.length} candidate URLs (skipped existing ${skippedExisting}, refused ${refused})`);

  const scraped = []; const skips = {};
  for (let i = 0; i < candidates.length; i += CONCURRENCY) {
    const results = await Promise.all(candidates.slice(i, i + CONCURRENCY).map(scrapePageMeta));
    for (const r of results) {
      if (r.item) {
        if (BLOCK.test(r.item.title + " " + r.item.url)) { refused++; continue; }
        scraped.push(r.item);
      } else skips[r.skip] = (skips[r.skip] || 0) + 1;
    }
    await new Promise(r => setTimeout(r, 200)); // rate limit
  }
  console.log(`Scraped ${scraped.length}, skips ${JSON.stringify(skips)}`);
  if (DRY) { console.log(JSON.stringify(scraped.slice(0, 3), null, 1)); return; }

  let added = 0, lastTotal = null;
  for (let i = 0; i < scraped.length; i += 25) {
    try {
      const r = await fetch(INGEST_URL, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items: scraped.slice(i, i + 25) }),
      });
      const j = await r.json();
      added += j.added || 0; lastTotal = j.indexed_pages ?? lastTotal;
      console.log(`ingest batch ${i / 25 + 1}: added ${j.added} total ${j.indexed_pages}`);
    } catch (e) { console.log("ingest fail", e.message); }
  }
  console.log(JSON.stringify({ submitted: scraped.length, added, skippedExisting, refused, skips, total: lastTotal }));
}
runSpider();
