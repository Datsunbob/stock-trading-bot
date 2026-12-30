"""Published articles as news: GDELT's minute-by-minute article list since 2020. Each article carries the minute GDELT first
saw it, which is also when a live bot reading the same free list could have known it."""
import asyncio
import gzip
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from multiprocessing import get_context

import httpx
import orjson

from ..catalyst import _SUFFIX, _plain, read_headline
from ..config import NY

LIST = "https://storage.googleapis.com/data.gdeltproject.org/gdeltv3/gal/{:%Y%m%d%H%M}00.gal.json.gz"
FIRST = date(2020, 1, 2)
HOURS = (6, 20)      # New York
LATENCY = 300        # the list appears a few minutes after its minute
SOURCES = {"prnewswire.com": "PR Newswire", "globenewswire.com": "GlobeNewswire", "businesswire.com": "Business Wire", "accesswire.com": "Accesswire", "accessnewswire.com": "Accesswire", "newsfilecorp.com": "Newsfile",
           "reuters.com": "Reuters", "cnbc.com": "CNBC", "bloomberg.com": "Bloomberg", "wsj.com": "Wall Street Journal", "ft.com": "Financial Times", "marketwatch.com": "MarketWatch", "barrons.com": "Barron's", "investors.com": "Investor's Business Daily",
           "finance.yahoo.com": "Yahoo Finance", "benzinga.com": "Benzinga", "seekingalpha.com": "Seeking Alpha", "fool.com": "Motley Fool", "investing.com": "Investing.com", "zacks.com": "Zacks", "thestreet.com": "TheStreet", "businessinsider.com": "Business Insider",
           "markets.businessinsider.com": "Business Insider", "nasdaq.com": "Nasdaq.com", "investorplace.com": "InvestorPlace", "streetinsider.com": "StreetInsider", "marketbeat.com": "MarketBeat", "forbes.com": "Forbes", "fiercebiotech.com": "Fierce Biotech",
           "fiercepharma.com": "Fierce Pharma", "techcrunch.com": "TechCrunch", "theverge.com": "The Verge", "tipranks.com": "TipRanks", "defenseworld.net": "Defense World", "apnews.com": "AP", "axios.com": "Axios", "cnn.com": "CNN", "foxbusiness.com": "Fox Business", "electrek.co": "Electrek", "oilprice.com": "OilPrice", "statnews.com": "STAT"}
_DOMAIN = re.compile(rb'"domain":\s*"(?:www\.)?(' + "|".join(re.escape(d) for d in SOURCES).encode() + rb')"')
WIRES = {"PR Newswire", "GlobeNewswire", "Business Wire", "Accesswire", "Newsfile"}


def pick(blob: bytes) -> list:
    out = []
    for line in gzip.decompress(blob).splitlines():
        m = _DOMAIN.search(line)
        if m:
            r = orjson.loads(line)
            title = " ".join((r.get("title") or "").split())
            if len(title) >= 15 and (r.get("lang") or "en")[:2].lower() == "en":
                ts = datetime.fromisoformat(r["date"].replace("Z", "+00:00")).timestamp()
                out.append([int(ts), SOURCES[m[1].decode()], title[:220], (r.get("url") or "")[:300]])
    return out


def spread(days: list) -> list:
    """Every eighth day first, then the days between, so a partly finished download already covers every year evenly."""
    return [d for start in (0, 4, 2, 6, 1, 5, 3, 7) for d in days[start::8]]


def read_day(job) -> tuple:
    """One day's lists, in a process of its own: unpacking them is the slow part."""
    folder, d = job
    start = datetime(d.year, d.month, d.day, HOURS[0], tzinfo=NY).astimezone(timezone.utc)
    tally = defaultdict(int)
    with httpx.Client(timeout=30, limits=httpx.Limits(max_connections=16, max_keepalive_connections=16), headers={"User-Agent": "stock-paper-bots/1.0"}) as client:
        def one(m):
            for attempt in range(4):
                try:
                    r = client.get(LIST.format(start + timedelta(minutes=m)))
                    if r.status_code == 200:
                        tally["read"] += 1
                        return pick(r.content)
                    if r.status_code == 404:
                        tally["absent"] += 1
                        return []
                except (httpx.TransportError, gzip.BadGzipFile, EOFError):
                    pass
                time.sleep(2 * (attempt + 1))
            tally["failed"] += 1
            return []

        with ThreadPoolExecutor(16) as pool:
            rows = [r for part in pool.map(one, range(60 * (HOURS[1] - HOURS[0]))) for r in part]
    tmp = folder / f"{d}.tmp"
    with gzip.open(tmp, "wt") as f:
        json.dump({"files": tally["read"], "rows": rows}, f)
    tmp.replace(folder / f"{d}.json.gz")
    return d, dict(tally), len(rows)


async def collect(root):
    folder = root / "press2"
    folder.mkdir(exist_ok=True)
    today = datetime.now(NY).date()
    days = [FIRST + timedelta(days=n) for n in range((today - FIRST).days)]
    todo = [d for d in spread([d for d in days if d.weekday() < 5]) if not (folder / f"{d}.json.gz").exists()]
    workers = min(12, os.cpu_count() or 4)
    print(f"Press: {len(todo):,} days to read, {os.cpu_count()} processors", flush=True)
    began, loop = time.time(), asyncio.get_running_loop()
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        for n, job in enumerate(asyncio.as_completed([loop.run_in_executor(pool, read_day, (folder, d)) for d in todo]), 1):
            d, tally, rows = await job
            if n % 10 == 1:
                print(f"Press: {len(todo) - n:,} days to go, {(time.time() - began) / n:.0f} seconds a day; {d}: {tally}, {rows:,} articles", flush=True)


# undated old pages turn up in the list when they are first crawled, so a date in the address must match the day
_URL_DAY = re.compile(r"(20[12]\d)[/-]?([01]\d)[/-]?([0-3]\d)")


def is_old(url: str, ts: float) -> bool:
    m = _URL_DAY.search(url)
    if not m:
        return False
    try:
        return abs(ts - datetime(int(m[1]), int(m[2]), int(m[3]), 12, tzinfo=timezone.utc).timestamp()) > 2.5 * 86400
    except ValueError:
        return False


# ---------------------------------------------------------------- which company, and what kind of news

_WORDS = set("""target gap block visa apple shell ball host best key match snap square unity trade desk progress dream finders vital farms core natural focus universal discover ally chase crown range resources noble
    sprout sprouts five below old dominion ross nice open door life time planet fitness lucky strike box twist gen now service guess fox news progressive hope ford general national first american united international western southern eastern
    the new one two three pool enterprise simply good foods chart industries bloom energy sun run array paramount summit post gold royal carnival ventures southwest delta frontier alliance equity residential public storage extra space realty income
    world acceptance advance auto parts genuine core main street capital energy transfer power integrations clean harbors cars com expand coherent masterbrand method vista stride sonos driven dutch bros nu carters travelers travel leisure intuitive
    monster nov celebrity crane amber interface assured guaranty impact origin pacific premier insight flex upwork zoom okay repay remit pay safe toast rocket bill lemonade root hippo oscar health circle""".split())


def company_index(names: dict) -> dict:
    """{phrase: symbol} for names long or unusual enough to find in a headline. A phrase two companies share is dropped."""
    out, clash = {}, set()
    for s, name in names.items():
        words = _plain(re.split(r" (?:Common|Class|Ordinary|American Depos|Depos)", name)[0]).split()
        while words and words[0] == "the":
            words.pop(0)
        while len(words) > 1 and words[-1] in _SUFFIX:
            words.pop()
        if not words:
            continue
        keys = {" ".join(words)}
        if words[0] not in _WORDS and len(words[0]) >= 5:
            keys.add(words[0] if len(words) == 1 else " ".join(words[:2]))
        for k in keys:
            if len(k) < 4 or (k in _WORDS):
                continue
            if k in out and out[k] != s:
                clash.add(k)
            out.setdefault(k, s)
    for k in clash:
        rivals = [s for s, n in names.items() if _plain(n).startswith(k)]
        same = {_plain(names[s]).split(" class")[0].split(" common")[0] for s in rivals}
        if len(same) > 1:
            out.pop(k, None)
        else:
            out[k] = min(rivals, key=len) if rivals else out[k]
    return out


_TICKER = re.compile(r"\((?:NYSE|NASDAQ|Nasdaq|NasdaqGS|NYSE American|NYSEAMERICAN|AMEX)\s?:\s?([A-Z.]{1,5})\)")


_PAGE = re.compile(r"stock (price|quote)|quotes? (and|&) news|price today|live ticker|stock analysis & news|\bform [\d-]+\w*\b|market (size|report|is|to)\b.*(cagr|forecast|20[23]\d)|\bCAGR\b", re.I)  # standing pages and paid market reports
_SHARED = {"nasdaq", "williams", "citizens", "atlantic", "north american", "morningstar", "quantum", "commercial vehicle", "here", "people", "meet", "medicines", "popular", "city", "employers", "team", "sound", "coffee", "home", "at home", "american battery", "jinko"}


def everyday(files, index: dict) -> set:
    """Phrases of the index that headlines also write in small letters. Those are ordinary words, not only names."""
    small, big = defaultdict(int), defaultdict(int)
    for path in files:
        with gzip.open(path, "rt") as f:
            for _, _, title, _ in json.load(f)["rows"]:
                raw = title.split()
                flat = [_plain(w) for w in raw]
                for i in range(len(raw)):
                    for n in (1, 2, 3):
                        k = " ".join(flat[i:i + n])
                        if k in index:
                            (small if raw[i][:1].islower() else big)[k] += 1
    return {k for k in small if small[k] >= 2 and small[k] > (0.3 if " " in k else 0.05) * (small[k] + big[k])} | _SHARED


def companies(title: str, index: dict, names: dict, near=99) -> list:
    """Symbols of the companies a headline names, in order. The name must be capitalised as in a name."""
    hit = [(0, m[1]) for m in _TICKER.finditer(title) if m[1] in names]
    if hit:  # an exchange and ticker in the headline settles it
        return list(dict.fromkeys(s for _, s in hit))
    raw = title.split()
    flat = [_plain(w) for w in raw]
    for i in range(min(len(raw), near)):
        if not flat[i] or not raw[i][:1].isupper() and not raw[i][:1].isdigit():
            continue
        for n in range(min(5, len(raw) - i), 0, -1):
            k = " ".join(w for w in flat[i:i + n] if w)
            k = re.sub(r" s$", "", k)
            s = index.get(k) or (index.get(k[:-1]) if k.endswith("s") else None)
            if s:
                hit.append((i, s))
                break
    return list(dict.fromkeys(s for _, s in sorted(hit)))


KINDS = [
    ("lawyer_ad", r"class action|investor alert|shareholder alert|law (firm|offices)|deadline (alert|reminder)|investigat\w+ on behalf|rosen|levi & korsinsky|pomerantz|securities (fraud|litigation)|encourages? .*investors"),
    ("holding_notice", r"(shares|stake|position|holdings?) (in|of|sold|bought|acquired|purchased|cut|raised|lifted|decreased|increased).*|\b(buys|sells|acquires|purchases) [\d,]+ shares|insider (selling|buying|sold)|\bstake in\b"),
    ("results_date", r"\b(to|will) (announce|report|release|host|issue|post|discuss|webcast|present|participate)\b|\bto hold\b.*(call|conference|webcast|meeting)|\b(announces?|sets?|schedules?)\b.*\b(date|schedule|timing)\b|conference call|transcript|ahead of .*(earnings|results)|earnings preview|what to expect"),
    ("offering", r"\b(prices|pricing|announces|proposed|launch\w*|upsized|closes|closing)\b.*\b(offering|senior notes|convertible notes|share sale)\b"),
    ("downgrade", r"\bdowngrad"), ("upgrade", r"\bupgrad"),
    ("target_cut", r"(price (target|objective)|\bpt\b).*(cut|lower|reduc|trim|slash|drop)|(cut|lower|reduc|trim|slash)\w*.*(price (target|objective)|\bpt\b)"),
    ("target_raise", r"(price (target|objective)|\bpt\b).*(rais|boost|increas|lift|hik|up )|(rais|boost|increas|lift|hik)\w*.*(price (target|objective)|\bpt\b)"),
    ("guidance_cut", r"(cuts?|lowers?|slash\w*|withdraws?|reduces?|trims?) .*(guidance|outlook|forecast)|profit warning|(guidance|outlook|forecast) .*(disappoint|below|weak|light)"),
    ("guidance_raise", r"(raises?|boosts?|lifts?|hikes?|increases?|ups) .*(guidance|outlook|forecast)"),
    ("earnings_miss", r"\bmiss(es|ed)?\b.*(estimate|expectation|earnings|revenue|eps)|(earnings|revenue|eps|profit|sales).*\b(miss(es|ed)?|falls? short|below)\b"),
    ("earnings_beat", r"\b(beats?|tops?|exceeds?|surpass\w*)\b.*(estimate|expectation|forecast|earnings|revenue|street|eps)|better.than.expected|(earnings|revenue|eps|profit).*\b(beats?|tops?)\b"),
    ("results", r"\b(reports?|announces?|posts?|releases?|delivers?)\b.*\b(quarter|q[1-4]|full.year|fiscal)\b.*|(first|second|third|fourth).quarter .*(results|earnings)|\bq[1-4]\b.*(results|earnings)"),
    ("fda", r"\bfda\b|(phase (2|3|ii|iii|2b)|pivotal|topline|late.stage)\b.*(trial|study|data|results|endpoint)|breakthrough (therapy|device)|european commission approv"),
    ("buyback", r"(share|stock) (repurchase|buyback)|buyback|repurchase program"),
    ("dividend_raise", r"(increase|raise|hike|boost)\w*.*dividend|dividend (increase|hike)"), ("dividend_cut", r"(cut|suspend|reduce|slash)\w*.*dividend"),
    ("takeover", r"\b(to acquire|acquires|acquisition of|to be acquired|merger|buyout|takeover|to buy|definitive agreement|take.private)\b"),
    ("contract", r"\b(awarded|wins?|secures?|receives?|lands?)\b.*\b(contract|order|deal|award)\b|contract (worth|valued)"),
    ("partnership", r"partner(s|ship|ed|ing)?\b|collaborat|teams? up|joint venture|alliance|selects|expands? agreement"),
    ("layoffs", r"lay(ing)? ?offs?|job cuts|cut(s|ting)? .*(jobs|workforce|staff)|workforce reduction|restructur"),
    ("leadership", r"\b(ceo|cfo|chief executive|chief financial)\b.*(step|resign|retir|depart|appoint|name|succe|oust|replac)|(appoints?|names?)\b.*\b(ceo|cfo|chief executive|chief financial)\b"),
    ("legal_trouble", r"\b(sued|sues|lawsuit|probe|investigation|fined|fraud|subpoena|doj|antitrust|recall|data breach|hack(ed)?|short.seller|hindenburg)\b"),
    ("price_jump", r"\b(shares?|stock)\b.*\b(jump|soar|surge|rall|spike|pop|rocket|skyrocket|climb|gain|rise|rose|higher)\w*|\b(jump|soar|surge|rocket|skyrocket)\w*.*\b(shares?|stock)\b"),
    ("price_drop", r"\b(shares?|stock)\b.*\b(fall|fell|drop|plunge|plummet|tumble|sink|sank|slump|slide|crash|crater|dive|lower|down)\w*|\b(plunge|plummet|tumble|sink|crater)\w*.*\b(shares?|stock)\b"),
    ("pick", r"\b(buy|best|top|undervalued|cheap|must.own|no.brainer|bullish)\b.*\bstocks?\b|\bstocks? to buy|is .*(a buy|stock)|should you (buy|invest)"),
    ("launch", r"\b(launch|unveil|introduc|debut|release)(es|s|ed|ing)?\b"),
]
KINDS = [(k, re.compile(v, re.I)) for k, v in KINDS]


def kind(title: str) -> str:
    return next((k for k, r in KINDS if r.search(title)), "other")


TOPICS = {"results": "results", "earnings_beat": "results", "earnings_miss": "results", "guidance_raise": "results", "guidance_cut": "results", "upgrade": "analyst", "downgrade": "analyst", "target_raise": "analyst", "target_cut": "analyst",
          "agreement": "deal", "partnership": "deal", "contract": "deal", "takeover": "takeover", "deal_closed": "takeover", "tender_offer": "takeover", "merger_vote": "takeover", "merger_filing": "takeover", "offering": "money", "shelf": "money", "share_sale": "money", "new_debt": "money",
          "layoffs": "restructuring", "price_jump": "price", "price_drop": "price"}


def topic(k: str) -> str:
    """The subject a piece of news is about, so a filing, a press release and an article on one event count as one story."""
    k = k.removeprefix("8k_")
    return TOPICS.get(k, k)


def events(root):
    """[time, symbol, signal, origin] for every source and every kind of news."""
    import pickle
    with open(root / "daily.pkl", "rb") as f:
        names = pickle.load(f)["names"]
    index = company_index(names)
    files = sorted((root / "press2").glob("*.json.gz"))
    drop = everyday(files[::12], index)
    print(f"Press: {len(drop & set(index)):,} company names are also everyday words and are left out", flush=True)
    print("EVERYDAY " + json.dumps(sorted(drop & set(index))), flush=True)
    index = {k: v for k, v in index.items() if k not in drop}
    out, seen, count, told = [], {}, defaultdict(int), {}
    tried, sample = 7, []
    for path in files:
        with gzip.open(path, "rt") as f:
            rows = json.load(f)["rows"]
        for ts, source, title, url in sorted(rows):
            if is_old(url, ts):
                continue
            if _PAGE.search(title):
                continue
            found = companies(title, index, names, 4 if source in WIRES else 99)  # a release opens with whose it is
            if not found or len(found) > 2:
                continue
            s, k = found[0], kind(title)
            if k not in ("other", "lawyer_ad", "holding_notice", "results_date", "pick"):  # who had the story, and when
                told.setdefault((s, topic(k), path.name[:10]), {}).setdefault(source, ts)
            key = (s, _plain(title)[:60])
            if ts - seen.get(key, 0) < 7 * 86400:  # the same headline again, from anyone, is not new
                continue
            seen[key] = ts
            at, day = ts + LATENCY, path.name[:10]
            if k not in ("lawyer_ad", "holding_notice"):
                out.append([at, s, f"source: {source}", f"{s}|{day}|{topic(k)}"])
            if k != "other":
                out.append([at, s, f"{'wire' if source in WIRES else 'press'}: {k}", f"{s}|{day}|{topic(k)}"])
            count[source] += 1
            tried = tried * 1103515245 + 12345 & 0x7FFFFFFF
            if tried % 6000 == 0:
                sample.append([s, k, source, title])
    for x in sample[:150]:
        print("SAMPLE " + json.dumps([*x, names[x[0]][:40]]), flush=True)
    race = defaultdict(list)
    for x in told.values():
        if len(x) > 1:
            for source, ts in x.items():
                race[source].append((ts - min(x.values())) / 60)
    lags = {k: {"stories": len(v), "first": sum(m == 0 for m in v) / len(v), "minutes_behind": sorted(v)[len(v) // 2]} for k, v in race.items() if len(v) >= 50}
    (root / "source_race.json").write_text(json.dumps(lags))
    print("Source race: " + json.dumps(lags), flush=True)
    with gzip.open(root / "press_events.json.gz", "wt") as f:
        json.dump(out, f)
    print(f"Press events: {len(out):,}; articles that name a listed company: {dict(sorted(count.items(), key=lambda x: -x[1]))}", flush=True)


async def build(root):
    await asyncio.to_thread(events, root)
