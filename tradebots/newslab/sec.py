"""SEC filings as news: every filing by a listed company with the second the SEC accepted it, and what insiders bought or sold.

The insider data sets carry the ticker each company used at the time, so companies that have since been delisted are kept."""
import asyncio
import csv
import gzip
import io
import json
import zipfile
from collections import defaultdict
from datetime import datetime

import httpx

from .. import filings

SINCE = "2019-10-01"
AGENT = {"User-Agent": "stock-paper-bots/1.0"}
SETS = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{}q{}_form345.zip"
FORMS = {"SC 13D": "13d", "SCHEDULE 13D": "13d", "SC 13D/A": "13d_change", "SCHEDULE 13D/A": "13d_change", "SC 13G": "13g", "SCHEDULE 13G": "13g", "424B5": "offering", "424B4": "offering", "S-3": "shelf", "S-3ASR": "shelf",
         "NT 10-K": "late_report", "NT 10-Q": "late_report", "10-K": "annual_report", "10-Q": "quarterly_report", "SC TO-T": "tender_offer", "SC TO-I": "own_tender", "DEFM14A": "merger_vote", "S-4": "merger_filing", "PREM14A": "merger_vote", "10-K/A": "restated_annual", "DFAN14A": "proxy_fight", "PREC14A": "proxy_fight"}
ITEMS = {"1.01": "agreement", "1.02": "agreement_ended", "1.05": "cyber_incident", "2.01": "deal_closed", "2.02": "results", "2.03": "new_debt", "2.04": "debt_trigger", "2.05": "restructuring", "2.06": "impairment", "3.01": "listing_notice",
         "3.02": "share_sale", "4.01": "auditor_change", "4.02": "accounts_unreliable", "5.01": "control_change", "5.02": "leadership", "7.01": "investor_update", "8.01": "other_event"}
LATENCY = 120  # seconds: public a little after acceptance, plus our own reading time


class Sec:
    def __init__(self, client):
        self.client, self.turn = client, asyncio.Lock()

    async def get(self, url):
        last = ""
        for attempt in range(7):
            async with self.turn:
                await asyncio.sleep(0.13)  # the SEC allows 10 a second
            try:
                r = await self.client.get(url)
            except httpx.TransportError as e:
                last = type(e).__name__
                await asyncio.sleep(5)
                continue
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r.content
            last = r.status_code
            await asyncio.sleep(15 * (attempt + 1))
        raise RuntimeError(f"the SEC refused {url} ({last})")


def _table(z, name):
    with z.open(name) as f:
        yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", errors="replace"), delimiter="\t", quoting=csv.QUOTE_NONE)


def read_insiders(blob: bytes) -> tuple[dict, dict]:
    """({accession: [dollars bought, dollars sold, is it an officer or director, planned in advance]}, {cik: {ticker: [first day, last day]}})"""
    z = zipfile.ZipFile(io.BytesIO(blob))
    out, tickers, form4 = {}, defaultdict(dict), set()
    for r in _table(z, "SUBMISSION.tsv"):
        s = (r["ISSUERTRADINGSYMBOL"] or "").strip().upper().replace("-", ".").replace("/", ".")
        day = datetime.strptime(r["FILING_DATE"].title(), "%d-%b-%Y").date().isoformat()
        if s and s.replace(".", "").isalpha() and len(s) <= 6:
            old = tickers[int(r["ISSUERCIK"])].setdefault(s, [day, day])
            old[:] = [min(old[0], day), max(old[1], day)]
        if r["DOCUMENT_TYPE"] == "4":
            form4.add(r["ACCESSION_NUMBER"])
            out[r["ACCESSION_NUMBER"]] = [0.0, 0.0, False, (r.get("AFF10B5ONE") or "").strip() in ("1", "true")]
    for r in _table(z, "NONDERIV_TRANS.tsv"):
        x = out.get(r["ACCESSION_NUMBER"])
        if x and r["TRANS_CODE"] in ("P", "S"):
            try:
                x[r["TRANS_CODE"] == "S"] += float(r["TRANS_SHARES"] or 0) * float(r["TRANS_PRICEPERSHARE"] or 0)
            except ValueError:
                pass
    for r in _table(z, "REPORTINGOWNER.tsv"):
        if r["ACCESSION_NUMBER"] in out and any(k in (r["RPTOWNER_RELATIONSHIP"] or "") for k in ("Officer", "Director")):
            out[r["ACCESSION_NUMBER"]][2] = True
    return {k: v for k, v in out.items() if v[0] or v[1]}, tickers


def label(form, items) -> list:
    if form == "8-K":
        return [f"8k_{ITEMS[i]}" for i in dict.fromkeys((items or "").split(",")) if i in ITEMS]
    return [FORMS[form]] if form in FORMS else []


def insider_labels(x) -> list:
    bought, sold, inside, planned = x
    if bought >= 25_000 and not sold:
        return ["insider_buy" if inside else "holder_buy"] + (["insider_buy_big"] if inside and bought >= 500_000 else [])
    if sold >= 1_000_000 and not bought and inside:
        return ["insider_sale_planned" if planned else "insider_sale"]
    return []


def clusters(rows: list) -> list:
    """A cluster is the second separate insider buying within 10 days, and it counts only from that second filing."""
    out, last = [], {}
    for t, s, name in sorted(rows):
        if name == "insider_buy":
            if s in last and 3600 < t - last[s] <= 10 * 86400:
                out.append([t, s, "insider_cluster"])
            last[s] = t
    return out


async def main(root):
    path = root / "sec_events.json.gz"
    if path.exists():
        return
    async with httpx.AsyncClient(timeout=120, headers=AGENT, follow_redirects=True) as client:
        sec, insiders, tickers = Sec(client), {}, defaultdict(dict)
        for y in range(2019, 2027):
            for q in range(1, 5):
                blob = await sec.get(SETS.format(y, q))
                if blob is None:
                    print(f"SEC insider set {y} Q{q}: not published", flush=True)
                    continue
                a, b = await asyncio.to_thread(read_insiders, blob)
                insiders |= a
                for cik, names in b.items():
                    for s, (first, last) in names.items():
                        old = tickers[cik].setdefault(s, [first, last])
                        old[:] = [min(old[0], first), max(old[1], last)]
                print(f"SEC insider set {y} Q{q}: {len(a):,} purchases or sales", flush=True)
        now = json.loads(await sec.get("https://www.sec.gov/files/company_tickers.json"))
        for x in now.values():
            tickers[x["cik_str"]].setdefault(x["ticker"].replace("-", "."), ["2019-01-01" if not tickers[x["cik_str"]] else "2026-06-01", "2099-01-01"])
        raw, left, gate = [], [len(tickers)], asyncio.Semaphore(12)
        empty = {"form": [], "items": [], "filingDate": [], "acceptanceDateTime": [], "accessionNumber": []}

        async def one(cik):
            async with gate:
                blob = await sec.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
                if blob:
                    d = json.loads(blob)
                    blocks = [d["filings"]["recent"]]
                    for f in d["filings"].get("files") or []:
                        if f["filingTo"] >= SINCE:
                            blocks.append(json.loads(await sec.get(f"https://data.sec.gov/submissions/{f['name']}") or "null") or empty)
                    for b in blocks:
                        for form, items, day, t, acc in zip(b["form"], b["items"], b["filingDate"], b["acceptanceDateTime"], b["accessionNumber"]):
                            if day >= SINCE:
                                names = label(form, items) if form != "4" else insider_labels(insiders[acc]) if acc in insiders else []
                                if names:
                                    raw.append([t, cik, day, names, acc])
            left[0] -= 1
            if left[0] % 500 == 0:
                print(f"SEC filings: {left[0]:,} companies to go, {len(raw):,} filings kept", flush=True)

        await asyncio.gather(*(one(c) for c in tickers))
    utc = filings.zones([r[0] for r in raw if "8k_results" in r[3]])
    rows = []
    for t, cik, day, names, acc in raw:
        live = [(last, s) for s, (first, last) in tickers[cik].items() if first <= day or len(tickers[cik]) == 1]
        after = [(last, s) for last, s in live if last >= day]
        s = min(after)[1] if after else max(live)[1] if live else None  # the ticker in use on that day
        if s:
            at = filings.to_seconds([t], utc.get(t[:4], True))[0] + LATENCY
            rows += [[at, s, n, acc] for n in names]
    rows += [[t, s, n, ""] for t, s, n in clusters([r[:3] for r in rows])]
    rows.sort()

    def write():
        with gzip.open(path.with_suffix(".tmp"), "wt") as f:
            json.dump(rows, f)
        path.with_suffix(".tmp").replace(path)
    await asyncio.to_thread(write)
    print(f"SEC events: {len(rows):,} for {len({r[1] for r in rows}):,} tickers", flush=True)
