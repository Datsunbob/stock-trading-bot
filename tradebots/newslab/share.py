"""Every article matched to a listed company, as one file for the other research service: first seen, symbol, source, kind,
headline. Served only on Railway's private network (http://news-lab.railway.internal:8080/headlines.tsv.gz)."""
import asyncio
import gzip
import json
import pickle
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from socket import AF_INET6

from .press import _PAGE, _plain, WIRES, companies, company_index, everyday, is_old, kind


def write(root, out):
    with open(root / "daily.pkl", "rb") as f:
        names = pickle.load(f)["names"]
    index, files = company_index(names), sorted((root / "press2").glob("*.json.gz"))
    drop = everyday(files[::12], index)
    index, seen, years, n = {k: v for k, v in index.items() if k not in drop}, {}, defaultdict(lambda: defaultdict(int)), 0
    with gzip.open(out / "headlines.part", "wt") as f:
        f.write("first_seen_utc\tsymbol\tsource\tkind\theadline\n")
        for path in files:
            with gzip.open(path, "rt") as g:
                rows = json.load(g)["rows"]
            for ts, source, title, url in sorted(rows):
                if is_old(url, ts) or _PAGE.search(title):
                    continue
                found = companies(title, index, names, 4 if source in WIRES else 99)
                key = (found[0], _plain(title)[:60]) if len(found) == 1 else None
                if not key or ts - seen.get(key, 0) < 7 * 86400:
                    continue
                seen[key] = ts
                at = datetime.fromtimestamp(ts, timezone.utc)
                f.write("\t".join((at.strftime("%Y-%m-%dT%H:%M:%SZ"), found[0], source, kind(title), " ".join(title.split()))) + "\n")
                years[source][at.year] += 1
                n += 1
    (out / "headlines.part").rename(out / "headlines.tsv.gz")
    print(f"Headlines: {n:,}", flush=True)
    for s, y in years.items():
        print("YEARS " + json.dumps({s: y}), flush=True)


class Private(ThreadingHTTPServer):
    address_family = AF_INET6


async def main(root):
    out = root / "share"
    out.mkdir(exist_ok=True)
    if not (out / "headlines.tsv.gz").exists():
        await asyncio.to_thread(write, root, out)
    print("Sharing headlines on the private network", flush=True)
    await asyncio.to_thread(Private(("::", 8080), partial(SimpleHTTPRequestHandler, directory=str(out))).serve_forever)
