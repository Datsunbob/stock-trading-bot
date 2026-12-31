"""Real accounts for the news bots, the ranking, the weights and the decision matrix."""
import numpy as np

from .study import BORROW, COST, HOLDS, SPLITS, benjamini_yekutieli, clustered, last_price, learn, net, once_a_day, within

SLOTS, SHARE = 5, 0.2          # up to five positions of a fifth of the account
SPY_COST = 0.0001              # moving between SPY and a stock
AGREE_HOURS, MATRIX_HOLD = 72, 1
LEAD = 2                       # the agreeing side must weigh at least twice as much as whoever disagrees
SHRINK = 200


def account(trades, clock, spy5, closes, first, last, cash=1000.0):
    """trades: [(slot, session, symbol, side, hold, price)] in time order. Idle money sits in SPY, so a bot differs from the
    index only through its trades. A short sets its full amount aside in cash: never more than 100% of the account at work.
    closes(symbol, session) gives the last price at that session's close. Returns daily equity, SPY equity and the trades done."""
    sessions = range(first, last)
    at_close = last_price(spy5, clock.close)
    start = float(at_close[first - 1])
    spy_units, held, curve, index, done, q = cash / start, {}, [], [], [], 0
    trades = [t for t in trades if first <= t[1] < last]
    slots_px = last_price(spy5, np.array([t[0] for t in trades], int)) if trades else []

    def worth(p, price):
        return p["put"] * (1 + p["side"] * (price / p["price"] - 1))

    for k in sessions:
        while q < len(trades) and trades[q][1] == k:
            slot, _, s, side, hold, price = trades[q]
            m = float(slots_px[q])
            q += 1
            if s in held or len(held) >= SLOTS or k + hold >= last:
                continue
            equity = spy_units * m + sum(p["mark"] for p in held.values())
            put = min(SHARE * equity, spy_units * m * (1 - SPY_COST))
            if put < 0.5 * SHARE * equity:
                continue
            spy_units -= put * (1 + SPY_COST) / m
            held[s] = {"put": put * (1 - COST), "side": side, "price": price, "until": k + hold, "mark": put * (1 - COST), "last": price, "fee": 0.0, "in": k, "paid": put, "m": m}
        m = float(at_close[k])
        for s in list(held):
            p = held[s]
            price = closes(s, k)
            if np.isfinite(price):
                p["last"] = price
            if p["side"] < 0:
                p["fee"] += p["put"] * BORROW / 252
            p["mark"] = worth(p, p["last"]) - p["fee"]  # a short that more than doubles costs more than was set aside
            if k >= p["until"]:
                got = p["mark"] - p["put"] * p["last"] / p["price"] * COST
                spy_units += got * (1 - SPY_COST) / m
                done.append((s, p["in"], k, p["side"], got / p["paid"] - 1, got / p["paid"] - m / p["m"]))
                del held[s]
        curve.append(spy_units * m + sum(p["mark"] for p in held.values()))
        index.append(cash * m / start)
        if curve[-1] <= 0:  # shorts lost everything: the account is closed for good
            curve += [0.0] * (last - 1 - k)
            index = [cash * float(at_close[j]) / start for j in sessions]
            curve[k - first] = 0.0
            break
    return np.array(curve), np.array(index), done


def excess_low(curve, index, cash=1000.0, seed=3, block=40, n=2000) -> tuple[float, float, float]:
    """Yearly log return above SPY: the average, its lower 10% bound, and the chance of seeing it if the true edge were zero."""
    if curve[-1] <= 0:
        return -np.inf, -np.inf, 1.0
    g = np.diff(np.log(np.insert(curve, 0, cash))) - np.diff(np.log(np.insert(index, 0, cash)))
    rng, m = np.random.default_rng(seed), len(g)
    at = (rng.integers(0, m, (n, m // block + 1))[:, :, None] + np.arange(block)) % m
    means = g[at.reshape(n, -1)[:, :m]].mean(axis=1)
    p = float((means - g.mean() >= g.mean()).mean()) if np.abs(g).max() > 1e-9 else 1.0  # no trades, no evidence
    return 252 * float(g.mean()), 252 * float(np.quantile(means, 0.10)), max(p, 1 / n)


def weight(x, i, rule) -> dict:
    """How often the signal was right in the select years, pulled towards a coin toss when there are few trades, times the
    share of the whole move that was still left when a trader could buy."""
    y, d = net(x, i, rule["mode"], rule["sign"], rule["hold"])
    n, won = len(y), int((y > 0).sum())
    p = (won + SHRINK / 2) / (n + SHRINK)
    pre, gap = float(np.nanmean(d * x["pre"][i])), float(np.nanmean(d * x["gap"][i]))
    left = float(np.nanmean(d * x[f"h{rule['hold']}"][i]))
    whole = abs(pre) + abs(gap) + abs(left)
    fresh = max(left, 0) / whole if whole else 0.0
    return {"right": won / n if n else None, "n": n, "fresh": fresh, "raw_weight": fresh * max(np.log(p / (1 - p)), 0.0)}


def signal_trades(x, i, rule, name=""):
    """The orders one signal gives, in time order."""
    d = rule["sign"] * (np.sign(x["react"][i]) if rule["mode"] == "follow" else np.ones(len(i)))
    keep = np.isfinite(d) & (d != 0)
    i, d = i[keep], d[keep]
    pe = x["price"][i]
    order = np.lexsort((x["t"][i], x["entry"][i]))
    return [(int(x["entry"][i[o]]), int(x["k"][i[o]]), int(x["sym"][i[o]]), int(d[o]), rule["hold"], float(pe[o])) for o in order]


def agree(near: list) -> float:
    """The decision matrix for one stock. Every fresh signal still running votes; a family has one voice, its heaviest, and
    one piece of information counts once. Two families must point the same way and outweigh any that disagree by LEAD."""
    best = {}
    for e in sorted((e for e in near if e["side"] and not e["stale"]), key=lambda e: -e["w"]):
        if e["family"] not in best and e["origin"] not in {b["origin"] for b in best.values()}:
            best[e["family"]] = e
    up, down = ([e["w"] for e in best.values() if e["side"] == s] for s in (1, -1))
    side, ours, theirs = (1, up, down) if sum(up) >= sum(down) else (-1, down, up)
    return side * (sum(ours) - sum(theirs)) if len(ours) >= 2 and sum(ours) >= LEAD * sum(theirs) else 0.0


def votes(weights) -> list:
    """What each signal's vote counts: half shared equally, half by its earned weight."""
    n = len(weights)
    return [0.5 / n + 0.5 * w if sum(weights) else 1 / n for w in weights]


def matrix_trades(x, chosen: dict, family, origin, early=False):
    """Trades only when independent families agree. chosen: {signal number: rule with weight}; family(signal) names who
    is speaking; origin(event) names the piece of information, so a filing and the articles about it count once. With
    `early`, votes count from the minute the news is out, so one that waits for a first reaction joins only once that is known,
    and each order comes with its event's number."""
    mine = np.flatnonzero((x["fake"] == 0) & np.isin(x["sig"], list(chosen)))
    mine = mine[np.lexsort((x["t"][mine], x["sym"][mine]))]
    out, near = [], []
    vote = dict(zip(chosen, votes([r["weight"] for r in chosen.values()])))
    for i in mine:
        r = chosen[int(x["sig"][i])]
        side = r["sign"] * (np.sign(x["react"][i]) if r["mode"] == "follow" else 1)
        if not np.isfinite(side):
            continue
        now = float(x["t"][i])
        near = [e for e in near if e["sym"] == x["sym"][i] and now - e["t"] <= AGREE_HOURS * 3600 and x["k"][i] <= e["until"]]
        near.append({"sym": x["sym"][i], "t": now, "until": x["k"][i] + r["hold"], "side": side, "w": vote[int(x["sig"][i])], "family": family(int(x["sig"][i])), "origin": origin(i), "stale": bool(x["stale"][i]), "from": now if r["mode"] == "fixed" else float(x["entry"][i]) * 300})
        score = 0 if near[-1]["stale"] else agree([e for e in near if e["from"] <= now] if early else near)
        if score:
            out.append((int(x["entry"][i]), int(x["k"][i]), int(x["sym"][i]), int(np.sign(score)), MATRIX_HOLD, float(x["price"][i]), *([int(i)] if early else [])))
    return sorted(out)


def bounds(clock, split):
    a, z = (d.toordinal() for d in SPLITS[split])
    return max(int(np.searchsorted(clock.day, a)), 2), int(np.searchsorted(clock.day, z))


def evaluate(x, spy5, closes, family, origin, least=10) -> dict:
    """The whole study: learn on train, choose and weigh on select, then open the exam once."""
    clock, first = x["clock"], once_a_day(x)
    real = {c: first[(x["fake"][first] == 0) & (x["sig"][first] == c)] for c in range(len(x["names"]))}
    table = []
    for c, i in real.items():
        rule = learn(x, i)
        row = {"signal": x["names"][c], "code": c, "family": family(c), "events": len(i)}
        if rule is None:
            table.append(row | {"why_not": "fewer than 100 events in the training years"})
            continue
        row |= rule
        fake = first[(x["fake"][first] > 0) & (x["sig"][first] == c)]
        for split in ("select", "exam"):
            j = within(x, i, split, rule["hold"])
            y, _ = net(x, j, rule["mode"], rule["sign"], rule["hold"])
            f, _ = net(x, within(x, fake, split, rule["hold"]), rule["mode"], rule["sign"], rule["hold"])
            m, e = clustered(y, x["day_no"][j])
            curve, index, done = account(signal_trades(x, j, rule), clock, spy5, closes, *bounds(clock, split))
            mean, low, p = excess_low(curve, index)
            row[split] = {"n": len(y), "days": len({t[1] for t in done}), "net": m, "error": e, "random": float(f.mean()) if len(f) else None, "right": float((y > 0).mean()) if len(y) else None,
                          "no_top5": float(np.sort(y)[:-5].mean()) if len(y) > 20 else None, "worst": float(y.min()) if len(y) else None, "stocks": len(set(x["sym"][j])), "money": float(curve[-1]), "spy": float(index[-1]), "edge": mean, "edge_low": low, "p": p, "trades": len(done), "curve": [round(float(v), 2) for v in curve[::5]]}
            if split == "select":
                row |= weight(x, j, rule) if len(j) else {"raw_weight": 0.0}
        table.append(row)
    fit = [r for r in table if "select" in r and r["select"]["trades"] >= 100 and r["select"]["days"] >= 50]
    hit = benjamini_yekutieli([r["select"]["p"] for r in fit]) if fit else []
    for r, h in zip(fit, hit):
        r["survives_count"] = bool(h)
        # it must beat SPY as an account, and beat buying the same stocks at random times, or the news itself adds nothing
        z = r["select"]
        r["beats_random"] = z["random"] is not None and z["net"] - z["random"] > 1.28 * z["error"]
        r["qualifies"] = z["edge_low"] > 0 and r["beats_random"]
        if not r["beats_random"]:
            r["raw_weight"] = 0.0
    keys = {r["code"]: set(zip(x["sym"][j], x["day_no"][j])) for r in fit for j in [within(x, real[r["code"]], "select", r["hold"])]}
    chosen = []  # BOBBY: no cap. Every signal that qualifies is in; near misses only fill the list up to ten, marked as such
    for r in sorted(fit, key=lambda r: (not r["qualifies"], -r["select"]["edge_low"])):
        if not r["qualifies"] and len(chosen) >= least:
            break
        a = keys[r["code"]]
        if all(len(a & keys[o["code"]]) <= 0.5 * min(len(a), len(keys[o["code"]])) for o in chosen):
            chosen.append(r)
        else:
            r["why_not"] = "mostly the same events as a better signal"
    total = sum(r["raw_weight"] for r in chosen)
    for n, r in enumerate(chosen, 1):
        r["rank"], r["weight"] = n, r["raw_weight"] / total if total else 0.0
    picks, matrix = {r["code"]: r for r in chosen}, {}
    orders = matrix_trades(x, picks, family, origin)
    for split in ("train", "select", "exam"):
        curve, index, done = account(orders, clock, spy5, closes, *bounds(clock, split))
        mean, low, p = excess_low(curve, index)
        matrix[split] = {"trades": len(done), "right": float(np.mean([t[5] > 0 for t in done])) if done else None, "average": float(np.mean([t[5] for t in done])) if done else None, "money": float(curve[-1]), "spy": float(index[-1]), "edge": mean, "edge_low": low, "p": p}
    # Holm across everything the exam judges
    tests = sorted([(r["exam"]["p"], r) for r in chosen] + [(matrix["exam"]["p"], matrix["exam"])], key=lambda t: t[0])
    passing = True
    for n, (p, r) in enumerate(tests):
        passing = passing and p <= 0.05 / (len(tests) - n)
        z = r.get("exam", r)
        r["proven"] = bool(passing and z["money"] > z["spy"] and (z.get("random") is None or z["net"] > z["random"]))
    return {"tested": len(table), "variants": len(table) * len(HOLDS) * 4, "signals": table, "chosen": [r["signal"] for r in chosen], "matrix": matrix}
