"""Run experiments and save per-seed numbers to results/<variant>.json.

    python scripts/run.py                 # everything
    python scripts/run.py core liar       # some variants
"""
import argparse
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from babel import generations, metrics  # noqa: E402
from babel.bots import OBJECTS, joint  # noqa: E402
from babel.game import Config, train  # noqa: E402

LESSONS = [0, 9, 27, 90]
LATE = 20  # "final" accuracy = mean of the last 20 of 100 snapshots, so cycles average out


def jobs():
    j = []
    add = lambda variant, setting, **kw: j.append((variant, setting, kw))
    for style in ("table", "parts"):
        add("core", f"{style}, 5 symbols", style=style, rounds=10000)
    for v in (4, 3):
        add("core", f"table, {v} symbols", vocab=v, rounds=10000)
    for q in (0, .1, .25, .4, .5, .6, .75, 1):
        add("liar", f"hidden, {q:.0%}", liar_rate=q, rounds=20000)
    for q in (.1, .25, .4, .5, .6, .75):
        add("liar", f"knows, {q:.0%}", liar_rate=q, liar_knows=True, rounds=20000)
    for k in (1, 3):
        for h in (0, .5, 1, 2):
            add("eavesdropper", f"{'no key' if k == 1 else 'secret key'}, penalty {h}",
                eve=True, hide=h, keys=k, rounds=20000)
    for start, name in ((0, "from birth"), (5000, "added later")):
        for c in (.02, .05, .1, .2, .3, .5, .8):
            add("lazy", f"{name}, cost {c}", cost=c, cost_from=start, rounds=10000)
    for v in (5, 4, 3):
        add("taboo", f"{v} symbols, 1 banned", vocab=v, ban_at=5000, rounds=10000)
    for f in (.05, .1, .2, .4):
        add("noise", f"flip {f:.0%}", flip=f, rounds=10000)
    for style in ("table", "parts"):
        for play in (0, 1000):
            for k in (0, 10, 20, 50)[not play:]:  # 0 lessons = control for teaching
                add("generations", f"{style}, {k} lessons, {'then play' if play else 'copy only'}",
                    style=style, lessons=k, play=play)
    return j


def language(code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ts = [metrics.topsim(c) for c in code]
    return {"words": [metrics.distinct_words(c) for c in code],
            "symbols": [metrics.distinct_symbols(c) for c in code], "topsim": ts}


def cross_play(sender, receiver):
    """accuracy[a, b] = sender of pair a talking to receiver of pair b."""
    said, guess = joint(sender.table()[:, 0]), joint(receiver.table()[:, 0])
    return np.einsum("aom,bmo->ab", said, guess, optimize=True) / said.shape[1]


def work(job):
    variant, setting, kw, n = job
    seeds, t0 = list(range(n)), time.time()
    if variant == "generations":
        h, bots = generations.run(seeds, **kw), None
        late = 1
    else:
        h, bots = train(Config(**kw), seeds)
        late = LATE
    # Language statistics on every 5th snapshot (enough for charts) plus the last.
    keep = sorted(set(range(0, len(h["round"]), 1 if late == 1 else 5)) | {len(h["round"]) - 1})
    h.update(language(h["code"][keep]))
    out = {"setting": setting, "config": kw, "seeds": n, "round": h["round"],
           "lang_round": h["round"][keep], "curves": {}, "final": {}, "first": {}}
    for k, v in h.items():
        if k in ("round", "code"):
            continue
        v = np.array(v, float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["curves"][k] = np.nanmean(v, 1)
        tail = 1 if k in ("words", "symbols", "topsim") else late
        out["final"][k] = v[-tail:].mean(0)
        out["first"][k] = v[0]
    code = h["code"]
    if variant == "core":
        s, r, _ = bots
        c = Config(**kw)
        fresh = lambda: [np.random.default_rng([x, 77]) for x in seeds]
        out["outsider"] = {style: {k: metrics.outsider(s, c.vocab, c.length, k, fresh(), style)
                                   for k in LESSONS} for style in ("table", "parts")}
        cross = cross_play(s, r)
        out["cross"] = cross
        if setting == "table, 5 symbols":
            # This quiet-room language, dropped into noise it never trained with.
            out["under_noise"] = {f"{f:.0%}": metrics.accuracy(
                s.table(), r.table(), metrics.noise_matrix(5, 2, f))[:, 0]
                for f in (.05, .1, .2, .4)}
            guess = joint(r.table()[:, 0])
            out["demo"] = {"objects": OBJECTS, "codes": code[:, :6], "acc": h["acc"][:, :6],
                           "guess": guess[:6].argmax(-1), "cross": cross[:6, :6]}
    if variant == "noise" or setting == "table, 5 symbols":
        a, b = np.triu_indices(code.shape[2], 1)
        out["word_gap"] = (code[-1][:, a] != code[-1][:, b]).sum(-1).mean(-1)
    if variant == "taboo":
        i = int(np.searchsorted(h["round"], kw["ban_at"]))
        before, after = code[i - 1], code[-1]
        hit = np.stack([(before[s] == b).any(-1) for s, b in enumerate(bots[0].banned.argmax(1))])
        same = (before == after).all(-1)
        out["before"], out["shock"] = h["acc"][i - 1], h["acc"][i]
        out["hit_words"] = hit.sum(1)
        out["safe_words"] = (~hit).sum(1)
        out["safe_words_kept"] = (same & ~hit).sum(1)
        ok = h["acc"][i:] >= 0.95 * out["before"]
        out["rounds_to_heal"] = np.where(ok.any(0), h["round"][i:][ok.argmax(0)] - kw["ban_at"], -1)
    print(f"{time.time() - t0:5.0f}s  {variant}: {setting}  acc {out['final']['acc'].mean():.3f}", flush=True)
    return variant, out


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 4)
    return int(x) if isinstance(x, np.integer) else x


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    todo = [(*j, a.seeds) for j in jobs() if not a.variants or j[0] in a.variants]
    results = {}
    with Pool(a.workers) as pool:
        for variant, out in pool.imap(work, todo):
            results.setdefault(variant, []).append(out)
            total = sum(j[0] == variant for j in todo)
            if len(results[variant]) == total:
                Path(a.out, f"{variant}.json").write_text(json.dumps(clean(results[variant])))
