"""
Summarise scripts/seed_replication.py: each score as mean and range over the
random nerves, and paired comparisons between conditions.

Per condition: mean, standard deviation and min-max over seeds of every score.
Per pair of conditions (ens4 vs single, single vs naive, exact vs single):
  - the difference on each nerve, and on how many nerves it has the same sign
  - identification: exact McNemar test per nerve (same 280 photos), and pooled
    over nerves (discordant photos summed)
  - brightness r: paired over photos within each nerve (share of photos better)

Usage:
    python scripts/seed_replication_summary.py
"""

import json
from math import comb
from pathlib import Path

import numpy as np

SRC, OUT = Path("outputs/seed_replication.json"), Path("outputs/seed_replication_summary.json")
SCORES = ("identify_whole", "identify_coarse", "brightness_r", "contrast_r", "fine_r", "cutoff_cpd")
PAIRS = (("ens4", "single"), ("single", "naive"), ("exact", "single"))


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)


def main():
    rows = json.loads(SRC.read_text())["rows"]
    seeds = sorted({int(k.split("|")[0].split()[1]) for k in rows})
    conds = sorted({k.split("|")[1].strip() for k in rows})
    get = lambda s, c: rows.get(f"seed {s} | {c}")
    out = {"seeds": seeds, "conditions": {}, "pairs": {}}
    print(f"{len(seeds)} random nerves: {seeds}\n")
    print(f"{'condition':9s} " + " ".join(f"{s:>22s}" for s in SCORES))
    for c in conds:
        vals = {s: [get(sd, c)[s] for sd in seeds if get(sd, c)] for s in SCORES}
        out["conditions"][c] = {s: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                    "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)} for s, v in vals.items()}
        cell = lambda s: (f"{100 * np.mean(vals[s]):5.1f} +- {100 * np.std(vals[s], ddof=1):4.1f}%"
                          if s.startswith("identify") else f"{np.mean(vals[s]):6.3f} +- {np.std(vals[s], ddof=1):.3f}")
        print(f"{c:9s} " + " ".join(f"{cell(s):>22s}" for s in SCORES))
    print()
    for a, b in PAIRS:
        both = [s for s in seeds if get(s, a) and get(s, b)]
        if not both:
            continue
        res = {}
        for key in ("identify_whole", "identify_coarse"):
            per, disc = [], [0, 0]
            for s in both:
                kind = key.split("_")[1]
                ha, hb = np.array(get(s, a)[f"hits_{kind}"], bool), np.array(get(s, b)[f"hits_{kind}"], bool)
                only_a, only_b = int((ha & ~hb).sum()), int((hb & ~ha).sum())
                disc[0] += only_a
                disc[1] += only_b
                per.append({"diff": float(ha.mean() - hb.mean()), "p": mcnemar(only_a, only_b)})
            d = [x["diff"] for x in per]
            res[key] = {"diff_mean": float(np.mean(d)), "diff_per_nerve": d,
                        "same_sign": int(max(sum(x > 0 for x in d), sum(x < 0 for x in d))),
                        "p_per_nerve": [x["p"] for x in per], "p_pooled": mcnemar(*disc)}
        bd, share = [], []
        for s in both:
            ra, rb = np.array(get(s, a)["brightness_per_image"]), np.array(get(s, b)["brightness_per_image"])
            bd.append(float((ra - rb).mean()))
            share.append(float((ra > rb).mean()))
        res["brightness_r"] = {"diff_mean": float(np.mean(bd)), "diff_per_nerve": bd,
                               "share_of_photos_better_per_nerve": share}
        out["pairs"][f"{a} vs {b}"] = res
        wi, co, br = res["identify_whole"], res["identify_coarse"], res["brightness_r"]
        print(f"{a} vs {b} ({len(both)} nerves):")
        print(f"   whole-photo identification {100 * wi['diff_mean']:+5.1f} points, same sign on {wi['same_sign']}/{len(both)}, "
              f"pooled p = {wi['p_pooled']:.3g}, per nerve p = " + ", ".join(f"{p:.2g}" for p in wi["p_per_nerve"]))
        print(f"   coarse identification      {100 * co['diff_mean']:+5.1f} points, same sign on {co['same_sign']}/{len(both)}, "
              f"pooled p = {co['p_pooled']:.3g}")
        print(f"   brightness r               {br['diff_mean']:+.3f}, better on "
              + ", ".join(f"{100 * x:.0f}%" for x in br["share_of_photos_better_per_nerve"]) + " of photos per nerve")
    OUT.write_text(json.dumps(out, indent=1))
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
