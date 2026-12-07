#!/usr/bin/env python3
"""Summarize nDNN-vs-oneDNN run CSVs (/tmp/nd_<tag>.csv) into markdown."""
import csv, os

RUNS = [
    ("a32_bf16_amx", "32c bf16, oneDNN AMX allowed"),
    ("a32_bf16_avx", "32c bf16, oneDNN capped 0xe7 (no AMX)"),
    ("a32_fp16_amx", "32c fp16, oneDNN AMX allowed"),
    ("a32_fp16_avx", "32c fp16, oneDNN capped 0x1ef (no AMX)"),
    ("c1_bf16_amx", "1c bf16 AMX-on"),
    ("c1_fp16_amx", "1c fp16 AMX-on"),
    ("c1_bf16_avx", "1c bf16 AMX-off"),
    ("c1_fp16_avx", "1c fp16 AMX-off"),
]

def load(tag):
    p = "/tmp/nd_%s.csv" % tag
    d = {}
    if not os.path.exists(p):
        return d
    with open(p) as f:
        for r in csv.DictReader(f):
            if not r.get("M"):
                continue
            try:
                d[(r["prec"], int(r["M"]), int(r["N"]), int(r["K"]))] = dict(
                    nd=float(r["ndnn_us"]), ndg=float(r["ndnn_gf"]),
                    od=float(r["onednn_us"]), odg=float(r["onednn_gf"]),
                    be=r["ndnn_backend"], ratio=float(r["od_us_over_nd_us"]),)
            except (ValueError, KeyError):
                pass
    return d

data = {t: load(t) for t, _ in RUNS}

def sec(name):
    print("\n## %s\n" % name)

for t, desc in RUNS:
    sec(desc)
    d = data[t]
    if not d:
        print("_missing_")
        continue
    print("| prec | M | N | K | nDNN us / GF | oneDNN us / GF | od/nd | nDNN backend |")
    print("|---|---|---|---|---|---|---|---|")
    for k in sorted(d, key=lambda k: (k[0], k[2], k[1], k[3])):
        r = d[k]
        print("| %s | %d | %d | %d | %.1f / %.1f | %.1f / %.1f | %.2f | %s |"
              % (k[0], k[1], k[2], k[3], r["nd"], r["ndg"], r["od"], r["odg"], r["ratio"], r["be"]))

sec("oneDNN AMX contribution at 32c: AMX-fac = od_avxoff / od_amx  [>1: AMX sped up oneDNN]")
for prec in ("bf16", "fp16"):
    a = data.get("a32_%s_amx" % prec, {})
    b = data.get("a32_%s_avx" % prec, {})
    print("\n### %s" % prec)
    print("| M | N | K | od AMX-on us | od AMX-off us | AMX-fac | nd us | ratio on | ratio off |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k in sorted(set(a) & set(b)):
        ra, rb = a[k], b[k]
        f = rb["od"] / ra["od"] if ra["od"] > 0 else 0
        print("| %d | %d | %d | %.1f | %.1f | %.2f | %.1f | %.2f | %.2f |"
              % (k[1], k[2], k[3], ra["od"], rb["od"], f, ra["nd"], ra["ratio"], rb["ratio"]))

sec("32c parallel efficiency = GF_32c / (32 x GF_1c)")
for prec in ("bf16", "fp16"):
    for side in ("nd", "od"):
        g1 = {(k[1], k[2], k[3]): r[side + "g"] for k, r in data.get("c1_%s_amx" % prec, {}).items()}
        d32 = data.get("a32_%s_amx" % prec, {})
        print("\n### %s %s" % (prec, side.upper()))
        print("| M | N | K | 1c GF | 32c GF | eff |")
        print("|---|---|---|---|---|---|")
        for (M, N, K), v in sorted(g1.items()):
            key = (prec, M, N, K)
            if key in d32 and v > 0:
                g32 = d32[key][side + "g"]
                print("| %d | %d | %d | %.1f | %.1f | %.2f |" % (M, N, K, v, g32, g32 / (32 * v)))
print("\n=== done ===")
