#!/usr/bin/env python3
"""Compact table of every cell the plan-2.3 primary seizure bar considers (v2 - pretrained, same feature form) from 21b's eval_results.json, plus the pass/fail rule applied to each. Read-only."""
import json, sys
from pathlib import Path

R = json.load(open(Path.home() / "steadystate-data/lejepa_v2/eval/eval_results.json"))
f = lambda t: f"{t[2]:+.3f} [{t[3]:+.3f}, {t[4]:+.3f}]"
beats = lambda t: bool(t[2] > 0 and t[3] > 0)
out = []
for form, F in (("single-window h", "single"), ("concat38", "concat38")):
    pair = f"v2/{F} - pre/{F}"
    out += [f"### Bar cells, v2 - pretrained, {form} (value difference [paired 95% CI]; beats = higher AND CI excludes 0)", "", "| cohort | metric | v2 - pretrained [95% CI] | beats? |", "|---|---|---|---|"]
    for coh, lab in (("chb", "CHB-MIT (n=17)"), ("siena", "Siena"), ("helsinki", "Helsinki")):
        if coh == "siena":
            for b in ("0.25", "0.5"):
                t = R[coh]["m0"]["loso|seizure subjects only"][pair][b]; out.append(f"| {lab} | LOSO M0 valid FROC <= {b} (n=14) | {f(t)} | {'YES' if beats(t) else 'no'} |")
        if coh == "helsinki":
            for b in ("0.25", "0.5"):
                t = R[coh]["m0"]["loso|all, seizure-free in the FA/h denominator"][pair][b]; out.append(f"| {lab} | LOSO M0 valid FROC <= {b} (all 79) | {f(t)} | {'YES' if beats(t) else 'no'} |")
        n = R[coh]["n"]; sub = "" if coh == "chb" else f" (M3 subset n={n})"
        for b in ("0.25", "0.5"):
            t = R[coh]["froc"][pair][b]; out.append(f"| {lab} | M3 valid FROC <= {b}{sub} | {f(t)} | {'YES' if beats(t) else 'no'} |")
        r = R[coh]["tau5"][pair]; s, fa, w = r["M3+B4.sens"], r["M3+B4.fa"], r["M3+B4.worst"]
        ok = s[2] > 0 and s[3] > 0 and fa[0] <= fa[1] and w[0] <= w[1]
        out.append(f"| {lab} | M3+B4 sensitivity{sub} (FA/h v2 {fa[0]:.2f} vs {fa[1]:.2f}; worst {w[0]:.2f} vs {w[1]:.2f}) | {f(s)} | {'YES' if ok else 'no'} |")
    out.append("")
print("\n".join(out))
