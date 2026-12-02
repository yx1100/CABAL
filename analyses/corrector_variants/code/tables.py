#!/usr/bin/env python3
"""Print Markdown tables from variants.py summary JSON: python tables.py FILE."""
import json
import sys

summary = json.load(open(sys.argv[1]))["summary"]
pct = lambda x: f"{100 * x:.2f}"


def ci(c):
    b, p = c["bootstrap"], c["permutation"]["p_value"]
    return (f"{100 * b['mean_difference']:+.2f} "
            f"[{100 * b['ci_95'][0]:+.2f}, {100 * b['ci_95'][1]:+.2f}] "
            f"p={p:.3g}")


print("| variant | RIA | Macro-F1 | Wolf-F1 | exact | NLL | Brier |")
print("|---|---|---|---|---|---|---|")
for name, v in summary.items():
    t, p = v["terminal_metrics"], v["probabilistic_metrics"]
    print(f"| {name} | {pct(t['ria'])} | {pct(t['macro_f1'])} | "
          f"{pct(t['wolf_f1'])} | {pct(t['game_exact_match'])} | "
          f"{p['nll']:.4f} | {p['brier']:.4f} |")
for ref in ("vs_full", "vs_dhi_only"):
    print(f"\nPaired difference {ref} (variant minus reference, points; "
          "95% bootstrap CI, sign-flip p)\n")
    print("| variant | RIA | Macro-F1 | Wolf-F1 | exact |")
    print("|---|---|---|---|---|")
    for name, v in summary.items():
        c = v[ref]
        print(f"| {name} | " + " | ".join(
            ci(c[m]) for m in ("ria", "macro_f1", "wolf_f1",
                               "game_exact_match")) + " |")
