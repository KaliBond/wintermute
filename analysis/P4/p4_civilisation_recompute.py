"""P4 three-domain extension: recompute canonical CAMS operators for the
civilisation panel (Rome, Latium Vetus) plus a corporate check entity (WorldCom),
validate every row against the stored Node Value, and evaluate the frozen
criteria in P4_civilisation_extension_spec.md §4.

Usage: python analysis/P4/p4_civilisation_recompute.py  (from repo root)
Writes: analysis/P4/P4_civilisation_recomputed_results.csv
"""
import csv
import math
import os
import sys

import numpy as np
from scipy import stats

NODES = ["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"]

SOURCES = [
    ("Rome", "cleaned_datasets/Rome_CAMS_recalculated_cleaned.csv"),
    ("Latium Vetus", "cleaned_datasets/LatimVetus_ENS_460_2010_cleaned.csv"),
    ("WorldCom", "analysis/P4/WorldCom_ENS.csv"),
]

# Audited comparison bands (operator_portability_synthesis.md, two audit passes)
BANDS = {
    "corporate": (0.076, 0.448),
    "france": (0.067, 0.491),
    "denmark": (0.223, 0.876),
}


def load(path):
    """Return {year: [(C,K,S,A) per node in NODES order]} with row validation."""
    years = {}
    violations = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            ent = row.get("Entity") or row.get("Society") or row.get("Nation")
            node = row["Node"].strip()
            if node not in NODES:
                continue
            try:
                C, K, S, A = (float(row["Coherence"]), float(row["Capacity"]),
                               float(row["Stress"]), float(row["Abstraction"]))
            except (KeyError, ValueError) as exc:
                violations.append((ent, row.get("Year"), node, f"unparseable: {exc}"))
                continue
            v_calc = C + K + 0.5 * A - S
            v_stored = row.get("Node Value")
            if v_stored not in (None, ""):
                if abs(v_calc - float(v_stored)) > 0.051:
                    violations.append((ent, row.get("Year"), node,
                                       f"V mismatch: calc {v_calc:.3f} vs stored {v_stored}"))
            years.setdefault(int(float(row["Year"])), {})[node] = (C, K, S, A)
    out = {}
    for yr, nd in years.items():
        if len(nd) == 8:
            out[yr] = [nd[n] for n in NODES]
        else:
            violations.append((None, yr, None, f"omitted: {len(nd)}/8 nodes"))
    return out, violations


def operators(rows):
    q = np.array([(0.6 * C + 0.4 * A) / 10.0 for C, K, S, A in rows])
    s = np.array([r[2] for r in rows])
    W = np.sqrt(np.outer(q, q)) * 2.0 ** (-(s[:, None] + s[None, :]) / 10.0)
    np.fill_diagonal(W, 0.0)
    iu = np.triu_indices(len(rows), 1)
    B_bar = W[iu].mean()
    L = np.diag(W.sum(axis=1)) - W
    lam2 = np.sort(np.linalg.eigvalsh(L))[1]
    return B_bar, lam2


def containment(vals, band):
    lo, hi = band
    return 100.0 * np.mean([(lo <= v <= hi) for v in vals])


def main():
    results = []
    all_violations = []
    for ent, path in SOURCES:
        if not os.path.exists(path):
            sys.exit(f"missing source file: {path}")
        data, violations = load(path)
        all_violations += violations
        for yr in sorted(data):
            B_bar, lam2 = operators(data[yr])
            results.append((ent, yr, round(B_bar, 6), round(lam2, 6)))
        print(f"{ent}: {len(data)} entity-years, {len(violations)} validation flags")

    out_path = "analysis/P4/P4_civilisation_recomputed_results.csv"
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["entity", "year", "B_bar", "lambda2"])
        w.writerows(results)
    print(f"wrote {out_path}")

    if all_violations:
        print("\nVALIDATION FLAGS (never silently corrected):")
        for v in all_violations:
            print("  ", v)

    print("\n--- Frozen criteria (spec §4) ---")
    by_ent = {}
    for ent, yr, b, l in results:
        by_ent.setdefault(ent, {"B": [], "L": []})
        by_ent[ent]["B"].append(b)
        by_ent[ent]["L"].append(l)
    for ent, d in by_ent.items():
        B, L = np.array(d["B"]), np.array(d["L"])
        rho = np.corrcoef(B, L)[0, 1]
        verdict = "PASS" if rho >= 0.85 else "TRIGGER (F-P4.1-C)"
        print(f"P.4.1-C {ent}: rho(B_bar,lambda2)={rho:.3f} -> {verdict}")
        for name, band in BANDS.items():
            print(f"  containment in {name} band {band}: {containment(B, band):.1f}%")
    civ = [e for e in by_ent if e != "WorldCom"]
    if len(civ) == 2:
        a, b = (np.array(by_ent[e]["B"]) for e in civ)
        ks = stats.ks_2samp(a, b)
        pooled_sd = math.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
        print(f"within-domain heterogeneity: KS D={ks.statistic:.3f} (p={ks.pvalue:.4g}), "
              f"Cohen's d={(a.mean()-b.mean())/pooled_sd:.2f}")
    print("NOTE: bridge/separation vs the pooled corporate distribution requires the "
          "corporate B_bar series; recompute it from the audited synthesis source CSVs "
          "and evaluate P.4.4-C (see spec §5 step 2).")


if __name__ == "__main__":
    main()
