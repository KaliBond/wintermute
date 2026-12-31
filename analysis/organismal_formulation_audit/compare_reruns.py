#!/usr/bin/env python3
"""Does cognition-margin alignment survive rescoring?

Compares two alignment CSVs written by audit_realdata.py. A society-year present
in both, with any changed value, now comes from a different scoring run.

Usage: python3 -I compare_reruns.py <old_alignment.csv> <new_alignment.csv>
"""
import sys
import pandas as pd

K, A, V = ["Society", "Year"], "align_corr_AC_M", "V_mean"
old, new = (pd.read_csv(p) for p in sys.argv[1:3])
vals = [c for c in old.columns if c not in K]
m = old.merge(new, on=K, suffixes=("_o", "_n"))
changed = pd.concat([(m[c + "_o"] != m[c + "_n"]) & ~(m[c + "_o"].isna() & m[c + "_n"].isna())
                     for c in vals], axis=1).any(axis=1)
r = m[changed].dropna(subset=[f"{A}_o", f"{A}_n"])
neg_o, neg_n = r[f"{A}_o"] < 0, r[f"{A}_n"] < 0
rho = lambda d, c: d[f"{c}_o"].corr(d[f"{c}_n"], method="spearman")

print(f"society-years in both: {len(m)}; rescored: {len(r)} in {r.Society.nunique()} societies")
print(f"Spearman old vs new, pooled: alignment {rho(r, A):.2f}, V_mean {rho(r, V):.2f}")
by = pd.DataFrame({s: {"n": len(g), "rho_alignment": rho(g, A), "rho_V_mean": rho(g, V),
                       "neg_old": (g[f"{A}_o"] < 0).sum(), "neg_new": (g[f"{A}_n"] < 0).sum()}
                   for s, g in r.groupby("Society")}).T
print(f"median within-society Spearman: alignment {by.rho_alignment.median():.2f}, V_mean {by.rho_V_mean.median():.2f}")
print(f"negative alignment: old {neg_o.sum()}, new {neg_n.sum()}, both {(neg_o & neg_n).sum()}")
print(by.round(2).to_string())
