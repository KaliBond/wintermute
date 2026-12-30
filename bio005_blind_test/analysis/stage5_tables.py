"""Format the Stage 5 H1 tables (markdown) from results/*.csv. No new statistics are computed here."""
import json
import pathlib
import sys

import pandas as pd

res = pathlib.Path(sys.argv[1])
pr = pd.read_csv(res / "stage5_per_run.csv")
pv = pd.read_csv(res / "stage5_per_provider.csv")
cons = pd.read_csv(res / "stage5_consensus_vs_keys.csv")
pairs = pd.read_csv(res / "stage5_pairwise_ari.csv")
h = json.load(open(res / "prereg_h1" / "h1_results.json"))
f3 = lambda x: f"{x:.3f}"
f2 = lambda x: f"{x:.2f}"


def pfmt(p):
    return "0.0001" if p <= 0.00011 else f"{p:.4f}"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


short = lambda s: s.split("__")[0] + " " + s.split("__")[1] + " " + s.split("__")[-1]
t1 = pd.DataFrame({
    "Run": pr["run"].map(short), "K": pr["K"], "Crit C (run)": pr["criterion_C_run"], "Mixing": pr["mixing"].map(f2),
    "ARI CAMS": pr["ari_CAMS_obs"].map(f3), "Null mean": pr["ari_CAMS_null_mean"].map(f3), "Null SD": pr["ari_CAMS_null_sd"].map(f3),
    "p": pr["ari_CAMS_p"].map(pfmt), "ARI AGIL": pr["ari_AGIL_obs"].map(f3), "p ": pr["ari_AGIL_p"].map(pfmt),
    "ARI Miller": pr["ari_Miller_obs"].map(f3), "p  ": pr["ari_Miller_p"].map(pfmt)})
t2 = pd.DataFrame({
    "Provider": pv["provider"], "K per run": pv["K_values"].str.replace(";", ", "), "Median K": pv["median_K"].astype(int),
    "Crit C": pv["criterion_C_provider"], "Mean mixing": pv["mean_mixing"].map(f2),
    "Mean ARI CAMS": pv["mean_ari_CAMS"].map(f3), "Mean ARI AGIL": pv["mean_ari_AGIL"].map(f3), "Mean ARI Miller": pv["mean_ari_Miller"].map(f3),
    "Runs passing A (CAMS)": pv["runs_A_pass_CAMS"].astype(str) + " of " + pv["runs"].astype(str),
    "Within-provider pairwise ARI": pv["within_provider_mean_pairwise_ari"].map(f3),
    "Weak consensus (<0.20)": pv["weak_consensus"].map({True: "yes", False: "no"})})
c = cons.copy()
t3 = pd.DataFrame({"Consensus cut": c["consensus_k"], "Key": c["key"], "ARI": c["ari_obs"].map(f3), "Null mean": c["ari_null_mean"].map(f3),
                   "Null SD": c["ari_null_sd"].map(f3), "Null 95th": c["ari_null_p95"].map(f3), "p": c["ari_p"].map(pfmt)})
within = pairs[pairs.same_provider]
across = pairs[~pairs.same_provider]
rows = [("All 66 run pairs", pairs), ("Within provider (12 pairs)", within), ("Across providers (54 pairs)", across)]
t4a = pd.DataFrame({"Set": [n for n, _ in rows], "Mean pairwise ARI": [f3(d["ari"].mean()) for _, d in rows],
                    "Pairs below 0.20": [f"{(d['ari'] < 0.20).sum()} of {len(d)}" for _, d in rows],
                    "Weak consensus (mean < 0.20)": ["yes" if d["ari"].mean() < 0.20 else "no" for _, d in rows]})
pairs["pp"] = pairs.apply(lambda r: " x ".join(sorted([r.provider_a, r.provider_b])) if r.provider_a != r.provider_b else r.provider_a + " (within)", axis=1)
g = pairs.groupby("pp")["ari"].agg(["mean", "min", "max", "count"]).reset_index()
t4b = pd.DataFrame({"Provider pairing": g["pp"], "Mean ARI": g["mean"].map(f3), "Min": g["min"].map(f3), "Max": g["max"].map(f3), "Pairs": g["count"]})
nest = []
for p, d in pr.groupby("provider"):
    for key in ("CAMS", "AGIL", "Miller"):
        nest.append({"Provider": p, "Key": key, "Homogeneity": f3(d[f"homogeneity_{key}_obs"].mean()), "Null mean": f3(d[f"homogeneity_{key}_null_mean"].mean()),
                     "Excess": f3((d[f"homogeneity_{key}_obs"] - d[f"homogeneity_{key}_null_mean"]).mean()),
                     "Mean z": f2(d[f"homogeneity_{key}_z"].mean()), "Purity": f3(d[f"purity_{key}_obs"].mean()), "Purity null": f3(d[f"purity_{key}_null_mean"].mean())})
t5 = pd.DataFrame(nest)
c8 = cons[cons.consensus_k == 8]
t6 = pd.DataFrame({"Key (consensus cut at 8)": c8["key"], "Homogeneity": c8["homogeneity_obs"].map(f3), "Null mean": c8["homogeneity_null_mean"].map(f3),
                   "z": c8["homogeneity_z"].map(f2), "Purity": c8["purity_obs"].map(f3), "Purity null": c8["purity_null_mean"].map(f3), "p (homogeneity)": c8["homogeneity_p"].map(pfmt)})
nodes = pd.DataFrame({"CAMS function": list(h["node_f1"].keys()), "F1 of matched consensus group": [f2(v["f1"]) for v in h["node_f1"].values()]})
mc = pd.DataFrame(h["mixing_clusters"])
t7 = pd.DataFrame({"Consensus group": mc["cluster"], "Items": mc["size"], "Cell": mc["cell"].map(f2), "Colony": mc["colony"].map(f2), "Institution": mc["institution"].map(f2), "Domain entropy": mc["entropy"].map(f2)})
out = []
for name, t in [("T1 per run", t1), ("T2 per provider", t2), ("T3 consensus vs keys", t3), ("T4a pairwise summary", t4a), ("T4b pairwise by provider pairing", t4b),
                ("T5 nesting per provider (exploratory)", t5), ("T6 nesting of consensus 8 (exploratory)", t6), ("T7 per-node F1", nodes), ("T8 consensus groups by domain", t7)]:
    out.append(f"<!-- {name} -->\n" + md(t) + "\n")
(res / "stage5_tables.md").write_text("\n".join(out))
print("ok")
