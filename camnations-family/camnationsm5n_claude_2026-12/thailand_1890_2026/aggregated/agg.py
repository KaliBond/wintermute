import csv, glob, math, os, re, statistics, sys
from collections import defaultdict

NODES = ["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
DIMS = ["C","K","S","A"]
SOC = "Thailand"
BATCHES = [1,2,3,4,5,6]

def num(x):
    x = x.strip().strip('"')
    if x.upper() == "NA" or x == "":
        return None
    try:
        return int(round(float(x)))
    except ValueError:
        return None

# scorer -> (year,node) -> [C,K,S,A]; keep later batch occurrence
data = {}
seam_diffs = []
seam_cells = 0
problems = []
for s in range(1,6):
    cells = {}
    for b in BATCHES:
        p = f"/home/claude/scores/s{s}_b{b}.csv"
        if not os.path.exists(p):
            problems.append(f"missing {p}")
            continue
        rows = []
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("```"):
                continue
            if line.startswith("Society,"):
                continue
            parts = next(csv.reader([line]))
            if len(parts) < 7:
                problems.append(f"bad row {p}: {line}")
                continue
            try:
                yr = int(parts[1])
            except ValueError:
                problems.append(f"bad year {p}: {line}")
                continue
            node = parts[2].strip()
            if node not in NODES:
                problems.append(f"bad node {p}: {line}")
                continue
            rows.append(((yr,node),[num(v) for v in parts[3:7]]))
        batch_cells = dict(rows)
        for k,v in batch_cells.items():
            if k in cells:
                seam_cells += 1
                for a,c in zip(cells[k], v):
                    if a is not None and c is not None:
                        seam_diffs.append(abs(a-c))
            cells[k] = v  # later occurrence wins
    data[s] = cells

years = list(range(1890,2027))
out1, out2 = [], []

def fmt(x, nd):
    return "NA" if x is None else f"{x:.{nd}f}"

for y in years:
    means = {}
    sds = {}
    neff = {}
    narate = {}
    vrange = {}
    for n in NODES:
        vals = {d:[] for d in range(4)}
        nacount = 0
        vlist = []
        for s in range(1,6):
            sc = data[s].get((y,n))
            if sc is None:
                sc = [None]*4
            for d in range(4):
                if sc[d] is None:
                    nacount += 1
                else:
                    vals[d].append(sc[d])
            if all(v is not None for v in sc):
                vlist.append(sc[0]+sc[1]-sc[2]+0.5*sc[3])
        m, sd, ne = [], [], []
        for d in range(4):
            v = vals[d]
            ne.append(len(v))
            if len(v) >= 3:
                m.append(round(statistics.mean(v),1))
                sd.append(round(statistics.stdev(v),2))
            else:
                m.append(None); sd.append(None)
        means[n] = m; sds[n] = sd
        neff[n] = min(ne)
        narate[n] = round(nacount/20,2)
        if len(vlist) >= 3:
            vrange[n] = (max(vlist)-min(vlist), min(vlist), max(vlist))
        else:
            vrange[n] = (None,None,None)
    # bond
    for n in NODES:
        C,K,S,A = means[n]
        nv = None
        if None not in (C,K,S,A):
            nv = round(C+K-S+0.5*A,1)
        bn = 0; bs = None
        if None not in (C,S,A):
            bl = []
            for m2 in NODES:
                if m2 == n: continue
                C2,K2,S2,A2 = means[m2]
                if None in (C2,S2,A2): continue
                bl.append((0.6*C*C2+0.4*A*A2)*math.exp(-(S+S2)/20))
            bn = len(bl)
            if bn >= 4:
                bs = round(sum(bl)/bn,3)
        out1.append([SOC,y,n]+[fmt(v,1) for v in means[n]]+[fmt(nv,1), fmt(bs,3)])
        vr = vrange[n]
        out2.append([SOC,y,n]+[fmt(v,2) for v in sds[n]]+[fmt(vr[0],1),fmt(vr[1],1),fmt(vr[2],1),neff[n],f"{narate[n]:.2f}",bn])

h1 = ["Society","Year","Node","Coherence","Capacity","Stress","Abstraction","Node Value","Bond Strength"]
h2 = ["Society","Year","Node","C_sd","K_sd","S_sd","A_sd","V_range","V_min","V_max","n_eff","NA_rate","bond_n"]
os.makedirs("/home/claude/final", exist_ok=True)
with open("/home/claude/final/Thailand 1890-2026 block1 ensemble mean.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(h1); w.writerows(out1)
with open("/home/claude/final/Thailand 1890-2026 block2 envelope.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(h2); w.writerows(out2)

seam = f"SEAM: n_overlap_cells={seam_cells}, mean_abs_diff={(sum(seam_diffs)/len(seam_diffs) if seam_diffs else 0):.2f}, max_abs_diff={(max(seam_diffs) if seam_diffs else 0):.2f}"
open("/home/claude/final/seam.txt","w").write(seam+"\n")
print(seam)
print("problems:", problems[:20], len(problems))

# verification
bad = 0
for r1, r2 in zip(out1, out2):
    nacnt = sum(1 for v in r1[3:7] if v == "NA")
    if nacnt and (r1[7] != "NA" or r1[8] != "NA"):
        # NV must be NA if any of C,K,S,A NA; Bond NA if C,S,A NA
        if r1[7] != "NA": bad += 1; print("NV rule", r1)
    neff = r2[10]; nar = float(r2[11])
    if (neff < 5) != (nar > 0):
        bad += 1; print("neff/NArate mismatch", r2)
    if r1[8] == "NA" and not (r2[12] < 4 or r2[12] == 0): bad += 1; print("bond rule", r1, r2)
print("rows", len(out1), len(out2), "violations", bad)
vr = [r[7] for r in out2 if r[7] != "NA"]
print("V_range distinct values:", len(set(vr)))
# NA stats
print("mean NA_rate overall:", round(sum(float(r[11]) for r in out2)/len(out2),3))
