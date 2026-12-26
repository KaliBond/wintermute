import re,sys
f=sys.argv[1]
lines=open(f).read().strip().split("\n")
g={}
for l in lines:
    y,r=l.split(":",1); g[int(y)]={p.split()[0]:p.split()[1:] for p in r.split(";") if p.strip()}
def s(y,spec):
    for part in spec.split(";"):
        p=part.split()
        if len(p)==1: g[y].pop(p[0],None)
        else: g[y][p[0]]=p[1:]
s(1835,"H 4 3 7 3"); s(1836,"H 4 3 6 3")
s(1853,"L 4 5 7 5"); s(1854,"L 4 5 6 5")
s(1873,"Ha 4 4 7 3"); s(1874,"Ha 4 4 6 3"); s(1875,"Ha 4 4 5 3")
s(1881,"Sh 4 4 6 5"); s(1882,"Sh 4 4 5 5")
s(1907,"St")
s(1919,"F 3 3 8 6; Ha 3 3 8 3"); s(1920,"Ha 3 3 7 3"); s(1921,"F 3 3 7 6; St 3 4 7 3")
s(1923,"St 3 5 7 3"); s(1926,"St 4 5 7 3")
s(1941,"Cr 5 5 6 6"); s(1942,"Cr 4 4 7 5")
s(1954,"F 5 4 7 6; H 5 5 7 6"); s(1955,"F 5 5 6 6; H 5 5 6 6"); s(1956,"F 5 5 5 6; H 5 5 5 6")
s(1969,"Sh 6 6 6 6")
s(1964,"St 3 4 7 4"); s(1966,"St 4 5 6 4"); s(1970,"St 4 5 6 5")
s(1982,"H 6 5 8 5; F 4 4 8 5"); s(1983,"H 6 5 7 5; F 4 4 7 5")
s(1989,"Sh 5 4 7 5; H 5 5 7 5"); s(1990,"Sh 5 4 6 5; H 5 5 6 5")
s(2013,"H 4 5 7 5; F 4 4 8 6; L 4 6 7 6"); s(2014,"H 5 5 6 5; St 4 4 7 5; Ar 5 5 6 4")
s(2016,"St 4 5 6 5")
s(2017,"St 4 5 7 5")
s(2018,"Cr 5 5 7 6; L 3 6 8 6"); s(2019,"Cr 5 5 8 6; L"); s(2021,"Cr 5 5 7 6")
out=[]
for y in sorted(g):
    out.append(f"{y}: "+"; ".join(k+" "+" ".join(v) for k,v in g[y].items()))
open(f,"w").write("\n".join(out)+"\n")
