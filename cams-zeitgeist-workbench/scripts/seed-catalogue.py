"""Normalise saved CAMS tables. Distinct file hashes remain distinct; no model-generated data."""
import csv, json, re, hashlib, math, sys, pathlib, collections
ROOT=pathlib.Path(sys.argv[1]); OUT=pathlib.Path("public/catalogue");OUT.mkdir(exist_ok=True,parents=True)
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
norm=lambda s:re.sub(r'[^a-z0-9]','',s.lower())
def n(x):
 try:
  v=float(x);return v if math.isfinite(v) else None
 except:return None
def get(r,*ks):
 for k in ks:
  if norm(k) in r and str(r[norm(k)]).strip()!='': return str(r[norm(k)]).strip()
 return ''
def date(r):
 p=get(r,'Period','Quarter','Year','Date','Time')
 y=get(r,'Year')
 if re.fullmatch(r'[1-4]',p) and y:p=y+'Q'+p
 m=re.fullmatch(r'(\d{3,4})\s*[- ]?\s*[Qq]([1-4])',p)
 if m:return int(m[1])+(int(m[2])-1)/4,m[1]+'Q'+m[2]
 v=n(p)
 return (v,str(int(v)) if v==int(v) else str(v)) if v is not None else (None,p)
def society(x): 
 return {'united states':'USA','united states of america':'USA','u.s.a.':'USA','us':'USA','united kingdom':'UK','great britain':'UK'}.get(x.lower(),x)
def keyname(s):
 s=s.lower().removesuffix('.csv');s=re.sub(r'\s*\(\d+\)\s*','',s)
 s=re.sub(r'block[12]','block',s);s=re.sub(r'raw[ _-]*envelope|ensemble[ _-]*mean|ensemblemean|ensemble|envelope|nodevalues','',s);s=s.replace('test','')
 return norm(s)
def suffix(s):return '-'.join(re.findall(r'\((\d+)\)',s))
items=[];envelopes=[];skips=[];hashes={}; groups={}
# sort newer input page first then file name; preserve provenance from identical copies
for p in sorted(ROOT.rglob('*.csv'),key=lambda x:(str(x.parent),x.name)):
 raw=p.read_bytes();h=hashlib.sha256(raw).hexdigest()
 if h in hashes:
  for x in hashes[h]:x['aliases'].append(p.name)
  continue
 rowsby=collections.defaultdict(list);seen=collections.defaultdict(set);dups=collections.Counter();bad=0
 try:
  reader=csv.DictReader(raw.decode('utf-8-sig',errors='replace').splitlines())
  keys={norm(k) for k in (reader.fieldnames or [])}
  kind='mean' if ({'coherence','capacity','stress','abstraction'}<=keys or {'c','k','s','a'}<=keys) else 'envelope' if ('vmin' in keys or 'csd' in keys or 'sdcoherence' in keys) else None
  if not kind or 'node' not in keys:skips.append({'source':p.name,'reason':'Not a node-level mean or envelope table'});continue
  for rr in reader:
   r={norm(str(k)):str(v or '') for k,v in rr.items() if k}
   node=get(r,'Node','Function').capitalize(); t,label=date(r);sc=society(get(r,'Society','Nation','Entity','Country'))
   if node not in NODES or t is None or not sc:bad+=1;continue
   k=(label,node)
   if k in seen[sc]:dups[sc]+=1;continue
   seen[sc].add(k)
   if kind=='mean':
    c,k,s,a=[n(get(r,*x)) for x in [('Coherence','C'),('Capacity','K'),('Stress','S'),('Abstraction','A')]]
    if None in (c,k,s,a):bad+=1;continue
    v=n(get(r,'Node Value','Node_Value_Calc','Node_Value_JUNO','Node_Value_v2','NV','V'))
    b=n(get(r,'Bond Strength','Bond_Strength_Calc','Bond_Strength_JUNO','Bond'))
    sbd=n(get(r,'SBD_Calc','System_Bond_Density_JUNO','SBD'));l2=n(get(r,'Lambda2_Calc','Lambda2'))
    row={'t':t,'date':label,'node':node,'C':c,'K':k,'S':s,'A':a}
    for key,val in [('sourceV',v),('B',b),('SBD',sbd),('L2',l2)]:
     if val is not None:row[key]=val
   else:
    row={'t':t,'date':label,'node':node}
    for key,aliases in {'Vmin':['V_min'],'Vmax':['V_max'],'Csd':['C_sd','SD_Coherence'],'Ksd':['K_sd','SD_Capacity'],'Ssd':['S_sd','SD_Stress'],'Asd':['A_sd','SD_Abstraction'],'n':['n_eff'],'NA':['NA_rate']}.items():
     v=n(get(r,*aliases))
     if v is not None:row[key]=v
   rowsby[sc].append(row)
 except Exception as e:skips.append({'source':p.name,'reason':str(e)});continue
 made=[]
 for sc,rs in rowsby.items():
  if not rs:continue
  rs.sort(key=lambda r:(r['t'],NODES.index(r['node'])))
  id=('seed-' if kind=='mean' else 'env-')+hashlib.sha256((h+sc).encode()).hexdigest()[:20]
  m={'id':id,'society':sc,'source':p.name,'aliases':[],'hash':h,'kind':kind,'start':rs[0]['date'],'end':rs[-1]['date'],'count':len(rs),'dates':len(set(r['date'] for r in rs)),'seed':True,'created':'2026-12-19T00:00:00Z','key':keyname(p.name),'suffix':suffix(p.name),'duplicateRows':dups[sc],'skippedRows':bad,'quarterly':any('Q' in r['date'] for r in rs)}
  (OUT/(id+'.json')).write_text(json.dumps({'rows':rs},separators=(',',':')))
  (items if kind=='mean' else envelopes).append(m);made.append(m)
 hashes[h]=made
 if not made:skips.append({'source':p.name,'reason':'No usable node-level records'})
# associate only a uniquely identified matching version by base name and matching time span.
# duplicate upload suffixes count as naming evidence, not mathematical identity.
for m in items:
 candidates=[e for e in envelopes if e['society'].lower()==m['society'].lower() and e['start']==m['start'] and e['end']==m['end'] and e['quarterly']==m['quarterly']]
 exact=[e for e in candidates if e['key']==m['key']]
 # inspect alternative filenames of byte-identical uploads
 same=[e for e in exact if e['suffix']==m['suffix'] or any(suffix(a)==m['suffix'] for a in e['aliases'])]
 if len(same)==1:m['envelopeId']=same[0]['id'];m['match']='Matching filename/version and period; verify provenance'
 elif len(exact)==1:m['envelopeId']=exact[0]['id'];m['match']='Matching series and period; verify provenance'
 else:m['match']='Select matching envelope manually' if candidates else 'No matching envelope in catalogue'
 m['envelopeChoices']=[e['id'] for e in candidates]
for m in items+envelopes:
 m.pop('key',None);m.pop('suffix',None)
items.sort(key=lambda x:(x['society'].lower(),not ('block1' in x['source'].lower() or 'ensemble' in x['source'].lower()),x['source'].lower()))
(OUT/'index.json').write_text(json.dumps({'datasets':items,'envelopes':envelopes,'skipped':skips,'sourceFiles':len(list(ROOT.rglob('*.csv')))},separators=(',',':')))
print('Datasets:',len(items),'societies:',len(set(x['society'] for x in items)),'envelopes:',len(envelopes),'matched:',sum('envelopeId'in m for m in items),'skipped:',skips)
