export const NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow'] as const;
export const PALADINS=['Sovereign','Sentinel','Oracle','Custodian','Artificer','Sustainer','Remembrancer','Voyager'];
export const COLORS=['#a14e34','#6375af','#847339','#34867e','#964b88','#b37731','#305c76','#6e8f46'];
export type NodeName=typeof NODES[number];
export type Row={t:number,date:string,node:string,C:number,K:number,S:number,A:number,sourceV?:number,B?:number,SBD?:number,L2?:number};
export type Envelope={t:number,date:string,node:string,Vmin?:number,Vmax?:number,Csd?:number,Ksd?:number,Ssd?:number,Asd?:number,n?:number,NA?:number};
export type Meta={id:string,society:string,source:string,aliases?:string[],hash?:string,start:string,end:string,count:number,dates:number,seed?:boolean,created:string,quarterly?:boolean,envelopeId?:string,envelopeChoices?:string[],match?:string,duplicateRows?:number,skippedRows?:number,revisionOf?:string,version?:string,envelopeSource?:string,kind?:string};
export type Data={rows:Row[],envelope?:Envelope[],sourceCsv?:string,envelopeCsv?:string};
export type RecordItem={id:string,kind:'reading'|'triptych'|'note',created:string,datasetId:string,datasetTitle:string,envelopeId?:string,start:string,end:string,title:string,body:string,category?:string,source?:string,parent?:string,status?:string};
export const METRICS:Record<string,string>={V:'Node value (V)',C:'Coherence (C)',K:'Capacity (K)',S:'Stress (S)',A:'Abstraction (A)',M:'Margin (K − S)',G:'Integration (A × C)',sigma:'Activation (σ = G × M)',B:'Supplied bond strength'};
export const SYSTEM:Record<string,string>={meanV:'Mean node value (V̄)',meanS:'Mean stress (S̄)',psi:'Ψ · Coherence × abstraction',phi:'Φ · Capacity × stress',theta:'Θ · Φ / Ψ',gamma:'Γ · Ψ − Φ',rho:'ρ · Ā / C̄',tau:'τ · K̄ / S̄',totalSigma:'Total activation (Σσ)',SBD:'Supplied system bond density',L2:'Supplied λ₂'};
export const fmt=(n:number|null|undefined,d=2)=>typeof n==='number'&&Number.isFinite(n)?n.toFixed(d):'—';
export const avg=(n:number[])=>n.length?n.reduce((a,b)=>a+b,0)/n.length:NaN;
export const metric=(r:Row,k:string):number=>k==='V'?r.C+r.K+.5*r.A-r.S:k==='M'?r.K-r.S:k==='G'?r.A*r.C:k==='sigma'?r.A*r.C*(r.K-r.S):Number((r as any)[k]??NaN);
export const key=(r:{date:string,node:string})=>r.date+'|'+r.node;
export const dt=(s:string)=>{const m=s.match(/^(\d{3,4})\s*[- ]?\s*Q([1-4])$/i);return m?+m[1]+(+m[2]-1)/4:Number(s)};
export function group(rows:Row[]){
 const m=new Map<string,Row[]>();for(const r of rows){if(!m.has(r.date))m.set(r.date,[]);m.get(r.date)!.push(r)}
 return [...m.entries()].map(([date,rs])=>({date,t:rs[0].t,rs})).sort((a,b)=>a.t-b.t)
}
export function system(rows:Row[]){
 return group(rows).map(({date,t,rs})=>{
 const complete=NODES.every(n=>rs.some(r=>r.node===n))&&rs.length===8;
 const psi=rs.reduce((s,r)=>s+metric(r,'G'),0),phi=rs.reduce((s,r)=>s+r.K*r.S,0);
 const c=avg(rs.map(r=>r.C)),a=avg(rs.map(r=>r.A)),k=avg(rs.map(r=>r.K)),s=avg(rs.map(r=>r.S));
 const sb=rs.map(r=>r.SBD).filter((v):v is number=>typeof v==='number');
 const l2=rs.map(r=>r.L2).filter((v):v is number=>typeof v==='number');
 const val={date,t,complete,count:rs.length,meanV:avg(rs.map(r=>metric(r,'V'))),meanS:s,psi,phi,theta:psi?phi/psi:NaN,gamma:psi-phi,rho:c?a/c:NaN,tau:s?k/s:NaN,totalSigma:rs.reduce((s,r)=>s+metric(r,'sigma'),0),SBD:avg(sb),L2:avg(l2)};
 if(!complete)for(const k of Object.keys(SYSTEM))(val as any)[k]=NaN;
 return val
 })
}
export function ruptures(rows:Row[],quarterly=false){
 const grouped=group(rows);const all=system(rows);
 return all.slice(1).flatMap((r,i)=>{
 const prev=all[i];if(!r.complete||!prev.complete)return[];
 const changes=NODES.map(n=>{const a=grouped[i].rs.find(x=>x.node===n)!,b=grouped[i+1].rs.find(x=>x.node===n)!;return {node:n,dV:metric(b,'V')-metric(a,'V'),dM:metric(b,'M')-metric(a,'M'),dG:metric(b,'G')-metric(a,'G'),dSigma:metric(b,'sigma')-metric(a,'sigma'),dS:b.S-a.S}}).sort((a,b)=>Math.abs(b.dV)-Math.abs(a.dV));
 return [{date:r.date,from:prev.date,t:r.t,fromT:prev.t,gap:r.t-prev.t>(quarterly?.251:1.001),dV:r.meanV-prev.meanV,dS:r.meanS-prev.meanS,dSigma:r.totalSigma-prev.totalSigma,theta:r.theta,changes,driver:changes[0]}]
 }).sort((a,b)=>Math.abs(b.dV)-Math.abs(a.dV))
}
const normal=(v:string)=>v.toLowerCase().replace(/[^a-z0-9]/g,'');
export function csvParse(text:string){
 const out:string[][]=[];let row:string[]=[],cell='',quoted=false;
 for(let i=0;i<text.length;i++){let c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){cell+='"';i++}else quoted=!quoted}
 else if(!quoted&&c===','){row.push(cell.trim());cell=''}
 else if(!quoted&&(c==='\n'||c==='\r')){if(c==='\r'&&text[i+1]==='\n')i++;row.push(cell.trim());if(row.some(Boolean))out.push(row);row=[];cell=''}else cell+=c}
 row.push(cell.trim());if(row.some(Boolean))out.push(row);if(quoted)throw Error('Unclosed CSV quotation.');
 return out
}
export function parseTable(text:string,isEnv=false){
 const [header,...raw]=csvParse(text);if(!header)throw Error('Empty CSV.');
 const h=header.map(normal);const idx=(aliases:string[])=>aliases.map(normal).map(a=>h.indexOf(a)).find(i=>i>=0)??-1;
 const nodeIdx=idx(['Node','Function']),socIdx=idx(['Society','Country','Entity','Nation']),yearIdx=idx(['Year']),periodIdx=idx(['Period','Quarter','Year','Date','Time']);
 if(nodeIdx<0||periodIdx<0)throw Error('CSV requires Node and Year or Period/Quarter columns.');
 const num=(a:string)=>a!==''&&a!==undefined&&Number.isFinite(Number(a))?Number(a):undefined;
 const read=(r:string[],aliases:string[])=>num(r[idx(aliases)]);
 const group:Record<string,any[]>={};const unique=new Set<string>();let skipped=0,duplicates=0;
 for(const r of raw){
 const node=NODES.find(n=>n.toLowerCase()===r[nodeIdx]?.toLowerCase());
 let date=r[periodIdx]||'';if(/^[1-4]$/.test(date)&&yearIdx>=0)date=r[yearIdx]+'Q'+date;
 date=date.replace(/^(\d{4})[ -]+Q/i,'$1Q').toUpperCase();let t=dt(date);
 const society=r[socIdx]?.trim()||'Unspecified society';
 if(!node||!Number.isFinite(t)){skipped++;continue}
 let val:any={t,date,node};const k=society+'|'+date+'|'+node;if(unique.has(k)){duplicates++;continue}
 if(isEnv){for(const [name,a] of Object.entries({Vmin:['V_min'],Vmax:['V_max'],Csd:['C_sd','SD_Coherence'],Ksd:['K_sd','SD_Capacity'],Ssd:['S_sd','SD_Stress'],Asd:['A_sd','SD_Abstraction'],n:['n_eff'],NA:['NA_rate']})){
 const v=read(r,a);if(v!==undefined)val[name]=v
 }if(Object.keys(val).length===3){skipped++;continue}}
 else{
 for(const [name,a] of Object.entries({C:['Coherence','C'],K:['Capacity','K'],S:['Stress','S'],A:['Abstraction','A'],sourceV:['Node Value','Node_Value_v2','Node_Value_Calc','Node_Value_JUNO','NV','V'],B:['Bond Strength','Bond_Strength_Calc','Bond_Strength_JUNO','Bond'],SBD:['SBD_Calc','System_Bond_Density_JUNO','SBD'],L2:['Lambda2_Calc','Lambda2']})) {const v=read(r,a);if(v!==undefined)val[name]=v}
 if(['C','K','S','A'].some(a=>val[a]===undefined)){skipped++;continue}}
 unique.add(k);(group[society]??=[]).push(val)
 }
 for(const g of Object.values(group))g.sort((a,b)=>a.t-b.t||NODES.indexOf(a.node)-NODES.indexOf(b.node));
 if(!Object.keys(group).length)throw Error('No usable '+(isEnv?'envelope':'ensemble')+' rows. Check column names and the eight CAMS nodes.');
 return {group,skipped,duplicates}
}
export function summary(rows:Row[]){
 const systems=system(rows).filter(r=>r.complete),first=systems[0],last=systems.at(-1);let low=systems.reduce((a,b)=>b.meanV<a.meanV?b:a,first),high=systems.reduce((a,b)=>b.meanV>a.meanV?b:a,first);
 const med=rows.map(r=>metric(r,'G')).sort((a,b)=>a-b);const threshold=med.length?med[Math.floor((med.length-1)/2)]:NaN;
 const nodes=NODES.map((node,i)=>{const data=rows.filter(r=>r.node===node).sort((a,b)=>a.t-b.t),a=data[0],b=data.at(-1);const M=b?metric(b,'M'):NaN,G=b?metric(b,'G'):NaN;
 const posture=M===0?'Margin boundary':!b?'Unobserved':G>=threshold?(M>0?'Vital':'Brilliant but fragile'):(M>0?'Nascent or dim':'Anxious or decoupled');
 return {node,paladin:PALADINS[i],a,b,M,G,posture,dV:a&&b?metric(b,'V')-metric(a,'V'):NaN,dM:a&&b?metric(b,'M')-metric(a,'M'):NaN,dG:a&&b?metric(b,'G')-metric(a,'G'):NaN,dSigma:a&&b?metric(b,'sigma')-metric(a,'sigma'):NaN}})
 return {first,last,low,high,threshold,nodes,systems}
}
const promises=['shape a common destiny','defend what I love','make the world intelligible','hold a future in trust','make what was impossible possible','keep others alive and the world running','remember those whom oblivion would take','bring distant worlds into contact'];
const imagery=['the council table','the watch at the threshold','the lesson and the argument','the storehouse and the ledger','the workbench and the measure','the meal and the daily shift','the record and the remembered name','the crossing and the exchange'];
export function readingDraft(rows:Row[],society:string,start:string,end:string,source:string,quarterly:boolean,envelope:Envelope[]=[],envelopeSource=''){
 const s=summary(rows);let r=ruptures(rows,quarterly);const first=s.first,last=s.last;
 const envMap=new Map(envelope.map(e=>[key(e),e]));const matches=rows.filter(row=>envMap.has(key(row))).length;
 const evidence=`# ${society} · ${start}–${end}\n\n## Descriptive findings — CAMS v2.0\nSource: ${source}. ${rows.length} node observations. ${s.systems.length} complete eight-node periods. Values are recalculated as V=C+K+0.5A−S.\n`+
 (first&&last?`Mean V: ${fmt(first.meanV)} (${first.date}) → ${fmt(last.meanV)} (${last.date}); maximum ${fmt(s.high?.meanV)} (${s.high?.date}); minimum ${fmt(s.low?.meanV)} (${s.low?.date}). Mean stress ${fmt(first.meanS)} → ${fmt(last.meanS)}. Θ ${fmt(first.theta)} → ${fmt(last.theta)}.\n`:'No complete eight-node system periods; aggregate claims withheld.\n')+
 (r.length?`Largest observed mean-V change: ${r[0].from} → ${r[0].date}: ${fmt(r[0].dV)}, largest node movement ${r[0].driver.node} (${fmt(r[0].driver.dV)}). ${r[0].gap?'Intervals contain a gap; timing is uncertain.':''}\n`:'')+
 `Integration: high means at or above the median of the selected node-period observations (G=${fmt(s.threshold)}); comparison is relative, not canonical.\n\n`+
 s.nodes.map(n=>n.b?`- ${n.node}: V ${fmt(n.a?metric(n.a,'V'):NaN)} → ${fmt(metric(n.b,'V'))} (${n.a?.date}–${n.b.date}); M ${fmt(n.M)}, G ${fmt(n.G)}, σ ${fmt(metric(n.b,'sigma'))}; ΔM ${fmt(n.dM)}, ΔG ${fmt(n.dG)}. Posture: ${n.posture}. ${(()=>{const rs=rows.filter(r=>r.node===n.node);const peak=rs.reduce((a,b)=>metric(b,'V')>metric(a,'V')?b:a);const low=rs.reduce((a,b)=>metric(b,'V')<metric(a,'V')?b:a);const e=envMap.get(key(n.b!));return 'Observed peak '+fmt(metric(peak,'V'))+' ('+peak.date+'), trough '+fmt(metric(low,'V'))+' ('+low.date+'); negative margin in '+rs.filter(r=>metric(r,'M')<0).length+'/'+rs.length+' observations.'+(e&&e.Vmin!==undefined&&e.Vmax!==undefined?' Endpoint V envelope ['+fmt(e.Vmin)+', '+fmt(e.Vmax)+'].':'')})()}`:`- ${n.node}: not observed.`).join('\n')+`\n\nEnvelope coverage: ${matches}/${rows.length} matching node observations${envelopeSource?' · '+envelopeSource:''}. Bounds are observed ensemble ranges, not confidence intervals; missing uncertainty is not zero uncertainty.\n`;
 const stances=(n:typeof s.nodes[number])=>n.M<0?'The demands of my calling exceed the capacity available to it.':n.M===0?'The capacity of my calling and its stress are in balance; little room remains for error.':'There is a positive margin for my calling; that says nothing about whether anyone will choose it.';
 const voiceTemplates=[
 (n:any)=>`At the council table I am offered a seal. I might shape a common destiny, but I cannot eat a seal or order a harvest into being. The Custodian brings the reckoning; the Oracle asks what the seal means. ${stances(n)} I can imagine a young successor refusing the easy promise of command and asking instead how a decision becomes a covenant.`,
 (n:any)=>`Listen: footsteps at the threshold. I am asked to defend what I love, and to remember whom the threshold was built to protect. ${stances(n)} The Sustainer prepares what supper there is; the Remembrancer keeps the record of what protection has cost. If another takes my watch, will courage mean defending a people, or merely defending the watch itself?`,
 (n:any)=>`A pupil interrupts the lesson. Good. The joy of my calling is making the world intelligible; its temptation is mistaking the lesson for the world. ${stances(n)} The Remembrancer puts an older account beside mine, and the Artificer asks whether either account works. I imagine the apprentice inheriting not a doctrine alone, but permission to ask another question.`,
 (n:any)=>`Open the ledger. What has been promised, what is stored, and what must remain for someone not yet born? ${stances(n)} I depend on the Sustainer's labour and the Voyager's arrival; I owe them more than an entry in a column. My successor must learn that possession is not stewardship, and that the future cannot always speak for itself.`,
 (n:any)=>`On the bench lies the thing that will not yet work. I turn it over; an apprentice laughs, then offers a better measure. ${stances(n)} The Oracle's explanation and the Archive's remembered technique meet in our hands. The desire to make something possible is a powerful invitation. But who will maintain the thing when the applause has ended?`,
 (n:any)=>`Before the celebration there is a meal to prepare. After it there is washing, mending and the next day's work. ${stances(n)} The Sovereign speaks of the future; the Voyager brings news of elsewhere. I ask whether they can see the people who make both journeys possible. My dignity ought not to depend on the rarity of my appearance in the story.`,
 (n:any)=>`I put a name beside a date. Someone has asked whose name deserves to survive. ${stances(n)} I pass the record to the Oracle, whose interpretation may change it, and to the Sovereign, who may prefer not to hear it. A successor can love the truth of a difficult inheritance without loving everything that inherited authority has done.`,
 (n:any)=>`At the crossing, an object changes hands and arrives carrying a story its maker never heard. I have been offered the pleasure of bringing distant worlds into contact. ${stances(n)} Yet every crossing depends upon crafted tools, stored provisions and hands that know the way. What happens when exchange rewards the traveller while forgetting the people who made departure possible?`
 ];
 const voices=s.nodes.map((n,i)=>`### ${n.node} · ${n.paladin}\n${n.b?voiceTemplates[i](n):'No measured trajectory for this voice; leave it unresolved.'}\n`).join('\n');
 return evidence+`\n\n## Imagined Paladin field reports — interpretive draft\nThese are conceptual voices, not historical testimony. Enrich with attested local objects, people and institutions before publication.\n\n`+voices+`\n## Chorus — interpretation\nThe eight callings do not rise and fall together. ${s.nodes.some(n=>n.b&&n.M<0)?'Negative endpoint margins appear in '+s.nodes.filter(n=>n.b&&n.M<0).map(n=>n.node).join(', ')+'.':'No measured endpoint function shows a negative margin.'} The historical question is how the society makes its necessary work desirable, distributes honour, and reproduces its successors. Test the imagined encounters against period sources; no score establishes prestige, consent or causality.\n\n## Residual question\nWho sustains the work that makes the most celebrated calling possible, and who will inherit it when the current bearer departs?\n`
}
export function promptReading(evidence:string){
 return `Write a CAMS Zeitgeist2 reading using only the measured observations below and explicitly sourced historical context. Australian English. Begin with a title locating society and dates, then trace the trajectory before interpreting the endpoint. Give eight distinct first-person imagined Paladin field reports (120–180 words each): Helm/Sovereign, Shield/Sentinel, Lore/Oracle, Stewards/Custodian, Craft/Artificer, Hands/Sustainer, Archive/Remembrancer, Flow/Voyager. Ask what makes the calling beguiling, what costs it imposes, who inherits/refuses it, and what other functions sustain it. Give each an attested local material motif or mark it conjectural. Write a polyphonic Chorus (200–300 words), one precise residual question. M=K−S, G=A×C, σ=GM. Check M and G separately, especially when σ seems to recover as G falls. A score is not evidence of glamour, consent, historical agency or causality. Maintain evidence, sourced context and imagined voices separately.\n\n${evidence.split('## Imagined Paladin')[0]}`
}
export function chooseTransitions(rows:Row[],quarterly:boolean){
 const all=ruptures(rows,quarterly).filter(r=>!r.gap),chosen:typeof all=[];
 const spacing=quarterly?1:3;
 for(const r of all){if(chosen.every(a=>Math.abs(a.t-r.t)>=spacing)){chosen.push(r);if(chosen.length===3)break}}
 return chosen.sort((a,b)=>a.t-b.t)
}
export function triptychDraft(rows:Row[],society:string,quarterly:boolean,chosenDates:string[],source:string,motif:string){
 const all=ruptures(rows,quarterly);const chosen=chosenDates.map(t=>all.find(r=>r.date===t)).filter((r):r is NonNullable<typeof r>=>!!r).sort((a,b)=>a.t-b.t);
 if(!chosen.length)return 'No supported adjacent complete-system transitions are available. Select a longer period, or add dates before drafting a Triptych.';
 const log=chosen.map((r,i)=>`Panel ${i+1} · ${r.from}–${r.date}: mean ΔV ${fmt(r.dV)}, ΔS̄ ${fmt(r.dS)}, leading movement ${r.driver.node} (ΔV ${fmt(r.driver.dV)}, ΔM ${fmt(r.driver.dM)}, ΔG ${fmt(r.driver.dG)}, Δσ ${fmt(r.driver.dSigma)}).${r.gap?' Gap: timing uncertain.':''}`).join('\n');
 const rest=chosen.length<3?`Only ${chosen.length} distinct transition(s) supported: use the remaining panel(s) as explicitly labelled alternative views of the available episode, not invented events. `:'';
 return `# ${society} — The Callings Across Time\n\n## Transition log — descriptive evidence\nSource: ${source}\n${log}\n\n## Image prompt — conjectural artwork\nCreate an original, panoramic 16:9 CAMS Triptych, three legible connected panels showing ${society} across ${chosen.map(r=>r.date).join(', ')}. ${rest}Use a continuous horizon and ${motif||'a locally attested recurring material object (research it before specifying)'} to carry one gesture and dependency through the joins. No text, labels, graphs or numeric overlays in the artwork.\n`+
 chosen.map((r,i)=>`Panel ${i+1} (${r.from}–${r.date}): foreground the changing calling of ${r.driver.node}, whose node value ${r.driver.dV>=0?'rose':'fell'}. Treat that change as a structural cue, not proof of sentiment. Stage a specific invitation to a calling; show the exemplar, a possible successor, a person doing the sustaining labour, and a visible handover or refusal. Ground dress, setting, material and work in attested local sources; otherwise mark scene as imaginative.\n`).join('')+
 `Keep all eight functions recognisable: Helm/Sovereign, Shield/Sentinel, Lore/Oracle, Stewards/Custodian, Craft/Artificer, Hands/Sustainer, Archive/Remembrancer, Flow/Voyager. Vary who wears each mantle. Let the local art, craft and materials shape each panel. Show the overlooked food, maintenance, energy, work and exchange that make the spectacle possible. Avoid generic pageantry or a predetermined rise and decline.\n\n## Curatorial statement — interpretive draft\nThe work asks what makes the culture beguiling enough to enlist a lifetime. The callings change their stance across the observed transitions, yet the material necessities of cooperation persist. The figures and gestures are imagined, not historical testimony; the structural movement is drawn from CAMS. The recurring object ties the visible exemplar to an unseen chain of labour and inheritance. Across the joins, one person receives the mantle while another maintains the world in which that mantle has meaning. The viewer is invited to ask who keeps the work alive when the most honoured figure departs.\n`
}
