// Independent check of derived/ against wintermute core/juno-v12.js. node verify.js REPO OUT
const fs=require('fs'),[,,R,O]=process.argv,J=require(R+'/core/juno-v12.js');
const rd=f=>{const L=fs.readFileSync(f,'utf8').trim().split(/\r?\n/).map(x=>x.split(','));const h=L.shift();return L.map(r=>Object.fromEntries(h.map((k,i)=>[k,r[i]])))};
const N=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow'],g={};for(const r of rd(O+'/derived/node_metrics.csv'))((g[r.Society+r.Year]??={})[r.Node]=r);
let n=0,bad=0,mx={V:0,B:0,s:0,l2:0};const u=(k,a,b)=>{const d=Math.abs(a-b);if(!(d<=mx[k]))mx[k]=d};
for(const y of rd(O+'/derived/year_metrics.csv')){const q=g[y.Society+y.Year],a=k=>N.map(x=>+q[x][k]),e=J.evaluate(N,a('Coherence'),a('Capacity'),a('Stress'),a('Abstraction')),m=e.metrics;N.forEach((x,i)=>{u('V',m.V[i],+q[x].Node_Value);u('B',m.nodeBond[i],+q[x].Bond_Strength);u('s',m.s[i],+q[x].Activation_s)});u('l2',m.lambda2,+y.lambda2);if(e.regime!==y.Regime)bad++;n++}
console.log(JSON.stringify({society_years:n,regime_mismatches:bad,max_abs_difference:mx}));
