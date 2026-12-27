"""Build the self-contained index.html from report.md and figures/. Run from the repo root:
    python reports/ten-countries-2026-12/build_report.py
Needs: markdown, pillow. Figures are embedded as WebP, so the page works as a single file."""
import base64,io,os,re,markdown
from PIL import Image
os.chdir(os.path.dirname(os.path.abspath(__file__)))
s=open('report.md',encoding='utf-8').read()
s=s.split('\n',4)[-1] # title and date live in the hero
MATH={r'\(V = C + K - S + 0.5A\)':'<i>V</i> = <i>C</i> + <i>K</i> − <i>S</i> + 0.5<i>A</i>',
r'\(q=(0.6C+0.4A)/10\)':'<i>q</i> = (0.6<i>C</i> + 0.4<i>A</i>)/10',
r'\(B_{ij}=\sqrt{q_iq_j}\,2^{-(S_i+S_j)/10}\)':'<i>B</i><sub>ij</sub> = √(<i>q</i><sub>i</sub><i>q</i><sub>j</sub>) · 2<sup>−(<i>S</i><sub>i</sub>+<i>S</i><sub>j</sub>)/10</sup>',
r'\(\lambda_2\)':'λ<sub>2</sub>',r'\(L=D-W\)':'<i>L</i> = <i>D</i> − <i>W</i>'}
for a,b in MATH.items():
    assert a in s,a; s=s.replace(a,b)
assert '\\(' not in s
h=markdown.markdown(s,extensions=['tables','toc','sane_lists'])
DESC='average and weakest-node score with conditions shaded, a heatmap of all eight node scores, bond strength, how often each node is weakest, and node scores now against 2016'
def fig(m):
    alt,src=m[1],m[2]; im=Image.open(src).convert('RGB'); b=io.BytesIO(); im.save(b,'WEBP',quality=86,method=6)
    over='overview' in src; name=alt.split(',')[0]
    full='Share of time each country spent in each condition, and the latest average and weakest-node score for all ten' if over else f'{name}: {DESC}'
    return (f'<figure><div class="scroll" tabindex="0" role="region" aria-label="{name} chart"><img src="data:image/webp;base64,{base64.b64encode(b.getvalue()).decode()}" '
      f'width="{im.width}" height="{im.height}" alt="{full}."></div><figcaption>{full}. <span class="hint">Swipe sideways to see the whole chart.</span></figcaption></figure>')
h=re.sub(r'<p><img alt="([^"]*)" src="([^"]*)" ?/?></p>',fig,h)
h=h.replace('<table>','<div class="scroll" tabindex="0" role="region" aria-label="Table"><table>').replace('</table>','</table></div>')
heads=re.findall(r'<h2 id="([^"]+)">(.*?)</h2>',h)
toc=''.join(f'<li><a href="#{i}">{t}</a></li>' for i,t in heads)
h=re.sub(r'(<h2 id=)',r'</section><section>\1',h).replace('</section>','',1)+'</section>'
D='Country-by-country CAMS readings for Sweden, the USA, China, Russia, Thailand, Iraq, Iran, Israel, Saudi Arabia and the UAE, with plots, to December 2026.'
CSS='''*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:64px}
body{margin:0;background:#fff;color:#1B2A33;font:17px/1.62 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
nav.top{position:sticky;top:0;z-index:5;background:#D0C4A8;border-bottom:1px solid #B8AC98;padding:10px 20px;display:flex;gap:18px;align-items:center}
nav.top a{color:#1B2A33;text-decoration:none;font-size:15px}nav.top a:first-child{font-weight:650;margin-right:auto}
main{max-width:1040px;margin:0 auto;padding:36px 20px 72px}
h1{font-size:clamp(28px,5vw,42px);line-height:1.15;letter-spacing:-.02em;margin:0 0 10px;text-wrap:balance}
.sub{font-size:19px;color:#46565F;margin:0 0 6px}.by{font-size:14px;color:#5A6872;margin:0}
.toc{margin:26px 0 8px;padding:16px 0;border-block:1px solid #DDD5C0}.toc ul{list-style:none;margin:0;padding:0;display:flex;flex-wrap:wrap;gap:4px 20px}.toc a{display:inline-block;padding:6px 0;font-size:15px}
section{margin-top:44px}h2{font-size:27px;line-height:1.25;margin:0 0 14px;letter-spacing:-.01em}
p,ul:not(.toc ul){max-width:74ch}section li{margin:7px 0}section ul{padding-left:22px}
a{color:#2F6F7D;overflow-wrap:anywhere}a:focus-visible,.scroll:focus-visible{outline:3px solid #D98B2B;outline-offset:2px}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font-size:14.5px;line-height:1.4;font-variant-numeric:tabular-nums;margin:6px 0}
th,td{padding:9px 10px;text-align:left;vertical-align:top;border-bottom:1px solid #E3DDCD}th{border-bottom:2px solid #1B2A33}
figure{margin:20px 0}figure img{display:block;width:100%;height:auto}figcaption{font-size:14px;color:#5A6872;margin-top:8px;max-width:80ch}
.hint{display:none}code{font-size:.88em;background:#F4F0E5;padding:1px 4px;overflow-wrap:anywhere}
footer{margin-top:56px;padding-top:16px;border-top:1px solid #DDD5C0;font-size:14px;color:#5A6872}
@media(max-width:760px){main{padding-top:24px}figure img{width:860px;max-width:none}section:nth-of-type(1) table{min-width:820px}.hint{display:inline;font-weight:600}h2{font-size:23px}}
@media print{nav.top,.toc{display:none}figure{break-inside:avoid}}'''
P=f'''<!DOCTYPE html>
<html lang="en-AU"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ten Societies Under JUNO: Country Reports - Neural Nations</title><meta name="description" content="{D}">
<link rel="canonical" href="https://neuralnations.org/reports/ten-countries-2026-12/">
<style>{CSS}</style></head><body>
<nav class="top" aria-label="Site"><a href="https://neuralnations.org/">Neural Nations</a><a href="https://neuralnations.org/research">Research</a><a href="https://neuralnations.org/nations">Nations</a></nav>
<main><header><h1>Ten Societies Under JUNO: Country Reports</h1>
<p class="sub">How ten societies are holding up, which part of each is weakest, and how they got here</p>
<p class="by">Neural Nations Research · 27 December 2026 · JUNO v1.2-Final · 2026 scores are provisional</p></header>
<nav class="toc" aria-label="Contents"><ul>{toc}</ul></nav>
{h}
<footer>Scores: camnationsm5n Claude-only runs, December 2026. AI-generated scores and analysis; treat as a structured reading of history, not measurement.</footer>
</main></body></html>'''
open('index.html','w',encoding='utf-8').write(P); print(round(len(P.encode())/1e6,2),'MB',len(re.findall('<img',P)),'images',len(heads),'sections')
