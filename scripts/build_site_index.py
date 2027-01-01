"""Build sitemap.xml and the page list inside site-index.html from one source.

Usage (from repo root):  python scripts/build_site_index.py
Maintenance checklist: SITE_INDEX_MAINTENANCE.md

Every public page must appear in GROUPS below. The script fails if a listed
page doesn't exist, is listed twice, or if a tracked page is neither listed
nor in EXCLUDE -- so new pages can't silently fall out of the index.
"""
import html, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
BASE = 'https://neuralnations.org/'

# Pages deliberately left out of both the sitemap and the index.
EXCLUDE_PREFIXES = ('test/', 'templates/', 'app/',
                    'YP_CAMS_corpus/T4_addendum/raw_captures/')  # frozen third-party page captures, not site pages
EXCLUDE = {
    'auth-callback',                            # OAuth plumbing
    'migration-plan', 'cams-network',           # noindex
    '404',                                      # not-found page
    'test', 'research',                         # 301 redirects (_redirects)
    'cams-reconstructor',                       # meta-refresh stub
    'mindscapes/Russia_2024-2026_CAMS_Report',  # duplicate of Russia_2026
    'archive',                                  # deliberately unlinked (#20)
    'cams-history/scripts/install-page',        # build template, not a page
}

# (group, default type, changefreq, priority, entries). An entry is a slug or
# (slug, type). Slugs are extensionless URLs; folders end in '/', home is ''.
GROUPS = [
    ('Start Here', 'Guide', 'monthly', '0.9', [
        '', 'start-here', 'what-is-cams', 'why-cams', 'model', 'framework/', 'faq',
        'a-short-history-of-cams', 'dynamics-of-social-organisation', 'cams-project-history', 'cams-foundational-conversations',
        'best', 'best-papers', 'best-tools', 'best-data',
    ]),
    ('Results & Predictions', 'Findings', 'monthly', '0.8', [
        'results', 'validation', 'predictions', 'predictions-2027-2028', 'status_report', 'escalation-archetypes',
        'cams-failure-modes', 'failure-modes-story', 'great-power-attractors', 'applications', 'reports',
        ('reports/your-party-cams-2026/', 'Report'),
        ('reports/japan-shocks-2026/REPORT', 'Report'),
        ('reports/cams-cymru-2026/', 'Report'),
        ('reports/ten-countries-2026-12/', 'Report'),
        ('reports/seven-countries-scoring-differences-2026-12/', 'Report'),
        ('reports/cams-emergent-mood-readings-2026-12/', 'Report'),
    ]),
    ('Datasets', 'Dataset', 'weekly', '0.8', [
        'datasets',         'camnations-family/', 'camnations-family/camnations5/', 'camnations-family/camnations5n/',
        'camnations-family/camnationsm5n_staging_2026-09/', 'camnations-family/camnationsmfin/',
        'camnations-family/camnationsm5n_claude_2026-12/',
        'camnations-family/camnationsm5n_claude_2026-12/sweden_1880_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/denmark_1880_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/iceland_1880_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/iceland_1990_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/estonia_1950_2025/',
        'camnations-family/camnationsm5n_claude_2026-12/iran_1880_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/iraq_1880_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/thailand_1890_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/usa_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/russia_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/china_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/italy_1861_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/egypt_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/afghanistan_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/iran_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/vietnam_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/maori_1800_2020/',
        'camnations-family/camnationsm5n_claude_2026-12/aboriginal_tsi_1800_2020/',
        'camnations-family/camnationsm5n_claude_2026-12/ukraine_1990Q1_2026Q4/',
        'camnations-family/camnationsm5n_claude_2026-12/israel_2010Q1_2026Q4/',
        'camnations-family/camnationsm5n_claude_2026-12/germany_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/austria_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/iran_1800_2026_r2/',
        'camnations-family/camnationsm5n_claude_2026-12/uae_2010Q1_2026Q4/',
        'camnations-family/camnationsm5n_claude_2026-12/iran_2010Q1_2026Q4/',
        'camnations-family/camnationsm5n_claude_2026-12/saudi_arabia_2010Q1_2026Q4/',
        'camnations-family/camnationsm5n_claude_2026-12/new_zealand_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/australia_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/south_vietnam_1954_1975/',
        'camnations-family/camnationsm5n_claude_2026-12/north_vietnam_1945_1975/',
        'camnations-family/camnationsm5n_claude_2026-12/south_korea_1945_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/north_korea_1945_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/greece_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/turkiye_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/syria_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/lebanon_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/south_africa_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/gambia_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/laos_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/cambodia_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/sri_lanka_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/burma_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/morocco_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/kenya_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/ghana_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/senegal_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/drc_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/chad_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/nigeria_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/guinea_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/angola_1800_2025/',
        'camnations-family/camnationsm5n_claude_2026-12/ethiopia_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/sudan_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/tunisia_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/libya_1800_2026/',
        'camnations-family/camnationsm5n_claude_2026-12/zimbabwe_1800_2025/',
        'camnations-family/camnationsm5n_claude_2026-12/malawi_1800_2025/',
        'camnations-family/camnationsm5n_claude_2026-12/zambia_1800_2025/',
        'camnations-family/camnationsm5n_claude_2026-12/tanzania_1800_2025/',
        'camnations-family/camnationsm5n_opus56_2026-12-27/',
        'bound-panel-10',
        'cams/', 'epiphenomenon/data', 'repository-access', 'request-access',
    ]),
    ('Tools & Explorers', 'Tool', 'monthly', '0.7', [
        'explore', 'sdrl/', 'cams', 'cams-scorer', 'cams-scorer-local', 'cams-explorer', 'juno-36-explorer', 'juno_calculator',
        'cams-interpreter', 'cams-interpreter/', 'cams-compare/', 'cams-zeitgeist', 'cams-advanced-analysis',
        'cams-integrated-dashboard', 'juno/CAMS_4society_dashboard', 'cams-network-explorer', 'attractors', 'cams-3d-attractor',
        'cams-coordination', 'seshat-explorer', 'shannon-laboratory', 'granger-validator', 'cams-telescope/',
        ('cams-telescope/guide', 'Guide'), 'cams-instrument', 'cams-field', 'cams-morphospace-atlas', 'mind-reader', 'story-maker', 'test/story_maker', 'narratives/',
        ('cams-diy-kit', 'Guide'), 'nations-lens', 'score-one',
        'cams-history', 'cams-history/app/', 'cams-history/app/primer/', 'cams-history/app/prophet/',
        'society-instrument/', ('diy', 'Guide'),
        'score-a-society/', 'compare-panel/', 'dynamics-lab/',
    ]),
    ('Papers & Validation', 'Paper', 'monthly', '0.7', [
        'research/', 'research/cams-validation-2026', 'research/pr-gap2-findings', 'pr-gap2-full-paper',
        'pr-gap2-rupture-study', 'analysis/pr_gap2_report', 'analysis/pr_gap2_synthesis',
        'analysis/pr_gap2_formalism_audit', 'analysis/pr_gap2_nct_loso_report', 'analysis/pr_gap2_robson_plane',
        'analysis/pr_gap2_general_audience', 'analysis/inelasticity_results', 'juno-v1-2', 'bond-strength-spec',
        'blind-protocol-v111', 'blind-test', ('cams-personality-experiment', 'Guide'), 'cams-blind-test-assessment', 'cams-testing-report-june2026',
        'cams5-thesis-validation-report', 'ensemble-validation', 'paladin-validation',
        'operator-portability-synthesis', 'peer-review', 'carbon-evaluation', 'blind-testing', 'papers-and-research', 'human-hurricanes', 'persistent-topology', 'sweet-sixteen-camn16', 'robodebt-cams-register', 'cams-praxis-methods', 'response-to-critics', 'functional_taxonomy', 'figures',
        'metabolism-meaning', 'scale-invariance', 'thermodynamic-jungle', 'war', 'social-cognition',
        'coupled-cattle', 'meta-animal-under-the-microscope', 'backstory-deep-time', 'organisational-pathologies', 'canonical-definitions',
        'natural-history-of-civilisations', 'geopolitics-as-group-adaptation', 'synchronised-slide', 'human-ai-scientific-record',
        'adversary-02-results', 'attractor-coherence-revisited',
        'validation-register',
        'p4-retrospective-validation',
        'cams-informational-perspective',
        'cams-general-theory',
        'cams-zg-001', 'cams7', 'cams6', 'bio-005-h1-report', 'cams-ipe-001',
        'cams-fc-001', 'tao-of-terra', 'grammar-of-collective-existence',
        'gemini-review-omnibus',
        'ab-002-functional-reconstruction', 'residual-layer-27-societies', 'cams-gce-002',
        'sa-pep-001a', 'helm-isolation-australia', 'organismal-formulation-audit', 'p3-coups',
    ]),
    ('Country & Case Studies', 'Study', 'monthly', '0.6', [
        ('nations', 'Guide'), 'the-empty-pulpit', ('the-empty-pulpit-map', 'Map'), 'usa-empty-pulpit-perspectives',
        'usa-empty-pulpit-detective-panel', 'usa-outlook-set', 'usa-elite-modularity', 'usa-zeitgeist-triptych', 'us-legitimacy-cams-study', 'crisis-before-trump',
        'analysis/us_legitimacy_cams_study', 'analysis/us_interest_burden_cams_study',
        'uk-arc-story', ('uk-arc-map', 'Map'), 'uk-detective-panel', 'uk-outlook-set',
        'norway-arc-story', ('norway-arc-map', 'Map'), 'norway-detective-panel', 'norway-outlook-set',
        'nz-arc-story', ('nz-arc-map', 'Map'), 'germany-arc-story', ('germany-arc-map', 'Map'),
        'canada-arc-story', ('canada-arc-map', 'Map'), 'argentina-cams-story', ('argentina-cams-map', 'Map'),
        'burning-house-story', ('burning-house-map', 'Map'), 'burning-house-detective-panel',
        'netherlands-cams-v1-2', 'slavery-path-dependency-2023', 'kimi-coordination-analysis',
        'north-south-vietnam-korea',
    ]),
    ('Aha! Maps', 'Map', 'monthly', '0.6', [
        'aha-maps', 'bond-wreck-map', 'mirror-escalation-map', 'us-covid-cams-map',
    ]),
    ('Mindscapes', 'Report', 'monthly', '0.6', [
        'mindscapes', 'mindscapes/Argentina_2026_CAMS_Report', 'mindscapes/France_2026_CAMS_Report',
        'mindscapes/New_Zealand_2026_CAMS_Report', 'mindscapes/Norway_2026_CAMS_Report',
        'mindscapes/Russia_2026_CAMS_Report', 'mindscapes/UK_2024-2026_CAMS_Report',
    ]),
    ('Series & Essays', 'Series', 'yearly', '0.5', [
        'newsletter',
        *[f'complex-adaptive-humans-{i}' for i in list(range(1, 26)) + list(range(28, 33))],
        'the-borrowed-nation', *[f'the-borrowed-nation-{i}' for i in range(1, 6)],
        'epiphenomenon/', 'epiphenomenon/australia-story', 'epiphenomenon/without-hindcasting', 'anxiety-machine',
        'anatomy-of-the-meta-organism',
    ]),
    ('Diary & About', 'Site', 'monthly', '0.5', [
        'research-diary', 'project-origins', 'kari-mckern-scientific-biography', 'site-index', 'explore-index', 'grok', 'about', 'contact',
    ]),
]

PRIORITY_OVERRIDE = {'': '1.0', 'nations': '0.8'}
FREQ_OVERRIDE = {'': 'weekly', 'nations': 'weekly', 'research-diary': 'weekly', 'explore': 'weekly', 'site-index': 'weekly'}

# For pages whose <title> is missing or unhelpful.
TITLE_OVERRIDE = {
    '': 'Neural Nations — Home',
    'framework/': 'CAMS v3.2 Framework',
    'cams-instrument': 'CAMS Instrument',
    'cams-morphospace-atlas': 'CAMS Morphospace Atlas',
    'burning-house-map': 'The Burning House Economy — Aha! Map',
    'canada-arc-map': 'Canada — Arc Map',
    'mirror-escalation-map': 'Mirror Escalation — Aha! Map',
    'us-covid-cams-map': 'US COVID — Aha! Map',
    'camnations-family/': 'CAMS Nations scoring runs',
}


# Key datasets listed first in the "Dataset files" group: (repo path, title, description).
KEY_DATASETS = [
    ('juno/v3/JUNO_Unified_Dataset_v3_2026-10-19.csv', 'JUNO v3 Unified Dataset (19 Oct 2026)',
     'The rebuilt JUNO v3 corpus used for the organisational-pathology signatures.'),
    ('juno/JUNO_Unified_Dataset.csv', 'JUNO Unified Dataset (v1.2)',
     'The unified JUNO dataset; the primary dataset named by the prospective registers.'),
    ('analysis/cams_personality_replication_public_kit_v1/inputs/arm_a_standard/era_means.csv', 'Personality kit: core era means',
     'Era-mean Cog, Aff, sigma and rank for the 56-era core panel (Russia, Australia, USA).'),
    ('analysis/cams_personality_replication_public_kit_v1/inputs/arm_a_standard/era_means_extension.csv', 'Personality kit: extension era means',
     'Era means for the 51-era extension panel (China, UK, Norway).'),
    ('analysis/cams_personality_replication_public_kit_v1/inputs/arm_a_standard/era_means_denmark.csv', 'Personality kit: Denmark era means',
     'Era means for the 19-era sparse-input Denmark control.'),
    ('records/cams-juno-prospective-predictions-2027-2028-v1-0-0-2026-11-08/CAMS_JUNO_2027-2028_Zenodo_package_v1.0.0.zip',
     'Prospective register 2027–2028: lodged package',
     'Input data, code and results for the 32 claims lodged at Zenodo (10.5281/zenodo.24046639).'),
]
GH = 'https://github.com/KaliBond/wintermute/blob/main/'


def dataset_rows():
    """Every published dataset file, for the searchable index (not the sitemap)."""
    import json

    def last_date(path):
        out = subprocess.run(['git', 'log', '-1', '--format=%ad', f'--date={GIT_DATE}', '--', path],
                             capture_output=True, text=True, encoding='utf-8', env=GIT_ENV).stdout.strip()
        return out or '2026-09-25'

    out, seen = [], set()
    for path, title, desc in KEY_DATASETS:
        if not os.path.exists(path):
            sys.exit(f'ERROR: key dataset {path!r} does not exist')
        out.append(dict(href=GH + path, title=title, desc=desc, date=last_date(path)))
        seen.add(GH + path)
    for ds in json.load(open('datasets.json', encoding='utf-8'))['datasets']:
        url = ds['github_url']
        if url in seen:
            continue
        seen.add(url)
        yrs = f"{ds['year_start']}–{ds['year_end']}" if ds.get('year_start') else ''
        bits = [ds.get('society', ''), yrs, f"{ds['records']:,} records" if ds.get('records') else '',
                'scorer envelope' if ds.get('is_envelope') else '', ds.get('region', '')]
        path = url.split('/blob/main/', 1)[-1]
        out.append(dict(href=url, title=ds['filename'], desc=' · '.join(b for b in bits if b),
                        date=last_date(path)))
    src = open('datasets.html', encoding='utf-8').read()
    for soc, meta, href in re.findall(
            r'<div class="dataset-card">\s*<span class="society">(.*?)</span>\s*<span class="meta">(.*?)</span>.*?href="(.*?)"',
            src, re.S):
        if href in seen:
            continue
        seen.add(href)
        path = href.split('/blob/main/', 1)[-1] if '/blob/main/' in href else ''
        out.append(dict(href=href, title=clean(soc) + ' (JUNO nation series)', desc=clean(meta),
                        date=last_date(path) if path else '2026-09-25'))
    return out


def slug_of(path):
    s = path[:-5]
    if s == 'index':
        return ''
    return s[:-5] if s.endswith('/index') else s


def file_of(slug):
    return 'index.html' if slug == '' else (slug + 'index.html' if slug.endswith('/') else slug + '.html')


def href_of(slug):
    return 'index.html' if slug == '' else (slug if slug.endswith('/') else slug + '.html')


SWEEP_THRESHOLD = 40  # commits touching this many pages are sitewide nav/style sweeps, not content edits

# The site is dated in Australia. git --date=short uses the committer's recorded
# timezone, so a UTC commit after 13:00 or 14:00 falls on the previous Sydney day.
GIT_ENV = {**os.environ, 'TZ': 'Australia/Sydney'}
GIT_DATE = 'format-local:%Y-%m-%d'


def git_dates():
    """Last content-change date per file, ignoring sitewide sweep commits.

    Dates are Australia/Sydney calendar dates. A file whose only commits are
    sweeps falls back to its oldest commit date.
    """
    log = subprocess.run(['git', 'log', '--format=@%ad', f'--date={GIT_DATE}', '--name-only', '--', '*.html'],
                         capture_output=True, text=True, encoding='utf-8', env=GIT_ENV).stdout
    commits = []  # newest first: (date, [files])
    for line in log.splitlines():
        if line.startswith('@'):
            commits.append((line[1:], []))
        elif line.strip():
            commits[-1][1].append(line)
    last, oldest = {}, {}
    for d, files in commits:
        for f in files:
            oldest[f] = d
            if len(files) < SWEEP_THRESHOLD and f not in last:
                last[f] = d
    dates = {f: last.get(f, oldest[f]) for f in oldest}
    # git log -- '*.html' can miss a nested page. Date any tracked page the
    # bulk log skipped from that file's own last commit, never from a default.
    tracked = subprocess.run(['git', 'ls-files', '*.html'], capture_output=True, text=True,
                             encoding='utf-8').stdout.splitlines()
    for f in tracked:
        if f in dates:
            continue
        out = subprocess.run(['git', 'log', '-1', '--format=%ad', f'--date={GIT_DATE}', '--', f],
                             capture_output=True, text=True, encoding='utf-8', env=GIT_ENV).stdout.strip()
        if out:
            dates[f] = out
    return dates


def clean(s):
    s = html.unescape(re.sub(r'<[^>]+>', '', s))
    return re.sub(r'\s+', ' ', s).strip()


def page_info(slug):
    src = open(file_of(slug), encoding='utf-8', errors='ignore').read()
    title = TITLE_OVERRIDE.get(slug)
    if not title:
        m = re.search(r'<title>(.*?)</title>', src, re.S | re.I)
        title = clean(m.group(1)) if m else slug
        title = re.sub(r'\s*[—·|–-]\s*Neural Nations.*$', '', title).strip() or slug
    m = (re.search(r'<meta\s+name=["\']description["\']\s+content=["\'](.*?)["\']', src, re.S | re.I)
         or re.search(r'<meta\s+content=["\'](.*?)["\']\s+name=["\']description["\']', src, re.S | re.I))
    desc = clean(m.group(1)) if m else ''
    if not desc:
        body = src.split('</nav>', 1)[-1]
        for p in re.findall(r'<p[^>]*>(.*?)</p>', body, re.S | re.I):
            t = clean(p)
            if len(t) > 60:
                desc = t
                break
    if len(desc) > 220:
        desc = desc[:217].rsplit(' ', 1)[0] + '…'
    return title, desc


def main():
    tracked = subprocess.run(['git', 'ls-files', '*.html'], capture_output=True, text=True,
                             encoding='utf-8').stdout.splitlines()
    dates = {slug_of(f): d for f, d in git_dates().items() if f.endswith('.html')}
    public = {slug_of(f) for f in tracked if not f.startswith(EXCLUDE_PREFIXES)} - EXCLUDE
    public.update({'site-index', 'nations'})

    rows, seen = [], set()
    for group, gtype, freq, prio, entries in GROUPS:
        for e in entries:
            slug, typ = (e if isinstance(e, tuple) else (e, gtype))
            if not os.path.exists(file_of(slug)):
                sys.exit(f'ERROR: {slug!r} listed but {file_of(slug)} does not exist')
            if slug in seen:
                sys.exit(f'ERROR: {slug!r} listed twice')
            seen.add(slug)
            title, desc = page_info(slug)
            rows.append(dict(slug=slug, group=group, type=typ, title=title, desc=desc,
                             date=dates.get(slug) or dates.get(file_of(slug)) or '2026-09-25',
                             freq=FREQ_OVERRIDE.get(slug, freq), prio=PRIORITY_OVERRIDE.get(slug, prio)))
    missing = sorted(public - seen)
    if missing:
        sys.exit('ERROR: public pages not in GROUPS (add them, or to EXCLUDE):\n  ' + '\n  '.join(missing))

    # ── sitemap.xml ──
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<!-- Generated by scripts/build_site_index.py — edit GROUPS there, not this file. -->',
           '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">', '']
    current = None
    for r in rows:
        if r['group'] != current:
            current = r['group']
            out.append(f'  <!-- ── {current} ' + '─' * max(3, 58 - len(current)) + ' -->')
        out += ['  <url>', f'    <loc>{BASE}{r["slug"]}</loc>', f'    <lastmod>{r["date"]}</lastmod>',
                f'    <changefreq>{r["freq"]}</changefreq>', f'    <priority>{r["prio"]}</priority>', '  </url>', '']
    out.append('</urlset>')
    open('sitemap.xml', 'w', encoding='utf-8', newline='\n').write('\n'.join(out) + '\n')

    # ── site-index.html page list (between markers) ──
    esc = lambda s: html.escape(s, quote=True)
    parts = []
    recent = sorted((r for r in rows if r['slug'] != 'site-index'), key=lambda r: r['date'], reverse=True)[:10]
    parts.append('<section class="si-recent" aria-labelledby="si-recent-h">'
                 '<h2 id="si-recent-h">Recently updated</h2><ol>')
    for r in recent:
        parts.append(f'<li><a href="{esc(href_of(r["slug"]))}">{esc(r["title"])}</a>'
                     f' <time datetime="{r["date"]}">{r["date"]}</time></li>')
    parts.append('</ol></section>')
    for group, *_ in GROUPS:
        items = [r for r in rows if r['group'] == group]
        gid = re.sub(r'[^a-z]+', '-', group.lower()).strip('-')
        parts.append(f'<details class="si-group" id="{gid}" open><summary><h2>{esc(group)}</h2>'
                     f'<span class="si-count">{len(items)}</span></summary><ul>')
        for r in items:
            parts.append(
                f'<li class="si-item" data-type="{esc(r["type"])}">'
                f'<a href="{esc(href_of(r["slug"]))}">{esc(r["title"])}</a>'
                f'<span class="si-badge si-{r["type"].lower()}">{esc(r["type"])}</span>'
                f'<time datetime="{r["date"]}">updated {r["date"]}</time>'
                + (f'<p>{esc(r["desc"])}</p>' if r['desc'] else '') + '</li>')
        parts.append('</ul></details>')
    drows = dataset_rows()
    parts.append(f'<details class="si-group" id="dataset-files"><summary><h2>Dataset files</h2>'
                 f'<span class="si-count">{len(drows)}</span></summary>'
                 '<p class="si-group-note">Every published dataset file, hosted on GitHub. '
                 'See <a href="datasets.html">Datasets</a> for scoring methods and documentation.</p><ul>')
    for d in drows:
        parts.append(
            f'<li class="si-item" data-type="Dataset">'
            f'<a href="{esc(d["href"])}" target="_blank" rel="noopener">{esc(d["title"])}</a>'
            f'<span class="si-badge si-dataset">Dataset</span>'
            f'<time datetime="{d["date"]}">updated {d["date"]}</time>'
            + (f'<p>{esc(d["desc"])}</p>' if d['desc'] else '') + '</li>')
    parts.append('</ul></details>')
    block = '\n'.join(parts)

    page = open('site-index.html', encoding='utf-8').read()
    page, n = re.subn(r'(<!-- INDEX:START -->).*?(<!-- INDEX:END -->)',
                      lambda m: m.group(1) + '\n' + block + '\n' + m.group(2), page, flags=re.S)
    if n != 1:
        sys.exit('ERROR: INDEX markers not found in site-index.html')
    types = sorted({r['type'] for r in rows})
    chips = ''.join(f'<button type="button" class="si-chip" data-type="{t}" aria-pressed="false">{t}</button>'
                    for t in types)
    page = re.sub(r'(<!-- CHIPS:START -->).*?(<!-- CHIPS:END -->)',
                  lambda m: m.group(1) + chips + m.group(2), page, flags=re.S)
    page = re.sub(r'<span id="si-total">\d*</span>', f'<span id="si-total">{len(rows) + len(drows)}</span>', page)
    open('site-index.html', 'w', encoding='utf-8', newline='\n').write(page)

    print(f'{len(rows)} pages in {len(GROUPS)} groups + {len(drows)} dataset files -> sitemap.xml + site-index.html')
    import build_site_constants
    build_site_constants.main()


if __name__ == '__main__':
    main()
