"""Append a run's README to its envelope (ENV / Block 2) CSV as notes below the data.

Usage (from repo root):  python scripts/add_envelope_notes.py
Re-running is safe: any notes already at the end of a file are replaced, the data rows are
never changed.

Format of the notes block, after the last data row:
  - every notes row is one CSV row whose first field starts with "#";
  - the rest of the row is empty fields, so every row has as many fields as the header
    (spreadsheets, pandas and GitHub's table view keep their column layout);
  - the README text sits in the first field, quoted only where it contains a comma or quote.

To load just the data, drop rows whose first field starts with "#". In pandas:
  df = pd.read_csv(path); df = df[~df.iloc[:, 0].astype(str).str.startswith('#')]
scripts/check_envelopes.py and build_datasets_json.py already do this.
"""
import csv
import io
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = 'camnations-family/camnationsm5n_claude_2026-12'

# (run folder, envelope files that carry that run's README). The cleaned_datasets copy is the
# download listed on the Data page; the run-folder copy is the same file kept beside the run.
TARGETS = [
    ('sweden_1880_2026', ['cleaned_datasets/Sweden_ENV_1880_2026_claude_m5n.csv',
                          'aggregated_v2/sweden_1880_2026_v2_block2_envelope.csv',
                          'aggregated/sweden_1880_2026_block2_envelope.csv']),
    ('denmark_1880_2026', ['cleaned_datasets/Denmark_ENV_1880_2026_claude_m5n.csv',
                           'aggregated/denmark_1880_2026_block2_envelope.csv']),
    ('iceland_1880_2026', ['cleaned_datasets/Iceland_ENV_1880_2026_claude_m5n.csv',
                           'aggregated/iceland_1880_2026_block2_envelope.csv']),
    ('iceland_1990_2026', ['cleaned_datasets/Iceland_ENV_1990_2026_claude_m5n.csv',
                           'aggregated/iceland_1990_2026_block2_envelope.csv']),
    ('estonia_1950_2025', ['cleaned_datasets/Estonia_ENV_1950_2025_claude_m5n.csv',
                           'aggregated/estonia_1950_2025_block2_envelope.csv']),
    ('iran_1880_2026', ['cleaned_datasets/Iran_ENV_1880_2026_claude_m5n.csv',
                        'aggregated/iran_1880_2026_block2_envelope.csv']),
    ('iraq_1880_2026', ['cleaned_datasets/Iraq_ENV_1880_2026_claude_m5n.csv',
                        'aggregated/iraq_1880_2026_block2_envelope.csv']),
    ('thailand_1890_2026', ['cleaned_datasets/Thailand_ENV_1890_2026_claude_m5n.csv',
                            'aggregated/thailand_1890_2026_block2_envelope.csv']),
    ('usa_1800_2026', ['cleaned_datasets/USA_ENV_1800_2026_claude_m5n.csv',
                       'aggregated/usa_1800_2026_block2_envelope.csv']),
    ('china_1800_2026', ['cleaned_datasets/China_ENV_1800_2026_claude_m5n.csv',
                         'aggregated/china_1800_2026_block2_envelope.csv']),
    ('russia_1800_2026', ['cleaned_datasets/Russia_ENV_1800_2026_claude_m5n.csv',
                          'aggregated/russia_1800_2026_block2_envelope.csv']),
    ('italy_1861_2026', ['cleaned_datasets/Italy_ENV_1861_2026_claude_m5n.csv',
                         'aggregated/italy_1861_2026_block2_envelope.csv']),
    ('maori_1800_2020', ['cleaned_datasets/Maori_ENV_1800_2020_5yr_claude_m5n.csv',
                         'aggregated/maori_1800_2020_block2_envelope.csv']),
    ('aboriginal_tsi_1800_2020', ['cleaned_datasets/AboriginalTSI_ENV_1800_2020_5yr_claude_m5n.csv',
                                  'aggregated/aboriginal_tsi_1800_2020_block2_envelope.csv']),
    ('egypt_1800_2026', ['cleaned_datasets/Egypt_ENV_1800_2026_claude_m5n.csv',
                         'aggregated/egypt_1800_2026_block2_envelope.csv']),
    ('afghanistan_1800_2026', ['cleaned_datasets/Afghanistan_ENV_1800_2026_claude_m5n.csv',
                               'aggregated/afghanistan_1800_2026_block2_envelope.csv']),
    ('iran_1800_2026', ['cleaned_datasets/Iran_ENV_1800_2026_claude_m5n.csv',
                        'aggregated/iran_1800_2026_block2_envelope.csv']),
    ('ukraine_1990Q1_2026Q4', ['cleaned_datasets/Ukraine_ENV_1990_2026_Q4annual_claude_m5n.csv',
                               'aggregated/ukraine_1990Q1_2026Q4_block2_envelope.csv']),
    ('israel_2010Q1_2026Q4', ['cleaned_datasets/Israel_ENV_2010_2026_Q4annual_claude_m5n.csv',
                              'aggregated/israel_2010Q1_2026Q4_block2_envelope.csv']),
    # Germany and the GDR side series share one run folder and one README.
    ('germany_1800_2026', ['cleaned_datasets/Germany_ENV_1800_2026_claude_m5n.csv',
                           'cleaned_datasets/GDR_ENV_1949_1990_claude_m5n.csv',
                           'aggregated/germany_1800_2026_block2_envelope.csv',
                           'aggregated/gdr_1949_1990_block2_envelope.csv']),
    ('austria_1800_2026', ['cleaned_datasets/Austria_ENV_1800_2026_claude_m5n.csv',
                           'aggregated/austria_1800_2026_block2_envelope.csv']),
    ('new_zealand_1800_2026', ['cleaned_datasets/NewZealand_ENV_1800_2026_claude_m5n.csv',
                               'aggregated/new_zealand_1800_2026_block2_envelope.csv']),
    # Vietnam 1800-2026 (18 Dec 2026), same design.
    ('vietnam_1800_2026', ['cleaned_datasets/Vietnam_ENV_1800_2026_claude_m5n.csv',
                           'aggregated/vietnam_1800_2026_block2_envelope.csv']),
    # Iran 1800-2026, run 2 (20 Dec 2026); a third Iran run beside iran_1880_2026 and iran_1800_2026.
    ('iran_1800_2026_r2', ['cleaned_datasets/Iran_ENV_1800_2026_claude_m5n_r2.csv',
                           'aggregated/iran_1800_2026_r2_block2_envelope.csv']),
    # UAE 2010Q1-2026Q4 (20 Dec 2026), quarterly, same design as Ukraine; the cleaned copy holds Q4 rows.
    ('uae_2010Q1_2026Q4', ['cleaned_datasets/UAE_ENV_2010_2026_Q4annual_claude_m5n.csv',
                           'aggregated/uae_2010Q1_2026Q4_block2_envelope.csv']),
    # Iran quarterly 2010Q1-2026Q4 (20 Dec 2026), single-pass quarterly re-score.
    ('iran_2010Q1_2026Q4', ['cleaned_datasets/Iran_ENV_2010_2026_Q4annual_claude_m5n.csv',
                            'aggregated/iran_2010Q1_2026Q4_block2_envelope.csv']),
    # Saudi Arabia, quarterly 2010Q1-2026Q4 (20 Dec 2026); the cleaned_datasets copy holds the Q4 rows.
    ('saudi_arabia_2010Q1_2026Q4', ['cleaned_datasets/Saudi_Arabia_ENV_2010_2026_Q4annual_claude_m5n.csv',
                                    'aggregated/saudi_arabia_2010Q1_2026Q4_block2_envelope.csv']),
    # Australia 1800-2026 (21 Dec 2026), same design; colonies taken together to 1900, Commonwealth from 1901.
    ('australia_1800_2026', ['cleaned_datasets/Australia_ENV_1800_2026_claude_m5n.csv',
                             'aggregated/australia_1800_2026_block2_envelope.csv']),
    # South Africa 1800-2026 (28 Dec 2026), same design; the present territory as one field, Union from 1910.
    ('south_africa_1800_2026', ['cleaned_datasets/SouthAfrica_ENV_1800_2026_claude_m5n.csv',
                                'aggregated/south_africa_1800_2026_block2_envelope.csv']),
    # The Gambia 1800-2026 (29 Dec 2026), same design; the present river territory as one field, Protectorate from 1894.
    ('gambia_1800_2026', ['cleaned_datasets/Gambia_ENV_1800_2026_claude_m5n.csv',
                          'aggregated/gambia_1800_2026_block2_envelope.csv']),
    # Laos 1800-2026 (29 Dec 2026), same design; the present Lao PDR territory as one field, French Laos from 1893.
    ('laos_1800_2026', ['cleaned_datasets/Laos_ENV_1800_2026_claude_m5n.csv',
                        'aggregated/laos_1800_2026_block2_envelope.csv']),
    # Cambodia 1800-2026 (29 Dec 2026), same design; the present territory as one field, Kingdom from 1993.
    ('cambodia_1800_2026', ['cleaned_datasets/Cambodia_ENV_1800_2026_claude_m5n.csv',
                            'aggregated/cambodia_1800_2026_block2_envelope.csv']),
    # Sri Lanka 1800-2026 (29 Dec 2026), same design; the whole island as one field, British Ceylon from 1815.
    ('sri_lanka_1800_2026', ['cleaned_datasets/SriLanka_ENV_1800_2026_claude_m5n.csv',
                             'aggregated/sri_lanka_1800_2026_block2_envelope.csv']),
    # Burma (Myanmar) 1800-2026 (29 Dec 2026), same design; the present territory as one field, kingdom and colony together to 1885.
    ('burma_1800_2026', ['cleaned_datasets/Burma_ENV_1800_2026_claude_m5n.csv',
                         'aggregated/burma_1800_2026_block2_envelope.csv']),
    # Morocco 1800-2026 (29 Dec 2026), same design; the present Kingdom, Western Sahara outside, protectorate zones 1912-1955.
    ('morocco_1800_2026', ['cleaned_datasets/Morocco_ENV_1800_2026_claude_m5n.csv',
                           'aggregated/morocco_1800_2026_block2_envelope.csv']),
    # Ghana 1800-2026 (29 Dec 2026), same design; the present territory as one field, Asante and the coast to 1873, colony 1874-1956, Ghana from 1957.
    ('ghana_1800_2026', ['cleaned_datasets/Ghana_ENV_1800_2026_claude_m5n.csv',
                         'aggregated/ghana_1800_2026_block2_envelope.csv']),
    # Senegal 1800-2026 (29 Dec 2026), same design; the present territory as one field, AOF 1895-1958, Republic from 1960.
    ('senegal_1800_2026', ['cleaned_datasets/Senegal_ENV_1800_2026_claude_m5n.csv',
                           'aggregated/senegal_1800_2026_block2_envelope.csv']),
    # Democratic Republic of the Congo 1800-2026 (29 Dec 2026), same design; the present territory as one field, pre-colonial polities to 1884.
    ('drc_1800_2026', ['cleaned_datasets/DRC_ENV_1800_2026_claude_m5n.csv',
                       'aggregated/drc_1800_2026_block2_envelope.csv']),
    # Chad 1800-2026 (29 Dec 2026), same design; the territory of present Chad as one field, French rule 1901-1959.
    ('chad_1800_2026', ['cleaned_datasets/Chad_ENV_1800_2026_claude_m5n.csv',
                        'aggregated/chad_1800_2026_block2_envelope.csv']),
    # Nigeria 1800-2026 (29 Dec 2026), same design; the present territory as one field, many polities to 1913.
    ('nigeria_1800_2026', ['cleaned_datasets/Nigeria_ENV_1800_2026_claude_m5n.csv',
                           'aggregated/nigeria_1800_2026_block2_envelope.csv']),
    # Guinea 1800-2026 (30 Dec 2026), same design; the Republic of Guinea (Conakry), French Guinea 1891-1957.
    ('guinea_1800_2026', ['cleaned_datasets/Guinea_ENV_1800_2026_claude_m5n.csv',
                          'aggregated/guinea_1800_2026_block2_envelope.csv']),
    # Sudan 1800-2026 (30 Dec 2026), same design; South Sudan inside to 2010, outside from 2011.
    ('sudan_1800_2026', ['cleaned_datasets/Sudan_ENV_1800_2026_claude_m5n.csv',
                         'aggregated/sudan_1800_2026_block2_envelope.csv']),
    # Tunisia 1800-2026 (30 Dec 2026), same design; the present territory as one field, beylik, protectorate 1881-1956, republic.
    ('tunisia_1800_2026', ['cleaned_datasets/Tunisia_ENV_1800_2026_claude_m5n.csv',
                           'aggregated/tunisia_1800_2026_block2_envelope.csv']),
    # Libya 1800-2026 (30 Dec 2026), same design; the present territory as one field, rival governments from 2014 as one field per node.
    ('libya_1800_2026', ['cleaned_datasets/Libya_ENV_1800_2026_claude_m5n.csv',
                         'aggregated/libya_1800_2026_block2_envelope.csv']),
    # Angola 1800-2025 (31 Dec 2026), same design; the present territory with Cabinda as one field, the colony an enclave to 1884,
    # conquest 1885-1925, Estado Novo, war of independence 1961-1974, independent from 1975.
    ('angola_1800_2025', ['cleaned_datasets/Angola_ENV_1800_2025_claude_m5n.csv',
                          'aggregated/angola_1800_2025_block2_envelope.csv']),
    # Zimbabwe 1800-2025 (31 Dec 2026), same design, ending 2025; the present territory as one field.
    ('zimbabwe_1800_2025', ['cleaned_datasets/Zimbabwe_ENV_1800_2025_claude_m5n.csv',
                            'aggregated/zimbabwe_1800_2025_block2_envelope.csv']),
    # Malawi 1800-2025 (31 Dec 2026), same design; the present territory as one field, protectorate from 1891, Federation 1953-1963.
    ('malawi_1800_2025', ['cleaned_datasets/Malawi_ENV_1800_2025_claude_m5n.csv',
                          'aggregated/malawi_1800_2025_block2_envelope.csv']),
    # Kenya 1800-2026 (29 Dec 2026), same design; the present territory as one field, no single state to 1894, Protectorate 1895, Colony 1920, independent 1963.
    ('kenya_1800_2026', ['cleaned_datasets/Kenya_ENV_1800_2026_claude_m5n.csv',
                         'aggregated/kenya_1800_2026_block2_envelope.csv']),
    # South Vietnam 1954-1975 (25 Dec 2026).
    ('south_vietnam_1954_1975', ['cleaned_datasets/SouthVietnam_ENV_1954_1975_claude_m5n.csv',
                                 'aggregated/south_vietnam_1954_1975_block2_envelope.csv']),
    # North Vietnam 1945-1975 (25 Dec 2026), same design; the DRV only, beside a South Vietnam series.
    ('north_vietnam_1945_1975', ['cleaned_datasets/NorthVietnam_ENV_1945_1975_claude_m5n.csv',
                                 'aggregated/north_vietnam_1945_1975_block2_envelope.csv']),
    # South Korea 1945-2026 (25 Dec 2026), same design; US zone 1945-1947, Republic of Korea from 1948.
    ('south_korea_1945_2026', ['cleaned_datasets/SouthKorea_ENV_1945_2026_claude_m5n.csv',
                               'aggregated/south_korea_1945_2026_block2_envelope.csv']),
    # North Korea 1945-2026 (25 Dec 2026), same design; Soviet zone then DPRK, beside a South Korea series.
    ('north_korea_1945_2026', ['cleaned_datasets/NorthKorea_ENV_1945_2026_claude_m5n.csv',
                               'aggregated/north_korea_1945_2026_block2_envelope.csv']),
    # Greece 1800-2026 (28 Dec 2026), same design; Greek society under Ottoman rule to 1820, revolutionary
    # Greece 1821-1831, the Greek state in each year's borders from 1832.
    ('greece_1800_2026', ['cleaned_datasets/Greece_ENV_1800_2026_claude_m5n.csv',
                          'aggregated/greece_1800_2026_block2_envelope.csv']),
    # Türkiye 1800-2026 (28 Dec 2026), same design; Ottoman state to 1918, contested 1919-22, Republic from 1923.
    ('turkiye_1800_2026', ['cleaned_datasets/Turkiye_ENV_1800_2026_claude_m5n.csv',
                           'aggregated/turkiye_1800_2026_block2_envelope.csv']),
    # Syria 1800-2026 (28 Dec 2026), same design; Ottoman provinces taken together to 1917, Mandate, Republic.
    ('syria_1800_2026', ['cleaned_datasets/Syria_ENV_1800_2026_claude_m5n.csv',
                         'aggregated/syria_1800_2026_block2_envelope.csv']),
    # Lebanon 1800-2026 (28 Dec 2026), same design; Ottoman lands taken together to 1919, Greater Lebanon under the Mandate from 1920, independent from 1943.
    ('lebanon_1800_2026', ['cleaned_datasets/Lebanon_ENV_1800_2026_claude_m5n.csv',
                           'aggregated/lebanon_1800_2026_block2_envelope.csv']),
    # Zambia 1800-2025 (31 Dec 2026), same design; the present territory as one field, Barotseland inside within
    # present borders; no single state to 1890, Company rule 1891-1923, Crown 1924, Federation 1953-63, independent 1964.
    ('zambia_1800_2025', ['cleaned_datasets/Zambia_ENV_1800_2025_claude_m5n.csv',
                          'aggregated/zambia_1800_2025_block2_envelope.csv']),
    # Cameroon 1800-2025 (1 Jan 2027), same design; the present territory as one field, Bakassi and the former Southern
    # Cameroons inside; no single state to 1883, German 1884-1915, mandates 1916, independent 1960, reunified 1961.
    ('cameroon_1800_2025', ['cleaned_datasets/Cameroon_ENV_1800_2025_claude_m5n.csv',
                            'aggregated/cameroon_1800_2025_block2_envelope.csv']),
]

# Opus 5.6 runs, 27 Dec 2026. Only the cleaned_datasets copies carry the notes, so the run folders'
# scripts can read their own envelopes directly.
RUNS_OPUS56 = 'camnations-family/camnationsm5n_opus56_2026-12-27'
TARGETS_OPUS56 = [
    ('seven_countries_1800_2026_revised_setup', [
        f'cleaned_datasets/{c}_ENV_1800_2026_claude_m5n_opus56_revised_setup.csv'
        for c in ('Denmark', 'Ireland', 'Latvia', 'Lithuania', 'Netherlands', 'Portugal', 'Spain')]),
    ('china_egypt_1800_2026_december_setup', [
        f'cleaned_datasets/{c}_ENV_1800_2026_claude_m5n_opus56_december_setup.csv' for c in ('China', 'Egypt')]),
    ('denmark_1880_2026_december_setup', ['cleaned_datasets/Denmark_ENV_1880_2026_claude_m5n_opus56_december_setup.csv']),
    ('denmark_1800_2026_december_setup', ['cleaned_datasets/Denmark_ENV_1800_2026_claude_m5n_opus56_december_setup.csv']),
]


def is_note(row):
    return bool(row) and row[0].lstrip().startswith('#')


def data_rows(path):
    """Header plus data rows of a CSV, with any notes rows dropped.

    Lines starting with '#' (or '"#') are removed before the CSV is parsed, so notes written in another
    style (unpadded, with stray commas or quotes) cannot run into the data."""
    with open(path, newline='', encoding='utf-8-sig') as f:
        lines = [ln for ln in f.read().splitlines(keepends=True) if not ln.lstrip().lstrip('"').startswith('#')]
    return [r for r in csv.reader(lines) if r and not is_note(r)]


def notes_block(readme_rel, readme_text):
    lines = [
        f'# NOTES, NOT DATA. The rows from here down are the README for this run, copied from {readme_rel}.',
        '# Every notes row starts with #. To load only the data, skip rows whose first field starts with #.',
        '#',
    ]
    lines += [('# ' + ln) if ln.strip() else '#' for ln in readme_text.rstrip('\n').split('\n')]
    return lines


def write(path, rows, notes, eol):
    width = len(rows[0])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=eol)
    w.writerows(rows)
    w.writerow(['#'] + [''] * (width - 1))  # visual break between data and notes
    for ln in notes:
        w.writerow([ln] + [''] * (width - 1))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        f.write(buf.getvalue())


def main():
    os.chdir(ROOT)
    for base, run, files in [(RUNS, *t) for t in TARGETS] + [(RUNS_OPUS56, *t) for t in TARGETS_OPUS56]:
        readme_rel = f'{base}/{run}/README.md'
        text = open(readme_rel, encoding='utf-8').read()
        notes = notes_block(readme_rel, text)
        for rel in files:
            path = rel if rel.startswith('cleaned_datasets/') else f'{base}/{run}/{rel}'
            raw = open(path, newline='', encoding='utf-8-sig').read()
            eol = '\r\n' if '\r\n' in raw else '\n'
            rows = data_rows(path)
            write(path, rows, notes, eol)
            print(f'{path}: {len(rows) - 1} data rows, {len(notes) + 1} notes rows')


if __name__ == '__main__':
    main()
