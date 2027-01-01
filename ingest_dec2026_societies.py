"""
Add ensemble-mean series that are already in the repo to cleaned_datasets/cams_index.json,
so the default (non-JUNO) view of Explorer, Interpreter, Zeitgeist, Thermodynamic Jungle and
Advanced Analysis lists them. Those tools build their society menus from Object.keys(DB).

Same pattern as ingest_new_csvs.py / ingest_uae_brazil.py: {society: {year: {node: [C,K,S,A]}}}.
Rules:
  - Never overwrite an existing key. Societies already in the index with older data get a
    "(cam5 ensemble)" variant key, matching the existing naming.
  - Every year must have all 8 canonical nodes with four numeric values, or the series is refused.
  - Italy and Netherlands 1850-2026 rescores are left out on purpose: datasets.html marks whether
    they supersede the published figures as an open methodology decision.
Run from the repo root:  python ingest_dec2026_societies.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "cleaned_datasets" / "cams_index.json"
NODES = ["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"]
DIMS = ["Coherence", "Capacity", "Stress", "Abstraction"]

# (index key, source CSV relative to repo root)
SOURCES = [
    # Not in the index at all
    ("Belgium", "juno/Belgium_CAMS_m5n_1900-2026_block1.csv"),
    ("Cambodia", "cleaned_datasets/Cambodia_ENS_1850_2026_cleaned.csv"),
    ("Democratic Republic of the Congo", "cleaned_datasets/DRC_ENS_1960_2026_cleaned.csv"),
    ("Eritrea", "analysis/camnations5_eritrea_1993_2026.csv"),
    ("Ethiopia", "cleaned_datasets/Ethiopia_ENS_1960_2026_cleaned.csv"),
    ("Greece", "cleaned_datasets/Greece_ENS_1875_2026_cleaned.csv"),
    ("Laos", "cleaned_datasets/Laos_ENS_1875_2026_cleaned.csv"),
    ("Mauritania", "cleaned_datasets/Mauritania_ENS_1960_2026_cleaned.csv"),
    ("Mongolia", "cleaned_datasets/Mongolia_ENS_1850_2026_cleaned.csv"),
    ("Morocco", "juno/Morocco_CAMS_m5n_1900-2026_block1.csv"),
    ("Nigeria", "cleaned_datasets/Nigeria_ENS_1960_2026_cleaned.csv"),
    ("Portugal", "juno/Portugal_CAMS_m5n_1900-2026_block1.csv"),
    ("Sri Lanka", "juno/Sri_Lanka_CAMS_m5n_1900-2026_block1.csv"),
    ("Vietnam", "juno/Vietnam_CAMS_mfin_1965-2026_block1.csv"),
    # In the index under the plain name with older data: add the ensemble as a variant
    ("Egypt (cam5 ensemble)", "cleaned_datasets/Egypt_ENS_1952_2026_cleaned.csv"),
    ("France (cam5 ensemble)", "cleaned_datasets/France_ENS_1850_2026_cleaned.csv"),
    ("Iran (cam5 ensemble)", "cleaned_datasets/Iran_ENS_1875_2026_cleaned.csv"),
    ("New Zealand (cam5 ensemble)", "cleaned_datasets/NewZealand_ENS_1875_2026_cleaned.csv"),
    # Batch 2 (11 Dec 2026): further ensemble runs, each its own entry beside the others for the
    # same country. Labels carry years + source so the menu tells them apart. Provenance:
    # cleaned_datasets/README_ensembles_2026-12-11.md
    ("Japan (cam5 ensemble 1850-2026)", "cleaned_datasets/Japan_ENS_1850_2026_cleaned.csv"),
    ("Japan (ensemble 1875-2026)", "cleaned_datasets/Japan_ENS_1875_2026_cam5.csv"),
    ("India (ensemble 1850-2026)", "cleaned_datasets/India_ENS_1850_2026_cam5.csv"),
    ("Ukraine (ensemble 1950-2026)", "cleaned_datasets/Ukraine_ENS_1950_2026_cam5.csv"),
    ("United States (CAMNATIONS5 1900-2026)", "cleaned_datasets/USA_ENS_1900_2026_camnations5.csv"),
    ("United States (Kimi ensemble 2000-2010)", "cleaned_datasets/USA_ENS_2000_2010_kimi.csv"),
    ("Germany (Kimi ensemble 1980-2026)", "cleaned_datasets/Germany_ENS_1980_2026_kimi.csv"),
    ("France (ensemble 1770-1820, final)", "cleaned_datasets/France_ENS_1770_1820_final.csv"),
    ("France (ensemble 1770-1830)", "cleaned_datasets/France_ENS_1770_1830.csv"),
    ("France (Claude cam5 1800-1830)", "cleaned_datasets/France_ENS_1800_1830_claude_cam5.csv"),
    ("Australia (CAMNATIONS5 1800-1899)", "cleaned_datasets/Australia_ENS_1800_1899_camnations5.csv"),
    ("Australia (CAMNATIONS5 1900-1930)", "cleaned_datasets/Australia_ENS_1900_1930_camnations5.csv"),
    ("Australia (ensemble 1900-2026)", "cleaned_datasets/Australia_ENS_1900_2026_ensemble.csv"),
    ("Canada (cam5 ensemble 1900-1950)", "cleaned_datasets/Canada_ENS_1900_1950_cam5.csv"),
    # Batch 3 (16 Dec 2026): Claude-only CAMNATIONSM5N runs (five independent Claude passes,
    # rubric v1.2-OPT). Each is its own labelled entry beside any older series for the country.
    # Provenance, method and seam notes: cleaned_datasets/README_claude_m5n_2026-12-16.md
    ("Sweden (Claude m5n 1880-2026)", "cleaned_datasets/Sweden_ENS_1880_2026_claude_m5n.csv"),
    ("Denmark (Claude m5n 1880-2026)", "cleaned_datasets/Denmark_ENS_1880_2026_claude_m5n.csv"),
    ("Iceland (Claude m5n 1880-2026)", "cleaned_datasets/Iceland_ENS_1880_2026_claude_m5n.csv"),
    ("Iceland (Claude m5n 1990-2026)", "cleaned_datasets/Iceland_ENS_1990_2026_claude_m5n.csv"),
    ("Estonia (Claude m5n 1950-2025)", "cleaned_datasets/Estonia_ENS_1950_2025_claude_m5n.csv"),
    ("Iran (Claude m5n 1880-2026)", "cleaned_datasets/Iran_ENS_1880_2026_claude_m5n.csv"),
    ("Iraq (Claude m5n 1880-2026)", "cleaned_datasets/Iraq_ENS_1880_2026_claude_m5n.csv"),
    # Thailand has NA cells in 1915 and 1916 (all five passes could not clear the evidence gate
    # for some nodes). The index needs all 8 nodes with numbers, so those two years are left out
    # of the index only; the CSV keeps them as NA.
    ("Thailand (Claude m5n 1890-2026)", "cleaned_datasets/Thailand_ENS_1890_2026_claude_m5n.csv",
     {"skip_na_years": True}),
    # Batch 4 (16-17 Dec 2026): USA, same Claude-only continuous design as Denmark and Estonia.
    # 1861-1865 are scored on the Union (the rubric's contested-polity rule); see the README.
    ("USA (Claude m5n 1800-2026)", "cleaned_datasets/USA_ENS_1800_2026_claude_m5n.csv"),
    # Italy, China, Russia (17 Dec 2026): Claude-only m5n runs, five passes each. Run folders and
    # READMEs: camnations-family/camnationsm5n_claude_2026-12/{italy_1861_2026,china_1800_2026,russia_1800_2026}/
    ("Italy (Claude m5n 1861-2026)", "cleaned_datasets/Italy_ENS_1861_2026_claude_m5n.csv"),
    ("China (Claude m5n 1800-2026)", "cleaned_datasets/China_ENS_1800_2026_claude_m5n.csv"),
    ("Russia (Claude m5n 1800-2026)", "cleaned_datasets/Russia_ENS_1800_2026_claude_m5n.csv"),
    # Egypt, Afghanistan, Iran 1800-2026 and two five-yearly runs (17-18 Dec 2026), same design.
    # Iran 1800-2026 is a second Iran run; it sits beside Iran (Claude m5n 1880-2026), not in place of it.
    # Afghanistan has NA cells in 1819-1825 and Maori in Archive 1800-1810 (fewer than three passes
    # scored them), so those years are left out of the index only; the CSVs keep them as NA.
    ("Egypt (Claude m5n 1800-2026)", "cleaned_datasets/Egypt_ENS_1800_2026_claude_m5n.csv"),
    ("Afghanistan (Claude m5n 1800-2026)", "cleaned_datasets/Afghanistan_ENS_1800_2026_claude_m5n.csv",
     {"skip_na_years": True}),
    ("Iran (Claude m5n 1800-2026)", "cleaned_datasets/Iran_ENS_1800_2026_claude_m5n.csv"),
    # Five-yearly points (1800, 1805, ... 2020). The scored society is the people, not the settler state.
    ("Maori (Claude m5n 1800-2020, 5-yearly)", "cleaned_datasets/Maori_ENS_1800_2020_5yr_claude_m5n.csv",
     {"skip_na_years": True}),
    ("Aboriginal and Torres Strait Islander (Claude m5n 1800-2020, 5-yearly)",
     "cleaned_datasets/AboriginalTSI_ENS_1800_2020_5yr_claude_m5n.csv"),
    # Batch 5 (17 Dec 2026): Ukraine, scored quarterly 1990Q1-2026Q4 (Claude-only m5n). The index is
    # keyed by year, so this entry holds the Q4 rows only (31 December, as in the annual runs).
    # The full quarterly blocks: camnations-family/camnationsm5n_claude_2026-12/ukraine_1990Q1_2026Q4/
    ("Ukraine (Claude m5n 1990-2026, Q4)", "cleaned_datasets/Ukraine_ENS_1990_2026_Q4annual_claude_m5n.csv"),
    # Israel, scored quarterly 2010Q1-2026Q4 (20 Dec 2026, Claude-only m5n), Q4 rows only as for Ukraine.
    # Full quarterly blocks: camnations-family/camnationsm5n_claude_2026-12/israel_2010Q1_2026Q4/
    ("Israel (Claude m5n 2010-2026, Q4)", "cleaned_datasets/Israel_ENS_2010_2026_Q4annual_claude_m5n.csv"),
    # Batch 6 (17 Dec 2026): Germany 1800-2026, Claude-only continuous design as USA. 1949-1989 is the
    # Federal Republic; the GDR 1949-1990 was scored as its own five-pass series. See the run README:
    # camnations-family/camnationsm5n_claude_2026-12/germany_1800_2026/
    ("Germany (Claude m5n 1800-2026)", "cleaned_datasets/Germany_ENS_1800_2026_claude_m5n.csv"),
    ("GDR (Claude m5n 1949-1990)", "cleaned_datasets/GDR_ENS_1949_1990_claude_m5n.csv"),
    # Batch 7 (18 Dec 2026): Austria 1800-2026, Claude-only continuous design as Germany. 1800-1917 is the
    # whole Habsburg monarchy; 1938-1944 is Austria as annexed territory. See the run README:
    # camnations-family/camnationsm5n_claude_2026-12/austria_1800_2026/
    ("Austria (Claude m5n 1800-2026)", "cleaned_datasets/Austria_ENS_1800_2026_claude_m5n.csv"),
    # Vietnam 1800-2026 (18 Dec 2026), same design.
    ("Vietnam (Claude m5n 1800-2026)", "cleaned_datasets/Vietnam_ENS_1800_2026_claude_m5n.csv"),
    # Iran 1800-2026, run 2 (20 Dec 2026): the Austria design, with a society-definition section in the prompt.
    # A third Iran run, beside the two above. See camnations-family/camnationsm5n_claude_2026-12/iran_1800_2026_r2/
    ("Iran (Claude m5n 1800-2026, run 2)", "cleaned_datasets/Iran_ENS_1800_2026_claude_m5n_r2.csv"),
    # UAE 2010Q1-2026Q4 (20 Dec 2026), scored quarterly like Ukraine; the index holds the Q4 rows only.
    # The full quarterly blocks: camnations-family/camnationsm5n_claude_2026-12/uae_2010Q1_2026Q4/
    ("UAE (Claude m5n 2010-2026, Q4)", "cleaned_datasets/UAE_ENS_2010_2026_Q4annual_claude_m5n.csv"),
    # Iran quarterly 2010Q1-2026Q4 (20 Dec 2026), single-pass re-score (each pass all 68 quarters); Q4 rows only.
    # The full quarterly blocks: camnations-family/camnationsm5n_claude_2026-12/iran_2010Q1_2026Q4/
    ("Iran (Claude m5n 2010-2026, Q4)", "cleaned_datasets/Iran_ENS_2010_2026_Q4annual_claude_m5n.csv"),
    # Saudi Arabia (20 Dec 2026), scored quarterly 2010Q1-2026Q4 like Ukraine; Q4 rows only here.
    # The full quarterly blocks: camnations-family/camnationsm5n_claude_2026-12/saudi_arabia_2010Q1_2026Q4/
    ("Saudi Arabia (Claude m5n 2010-2026, Q4)", "cleaned_datasets/Saudi_Arabia_ENS_2010_2026_Q4annual_claude_m5n.csv"),
    # New Zealand 1800-2026 (21 Dec 2026), same continuous design as Austria. The islands as one field:
    # 1800-1839 (no state) is largely Maori society at the scale of the islands; Crown colony from 1840.
    # Separate from the Maori 5-yearly series. See camnations-family/camnationsm5n_claude_2026-12/new_zealand_1800_2026/
    ("New Zealand (Claude m5n 1800-2026)", "cleaned_datasets/NewZealand_ENS_1800_2026_claude_m5n.csv"),
    # Australia 1800-2026 (21 Dec 2026), same design, with a society-definition section: the settler
    # colonies taken together to 1900, the Commonwealth from 1901. Beside the older Australia entries.
    # See camnations-family/camnationsm5n_claude_2026-12/australia_1800_2026/
    ("Australia (Claude m5n 1800-2026)", "cleaned_datasets/Australia_ENS_1800_2026_claude_m5n.csv"),
    # South Vietnam 1954-1975 (25 Dec 2026), one file per pass. The southern zone during the division, NLF/PRG inside
    # the society; 1975 is the post-April administration. See camnations-family/camnationsm5n_claude_2026-12/south_vietnam_1954_1975/
    ("South Vietnam (Claude m5n 1954-1975)", "cleaned_datasets/SouthVietnam_ENS_1954_1975_claude_m5n.csv"),
    # North Vietnam 1945-1975 (25 Dec 2026), same design, with a society-definition section: the DRV and the
    # territory it administered, beside a South Vietnam series. See camnations-family/camnationsm5n_claude_2026-12/north_vietnam_1945_1975/
    ("North Vietnam (Claude m5n 1945-1975)", "cleaned_datasets/NorthVietnam_ENS_1945_1975_claude_m5n.csv"),
    # South Korea 1945-2026 (25 Dec 2026), same design, with a society-definition section: the US zone
    # 1945-1947, the Republic of Korea from 1948. See camnations-family/camnationsm5n_claude_2026-12/south_korea_1945_2026/
    ("South Korea (Claude m5n 1945-2026)", "cleaned_datasets/SouthKorea_ENS_1945_2026_claude_m5n.csv"),
    # North Korea 1945-2026 (25 Dec 2026), same design, with a society-definition section: Soviet zone 1945-47, then the
    # DPRK, beside a South Korea series. See camnations-family/camnationsm5n_claude_2026-12/north_korea_1945_2026/
    ("North Korea (Claude m5n 1945-2026)", "cleaned_datasets/NorthKorea_ENS_1945_2026_claude_m5n.csv"),
    # Greece 1800-2026 (28 Dec 2026), same design, with a society-definition section: Greek society under Ottoman
    # rule to 1820, revolutionary Greece 1821-1831, the Greek state from 1832. Beside the older "Greece" entry.
    # See camnations-family/camnationsm5n_claude_2026-12/greece_1800_2026/
    ("Greece (Claude m5n 1800-2026)", "cleaned_datasets/Greece_ENS_1800_2026_claude_m5n.csv"),
    # Türkiye 1800-2026 (28 Dec 2026), same design, with a society-definition section: the Ottoman state to 1918,
    # Anatolia and eastern Thrace 1919-1922, the Republic from 1923. See camnations-family/camnationsm5n_claude_2026-12/turkiye_1800_2026/
    ("Türkiye (Claude m5n 1800-2026)", "cleaned_datasets/Turkiye_ENS_1800_2026_claude_m5n.csv"),
    # Syria 1800-2026 (28 Dec 2026), same design, with a society-definition section: the Ottoman provinces of the
    # later Syrian state to 1917, then the Mandate and the Republic. See camnations-family/camnationsm5n_claude_2026-12/syria_1800_2026/
    ("Syria (Claude m5n 1800-2026)", "cleaned_datasets/Syria_ENS_1800_2026_claude_m5n.csv"),
    # Lebanon 1800-2026 (28 Dec 2026), same design, with a society-definition section: the Ottoman lands of today's
    # Lebanon taken together to 1919, Greater Lebanon under the French Mandate from 1920, independent from 1943.
    # See camnations-family/camnationsm5n_claude_2026-12/lebanon_1800_2026/
    ("Lebanon (Claude m5n 1800-2026)", "cleaned_datasets/Lebanon_ENS_1800_2026_claude_m5n.csv"),
    # South Africa 1800-2026 (28 Dec 2026), same continuous design, with a society-definition section: the present
    # territory and its whole population as one field; 1800-1909 (no single state) takes the Cape, the African kingdoms
    # and the Boer republics together, the Union from 1910. See camnations-family/camnationsm5n_claude_2026-12/south_africa_1800_2026/
    ("South Africa (Claude m5n 1800-2026)", "cleaned_datasets/SouthAfrica_ENS_1800_2026_claude_m5n.csv"),
    # The Gambia 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section: the present river
    # territory (1889 borders) and its whole population as one field; 1800-1893 takes the river kingdoms and the Bathurst
    # colony together, the Colony and Protectorate from 1894, independent from 1965.
    # See camnations-family/camnationsm5n_claude_2026-12/gambia_1800_2026/
    ("The Gambia (Claude m5n 1800-2026)", "cleaned_datasets/Gambia_ENS_1800_2026_claude_m5n.csv"),
    # Laos 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section: the present Lao PDR
    # territory as one field; 1800-1892 (no single state) takes the Luang Prabang, Vientiane and Champasak kingdoms
    # under Siamese suzerainty together, French Laos from 1893, both zones 1954-1975, the Lao PDR from 1975.
    # Beside the older five-scorer Laos 1875-2026 entry above, not replacing it. See camnations-family/camnationsm5n_claude_2026-12/laos_1800_2026/
    ("Laos (Claude m5n 1800-2026)", "cleaned_datasets/Laos_ENS_1800_2026_claude_m5n.csv"),
    # Cambodia 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section: the present
    # territory as one field; rival Siamese and Vietnamese overlordship to 1862, French protectorate 1863-1952, then
    # independence, Khmer Republic, DK, PRK and the Kingdom from 1993. Beside the older "Cambodia" 1850-2026 entry.
    # 21 NA node-years (1800-1806, 1836-1840) leave those years out. See camnations-family/camnationsm5n_claude_2026-12/cambodia_1800_2026/
    ("Cambodia (Claude m5n 1800-2026)", "cleaned_datasets/Cambodia_ENS_1800_2026_claude_m5n.csv", {"skip_na_years": True}),
    # Sri Lanka 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section: the whole island
    # as one field; 1800-1814 the British Maritime Provinces and the Kandyan kingdom together, British Ceylon from 1815,
    # Dominion 1948, Republic 1972. See camnations-family/camnationsm5n_claude_2026-12/sri_lanka_1800_2026/
    ("Sri Lanka (Claude m5n 1800-2026)", "cleaned_datasets/SriLanka_ENS_1800_2026_claude_m5n.csv"),
    # Burma (Myanmar) 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section: the present
    # territory of Myanmar and all its peoples as one field; 1800-1885 takes the Konbaung kingdom and British Lower Burma
    # together, a province of British India 1886-1937, a separate colony from 1937, independent from 1948. Beside the older
    # cams/Burma_Block1.csv series, not replacing it. See camnations-family/camnationsm5n_claude_2026-12/burma_1800_2026/
    # Craft 1805-1807 is NA (fewer than three passes), so those three years are left out of the index.
    ("Burma (Claude m5n 1800-2026)", "cleaned_datasets/Burma_ENS_1800_2026_claude_m5n.csv", {"skip_na_years": True}),
    # Morocco 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section: the present Kingdom
    # within its internationally recognised borders; Western Sahara, Ceuta and Melilla outside. The sultanate to 1911,
    # the French and Spanish zones and Tangier taken together 1912-1955, independent from 1956. Beside the older
    # juno/Morocco_CAMS_m5n_1900-2026 series, not replacing it. See camnations-family/camnationsm5n_claude_2026-12/morocco_1800_2026/
    ("Morocco (Claude m5n 1800-2026)", "cleaned_datasets/Morocco_ENS_1800_2026_claude_m5n.csv"),
    # Ghana 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section: the present territory
    # (former British Togoland included) as one field. Asante, the coastal states and forts and the northern kingdoms
    # together to 1873, the Gold Coast Colony from 1874 with Asante and the Northern Territories from 1902, Ghana from 1957.
    # The first Ghana series in the repo. See camnations-family/camnationsm5n_claude_2026-12/ghana_1800_2026/
    ("Ghana (Claude m5n 1800-2026)", "cleaned_datasets/Ghana_ENS_1800_2026_claude_m5n.csv"),
    # Senegal 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section: the present territory
    # as one field; the kingdoms and French Senegal together to 1894, AOF 1895-1958, the Mali Federation 1959-1960, the
    # Republic from 1960. First Senegal series. See camnations-family/camnationsm5n_claude_2026-12/senegal_1800_2026/
    ("Senegal (Claude m5n 1800-2026)", "cleaned_datasets/Senegal_ENS_1800_2026_claude_m5n.csv"),
    # Kenya 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section: the territory of present
    # Kenya and its whole population as one field, Eastern Province inside throughout and Jubaland outside; 1800-1894 has
    # no single state (Mazrui and Busaidi coast, interior peoples, IBEA from 1888), East Africa Protectorate 1895-1920,
    # Colony and Protectorate 1920-1963, independent from 1963. No earlier Kenya series in the repo.
    # See camnations-family/camnationsm5n_claude_2026-12/kenya_1800_2026/
    # Stewards, Craft and Archive 1800-1823 are NA (fewer than three passes), so those 24 years are left out of the index.
    ("Kenya (Claude m5n 1800-2026)", "cleaned_datasets/Kenya_ENS_1800_2026_claude_m5n.csv", {"skip_na_years": True}),
    # Democratic Republic of the Congo 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section:
    # the territory of the present DRC as one field; 1800-1884 the pre-colonial polities taken together, the Congo Free State
    # 1885-1907, the Belgian Congo 1908-1959, independent from 1960. Beside the older DRC_ENS_1960_2026_cleaned.csv, not
    # replacing it. See camnations-family/camnationsm5n_claude_2026-12/drc_1800_2026/
    # Archive 1800-1871 is NA (fewer than three passes), so those years are left out of the index.
    ("Democratic Republic of the Congo (Claude m5n 1800-2026)", "cleaned_datasets/DRC_ENS_1800_2026_claude_m5n.csv", {"skip_na_years": True}),
    # Chad 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section: the territory of present
    # Chad as one field; 1800-1891 takes Wadai, Baguirmi, Kanem and the other polities together, Rabih's state 1892-1900,
    # French rule 1901-1959, the Republic from 1960. Archive is NA in ten years between 1820 and 1834 (fewer than three
    # passes), so those years are left out of the index. See camnations-family/camnationsm5n_claude_2026-12/chad_1800_2026/
    ("Chad (Claude m5n 1800-2026)", "cleaned_datasets/Chad_ENS_1800_2026_claude_m5n.csv", {"skip_na_years": True}),
    # Nigeria 1800-2026 (29 Dec 2026), same continuous design, with a society-definition section: the present territory
    # of Nigeria and all its peoples as one field; 1800-1913 takes the many polities together (Sokoto, Bornu, Oyo and the
    # Yoruba states, Benin, the Delta city-states, the Igbo, Lagos colony and the protectorates), colonial Nigeria
    # 1914-1960, independent from 1960, Biafra inside 1967-1970. Beside the older Nigeria_ENS_1960_2026_cleaned.csv
    # series, not replacing it. See camnations-family/camnationsm5n_claude_2026-12/nigeria_1800_2026/
    # Archive 1800-1803 is NA (fewer than three passes), so those four years are left out of the index.
    ("Nigeria (Claude m5n 1800-2026)", "cleaned_datasets/Nigeria_ENS_1800_2026_claude_m5n.csv", {"skip_na_years": True}),
    # Guinea 1800-2026 (30 Dec 2026), same continuous design, with a society-definition section: the present Republic
    # of Guinea (Conakry) as one field; Futa Jallon, the coast, the Malinke lands and Samory's state and the forest
    # region together to 1890, French Guinea 1891-1957, the Republic from 1958. First Guinea series in wintermute.
    # Archive 1800-1817 is NA (fewer than three passes), so those years are left out of the index.
    # See camnations-family/camnationsm5n_claude_2026-12/guinea_1800_2026/
    ("Guinea (Claude m5n 1800-2026)", "cleaned_datasets/Guinea_ENS_1800_2026_claude_m5n.csv", {"skip_na_years": True}),
    # Sudan 1800-2026 (30 Dec 2026), same continuous design, with a society-definition section: the territory as one
    # field, South Sudan inside to 2010 and outside from 2011; Funj and Darfur to 1820, Turkiyya, Mahdist state, Condominium,
    # independent from 1956; 2023-2026 one field under divided authority. Craft 1800-1812 NA, so those years are skipped in
    # the index. See camnations-family/camnationsm5n_claude_2026-12/sudan_1800_2026/
    ("Sudan (Claude m5n 1800-2026)", "cleaned_datasets/Sudan_ENS_1800_2026_claude_m5n.csv", {"skip_na_years": True}),
    # Tunisia 1800-2026 (30 Dec 2026), same continuous design, with a society-definition section: the present territory
    # as one field; the Husainid beylik to 1880, the French protectorate 1881-1956, independent from 1956. No earlier
    # Tunisia series. Hands 1800-1802 is NA (fewer than three passes), so those three years are left out of the index.
    # See camnations-family/camnationsm5n_claude_2026-12/tunisia_1800_2026/
    ("Tunisia (Claude m5n 1800-2026)", "cleaned_datasets/Tunisia_ENS_1800_2026_claude_m5n.csv", {"skip_na_years": True}),
    # Libya 1800-2026 (30 Dec 2026), same continuous design, with a society-definition section: the present territory
    # (Tripolitania, Cyrenaica, Fezzan) as one field, Aouzou strip outside; Karamanli regency, Ottoman rule from 1835,
    # Italian colony 1911-1942, Kingdom 1951, Gaddafi 1969, rival governments from 2014 scored as one field per node.
    # No earlier Libya series. See camnations-family/camnationsm5n_claude_2026-12/libya_1800_2026/
    ("Libya (Claude m5n 1800-2026)", "cleaned_datasets/Libya_ENS_1800_2026_claude_m5n.csv"),
    # Ethiopia 1800-2026 (30 Dec 2026), same continuous design, with a society-definition section: the territory of present
    # Ethiopia and its whole population as one field, Eritrea inside 1952-1990 only; Zemene Mesafint to 1854, then Tewodros,
    # Yohannes, Menelik, Haile Selassie, the Italian occupation 1936-1940, the Derg, the EPRDF and Abiy. Beside the older
    # camnations5 Ethiopia 1960-2026 series (index key "Ethiopia"), not replacing it.
    # See camnations-family/camnationsm5n_claude_2026-12/ethiopia_1800_2026/
    # Craft 1800-1809 is NA (fewer than three passes), so those 10 years are left out of the index.
    ("Ethiopia (Claude m5n 1800-2026)", "cleaned_datasets/Ethiopia_ENS_1800_2026_claude_m5n.csv", {"skip_na_years": True}),
    # Angola 1800-2025 (31 Dec 2026), same continuous design, with a society-definition section: the territory of present
    # Angola with Cabinda and its whole population as one field; the Portuguese enclave and the African kingdoms together to
    # 1884, conquest 1885-1925, the Estado Novo colony and overseas province, the war of independence 1961-1974, independent
    # from 1975 (UNITA-held areas inside the field). No federation years. First Angola series.
    # See camnations-family/camnationsm5n_claude_2026-12/angola_1800_2025/
    # Craft 1800-1811 is NA (fewer than three passes), so those 12 years are left out of the index.
    ("Angola (Claude m5n 1800-2025)", "cleaned_datasets/Angola_ENS_1800_2025_claude_m5n.csv", {"skip_na_years": True}),
    # Zimbabwe 1800-2025 (31 Dec 2026), same continuous design, ending 2025, with a society-definition section: the territory
    # of present Zimbabwe as one field; Rozvi, Mutapa and Shona polities to 1839, the Ndebele kingdom, Company rule, the self-governing colony,
    # Southern Rhodesia only in the Federation years, Rhodesia and UDI with ZANLA and ZIPRA inside, Zimbabwe from 1980.
    # No earlier Zimbabwe series. See camnations-family/camnationsm5n_claude_2026-12/zimbabwe_1800_2025/
    # Stewards 1800-1814 and Archive 1800-1829 are NA (fewer than three passes), so those 30 years are left out of the index.
    ("Zimbabwe (Claude m5n 1800-2025)", "cleaned_datasets/Zimbabwe_ENS_1800_2025_claude_m5n.csv", {"skip_na_years": True}),
    # Malawi 1800-2025 (31 Dec 2026), same continuous design, ending at 2025, with a society-definition section: the
    # present territory of Malawi as one field; no single state to 1890, British protectorate from 1891, the Federation
    # 1953-1963, independent from 1964, multiparty from 1994. No earlier Malawi series. Stewards 1800-1824 and Archive
    # 1800-1840 are NA (fewer than three passes), so those 41 years are left out of the index.
    # See camnations-family/camnationsm5n_claude_2026-12/malawi_1800_2025/
    ("Malawi (Claude m5n 1800-2025)", "cleaned_datasets/Malawi_ENS_1800_2025_claude_m5n.csv", {"skip_na_years": True}),
    # Zambia 1800-2025 (31 Dec 2026), same continuous design, ending at 2025, with a society-definition section: the
    # present territory as one field, Barotseland inside within present borders; no single state to 1890, British South
    # Africa Company 1891-1923, Colonial Office protectorate from 1924, Federation 1953-1963, independent from 1964.
    # No earlier Zambia series. Archive 1800-1829 is NA (fewer than three passes), so those 30 years are left out of the index.
    # See camnations-family/camnationsm5n_claude_2026-12/zambia_1800_2025/
    ("Zambia (Claude m5n 1800-2025)", "cleaned_datasets/Zambia_ENS_1800_2025_claude_m5n.csv", {"skip_na_years": True}),
    # Mozambique 1800-2025 (1 Jan 2027), same continuous design, ending at 2025, with a society-definition section: the
    # present territory as one field; no single state to 1890 (Portuguese posts, prazos, northern chiefdoms, Swahili
    # sheikhdoms, the Gaza kingdom), Portuguese rule and the chartered companies 1891-1974, independent from 1975.
    # No earlier Mozambique series. Lore 1800-1814, Archive 1800-1819 and Craft 1800-1849 are NA (fewer than three
    # passes), so those 50 years are left out of the index.
    # See camnations-family/camnationsm5n_claude_2026-12/mozambique_1800_2025/
    ("Mozambique (Claude m5n 1800-2025)", "cleaned_datasets/Mozambique_ENS_1800_2025_claude_m5n.csv", {"skip_na_years": True}),
    # Claude Opus 5.6 runs (27 Dec 2026), five passes each. The setup (December or revised prompt) is part of the label
    # because levels are only comparable between runs with the same setup. NA years (Egypt 6) are left out
    # of the index only. The seven revised-setup series are kept out of the tools on purpose (Kari, 30 Dec 2026).
    # See cleaned_datasets/README_claude_m5n_opus56_2026-12-27.md
    ("China (Claude m5n Opus 5.6 1800-2026, december setup)", "cleaned_datasets/China_ENS_1800_2026_claude_m5n_opus56_december_setup.csv"),
    ("Denmark (Claude m5n Opus 5.6 1800-2026, december setup)", "cleaned_datasets/Denmark_ENS_1800_2026_claude_m5n_opus56_december_setup.csv"),
    ("Denmark (Claude m5n Opus 5.6 1880-2026, december setup)", "cleaned_datasets/Denmark_ENS_1880_2026_claude_m5n_opus56_december_setup.csv"),
    ("Egypt (Claude m5n Opus 5.6 1800-2026, december setup)", "cleaned_datasets/Egypt_ENS_1800_2026_claude_m5n_opus56_december_setup.csv", {"skip_na_years": True}),
]


def num(v):
    f = float(v)
    return int(f) if f == int(f) else f


def load(path, skip_na_years=False):
    out = {}
    na_years = set()
    with open(ROOT / path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            node = (r.get("Node") or "").strip()
            if node not in NODES:
                raise ValueError(f"{path}: unexpected node {node!r}")
            year = str(int(float(r["Year"])))
            if skip_na_years and any(r[d].strip().upper() == "NA" for d in DIMS):
                na_years.add(year)
                continue
            out.setdefault(year, {})[node] = [num(r[d]) for d in DIMS]
    for year in sorted(na_years, key=int):
        out.pop(year, None)
        print(f"       {path}: {year} has NA cells, left out of the index")
    for year, nodes in out.items():
        missing = [n for n in NODES if n not in nodes]
        if missing:
            raise ValueError(f"{path}: {year} missing {missing}")
    return {y: {n: out[y][n] for n in NODES} for y in sorted(out, key=int)}


def main():
    raw = INDEX.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    index = json.loads(raw.decode("utf-8-sig"))
    added = 0
    for key, path, *opts in SOURCES:
        if key in index:
            print(f"skip   {key}: already in index")
            continue
        series = load(path, **(opts[0] if opts else {}))
        index[key] = series
        added += 1
        years = list(series)
        print(f"add    {key}: {years[0]}-{years[-1]}, {len(years)} years  <- {path}")
    if not added:
        print("Nothing to add.")
        return 0
    body = json.dumps(index, separators=(",", ":")).encode("utf-8")
    INDEX.write_bytes((b"\xef\xbb\xbf" if bom else b"") + body)
    print(f"\n{added} series added; index now has {len(index)} societies.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
