"""Input paths for a Wintermute checkout. Run at the data revision in the README."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'cleaned_datasets'
PROTOCOL = ROOT / 'analysis' / 'ab002_functional_reconstruction_2026-12' / 'protocol'
AB002 = PROTOCOL / 'analysis' / 'run_ab002.py'
TEN = ROOT / 'analysis' / 'bound_panel_10_1976_2026' / 'CAMS_panel10_1976_2026_ENS.csv'


def ens_path(society):
    suffix = '_r2' if society == 'Iran' else ''
    return DATA / f'{society}_ENS_1800_2026_claude_m5n{suffix}.csv'
