# CAMS-EGH — The Emergent Grammar of History, Phase I

Research record dated 21–22 December 2026. All results exploratory.

- [Report and first preliminary narrator receipt status](REPORT.md)
- Dynamic adaptation protocol, executable script, input audit and numerical outputs.
- Independent Seshat functional-discovery protocol, script, input audit and outputs.
- Historiographical recovery protocol (public design only).

The first two pilots are negative for incremental prediction and inconclusive for independent functional recovery, respectively. The third is not adjudicated. No changes to frozen CAMS definitions. Exact anonymous cases, key, historical source leads, generator and individual readings are withheld from this public branch to protect ongoing assessment. Do not provide these research records to blind narrators or matchers.

## Reproduce computational pilots

Fetch exact inputs at the commit references:
- https://github.com/KaliBond/wintermute/blob/592ab7fed57593771b9b3852fe349b300aa1383c/juno/JUNO_Unified_Dataset.csv
- https://github.com/datasets/seshat/blob/ba0cdc943c7f938662afb29807c65a37478941bc/sc_dataset.12.2017.xlsx

Verify SHA-256 values in the input audit JSON files. Python dependencies: numpy, pandas, scipy, scikit-learn, openpyxl. Execute from this directory:

```sh
python dynamic_adaptation.py JUNO_Unified_Dataset.csv --out rerun
python ontology_cluster.py sc_dataset.12.2017.xlsx --out rerun
```

No raw Seshat data are redistributed. This research employed data from the Seshat Databank (seshatdatabank.info) under Creative Commons Attribution Non-Commercial (CC By-NC SA) licensing. Cite Turchin et al. (2015), Seshat: The Global History Databank, and Turchin et al. (2018), DOI 10.1073/pnas.1708800115.
