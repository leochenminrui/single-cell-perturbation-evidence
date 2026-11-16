# Reproducing tables and figures

Start in a fresh checkout or extracted copy. The saved checks use the Python 3 standard library. Table generation also uses the standard library. Figure generation uses the packages pinned in [the environment file](../review/config/requirements.lock.txt). Set `PYTHON` to the intended interpreter if it differs from `python3`.

```sh
bash reproduce.sh check
bash reproduce.sh tables
PYTHON=python3 bash reproduce.sh figures
```

| Command | Inputs and expected output |
| --- | --- |
| `check` | Verifies the sizes and SHA-256 hashes of the code, data and workbooks in `MANIFEST.json`. Checks study, report, task and metric membership, evidence-level assignments, both Norman Ridge designs, acquisition policy choices and target differences, matched retrieval and RPE1 technical comparisons. The filter regression exercises an explicitly empty strict set. |
| `tables` | Rebuilds the fixed-target measurement synthesis in `review/results/literature_synthesis/measurement_selection/` from `review/results/systematic_review/` and recorded task judgments. The tables cover 79 tasks, 251 metric records and 1,533 native paired differences. The build records its execution time, so use a fresh checkout for another integrity check. |
| `figures` | Loads saved values from `review/results/` and renders 14 vector PDFs in `review/outputs/figures/`. Authoritative copies are in `review/figures/`. The renderer also records its coordinate and artwork-boundary checks. Figures use Helvetica Neue where installed, with a system sans-serif fallback. |

The two methods PDFs have separate [checksums](../supplementary/methods.sha256). With both PDFs present, run `(cd supplementary && shasum -a 256 -c methods.sha256)`. The [data manifest](../MANIFEST.json) lists the repository paths, sizes and SHA-256 hashes for the workbooks and core analysis files.

## Data and analysis scope

The search cutoff was 16 July 2026. Study identifiers link the catalogue to the task, metric, source-scope and exclusion ledgers. The first search stream retains a study-ID ledger, while later streams also identify screening records. The earlier source-file locators identify archived research records. Where a locator starts with `source-records/`, use the accompanying filename, DOI, URL or source-location record to identify the original item. Abstracts and copied source papers are held outside the distribution.

The Norman support experiment and the Norman/Tian validation models used different Ridge fitting procedures. Saved target losses, fitted parameters and prediction arrays document the comparisons. The random acquisition comparator is the exact expected loss of the two actions for each target. Retrieval resampling varies technical reference measurements within the recorded target population.

For raw expression data, [the scPerturb deposit](https://zenodo.org/records/13350497) hosts the Norman, Tian and Replogle matrices. The [public input record](../reference_data/public/scperturb_record.json) and [download script](../review/scripts/download_inputs.py) identify the files and their checksums. Running the download script writes to `review/data/`. The [analysis scripts](../review/scripts/) cover external validation, support removal, acquisition, matched retrieval and simulation. The GitHub checkout includes 384 development and 1,280 confirmation simulation draws, 2,000 recorded RPE1 control-cell selections, per-budget RPE1 scores and frozen preprocessing inputs. It also supplies held-out predictions and scores, response centroids and normalized panels for Norman and Tian. The additional files retain the paths read by the analysis scripts. A raw-cell replay requires the public expression matrices. The verification reported here uses the saved results.
