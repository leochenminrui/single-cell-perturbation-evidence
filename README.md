# Single-cell perturbation evidence

When can a prediction tell an experimentalist which measurement to collect next? This repository links the evidence behind *When can single-cell perturbation models guide experiments? A systematic review* to saved, target-level results. The catalogue covers 230 studies and 246 reports. For 79 tasks in which the prediction target stayed fixed, readers can look up which measurements changed, which outcome was scored and where each comparison was reported.

The Norman reanalysis illustrates the difference between having a measurement and choosing one. Among 23 represented gene pairs, removing both single-gene responses increased mean squared error by 17.9%. When only one response could be measured, the retrospective selection rule and a coverage rule chose the same gene for 22 of the 23 pairs. The target-level tables show where each choice helped or hurt.

## Find a result

| Question | Start here |
| --- | --- |
| Which studies, comparisons and metrics are available? | [Evidence workbook (Supplementary File 2)](supplementary/Supplementary_File_2_Review_Evidence.xlsx) and [machine-readable tables](review/results/systematic_review/) |
| How were records identified, screened and linked? | [Search and screening records](review/evidence/screening/), [study membership by search stream](review/scripts/prisma_flow_membership.py) and [completed PRISMA checklist (Supplementary File 3)](supplementary/Supplementary_File_3_PRISMA_Checklist.xlsx) |
| What evidence supports each measurement comparison? | [Source-scope records](review/evidence/literature_synthesis/source_scope/) and [task-level synthesis](review/results/literature_synthesis/measurement_selection/) |
| Which targets changed with measurement availability? | [Norman support and matched retrieval](review/results/measurement_value/) and [selection against random and coverage baselines](review/results/acquisition_policy/) |
| Can response magnitude and perturbation identity give different answers? | [Norman and Tian predictions](review/results/external_primary/), [RPE1 technical comparisons](review/results/rpe1_replay/) and [simulation summaries](review/results/simulation/) |

The [review methods (Supplementary File 1)](supplementary/Supplementary_File_1_Review_Methods.pdf) give the search strategy, eligibility criteria and source judgments. The [reanalysis methods (Supplementary File 4)](supplementary/Supplementary_File_4_Reanalysis_Methods.pdf) explain the benchmarks, baselines, endpoints and target-level results. In the journal submission, these two PDFs accompany the data archive as separate files.

## Check and reproduce

Run `bash reproduce.sh check` from the repository root with Python 3. It checks the file inventory and recalculates review counts, target-level contrasts and retrieval summaries from the saved results. The [verification record](docs/verification.md) lists the checks performed. The [reproduction guide](docs/reproduction.md) gives commands to rebuild the synthesis tables and 14 figures and identifies the public inputs for the original analyses.

The GitHub checkout supplies the individual files, including the per-draw simulation results, RPE1 control-cell selections and scores at each budget, and the normalized expression panels, centroids and paired scores for Norman and Tian. The journal data download contains the core evidence, code, workbooks and numerical results needed to check the reported comparisons and redraw the figures. The checkout indexes the additional arrays and sampling records in `EXTENDED_DATA_MANIFEST.tsv`.

The work accompanying these data is by Minqi Chen, Minrui Chen, Guanjie Zou, Guangzhi Ma and Lunxu Liu. Author-written code is available under the [MIT license](LICENSE). The [third-party notices](THIRD_PARTY_NOTICES.md) describe the terms for external data and bibliographic records.
