# Verification record

The distributed files were extracted outside the research project on 16 November 2026. Verification used the supplied scripts and tables. Figure rendering used a fresh Python 3.12.14 virtual environment on macOS (Apple silicon), with Matplotlib 3.11.2, NumPy 2.5.3, pandas 3.0.6 and fontTools 4.66.0 installed under the supplied dependency constraints.

| Check | Result |
| --- | --- |
| File integrity | The extracted files matched their recorded sizes and SHA-256 checksums. The two methods PDFs were checked separately. |
| Saved results | All six check groups passed. Recounting the catalogue gave 230 studies, 246 reports, 196 comparison studies, 481 tasks, 1,031 metrics and 79 fixed-target tasks. Checks also covered original and partial numerical recovery, Norman support contrasts, acquisition choices and exact random expectations, matched retrieval, and the RPE1 technical comparisons. |
| Source-filter logic | All five targeted regression cases passed, including an explicitly empty stricter selection and an absent field. |
| Review synthesis | The regenerated CSV records agreed with the distributed measurement-synthesis tables after excluding the recorded execution time. The generator verified 1,533 native paired differences. |
| Figures | All 14 figures redrew from saved inputs. A 1,200-pixel rendering of each PDF matched the corresponding distributed figure pixel for pixel. The figure code also checked the artwork bounds and that numerical inputs were unchanged. |

The GitHub distribution also includes 3,684 intermediate arrays and sampling records. Each file was matched against its archived source by path, size and SHA-256. With the full checkout, `bash reproduce.sh check` verifies the additional inventory automatically.

The checks evaluated saved results. They did not refit models, replay raw data or repeat source adjudication.
