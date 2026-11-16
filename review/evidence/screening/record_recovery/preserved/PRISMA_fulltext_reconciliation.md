# PRISMA and study-level full-text reconciliation

## Frozen arithmetic

The current frozen report-level flow is:

`2,965 identified - 702 duplicates/linked versions = 2,263 screened`  
`2,263 - 2,095 title/abstract exclusions = 168 reports assessed for eligibility`  
`168 - 16 full-text exclusions = 152 eligible reports`  
`152 reports map to 151 independent studies after version linkage.`

These report-level values are supported by the frozen ledger and must not be
changed by the post-freeze local material check.

## The two meanings of “full text”

The study ledger currently has 123 studies coded `Full_text_available=Yes` and
28 coded `No`. The 28 rows are 21 structured-abstract/API records, six
abstract/metadata-only records and one metadata/abstract-only record. This is a
study-level material-availability field; it is not the PRISMA count of reports
that entered the eligibility-assessment stage.

The PRISMA value 168 means reports assessed at the report-level eligibility
stage. It cannot be described as “168 complete article PDFs.” Conversely,
123/151 cannot be substituted for the PRISMA eligibility-assessment count,
because it is a post-linkage study-level availability classification.

## Current audit finding

The local inventory located a substantive PMC XML candidate for RAFT067, but the
original acquisition date and eligibility decision have not been independently
reconstructed. RAFT020 is metadata XML without article sections; RAFT024 is a
subscription-preview HTML page saved with a `.pdf` suffix; N34 is an access
challenge. The other 27 rows remain unresolved under the bounded ID-linked
inventory. The row-level table is `Fulltext_28_status_WORKING.csv`.

Therefore no denominator, eligibility decision or PRISMA box is automatically
recoded. The final manuscript should use separate labels:

- `reports assessed for eligibility` (168, report-level PRISMA flow);
- `substantive full-text report available` (study-level material field, after
  adjudication);
- `structured abstract/API or metadata only` (study-level recoverability
  field).

Any change to the 28 rows requires report identity, eligibility evidence,
retrieval-history status and a documented second-reviewer/adjudicator decision.
