# Supplementary coverage search, recorded before execution

Execution date: 30 September 2026 (Asia/Shanghai); individual API requests retain UTC timestamps. Literature eligibility cutoff remains 16 July 2026. This is a retrospective coverage supplement, not a claim that new searches occurred in July, and not an extension of the publication cutoff.

Purpose: test coverage without requiring generalization, declining performance, bias, or metric criticism in the search. Retrieve the complete returned set from each accessible source, retaining raw responses, exact query, pagination, identifiers, abstract and publication dates. Screen all returned records, including records already in the catalogue. Do not interpret access failure as zero hits.

Planned sources: PubMed via NCBI E-utilities; Europe PMC via its REST API (a separately named complementary source if NCBI access fails); arXiv API; OpenAlex public API access probe. Subscription Scopus, Web of Science, IEEE and ACM searches will not be impersonated through a different platform. Existing historical exports and ZIP members are inventoried separately.

PubMed query: ("single cell"[Title/Abstract] OR "single-cell"[Title/Abstract] OR "scRNA-seq"[Title/Abstract]) AND (perturbation*[Title/Abstract] OR counterfactual[Title/Abstract]) AND (predict*[Title/Abstract] OR forecast*[Title/Abstract]) AND ("1900/01/01"[Date - Publication] : "2026/07/16"[Date - Publication]). No language or article-type filter.

Europe PMC query: (TITLE_ABS:"single cell" OR TITLE_ABS:"single-cell" OR TITLE_ABS:"scRNA-seq") AND (TITLE_ABS:perturbation* OR TITLE_ABS:counterfactual) AND (TITLE_ABS:predict* OR TITLE_ABS:forecast*) AND FIRST_PDATE:[1900-01-01 TO 2026-07-16]. No full-text availability, language or article-type filter. Use resultType=core and cursor pagination through the full hit count.

arXiv query: (ti:"single cell" OR ti:"single-cell" OR ti:"scRNA-seq" OR abs:"single cell" OR abs:"single-cell" OR abs:"scRNA-seq") AND (ti:perturbation OR abs:perturbation OR ti:counterfactual OR abs:counterfactual) AND (ti:prediction OR abs:prediction OR ti:predicting OR abs:predicting) AND submittedDate:[199101010000 TO 202607162359]. No recent-year restriction. Paginate all results.

Deduplicate within the new set by normalized DOI, PMID, arXiv identifier/version, then normalized title with manual check of candidate title matches. Link to the existing 151-study/152-report map using the same keys. Do not merge related but distinct studies solely on model names. Preserve every returned source record and explicit record-to-study links.

Screening: quantitative held-out prediction of experimentally measured post-perturbation single-cell expression, response or distribution is eligible. Classification only, bulk only, observed-outcome reconstruction only, inferred regulatory effects without evaluated transcriptomic forecasting, reviews, and non-transcriptomic prediction are excluded. Title/abstract evidence can resolve clear exclusions; ambiguous or potentially eligible new records proceed to source inspection. Records without sufficient accessible evidence remain unresolved, not invented exclusions. Automated assistance is disclosed and never counted as independent human review.

Eligibility and direction corrections for existing records use the unchanged primary 75% concordance rule with the existing material-heterogeneity safeguard. New comparisons are admitted only with recoverable source support. New searches do not overwrite historical aggregate-only 702/2095/37 records.

## OpenAlex bounded supplement (before execution)
The access probe returned 41,622 full-text-search hits; it is not a screened collection. Execute a narrower, complete title search: filter=title.search:single-cell,title.search:perturbation,to_publication_date:2026-07-16, with cursor pagination. This deliberately does not require generalization or performance-direction terms. It supplements title/abstract searches, does not reproduce the missing historical 37 records, and cannot validate all 41,622 broad-query hits.
