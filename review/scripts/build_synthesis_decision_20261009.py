#!/usr/bin/env python3
"""Build a descriptive scientific synthesis; does not change authority tables.
No pooled standardized effect or vote-count success probability is calculated.
"""
import csv, json, hashlib, re, datetime, math
from pathlib import Path
from collections import Counter,defaultdict
R=Path(__file__).resolve().parents[1]; D=R/'results/systematic_review'; O=R/'results/literature_synthesis/measurement_selection'; E=R/'evidence/literature_synthesis/measurement_selection'
O.mkdir(parents=True,exist_ok=True)
inputs = {}
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(name):
 p = D / name
 inputs[name] = hashlib.sha256(p.read_bytes()).hexdigest()
 return list(csv.DictReader(p.open()))
def write(name, rows, fields=None):
 if fields is None: fields=list(dict.fromkeys(k for r in rows for k in r))
 with (O/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def key(r):return(r['Study_ID'],r['Independence_mechanism'])
def join(vals):return ' | '.join(dict.fromkeys(str(v) for v in vals if str(v)))
F=read('fixed_target_scientific_directions_current.csv'); C=read('comparisons_current.csv'); FX=read('recovered_effects_current.csv'); X=read('comparison_experiments_current.csv'); Q=read('core_restriction_flags_current.csv'); S=read('studies_current.csv'); excluded=read('excluded_comparisons_current.csv')
M=json.loads((E/'task_theme_adjudications.json').read_text())['rows']
extension=R/'evidence/literature_synthesis/source_scope/theme_adjudications_extension.json'
if extension.exists():M+=json.loads(extension.read_text())['rows']
M={key(r):r for r in M};FK={key(r) for r in F}
assert len(F)==len(FK) and FK==set(M), 'Adjudication must cover current fixed target tasks exactly; manually reconcile changes.'
fixedC=[r for r in C if key(r) in FK]; Cby=defaultdict(list)
for r in fixedC:Cby[key(r)].append(r)
ID={r['Direction_ID']:r for r in fixedC};assert len(ID)==len(fixedC)
fx=[r for r in FX if r['Direction_ID'] in ID];fxby=defaultdict(list)
for r in fx:fxby[r['Direction_ID']].append(r)
# Experiments are normalized only to named SOURCE FAMILIES, not independent biological repeats.
# Composite labels are split when the comparison-level label names each source. Ambiguous
# bibliographies, anonymous datasets, counts and training-only sources stay unresolved/excluded.
def sources(raw,role):
 if role=='No':return [],'Training/prior only; not evaluation'
 s=raw.lower(); a=[]
 if any(x in s for x in ['not resolved','unresolved','citation/year inconsistency','2020/2022','perturbation prediction benchmark','perturbase','training prior','training support','pretraining is training']):return [],'Unresolved or explicitly non-evaluation'
 for term,name in [('kang','Kang2018 IFN-beta PBMC'),('hagai','Hagai2018 LPS species'),('haber','Haber2017 intestinal infection'),('glioblastoma','GBM panobinostat GSE148842'),('gbm','GBM panobinostat GSE148842'),('norman','Norman2019 CRISPRa'),('adamson','Adamson2016 UPR'),('dixit','Dixit2016 Perturb-seq'),('replogle','Replogle2022 Perturb-seq'),('nadig','Nadig Perturb-seq'),('frangieh','Frangieh2021 Perturb-CITE-seq'),('tahoe','Tahoe100M chemical screen'),('sciplex','SciPlex chemical screen'),('sciplex/srivatsan','SciPlex chemical screen'),('parse','Parse PBMC cytokine screen'),('dong2023','Dong2023 cytokine screen'),('gse129628','GSE129628 Nkx2-1 mouse knockout'),('a549_emt','A549 EMT time course'),('pbmc10x2023','10x2023 PBMC dataset'),('openproblems neurips2023','OpenProblems2023 chemical screen'),('openproblems2025','OpenProblems2025 chemical screen'),('joung','Joung2023 screen'),('mcfaline','McFaline-Figueroa screen'),('hct116','HCT116 CRISPR screen')]:
  if term in s:a.append(name)
 # Jiang is named without a recoverable exact assay in the composite label; do not count it.
 if 'combosciplex' in s:a=['combosciplex A549 drug-combination experiment']
 if 'synthetic' in s or 'scperturbsim' in s:return [],'Synthetic component; not an experimental replication'
 a=list(dict.fromkeys(a))
 if not a:return [],'Unresolved non-identifying label; not counted'
 return a,'Named experimental source family; overlap within and between comparisons is retained'
xl=[];xb=defaultdict(list)
for r in X:
 if r['Direction_ID'] not in ID:continue
 a,st=sources(r['Evaluation_experiment'],r['Is_evaluation_source']);t=ID[r['Direction_ID']]
 out=dict(r,Theme=M[key(t)]['Theme'],Normalized_source_families=join(a),Source_family_resolution=st,Independent_biological_replications='Not established by source-family linkage')
 xl.append(out);xb[r['Direction_ID']].append(out)
# Exactly preserve all native numerical pairs, missing values, conditions and uncertainty units.
complete=[]
for c in fixedC:
 base={'Theme':M[key(c)]['Theme'],'Task_key_canonical':c['Study_ID']+' || '+c['Independence_mechanism'],'Scientific_direction_task':next(f['Scientific_direction'] for f in F if key(f)==key(c))}
 for r in fxby[c['Direction_ID']]:complete.append(dict(base,**r,Effect_row_status='Native paired values' if r['Reference_value'] and r['Comparison_value'] else 'Recorded non-numeric or partially numeric result'))
 if not fxby[c['Direction_ID']]:
  complete.append(dict(base,Study_ID=c['Study_ID'],Task_key=c['Independence_mechanism'],Direction_ID=c['Direction_ID'],Metric=c['Metric_name_or_level'],Dataset=c['Dataset_scope'],Model=c['Model_scope'],Reference_condition=c['Low_independence_design'],Comparison_condition=c['High_independence_design'],Reference_value='',Comparison_value='',Delta_comparison_minus_reference='',Uncertainty_unit=c['Uncertainty_unit'],Source_locator=c['Evidence_locator'],Original_results_text=c.get('Original_results_text',''),Missing_numeric_reason=c['Missing_numeric_reason'] or 'No paired numeric row in current authoritative recovery table; source description retained in comparison table.',Effect_row_status='Explicit missing paired-effect placeholder'))
# Additional restrictions here are for conservative CLAIM sensitivity, not eligibility rejection.
rows=[]
for f in F:
 k=key(f);m=M[k];cc=Cby[k];zz=[z for c in cc for z in xb[c['Direction_ID']]];ff=[z for c in cc for z in fxby[c['Direction_ID']]]
 severe=[r['Quality_exclusion_reason'] for r in cc if r.get('Quality_exclusion_required','').lower() in ['yes','true']]
 severe += [q['Relevant_domains_and_reason'] for q in Q if q['Study_ID']==f['Study_ID'] and q['Independence_mechanism']==f['Independence_mechanism']]
 strict=bool(severe or m['Strict_claim_sensitivity_remove'])
 ns=join(a for z in zz for a in z['Normalized_source_families'].split(' | ') if a)
 rows.append(dict(Study_ID=f['Study_ID'],Title=f['Title'],Task=f['Independence_mechanism'],Theme=m['Theme'],Scientific_direction=f['Scientific_direction'],Information_order=f['Information_order'],Ordered_information_comparison=f['Scientific_direction']!='Not applicable',Metric_records=len(cc),Direction_IDs=join(c['Direction_ID'] for c in cc),Endpoints=join(c['Metric_name_or_level'] for c in cc),Target_sets=join(c.get('Target_set','') or c['Dataset_scope'] for c in cc),Available_support=join(c['Available_support'] for c in cc),Target_response_exposure=join(c['Target_response_exposure'] for c in cc),Actual_report_versions=join(c['Report_version'] for c in cc),Source_locators=join(c['Evidence_locator'] for c in cc),Source_URLs=join(c['Source_URL'] for c in cc),Direction_basis=join(c['Direction_basis'] for c in cc),Heterogeneity_axis=m['Heterogeneity_axis'],Heterogeneity_explanation=m['Heterogeneity_explanation'],Native_effect_rows=len(ff),Numeric_pair_rows=sum(bool(e['Reference_value'] and e['Comparison_value']) for e in ff),Metric_records_without_effect_row=sum(not fxby[c['Direction_ID']] for c in cc),Missing_numeric_reasons=join(c['Missing_numeric_reason'] for c in cc),Unclear_reasons=join(c['Unclear_reason'] for c in cc),Uncertainty_units=join(c['Uncertainty_unit'] for c in cc),Evaluation_source_families=ns,Unresolved_evaluation_source_labels=join(z['Evaluation_experiment'] for z in zz if not z['Normalized_source_families'] and z['Is_evaluation_source']!='No'),Independent_replication_count='Not estimated; named source families are not independent biological repeats',Authoritative_severe_restriction=join(severe),Additional_claim_restriction=m['Additional_claim_restriction'],Strict_claim_sensitivity_remove=strict,Scientific_scope='Within-report descriptive information contrast; catalogue restrictions do not require completed declared-source verification. Strict completed-source synthesis is separate in C17/C32; direction does not establish significance or a common effect size',Synthesis_actor='AI assistant',Actual_synthesis_utc=now))
write('task_theme_scope.csv',rows);write('native_effects_complete.csv',complete);write('comparison_source_family_links.csv',xl)
write('fixed_target_metric_records.csv',[dict(Theme=M[key(c)]['Theme'],**c) for c in fixedC])
write('mixed_heterogeneity.csv',[r for r in rows if r['Scientific_direction']=='Mixed'])
# Preserve classification boundary for every current metric, including relevant contextual tasks.
write('scope_crossreference_all_comparisons.csv',[dict(Study_ID=c['Study_ID'],Title=c['Title'],Task=c['Independence_mechanism'],Direction_ID=c['Direction_ID'],Design_class=c['Design_class'],Fixed_target_synthesis=key(c) in FK,Theme=M[key(c)]['Theme'] if key(c) in M else 'Outside fixed-target synthesis',Reason='' if key(c) in FK else 'Retained in review under its stated design; do not interpret as the ordered fixed-target information effect',Source_URL=c['Source_URL'],Evidence_locator=c['Evidence_locator']) for c in C])
write('excluded_scope_records.csv',excluded)
THEMES={
'T1_target_context_measurements':('Target-context controls and measured responses','Target-context measurements can anchor baseline state or response transfer; their usefulness depends on what is measured and the target context.','Control access is not uniformly beneficial. Retained effects span control covariates, treated support and donor calibration; they do not identify an equal-cost best measurement.','Support composition and model-specific effects remain after the named restrictions. The stricter core-source analysis separately withholds a prospective outcome-blind interpretation of the CellFlow and scVIDR gains; neither analysis establishes a universal control benefit.'),
'T2_matching_perturbation_responses':('Matched perturbation responses in components or other contexts','Reported comparisons provide descriptive evidence that direct component responses and matched-gene reference expression can improve prediction under their source-specific training conditions.','chemCPA evaluates the same nine A549 Panobinostat combinations with training size changing alongside singleton availability; its relevant appendix remains inaccessible. Cross-context genetic tasks reuse Replogle/Nadig.','The broader catalogue sensitivity retains chemCPA DIRECT_SINGLE_SUPPORT and two cross-context reference-response tasks after its named restrictions. It does not require completed declared-source verification. In the stricter C17/C32 CORE_COMPONENT synthesis, no literature candidate remains; chemCPA is descriptive evidence only. Genetic tasks share experimental origins.'),
'T3_support_breadth_and_depth':('Number, identity and cellular coverage of training responses','More support can improve fixed-target prediction, but which responses enter the support set and which endpoint is evaluated determine the gain.','Sample count and identity often change together; some support-selection procedures already observe the full candidate response pool.','Qualified conclusion persists after removal of exposure/selection-limited contrasts: IterPert budget, scGen cell types, PertAdapt and tabular training fractions retain model, context and endpoint heterogeneity.'),
'T4_external_priors_pretraining_covariates':('External priors, pretraining and condition covariates','Prior information is useful when it represents transferable perturbation biology; adding modalities or pretrained weights is not uniformly beneficial.','Reference assays can be more informative than generic gene priors; heterogeneous training corpora, model changes and unresolved overlap preclude a universal modality ranking.','Heterogeneity persists after restricted contrasts are removed: IterPert prior composition, Gene2Vec architecture and source-specific pretraining still show reversals.'),
'T5_evaluated_response_exposure':('Measured target responses and oracle predictors','Giving the model the evaluated response, or measured genes from that response, changes the prediction problem and may diagnose the source of apparent skill.','These are exposure/oracle diagnostics; held-out cells of an observed condition do not establish prediction of an unmeasured intervention.','No unmeasured-response acquisition claim survives this deliberately strict sensitivity; all six diagnostic tasks are removed from that claim.'),
'T6_support_replacement_and_allocation':('Support replacement, selection and budget allocation','At a fixed budget, response composition and acquisition rules can change performance without increasing the information count.','Non-nested comparisons are not more-versus-less effects. FPS uses measured pool outcomes; MORPH is a retrospective executable selection rule.','Retained tasks support conditional composition and same-budget acquisition effects, with endpoint reversals. The comparisons do not identify an ordered information direction or verify experimental savings.')}
summary=[]
for th,(label,claim,limits,sensitivity) in THEMES.items():
 rr=[r for r in rows if r['Theme']==th];ordered=[r for r in rr if r['Ordered_information_comparison']];ret=[r for r in rr if not r['Strict_claim_sensitivity_remove']];retord=[r for r in ret if r['Ordered_information_comparison']]
 def dirs(z):return '; '.join(f'{a}={sum(r["Scientific_direction"]==a for r in z)}' for a in ['Higher','Lower','Mixed','Unclear'])
 sourcefamilies=sorted(set(x for r in rr for x in r['Evaluation_source_families'].split(' | ') if x)); retainedfamilies=sorted(set(x for r in ret for x in r['Evaluation_source_families'].split(' | ') if x))
 summary.append(dict(Theme=th,Information_type=label,Study_tasks=len(rr),Studies=len(set(r['Study_ID'] for r in rr)),Ordered_tasks=len(ordered),Ordered_directions=dirs(ordered),Non_nested_tasks=len(rr)-len(ordered),Named_evaluation_source_families=join(sourcefamilies),Named_source_family_count=len(sourcefamilies),Unresolved_source_task_count=sum(bool(r['Unresolved_evaluation_source_labels']) for r in rr),Conclusion=claim,Execution_judgment=limits,Restricted_tasks_removed=len(rr)-len(ret),Retained_tasks=len(ret),Retained_ordered_tasks=len(retord),Retained_ordered_directions=dirs(retord),Retained_named_source_families=join(retainedfamilies),Conclusion_after_restriction=sensitivity,Restriction_scope='Catalogue task-level severe and additional claim restrictions; does not require completed declared-source verification. C17/C32 separately report the stricter core-source sets.',Task_keys=join(r['Study_ID']+'::'+r['Task'] for r in rr),Removed_task_keys=join(r['Study_ID']+'::'+r['Task'] for r in rr if r['Strict_claim_sensitivity_remove']),Source_count_meaning='Named experimental SOURCE families, collapsed across all reused comparisons; not independent replications or a meta-analysis denominator'))
write('theme_summary.csv',summary)
# Integrity and actual coverage; absent values never interpreted as null effects.
counts={'fixed_target_tasks':len(F),'ordered_tasks':sum(r['Scientific_direction']!='Not applicable' for r in F),'non_nested_tasks':sum(r['Scientific_direction']=='Not applicable' for r in F),'directions':dict(Counter(r['Scientific_direction'] for r in F)),'fixed_target_metric_records':len(fixedC),'native_effect_rows':len(fx),'native_numeric_pair_rows':sum(bool(r['Reference_value'] and r['Comparison_value']) for r in fx),'metric_records_with_effect_rows':len(fxby)-sum(not v for v in fxby.values()),'explicit_missing_pair_placeholders':sum(r['Effect_row_status']=='Explicit missing paired-effect placeholder' for r in complete),'tasks_with_numeric_pairs':sum(r['Numeric_pair_rows']>0 for r in rows),'tasks_with_no_numeric_pairs':sum(r['Numeric_pair_rows']==0 for r in rows),'mixed_task_count':sum(r['Scientific_direction']=='Mixed' for r in F),'full_review_metric_rows_in_scope_crossreference':len(C),'full_review_tasks_in_scope_crossreference':len({key(c) for c in C})}
assert sum(s['Study_tasks'] for s in summary)==len(F); assert sum(s['Ordered_tasks'] for s in summary)==sum(r['Scientific_direction']!='Not applicable' for r in F); assert all(r['Heterogeneity_explanation'] for r in rows if r['Scientific_direction']=='Mixed')
assert len({r['Direction_ID'] for r in complete})==len(fixedC)
# Validate the actual scientific native-scale arithmetic, not just file existence.
paired_delta_checks=0
for r in fx:
 if r['Reference_value'] and r['Comparison_value'] and r['Delta_comparison_minus_reference']:
  a,b,d=map(float,(r['Reference_value'],r['Comparison_value'],r['Delta_comparison_minus_reference']))
  assert all(math.isfinite(v) for v in [a,b,d])
  assert math.isclose(b-a,d,rel_tol=1e-7,abs_tol=1e-8), (r['Direction_ID'],a,b,d)
  paired_delta_checks+=1
counts['native_pair_arithmetic_checks']=paired_delta_checks
assert all(not r['Normalized_source_families'] for r in xl if r['Is_evaluation_source']=='No')
assert all(not r['Normalized_source_families'] for r in xl if 'Synthetic component' in r['Source_family_resolution'])
assert not any(c['Study_ID']=='B9' and 'MATRIXSUPPORT' in c['Independence_mechanism'] for c in fixedC)
manifest={'actual_built_at_utc':now,'actor':'AI assistant; no human independent screening or extraction asserted','synthesis_type':'Post-result descriptive theme synthesis; not prospective registration','inclusion_cutoff':'2026-07-16','counts':counts,'rules':[f'All{len(F)} current fixed-target tasks assigned exactly one primary theme',f'{counts["non_nested_tasks"]} non-nested support replacements excluded from ordered{counts["ordered_tasks"]}','All16 Mixed tasks retain explicit source-stratum explanation','Every fixed metric maps to native effect rows or explicit missing-pair placeholder','Complete native arm values and uncertainties retained without common-scale pooling','Catalogue sensitivity removes entire task if authoritative severe flag or explicit additional claim restriction applies; it does not apply the stricter C17/C32 declared-source completion filter','Source-family counts are descriptive source origins, not independent replications','Unresolved/synthetic/training-only labels never counted as named validation origins'],'inputs':inputs,'outputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in O.glob('*.csv')}}
(O/'verification.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(counts,indent=2))
