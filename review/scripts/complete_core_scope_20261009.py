#!/usr/bin/env python3
"""Integrate the dated, bounded core-source judgments, without redoing screening.

Inputs are actual source assessments, not inferred completion from file presence.
This idempotent overlay must run AFTER older evidence builders. It never changes
the inclusion cutoff, raw reports, saved predictions, or whole-report status.
"""
import csv, json, hashlib, datetime, math, runpy
from pathlib import Path
from collections import Counter, defaultdict

R = Path(__file__).resolve().parents[1]
D = R / 'results/systematic_review'
E = R / 'evidence/literature_synthesis/source_scope'
K = R / 'results/literature_synthesis/core_claims'
L = R.parent / 'LaTeX_project'
NOW = datetime.datetime.now(datetime.timezone.utc).isoformat()

def read(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(p, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

def join(v):
    if isinstance(v, (str, int, float, bool)): return str(v)
    return ' | '.join(dict.fromkeys(str(x) for x in v if x))

def rel(p):
    q = Path(p)
    return str(q.relative_to(R)) if q.is_absolute() and q.is_relative_to(R) else str(q)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def tk(r): return (r['Study_ID'], r['Independence_mechanism'])
def upsert(rows, additions, key):
    index = {key(r): i for i, r in enumerate(rows)}
    for r in additions:
        k = key(r)
        if k in index: rows[index[k]].update(r)
        else: index[k] = len(rows); rows.append(r)
    return rows

def aggregate(directions):
    known = set(directions) - {'Unclear', 'Not applicable', ''}
    if 'Mixed' in known or {'Lower', 'Higher'} <= known: return 'Mixed'
    return next(iter(known)) if known else 'Unclear'

def load_inputs():
    names = ['component_transfer_results.json', 'reference_identity_results.json',
             'acquisition_function_results.json']
    return [json.loads((E / n).read_text()) for n in names]

def strict_claim_result(record, candidates, scopes):
    """Bind a retained set to the conclusion written for that same restriction.

    The claim's explicit contract selects its restriction: an empty strict set
    is a result, not a reason to use a broader descriptive contrast.
    Missing/null fields or source-inconsistent retained IDs require adjudication.
    """
    paired_fields = {
        'CORE_COMPONENT': ('strict_completion_retained_candidate_ids', 'after_strict_completion_filter'),
        'CORE_DONOR': ('strict_completion_and_named_exposure_retained_candidate_ids',
                       'after_strict_completion_and_named_exposure_filter'),
        'CORE_REFERENCE': ('retained_candidate_ids', 'restricted_conclusion'),
        'CORE_WEIGHTING': ('retained_candidate_ids', 'restricted_conclusion'),
        'CORE_DISCRIMINATION': ('retained_candidate_ids', 'restricted_conclusion'),
        'CORE_ACQUISITION': ('retainedcandidateIDs', 'restrictedconclusion'),
        'CORE_COMPOSITION': ('retainedcandidateIDs', 'restrictedconclusion'),
        'CORE_DOWNSTREAM': ('strict_pipeline_retainedcandidateIDs', 'strict_pipeline_restrictedconclusion'),
    }
    if record['claim_id'] not in paired_fields:
        raise ValueError(f"{record['claim_id']}: strict restriction contract is missing")
    ids_field, conclusion_field = paired_fields[record['claim_id']]
    if ids_field not in record:
        raise ValueError(f"{record['claim_id']}: strict retained-candidate field {ids_field} is missing")
    retained = record[ids_field]
    if not isinstance(retained, list) or not all(isinstance(x, str) for x in retained):
        raise ValueError(f"{record['claim_id']}: {ids_field} must be a list (empty is allowed)")
    if len(retained) != len(set(retained)):
        raise ValueError(f"{record['claim_id']}: duplicate strict retained candidates")
    conclusion = record.get(conclusion_field)
    if not isinstance(conclusion, str) or not conclusion.strip():
        raise ValueError(f"{record['claim_id']}: paired {conclusion_field} is missing or empty")
    for candidate_id in retained:
        c = candidates.get(candidate_id)
        if c is None or record['claim_id'] not in c['claim_ids']:
            raise ValueError(f"{record['claim_id']}: unknown/unrelated retained candidate {candidate_id}")
        if c['disposition'] not in ['include', 'redundant'] or not scopes[c['scope_id']]['integrated_scope_complete']:
            raise ValueError(f"{record['claim_id']}: retained candidate {candidate_id} has an unresolved source/disposition; revise its set and conclusion together")
    return list(retained), conclusion, ids_field, conclusion_field

def main():
    inputs = load_inputs()
    scopes = [s for d in inputs for s in d['scopes']]
    candidates = [c for d in inputs for c in d['candidates']]
    sensitivity = [s for d in inputs for s in d['claim_sensitivity']]
    assert len({s['scope_id'] for s in scopes}) == len(scopes)
    assert len({c['candidate_id'] for c in candidates}) == len(candidates)
    assert len({s['claim_id'] for s in sensitivity}) == 8
    additions = {k: [] for k in ['comparisons','effects','threshold_inputs','experiments','tasks']}
    chem = json.loads((E / 'chemCPA_metric_addition.json').read_text())
    additions['comparisons'].append(chem['proposed_record'])
    additions['effects'].append(dict(chem['proposed_effect'], Reviewer_type='AI',
       Actual_extraction_date='2026-10-09', Actual_extraction_UTC=chem['recorded_utc']))
    addition_files=sorted(set(E.glob('*canonical_additions.json')) | set(E.glob('*_additions.json')) | {E/'cellflow_additional_metric_proposals.json',E/'chemCPA_lowdose_comparison_proposals.json'})
    replace_effect_ids=set()
    record_updates=[]
    candidate_updates={}
    for p in addition_files:
        dd = json.loads(p.read_text())
        for k in additions: additions[k].extend(dd.get(k, []))
        record_updates.extend(dd.get('record_updates',[]))
        candidate_updates.update(dd.get('candidate_updates',{}))
        replace_effect_ids.update(dd.get('existing_effect_rows_to_replace',dd.get('replace_existing_effect_IDs',dd.get('replace_effect_ids',[]))))
    metrics = read(D/'comparisons_current.csv')
    prior_ids = {r['Direction_ID'] for r in read(E/'inputs/comparisons_scope_baseline.csv')}
    upsert(metrics, additions['comparisons'], lambda r:r['Direction_ID'])
    for patch in record_updates:
        assert any(r['Direction_ID']==patch['Direction_ID'] for r in metrics)
        upsert(metrics,[patch],lambda r:r['Direction_ID'])
    mid = {r['Direction_ID']:r for r in metrics}
    assert len(mid) == len(metrics)
    effects = [r for r in read(D/'recovered_effects_current.csv') if r['Direction_ID'] not in replace_effect_ids]
    effectkey = lambda r:tuple(str(r.get(k,'')) for k in ['Direction_ID','Dataset','Model','Reference_condition','Comparison_condition','Source_locator'])
    upsert(effects, additions['effects'], effectkey)
    thresholds = read(D/'threshold_inputs_current.csv')
    upsert(thresholds, additions['threshold_inputs'], lambda r:r['Direction_ID'])
    experiments = read(D/'comparison_experiments_current.csv')
    chemexp = [dict(r,Direction_ID=chem['proposed_record']['Direction_ID']) for r in experiments
               if r['Direction_ID']=='REV8-B5-DIRECT_SINGLE_SUPPORT-r2de']
    upsert(experiments, chemexp+additions['experiments'],
           lambda r:(r['Direction_ID'],r['Evaluation_experiment'],r.get('Role','')))
    for r in effects + thresholds + experiments:
        assert r['Direction_ID'] in mid, r['Direction_ID']
    for c in candidates:
        if c['candidate_id'] in candidate_updates:
            patch=candidate_updates[c['candidate_id']]
            ids=list(dict.fromkeys(c.get('comparison_ids',[])+patch.get('comparison_ids',[])))
            c.update(patch)
            if c['disposition'] in ['include','redundant']:c['comparison_ids']=ids
    # Retain the original zero-arm missing entries and link a distinct partial curve.
    cf = read(E/'cellflow_linked_positive_budget_values.csv')
    cfsummary = json.loads((E/'cellflow_recovery_summary.json').read_text())
    for r in effects:
        if 'SUP0294-FIXED_DONOR_CYTOKINES' not in r['Direction_ID']: continue
        r['Linked_partial_recovery'] = 'C33; cellflow_fixed_target_positive_budget_means.csv'
        r['Original_arm_recovery'] = 'Original zero-to-positive comparison remains unpaired'
        if r['Direction_ID'].endswith('-energy'):
            r['Missing_numeric_reason'] = ('Zero-support energy mean and per-target pairs absent. C33 retains40 positive-budget means:8 fixed-target CellFlow,24 nominally matched baseline means with rowwise pairing unresolved,8 identity means on a different12-cytokine set. Positive1–80 is partial recovery, not recovery of0.')
            r['Pair_array_coverage'] = 'Eight of nine CellFlow budget means; original0contrast missing; no target-level paired array'
        elif r['Direction_ID'].endswith('-r2'):
            r['Missing_numeric_reason'] = 'Original zero-to-positive R-squared grid remains unrecovered. C33 is energy distance and supplies no R-squared values.'
        else:
            r['Missing_numeric_reason'] = 'Original zero-to-positive grid for '+r['Metric']+' remains unrecovered. C33 supplies only aggregate energy-distance means, not this endpoint.'
    # Task identity is explicit. Metrics never create extra studies or replications.
    tasks = read(D/'mechanisms_current.csv')
    upsert(tasks, additions['tasks'], tk)
    taskby = {tk(t):t for t in tasks}
    blocks = defaultdict(list)
    for m in metrics: blocks[tk(m)].append(m)
    assert set(taskby) == set(blocks), {'unregistered_tasks':list(set(blocks)-set(taskby))}
    affected = {tk(m) for m in additions['comparisons']}
    for key in affected:
        t, rows = taskby[key], blocks[key]
        dc = Counter(m['Direction'] for m in rows)
        direction = aggregate(dc)
        t.update(Metric_family_count=len(rows), Worse_metric_families=dc['Lower'],
          Better_metric_families=dc['Higher'],Mixed_metric_families=dc['Mixed'],
          Unclear_metric_families=dc['Unclear'],Direction=direction,
          Mechanism_level_result=direction,Source_arm_direction=direction,
          High_independence_result=direction,
          Direction_symbol={'Lower':'↓','Higher':'↑','Mixed':'↕','Unclear':'?'}[direction],
          Aggregation_note='Current metric endpoint records (legacy column name Metric_family_count): '+join(f'{k}={v}' for k,v in dc.items())+'. Opposing source-defined endpoint directions retain Mixed; no effect-size or significance pooling.')
        order=t.get('Information_order','Not ordered for this design')
        t['Scientific_direction']=({'Higher':'Lower','Lower':'Higher'}.get(direction,direction)
            if order=='Reference more information' else direction) if order in ['Reference more information','Comparison more information'] else 'Not applicable'
    studies = read(D/'studies_current.csv')
    for s in studies: s['Current_comparison_records']=sum(m['Study_ID']==s['Study_ID'] for m in metrics)
    extraction_status=read(D/'comparison_extraction_status_current.csv')
    characteristics=read(D/'study_characteristics_current.csv')
    for row in extraction_status+characteristics:
        sid=row['Study_ID']
        mc=sum(m['Study_ID']==sid for m in metrics)
        if 'Current_metric_records' in row:row['Current_metric_records']=mc
        if 'Current_comparison_records' in row:row['Current_comparison_records']=mc
        if 'Current_comparison_tasks' in row:row['Current_comparison_tasks']=sum(t['Study_ID']==sid for t in tasks)
        if any(s['study_id']==sid for s in scopes):
            row['Finite_core_scope_link']='C11/C26/C32; evidence/literature_synthesis/source_scope; no change to historical or whole-report completion'
    # Every admitted core candidate must name the extracted metric(s).
    unresolved_links=[]
    for c in candidates:
        ids=c.get('comparison_ids',[])
        assert all(i in mid for i in ids), (c['candidate_id'],ids)
        if c['disposition']=='include' and not ids: unresolved_links.append(c['candidate_id'])
    # A missing linkage is an explicit unfinished extraction, never an auto-completion.
    scopeby={s['scope_id']:s for s in scopes}
    for s in scopes:
        cc=[c for c in candidates if c['scope_id']==s['scope_id']]
        missing=[c['candidate_id'] for c in cc if c['candidate_id'] in unresolved_links]
        open_candidates=[c['candidate_id'] for c in cc if c['disposition']=='unresolved']
        stated=s['scope_status'].lower()
        identified=('complete' in stated and not any(x in stated for x in ['incomplete','unresolved','pending']))
        s['integrated_scope_complete']=identified and not missing and not open_candidates
        s['unresolved_candidate_ids']=open_candidates
        s['unlinked_included_candidate_ids']=missing
        s['candidate_count']=len(cc)
        s['included_candidate_count']=sum(c['disposition']=='include' for c in cc)
        s['integrated_status']=('Complete for the explicitly named source locations; numerical recovery separate' if s['integrated_scope_complete'] else 'Partial: '+('; '.join(filter(None,[s['scope_status'],'unresolved candidates '+join(open_candidates) if open_candidates else '', 'eligible comparisons awaiting linkage '+join(missing) if missing else '']))))
    coverage=read(D/'scoped_extraction_coverage_current.csv')
    for r in coverage:
        ss=[s for s in scopes if s['study_id']==r['Study_ID']]
        if ss:
            r.update(Core_scope_IDs=join(s['scope_id'] for s in ss),
              Core_scopes_completed=sum(s['integrated_scope_complete'] for s in ss),
              Core_scopes_total=len(ss),Core_scope_candidate_locations=sum(s['candidate_count'] for s in ss),
              Core_scope_completion=join(s['scope_id']+': '+s['integrated_status'] for s in ss),
              Core_scope_remaining_limits=join(s.get('remaining_gap','') for s in ss),
              Core_scope_record='C26 Source locations; evidence/literature_synthesis/source_scope/*_results.json',
              Core_scope_actual_utc=NOW)
            # Whole_report_extraction_complete and original broad scope remain unchanged.
        r['Registered_tasks']=sum(t['Study_ID']==r['Study_ID'] for t in tasks)
        r['Registered_metric_records']=sum(m['Study_ID']==r['Study_ID'] for m in metrics)
    locations=read(D/'scoped_source_location_dispositions_current.csv')
    newloc=[]
    for c in candidates:
        s=scopeby[c['scope_id']]
        newloc.append(dict(Location_ID=c['candidate_id'],Study_ID=c['study_id'],Source_version=s['version'],
          Source_location=c['source_location'],Disposition=c['disposition'],Scope_rule=join(s['declared_locations']),
          Reason=c.get('reason',''),Comparison_task=c.get('task_id',''),Comparison_IDs=join(c.get('comparison_ids',[])),
          Source_paths=join(rel(p) for p in c.get('source_paths',[])),Review_record='evidence/literature_synthesis/source_scope',
          Location_inventory_status=s['integrated_status'],Reviewer_type='AI-assisted source assessment',
          Inventory_utc=NOW,Original_read_utc=c.get('actual_read_utc',s['actual_read_utc']) if s.get('source_read',True) else '',
          Source_read_in_this_scope=s.get('source_read',True),
          Core_scope_ID=c['scope_id'],Core_claim_IDs=join(c['claim_ids']),Target_set=c.get('targets',''),
          Changed_information=c.get('changed_information',''),Metric=c.get('metric',''),Direction=c.get('direction',''),
          Critical_exposure_issue=c.get('critical_exposure_issue',''),Numerical_recovery=c.get('numeric_status',''),
          Consequence_for_claim=c.get('conclusion_effect',''),Source_scope_complete=s['integrated_scope_complete']))
    upsert(locations,newloc,lambda r:r['Location_ID'])
    inventory=read(D/'source_document_inventory_current.csv')
    for s in scopes:
        for p in s['source_paths']:
            rp=rel(p); fp=R/rp
            assert fp.is_file(), ('Listed actual source absent',rp)
            row=dict(Study_ID=s['study_id'],Recorded_source_path=rp,Resolved_source_path=rp,
              Source_available_on_disk='Yes',SHA256=sha(fp),File_role='Source examined in the named finite scope' if s.get('source_read',True) else 'Neighboring candidate identified in existing library; primary source not reread in this scope',
              Document_heading_inventory=join(s['declared_locations']),Heading_inventory_basis=('Actual scoped reading; no whole-report certification' if s.get('source_read',True) else 'Location identified in existing library; primary source not reread in this scope'),
              Original_read_scope=join(s['declared_locations']),Core_scope_ID=s['scope_id'],
              Actual_read_utc=s['actual_read_utc'] if s.get('source_read',True) else '',Report_version=s['version'])
            upsert(inventory,[row],lambda r:(r['Study_ID'],r['Recorded_source_path'],r.get('Core_scope_ID','')))
    profiles=read(D/'comparison_characteristic_profiles_current.csv')
    for k in affected:
        ms=blocks[k]; t=taskby[k]
        row=dict(Study_ID=k[0],Comparison_task=k[1],Comparison_IDs=';'.join(m['Direction_ID'] for m in ms),
          Question=t['Question'],Design_class=t['Design_class'],Available_support=join(m.get('Available_support','') for m in ms),
          Target_set=join(m.get('Target_set','') or m.get('Dataset_scope','') for m in ms),
          Dataset_scope=join(m.get('Dataset_scope','') for m in ms),Reference_arm=join(m.get('Low_independence_design','') for m in ms),
          Comparison_arm=join(m.get('High_independence_design','') for m in ms),Report_version=join(m['Report_version'] for m in ms),
          Source_locator=join(m['Evidence_locator'] for m in ms),Source_URL=join(m['Source_URL'] for m in ms),
          Scope='Named task/endpoint records; no whole-report completeness or independent-experiment count')
        upsert(profiles,[row],lambda r:(r['Study_ID'],r['Comparison_task']))
    # Threshold analysis changes only the explicitly recodable record set.
    thby={r['Direction_ID']:r for r in thresholds}
    assert len(thby)==len(thresholds)
    symbol={'↓':'Lower','↑':'Higher','↕':'Mixed','?':'Unclear'}
    thsummary=[]
    for rule in ['Primary subgroup guard','60%','70%','75%','80%','100%']:
        dc=Counter()
        for m in metrics:
            if rule=='Primary subgroup guard' or m['Direction_ID'] not in thby: d=m['Direction']
            else:d=symbol[thby[m['Direction_ID']]['code_'+rule[:-1]]]
            dc[d]+=1
        thsummary.append(dict(Rule=rule,Records=len(metrics),Recodeable_metric_records=len(thresholds),
           Unchanged_nonrecodeable_records=len(metrics)-len(thresholds),**{k:dc[k] for k in ['Lower','Higher','Mixed','Unclear']}))
    counts=json.loads((D/'current_counts.json').read_text())
    counts.update(studies=len(studies),reports=len(read(D/'reports_current.csv')),
      comparison_studies=len({m['Study_ID'] for m in metrics}),mechanisms=len(tasks),metric_rows=len(metrics),
      metric_directions=dict(Counter(m['Direction'] for m in metrics)),mechanism_directions=dict(Counter(t['Direction'] for t in tasks)),
      threshold_records=len(thresholds),threshold_changed=sum(str(r.get('Changed_any_rule','')).lower()=='true' for r in thresholds))
    # Claim sensitivity is kept in the existing C17/C32 routes, with candidate-level links.
    claims=read(K/'core_claim_judgments.csv'); sensby={s['claim_id']:s for s in sensitivity}
    editorial=json.loads((E/'core_claim_editorial_adjudications.json').read_text())['rows']
    for c in claims:c.update(editorial.get(c['Claim_ID'],{}))
    quality=read(D/'quality_sensitivity_current.csv')
    cb={q['candidate_id']:q for q in candidates}
    for c in claims:
        cid=c['Claim_ID']; ss=[s for s in scopes if cid in s['claim_ids']]; z=sensby[cid]
        strict_candidates,concl,ids_field,conclusion_field=strict_claim_result(z,cb,scopeby)
        conditional_candidates=z.get('descriptive_endpoint_candidateIDs',[]) if cid=='CORE_DOWNSTREAM' else []
        restriction_scope='Completed declared source scope, comparable conditions for the named inference, and no unresolved critical exposure under the claim-specific rule; numerical recovery is separate'
        z=dict(z,integrated_strict_retained_candidate_ids=strict_candidates,
          integrated_strict_retained_candidate_count=len(strict_candidates),
          integrated_strict_conclusion=concl,integrated_strict_candidate_field=ids_field,
          integrated_strict_conclusion_field=conclusion_field,
          integrated_strict_filter_scope=restriction_scope)
        # Existing IDs name the direct illustrative evidence. Add extra endpoints
        # of those same tasks; the wider candidate inventory remains separate.
        original_ids=[x for x in c['Comparison_IDs'].split(';') if x in mid]
        direct_keys={tk(mid[i]) for i in original_ids}
        direct_ids=[m['Direction_ID'] for m in metrics if tk(m) in direct_keys]
        c['Comparison_IDs']=';'.join(direct_ids); c['Metric_records']=len(direct_ids)
        c['Direct_evidence_count_scope']='Existing direct illustrative study/task set, including newly extracted endpoints; wider claim-related candidate scopes are listed separately'
        c.update(Finite_scope_IDs=join(s['scope_id'] for s in ss),Finite_scopes_total=len(ss),
          Finite_scopes_complete=sum(s['integrated_scope_complete'] for s in ss),
          Finite_scope_status=join(s['scope_id']+': '+s['integrated_status'] for s in ss),
          Candidate_location_count=sum(cid in x['claim_ids'] for x in candidates),
          Candidate_location_IDs=join(x['candidate_id'] for x in candidates if cid in x['claim_ids']),
          Strict_retained_candidate_IDs=join(strict_candidates),Restricted_core_conclusion=concl,
          Strict_retained_candidate_count=len(strict_candidates),Strict_restriction_scope=restriction_scope,
          Strict_candidate_source_field=ids_field,Strict_conclusion_source_field=conclusion_field,
          Conditional_endpoint_candidate_IDs=join(conditional_candidates) if cid=='CORE_DOWNSTREAM' else '',
          Finite_scope_remaining_limits=join(s.get('remaining_gap','') for s in ss),
          Full_sensitivity_record=json.dumps(z,ensure_ascii=False),Core_scope_actual_utc=NOW)
        row=dict(Restriction='Finite core scope: '+cid,Question=c.get('Scientific_question',cid),
          Study_task_comparisons='',Studies='',Lower='',Higher='',Mixed='',Unclear='',
          Interpretation=concl,Claim_ID=cid,Finite_scopes_total=len(ss),
          Finite_scopes_complete=sum(s['integrated_scope_complete'] for s in ss),
          Retained_candidate_locations=len(strict_candidates),Retained_candidate_IDs=join(strict_candidates),
          Restriction_scope=restriction_scope,Strict_candidate_source_field=ids_field,
          Strict_conclusion_source_field=conclusion_field,
          Denominator_note='Candidate location groups, not studies, tasks, effects or independent experiments',
          Full_sensitivity_record=json.dumps(z,ensure_ascii=False))
        upsert(quality,[row],lambda r:(r['Restriction'],r['Question']))
    fixed=[t for t in tasks if t['Design_class']=='Fixed targets; information changed']
    fixedkeys={tk(t) for t in fixed}
    native_pair_ids={r['Direction_ID'] for r in effects if str(r.get('Reference_value','')) and str(r.get('Comparison_value',''))}
    fixed_with_pairs={tk(mid[i]) for i in native_pair_ids if tk(mid[i]) in fixedkeys}
    cfkey=next(tk(t) for t in fixed if t['Study_ID']=='SUP0294' and t['Independence_mechanism'].startswith('FIXED_DONOR_CYTOKINES:'))
    cfsummary['baseline_original_pair_recovery_denominator_effect'] = cfsummary['original_pair_recovery_denominator_effect']
    cfsummary['original_pair_recovery_denominator_effect'] = (
      f"Current integrated catalogue: {len(fixed_with_pairs)}/{len(fixed)} fixed-target tasks have original registered numeric arm pairs; "
      f"{len(fixed_with_pairs|{cfkey})}/{len(fixed)} have those pairs or a source-confirmed positive-support subcontrast. "
      "CellFlow contributes only the latter; its original zero-to-positive pairs remain unrecovered. These are availability counts, not whole-task completeness.")
    summary=dict(recorded_utc=NOW,actor='AI-assisted assessment; no new independent human review asserted',
      studies=len(studies),reports=counts['reports'],comparison_studies=counts['comparison_studies'],tasks=len(tasks),metrics=len(metrics),
      fixed_target_tasks=len(fixed),original_registered_arm_pair_tasks=len(fixed_with_pairs),
      numeric_tasks_including_partial_positive_support=len(fixed_with_pairs|{cfkey}),
      threshold_records=len(thresholds),core_claims=8,finite_scope_units=len(scopes),
      finite_scope_units_complete=sum(s['integrated_scope_complete'] for s in scopes),
      candidate_locations=len(candidates),candidate_dispositions=dict(Counter(c['disposition'] for c in candidates)),
      included_candidates_without_extracted_IDs=unresolved_links,cellflow=cfsummary,
      whole_report_completion_changed=False,new_metric_IDs=sorted(set(mid)-prior_ids))
    counts['finite_core_scope_20261009']=summary
    for name,rows in [('comparisons_current.csv',metrics),('mechanisms_current.csv',tasks),
       ('recovered_effects_current.csv',effects),('threshold_inputs_current.csv',thresholds),
       ('comparison_experiments_current.csv',experiments),('studies_current.csv',studies),
       ('comparison_extraction_status_current.csv',extraction_status),('study_characteristics_current.csv',characteristics),
       ('scoped_extraction_coverage_current.csv',coverage),('scoped_source_location_dispositions_current.csv',locations),
       ('source_document_inventory_current.csv',inventory),('comparison_characteristic_profiles_current.csv',profiles),
       ('threshold_sensitivity_current.csv',thsummary),('quality_sensitivity_current.csv',quality),
       ('fixed_target_scientific_directions_current.csv',fixed)]:write(D/name,rows)
    # Existing count/flag implementation runs on the current overlay, not its
    # historical snapshot. Keep the new claim-specific sensitivity rows.
    rebuilt=runpy.run_path(str(R/'scripts/rebuild_evidence_derived_20261009.py'),
       init_globals=dict(baseline=str(D),output=str(D),metrics=metrics,tasks=tasks,additions=[]))
    counts.update(rebuilt['count_updates'])
    regenerated_quality=read(D/'quality_sensitivity_current.csv')
    upsert(regenerated_quality,[q for q in quality if q.get('Claim_ID')],lambda r:(r['Restriction'],r['Question']))
    write(D/'quality_sensitivity_current.csv',regenerated_quality)
    write(K/'core_claim_judgments.csv',claims);write(K/'cellflow_fixed_target_positive_budget_means.csv',cf)
    c13=read(D/'core_claims_current.csv')
    for c in c13:
        c['Evidence_filter_scope']='Claim-specific descriptive synthesis and named source-removal sensitivity; strict finite-scope retained sets are reported separately in C17/C32'
        if c['Claim']=='Direct component measurements help the tested fixed-combination predictor':
            c['Restricted_evidence_removed']='Descriptive source removal: removing Norman removes the numerical 17.9% genetic effect; the reported chemCPA chemical comparison remains. Strict completed-scope literature sensitivity: no candidate is retained because the relevant chemCPA appendix is inaccessible. The separate Norman analysis does not complete that literature scope. The 23-target effect remains +17.9%; the full 27-target effect is +20.2%.'
            c['Supported_scope']='In the reported chemCPA comparison, removing the direct singleton response on the same nine Panobinostat combinations lowers all-gene R² from 0.92 to 0.77 and DEG R² from 0.85 to 0.38; training size changes concurrently. This descriptive literature result and the separate Norman analysis support the value of constituent measurements under their tested conditions. The chemCPA source is outside the strict completed-scope literature subset.'
        if c['Claim']=='Biological usefulness can differ from aggregate expression fit':
            c['Experiments']='Report-v1 sci-Plex3 for forecasts and downstream phenotype modeling. McFarland generated-profile panels exist in the eligible 2026-06-22 code extension, with unresolved upstream folds and result matrices.'
            c['Restricted_evidence_removed']='Remove sci-Plex3: no scope-closed generated-profile functional example remains in this bounded core group. The McFarland extension is unresolved, not evidence of absence. Strict nested-pipeline effect remains undetermined.'
            c['Supported_scope']='Generated profiles retain phenotype-related information under the reported learner/model arrangement; GEARS reverses under changed phenotype-training profiles. This is a conditional endpoint demonstration, not a clean universal pipeline effect.'
        if c['Claim']=='Support selection can change conclusions across biological endpoints':
            c['Transparency']='All 12 original endpoint fields and the complete 230-row support-set grid are available, with links to the corresponding coverage and composition tasks.'
    write(D/'core_claims_current.csv',c13)
    (D/'current_counts.json').write_text(json.dumps(counts,indent=2,ensure_ascii=False)+'\n')
    (E/'integrated_scopes.json').write_text(json.dumps(scopes,indent=2,ensure_ascii=False)+'\n')
    (E/'integration_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['cellflow','new_metric_IDs']},indent=2))

if __name__=='__main__': main()
