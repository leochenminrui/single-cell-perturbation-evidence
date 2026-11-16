"""Rebuild count/dependency tables after post-freeze source QA. Called by current builder."""
import csv,collections,json
from pathlib import Path
B=Path(baseline);D=Path(output);directions=['Lower','Higher','Mixed','Unclear'];symbols={'Lower':'↓','Higher':'↑','Mixed':'↕','Unclear':'?'};decode={v:k for k,v in symbols.items()}
def read(n):return list(csv.DictReader((B/n).open()))
def write(n,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with (D/n).open('w',newline='') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def key(r):return r['Study_ID'],r['Independence_mechanism']
metricby={r['Direction_ID']:r for r in metrics}
# Recodeable denominators are retained only for existing complete contrast grids; new partial examples do not enter.
thresholds=[r for r in read('threshold_inputs_current.csv') if r['Direction_ID'] in metricby]
for a in additions:
 for m in a['Metrics']:
  pp=m.get('pairs',[])
  if not pp or 'higher_is_better' not in m:continue
  if not all(isinstance(p.get('reference'),(int,float)) and isinstance(p.get('comparison'),(int,float)) for p in pp):continue
  delta=[round((p['comparison']-p['reference'])*(1 if m['higher_is_better'] else -1),12) for p in pp]
  thresholds.append(dict(Direction_ID='REV9-'+a['Study_ID']+'-'+a['Task_key']+'-'+m['key'],Study_ID=a['Study_ID'],Panel='Source-specific contrast',Raw_n=len(pp),Worse_n=sum(v<0 for v in delta),Better_n=sum(v>0 for v in delta),Tie_n=sum(v==0 for v in delta),Coverage_scope='Complete explicitly declared paired grid for this task only',Completeness_basis='Structured original-source pairs; partial examples excluded',Raw_unit='Source-defined paired strata, not independent experiments'))
for tr in thresholds:
 m=metricby[tr['Direction_ID']];n=int(tr['Raw_n']);w=int(tr['Worse_n']);b=int(tr['Better_n'])
 tr.update(Original_code=symbols[m['Direction']],Reference_condition=m['Low_independence_design'],Comparison_condition=m['High_independence_design'],Worse_proportion=w/n,Better_proportion=b/n,Tie_n=n-w-b)
 tr['Guarded_code']='↕' if w and b else symbols[m['Direction']]
 for level in [60,70,75,80,100]:tr['code_'+str(level)]='?' if not(w or b) else '↓' if w/n>=level/100 else '↑' if b/n>=level/100 else '↕'
 tr['Changed_any_rule']=any(tr['code_'+str(k)]!=tr['Original_code'] for k in [60,70,75,80,100])
 tr['Direction_semantics']='Declared comparison arm versus reference; different tasks have different orientations. No pooled information-benefit vote.'
write('threshold_inputs_current.csv',thresholds)
ss=[]
for rule in ['Primary subgroup guard','60%','70%','75%','80%','100%']:
 lookup={} if rule=='Primary subgroup guard' else {r['Direction_ID']:decode[r['code_'+rule[:-1]]] for r in thresholds}
 cc=collections.Counter(lookup.get(m['Direction_ID'],m['Direction']) for m in metrics)
 ss.append(dict(Rule=rule,Records=len(metrics),Recodeable_metric_records=len(thresholds),Unchanged_nonrecodeable_records=len(metrics)-len(thresholds),**{d:cc[d] for d in directions}))
write('threshold_sensitivity_current.csv',ss)
# Explicit restrictions use current source flags; baseline restrictions are preserved, never mistaken for a total quality score.
flags={key(r):r for r in read('core_restriction_flags_current.csv')}
for m in metrics:
 val=str(m.get('Quality_exclusion_required','')).strip().lower()
 if val in ['true','yes','1'] or val.startswith('yes:'):
  flags[key(m)]=dict(Study_ID=m['Study_ID'],Task=m['Independence_mechanism'].split(':')[0],Independence_mechanism=m['Independence_mechanism'],Relevant_domains_and_reason=m.get('Quality_exclusion_reason') or m.get('Rationale') or val,Direction=m['Direction'],Source_locator=m['Evidence_locator'])
currentkeys={key(t) for t in tasks};flagged=[]
for k,r in flags.items():
 if k in currentkeys:
  r['Direction']=next(t['Direction'] for t in tasks if key(t)==k);flagged.append(r)
write('core_restriction_flags_current.csv',flagged);restricted={key(r) for r in flagged}
filters=[('All current tasks',lambda r:True),('Omit identified source/selection/exposure restrictions',lambda r:key(r) not in restricted),('Fixed-target information contrasts only',lambda r:r['Design_class']=='Fixed targets; information changed'),('Fixed-target information; omit identified restrictions',lambda r:r['Design_class']=='Fixed targets; information changed' and key(r) not in restricted),('Fixed-prediction scoring contrasts only',lambda r:r['Design_class']=='Fixed predictions and observations; scoring changed'),('Omit specified oracle/prior cases (CausalGRN, PerturbCellRL, CGCompass)',lambda r:r['Study_ID']!='SUP0230' and not(r['Study_ID']=='SUP0005' and r['Independence_mechanism'].startswith('ORACLE')) and not(r['Study_ID']=='RAFT022' and r['Independence_mechanism'].startswith('PATHWAYPRIOR')))]
rows=[]
for name,pred in filters:
 for question in ['All scientific questions']+list(dict.fromkeys(t['Question'] for t in tasks)):
  rr=[t for t in tasks if pred(t) and (question=='All scientific questions' or t['Question']==question)];cc=collections.Counter(r['Direction'] for r in rr)
  # Shared interpretation of directions and counts appears once in S2 C0.
  rows.append(dict(Restriction=name,Question=question,Study_task_comparisons=len(rr),Studies=len({r['Study_ID'] for r in rr}),**{d:cc[d] for d in directions},Interpretation=''))
write('quality_sensitivity_current.csv',rows)
rows=[]
for design in dict.fromkeys(t['Design_class'] for t in tasks):
 rr=[t for t in tasks if t['Design_class']==design];cc=collections.Counter(r['Direction'] for r in rr)
 rows.append(dict(Design_class=design,Studies=len({r['Study_ID'] for r in rr}),Study_task_comparisons=len(rr),Metric_blocks=sum(int(r['Metric_family_count']) for r in rr),**{d:cc[d] for d in directions}))
write('design_counts_current.csv',rows);design_rows=rows.copy()
rows=[]
newids={t['Study_ID'] for t in tasks if t.get('Cohort','').startswith('2026') or t.get('Cohort','').startswith('Post-freeze')}
for label,exclude in [('All comparisons',set()),('Omit PRnet source-data conflict',{'N23'}),('Omit CMonge prose/table conflict',{'N26'}),('Omit both PRnet and CMonge',{'N23','N26'}),('Omit CGCompass target-feature/source-label restrictions',{'SUP0230'}),('Omit all three source-restricted studies',{'N23','N26','SUP0230'}),('Restrict to the initial extraction set',None)]:
 rr=[t for t in tasks if (t.get('Cohort','')!='Post-freeze original-source QA addition' if exclude is None else t['Study_ID'] not in exclude)];cc=collections.Counter(t['Direction'] for t in rr)
 rows.append(dict(Analysis=label,Unit='Study-task comparison',Studies=len({t['Study_ID'] for t in rr}),Tasks=len(rr),**{d:cc[d] for d in directions},Interpretation='Descriptive dependency check; source-arm directions have different orientations; no pooled causal effect'))
write('source_sensitivity_current.csv',rows)
family=list(csv.DictReader((D/'dataset_normalization_current.csv').open()));deps=[]
for question in dict.fromkeys(t['Question'] for t in tasks):
 group=[t for t in tasks if t['Question']==question]
 for fam in ['Norman 2019 combinatorial Perturb-seq','Replogle Perturb-seq','sci-Plex / Srivatsan','Kang PBMC IFN']:
  excluded={r['Study_ID'] for r in family if r['Canonical_family']==fam};rr=[t for t in group if t['Study_ID'] not in excluded];cc=collections.Counter(t['Direction'] for t in rr)
  deps.append(dict(Question=question,Family=fam,Removed_mechanisms=len(group)-len(rr),Remaining_mechanisms=len(rr),**{d:cc[d] for d in directions},Linkage_scope='Study-level any-use exclusion; not comparison-specific independent experiment removal'))
write('task_dependency_sensitivity.csv',deps)
count_updates={'threshold_records':len(thresholds),'threshold_changed':sum(r['Changed_any_rule'] for r in thresholds),'quality_restricted_tasks':len(restricted),'design_counts':design_rows}
