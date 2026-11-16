"""Derive search-stream membership from retained screening and study-ID links.

This is a presentation crosswalk, not a new eligibility decision. Missing original
screening identifiers remain blank for the initial-study ledger.
"""
from pathlib import Path
from collections import Counter
import csv
import json


def flow_membership(review_root):
    root = Path(review_root)
    data = root / 'results/systematic_review'
    search = root / 'evidence/screening/search_records'
    decisions = root / 'evidence/screening/decisions/derived'

    def read(path):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    catalogue = read(data / 'studies_current.csv')
    included = {row['Study_ID'] for row in catalogue}
    assert len(included) == len(catalogue), 'Duplicate current Study_ID'
    september = read(data / 'supplementary_screening.csv')
    september_ids = {row['screen_id'] for row in september}
    october = read(search / 'new_record_triage.csv')
    october_ids = {row['screen_id'] for row in october}
    assert september_ids.isdisjoint(october_ids)
    assigned = {}

    def add(study, stream, record, source, note=''):
        assert study in included, ('Study absent from current catalogue', study)
        assert study not in assigned, ('Study assigned twice', study)
        if record:
            expected = september_ids if stream == 'supplementary' else october_ids
            assert record in expected, ('Record absent from named search', record)
        assigned[study] = dict(
            Study_ID=study, Search_stream=stream, Source_record_ID=record,
            Source_file=str(source.relative_to(root)), Linkage_note=note)

    initial_file = data / 'included_studies_151.csv'
    for row in read(initial_file):
        if row['Study_ID'] in included:
            add(row['Study_ID'], 'initial', '', initial_file,
                'Retained original study ID; individual initial screening link unavailable.')

    for row in september:
        if row['final_decision'] == 'Include':
            add(row['current_study_id'], 'supplementary', row['screen_id'],
                data / 'supplementary_screening.csv',
                'Included September search record linked to its current study ID.')

    pending_file = search / 'pending_candidate_decisions.csv'
    for row in read(pending_file):
        if row['decision'] == 'Include':
            add(row['candidate_id'], 'supplementary', row['screen_id'], pending_file,
                'Previously unresolved September candidate resolved from source.')

    priority_file = decisions / 'priority31_current.csv'
    for row in read(priority_file):
        if row['decision'] == 'Include':
            add(row['linked_study_id'], 'update', row['screen_id'], priority_file,
                'October priority inclusion with explicit retained study link.')

    mapping_file = root / 'evidence/literature/evidence_validation/unified_inclusions.json'
    mapping = json.loads(mapping_file.read_text())
    for row in mapping['studies']:
        record = row['Screen_ID']
        if record in september_ids:
            stream = 'supplementary'
        else:
            assert record in october_ids, ('Unlinked included record', record)
            stream = 'update'
        add(row['Study_ID'], stream, record, mapping_file,
            'Completed source decision mapped to a stable study ID.')

    assert set(assigned) == included, ('Catalogue coverage mismatch',
                                     included - set(assigned), set(assigned) - included)
    rows = sorted(assigned.values(), key=lambda row: (row['Search_stream'], row['Study_ID']))
    counts = dict(Counter(row['Search_stream'] for row in rows))
    assert counts == {'initial': 142, 'supplementary': 57, 'update': 31}, counts
    assert len(rows) == 230
    return rows, counts


