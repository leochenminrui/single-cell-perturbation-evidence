#!/usr/bin/env python3
"""Regression for strict-set/conclusion binding; no source or analysis reruns."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('core_scope', ROOT / 'scripts/complete_core_scope_20261009.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class StrictClaimFilterRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        inputs = MODULE.load_inputs()
        cls.records = {z['claim_id']: z for d in inputs for z in d['claim_sensitivity']}
        cls.candidates = {c['candidate_id']: c for d in inputs for c in d['candidates']}
        cls.scopes = {s['scope_id']: s for s in json.loads((ROOT / 'evidence/literature_synthesis/source_scope/integrated_scopes.json').read_text())}

    def resolve(self, record):
        return MODULE.strict_claim_result(record, self.candidates, self.scopes)

    def test_empty_strict_set_keeps_its_conclusion_and_separate_description(self):
        z = self.records['CORE_COMPONENT']
        self.assertEqual(len(z['matched_target_retained_candidate_ids']), 2)
        retained, conclusion, ids_field, conclusion_field = self.resolve(z)
        self.assertEqual(retained, [])
        self.assertEqual(ids_field, 'strict_completion_retained_candidate_ids')
        self.assertEqual(conclusion_field, 'after_strict_completion_filter')
        self.assertEqual(conclusion, z['after_strict_completion_filter'])
        self.assertNotEqual(conclusion, z['after_scope_filter'])
        self.assertIn('No literature candidate is retained', conclusion)
        self.assertIn('appendix is inaccessible', conclusion)
        for value in ['0.92', '0.77', '0.85', '0.38', 'training size']:
            self.assertIn(value, z['after_scope_filter'])

    def test_missing_strict_conclusion_does_not_fall_back(self):
        z = copy.deepcopy(self.records['CORE_COMPONENT'])
        del z['after_strict_completion_filter']
        with self.assertRaisesRegex(ValueError, 'paired .* is missing or empty'):
            self.resolve(z)

    def test_missing_or_null_strict_set_is_not_an_empty_set(self):
        for claim in ['CORE_COMPONENT', 'CORE_DONOR', 'CORE_DOWNSTREAM']:
            ids_field = self.resolve(self.records[claim])[2]
            for missing in [True, False]:
                z = copy.deepcopy(self.records[claim])
                if missing:
                    del z[ids_field]
                else:
                    z[ids_field] = None
                with self.subTest(claim=claim, missing=missing), self.assertRaises(ValueError):
                    self.resolve(z)

    def test_incomplete_retained_source_requires_joint_readjudication(self):
        z = copy.deepcopy(self.records['CORE_COMPONENT'])
        z['strict_completion_retained_candidate_ids'] = ['CT-B5-FIG4G_DE']
        with self.assertRaisesRegex(ValueError, 'revise its set and conclusion together'):
            self.resolve(z)

    def test_existing_claims_bind_their_own_named_restriction(self):
        counts = {claim: len(self.resolve(z)[0]) for claim, z in self.records.items()}
        self.assertEqual(counts, {
            'CORE_COMPONENT': 0, 'CORE_DONOR': 6, 'CORE_REFERENCE': 1,
            'CORE_WEIGHTING': 4, 'CORE_DISCRIMINATION': 6,
            'CORE_ACQUISITION': 8, 'CORE_COMPOSITION': 0, 'CORE_DOWNSTREAM': 0,
        })
        self.assertEqual(self.resolve(self.records['CORE_DONOR'])[3],
                         'after_strict_completion_and_named_exposure_filter')
        self.assertEqual(self.resolve(self.records['CORE_DOWNSTREAM'])[3],
                         'strict_pipeline_restrictedconclusion')


if __name__ == '__main__':
    unittest.main()
