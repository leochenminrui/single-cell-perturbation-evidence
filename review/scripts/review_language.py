"""Read current English labels while retaining compatibility with earlier extractions."""
from functools import lru_cache
from pathlib import Path
import json
import re


@lru_cache(maxsize=1)
def legacy_labels():
    for parent in Path(__file__).resolve().parents:
        candidate = parent / 'reference_data/literature_sources/legacy_review_labels.json'
        if candidate.is_file():
            return json.loads(candidate.read_text())
    raise FileNotFoundError('Missing reference_data/literature_sources/legacy_review_labels.json')


def direction(value):
    """Return the English direction label, or None for an unrecognized value."""
    labels = legacy_labels()['directions']
    return {**labels, **{v: v for v in labels.values()}}.get(value)


def pattern(english, *term_groups):
    """Extend an English extraction pattern with the original-language labels."""
    terms = legacy_labels()['terms']
    return '|'.join([english] + [re.escape(v) for group in term_groups for v in terms[group]])


def has_term(value, english, group):
    return bool(re.search(pattern(english, group), str(value), re.I))


def normalize_direction_quantity(value):
    prefix = 'metric_direction_'
    if str(value).startswith(prefix):
        label = direction(str(value)[len(prefix):])
        return prefix + label if label is not None else value
    return value
