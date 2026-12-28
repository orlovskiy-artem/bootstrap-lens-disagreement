"""Explicit answer scoring policies for factual probes.

Lexical matching detects mention, not semantic entailment or full-answer correctness.
Strict policies reproduce the two whole-response checks in outputs/integrity/provenance.py.
Keep legacy policies when comparing against archived results.
"""
import re

POLICIES = ('lexical', 'strict', 'strict_article')

def accepted(answers):
    return [a for a in answers if isinstance(a, str) and len(a) > 1]

def legacy_substring(answers, text):
    return any(a.lower() in text.lower() for a in accepted(answers))

def legacy_whole_words(answer, text):
    return re.search(r'\b' + re.escape(answer) + r'\b', text, flags=re.IGNORECASE) is not None

def lexical_match(answer, text):
    return re.search(r'(?<!\w)' + re.escape(answer) + r'(?!\w)', text, flags=re.IGNORECASE) is not None

def matched_answers(answers, text):
    return [a for a in accepted(answers) if lexical_match(a, text)]

def normalize_response(text, remove_article=False):
    # Deliberately limited normalization, exactly the prior whole-response audit.
    text = text.strip().lower().rstrip('.')
    return re.sub(r'^(a|an|the) ', '', text) if remove_article else text

def score(answers, text, policy='lexical'):
    if policy == 'lexical':
        return bool(matched_answers(answers, text))
    if policy not in ('strict', 'strict_article'):
        raise ValueError('Unknown scoring policy: ' + str(policy))
    fn = lambda s: normalize_response(s, remove_article=policy == 'strict_article')
    return any(fn(a) and fn(text) == fn(a) for a in accepted(answers))
