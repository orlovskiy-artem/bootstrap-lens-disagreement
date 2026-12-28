"""Regression tests target the observed punctuation and substring failures."""
import unittest
from bayeslens.scoring import score, legacy_substring, legacy_whole_words, matched_answers

class AnswerScoringTests(unittest.TestCase):
    def test_punctuation_alias(self):
        self.assertFalse(legacy_whole_words('U.S.', 'U.S. '))
        self.assertTrue(score(['U.S.'], 'U.S. '))
    def test_substring_false_positive(self):
        self.assertTrue(legacy_substring(['York'],'Yorkshire'))
        self.assertFalse(score(['York'],'Yorkshire'))
    def test_flags_and_boundaries(self):
        self.assertTrue(score(['🇺🇦'],'🇺🇦'))
        self.assertTrue(score(['Mass.'],'(Mass.)'))
        self.assertFalse(score(['Mass.'],'Mass.foo'))
    def test_strict_is_whole_response(self):
        self.assertTrue(score(['Paris'],' Paris. ','strict'))
        self.assertFalse(score(['Paris'],'not Paris','strict'))
        self.assertTrue(score(['Paris'],'not Paris','lexical'))
    def test_article_variant_explicit(self):
        self.assertFalse(score(['Netherlands'],'the Netherlands','strict'))
        self.assertTrue(score(['Netherlands'],'the Netherlands','strict_article'))
    def test_retains_historical_short_alias_rule(self):
        self.assertFalse(score(['A'],'A'))
        self.assertEqual(matched_answers(['U.S.','United States'],'U.S.'),['U.S.'])
    def test_unknown_policy_raises(self):
        with self.assertRaises(ValueError):score(['Paris'],'Paris','invalid')

if __name__=='__main__':unittest.main()
