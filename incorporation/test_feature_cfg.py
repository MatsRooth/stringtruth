import unittest
from pathlib import Path
from nltk.grammar import CFG, FeatureGrammar
from nltk.parse import ChartParser, FeatureChartParser
from feature_cfg import compile_cfg, cfg_text

ROOT = Path(__file__).parent

class CompilationTests(unittest.TestCase):
    def test_nested_lecture_grammar(self):
        text = (ROOT / 'fixtures' / 'nested-agreement.fcfg').read_text()
        grammar = FeatureGrammar.fromstring(text)
        agr = {'NUM': ['sg', 'pl'], 'PER': [3]}
        schemas = {'S': {}, 'DP': {'AGR': agr, 'CASE': ['nom', 'acc']},
                   'VP': {'AGR': agr},
                   'V': {'AGR': agr, 'VAL': ['pp'], 'PFORM': ['on', 'for']},
                   'PP': {'PFORM': ['on', 'for']}, 'P': {'PFORM': ['on', 'for']}}
        compiled = ChartParser(compile_cfg(grammar, schemas))
        original = FeatureChartParser(grammar)
        from itertools import product
        for words in product(['she', 'they', 'her'], ['depends', 'depend', 'yearns'],
                             ['on', 'for'], ['her', 'them', 'she']):
            self.assertEqual(bool(list(original.parse(words))),
                             bool(list(compiled.parse(words))), words)

    def test_semantics_and_omitted_features(self):
        grammar = FeatureGrammar.fromstring((ROOT / 'fixtures' / 'simplest-sem.fcfg').read_text())
        schemas = {'S': {}}
        for name in ['NP', 'VP', 'Det', 'N']:
            schemas[name] = {'NUM': ['sg', 'pl']}
        schemas['PropN'] = {'NUM': ['sg', 'pl'], 'LOC': [False, True]}
        for name in ['IV', 'TV']:
            schemas[name] = {'NUM': ['sg', 'pl'], 'TNS': ['pres']}
        parser = ChartParser(compile_cfg(grammar, schemas))
        for sentence, expected in [('some dogs bark', True), ('some dog barks', True),
                                   ('every dogs bark', False), ('Angus chases Irene', True),
                                   ('Angus chase Irene', False)]:
            self.assertEqual(bool(list(parser.parse(sentence.split()))), expected)

    def test_slash_constraints_and_serialization(self):
        grammar = FeatureGrammar.fromstring("""
S -> R[NUM=sg]/NP[NUM=sg]
R[NUM=?n]/NP[NUM=?n] -> V[NUM=?n] NP/NP
V[NUM=sg] -> 'walks'
V[NUM=pl] -> 'walk'
NP/NP ->
""")
        schemas = {'S': {}, 'R/NP': {'NUM': ['sg', 'pl'],
                   'GAP': {'NUM': ['sg', 'pl']}},
                   'V': {'NUM': ['sg', 'pl']}, 'NP/NP': {'GAP': {}}}
        parser = ChartParser(CFG.fromstring(cfg_text(compile_cfg(grammar, schemas))))
        self.assertTrue(list(parser.parse(['walks'])))
        self.assertFalse(list(parser.parse(['walk'])))

    def test_project_grammar_round_trip(self):
        import json
        source = FeatureGrammar.fromstring(
            (ROOT / 'grammar/ps6_grammar_25.fcfg').read_text())
        schemas = json.loads((ROOT / 'grammar/ps6_grammar_25.types.json').read_text())
        compiled = ChartParser(CFG.fromstring(cfg_text(compile_cfg(source, schemas))))
        original = FeatureChartParser(source)
        for sentence in ['every letter follows a vowel',
                         'every letter follow a vowel',
                         'all letters follow a vowel',
                         'letter one is vocalic',
                         'every letter that follows a vowel is vocalic',
                         'every letter that letter one follows is vocalic',
                         'there is a letter']:
            words = sentence.split()
            self.assertEqual(next(original.parse(words), None) is not None,
                             next(compiled.parse(words), None) is not None, sentence)

    def test_validation_and_limit(self):
        grammar = FeatureGrammar.fromstring("S[NUM=sg] -> 'x'")
        with self.assertRaisesRegex(ValueError, 'undeclared feature'):
            compile_cfg(grammar, {'S': {}})
        with self.assertRaisesRegex(ValueError, 'outside declared domain'):
            compile_cfg(grammar, {'S': {'NUM': ['pl']}})
        with self.assertRaisesRegex(ValueError, 'max_combinations'):
            compile_cfg(grammar, {'S': {'NUM': ['sg']}}, max_combinations=0)

if __name__ == '__main__':
    unittest.main()
