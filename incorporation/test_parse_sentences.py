import io
from pathlib import Path
import unittest

from nltk.grammar import CFG, FeatureGrammar
from nltk.parse import ChartParser, FeatureChartParser

from parse_sentences import CyclicForest, forest_count, forest_trees, load_grammar, parse_file, analyze

ROOT = Path(__file__).parent


class SentenceParsingTests(unittest.TestCase):
    def test_counts_match_enumeration_with_ambiguity_and_epsilon(self):
        grammar = CFG.fromstring("S -> A A\nA -> B | C\nB -> 'a'\nC -> 'a' |")
        parser = ChartParser(grammar)
        for tokens in [[], ['a'], ['a', 'a']]:
            chart = parser.chart_parse(tokens)
            roots = list(chart.select(start=0, end=len(tokens), lhs=grammar.start(),
                                      is_complete=True))
            expected = list(parser.parse(tokens))
            self.assertEqual(forest_count(chart, roots), len(expected))
            self.assertEqual([t for r in roots for t in forest_trees(chart, r)], expected)

    def test_lowercase_ids_failures_and_bounded_trees(self):
        grammar = CFG.fromstring("S -> A | B\nA -> 'hello'\nB -> 'hello'")
        output = io.StringIO()
        totals = parse_file(grammar, ['ID-1 HELLO\n', 'ID-2 UNKNOWN\n',
                                     'ID-3 HELLO HELLO\n', 'ID-4\n', '\n'],
                            trees=1, output=output)
        self.assertIn('ID-1\thello', output.getvalue())
        self.assertIn('trees: 2', output.getvalue())
        self.assertIn('showing 1 of 2', output.getvalue())
        self.assertEqual(output.getvalue().count('tree 1:'), 1)
        self.assertEqual(dict(totals), {'sentences': 4, 'parsed': 1, 'unknown': 1,
                                       'unparsed': 1, 'invalid': 1})

    def test_plain_and_limit(self):
        grammar = CFG.fromstring("S -> 'hello' 'world'")
        out = io.StringIO()
        totals = parse_file(grammar, ['\n', 'HELLO WORLD\n', 'OTHER\n'],
                            plain=True, limit=1, output=out)
        self.assertIn('line-2\thello world', out.getvalue())
        self.assertEqual(totals['sentences'], 1)
        self.assertEqual(totals['parsed'], 1)

    def test_cyclic_forest_is_reported(self):
        grammar = CFG.fromstring("S -> S | 'a'")
        out = io.StringIO()
        totals = parse_file(grammar, ['x A'], output=out)
        self.assertEqual(totals['cyclic'], 1)
        self.assertIn('trees: cyclic', out.getvalue())

    def test_feature_grammar_compilation(self):
        grammar = load_grammar(ROOT / 'grammar/ps6_grammar_25.fcfg')
        out = io.StringIO()
        totals = parse_file(grammar, ['example LETTER ONE IS VOCALIC'], output=out)
        self.assertEqual(totals['parsed'], 1)

    def test_comparison_flags_both_acceptance_directions(self):
        cfg = CFG.fromstring("S -> 'cfgonly' | 'both' | 'blocked' 'blocked'")
        fcfg = FeatureGrammar.fromstring("S -> 'fcfgonly' | 'both' | 'blocked'")
        out = io.StringIO()
        totals = parse_file(cfg, ['a CFGONLY', 'b FCFGONLY', 'c BOTH',
                                  'd BLOCKED', 'e BOTH BOTH'],
                            compare_fcfg=fcfg, output=out)
        self.assertEqual(totals['cfg_only'], 1)
        self.assertEqual(totals['fcfg_only'], 2)
        self.assertEqual(totals['both'], 1)
        self.assertEqual(totals['neither'], 1)
        self.assertIn('ACCEPTANCE MISMATCH: CFG only', out.getvalue())
        self.assertIn('ACCEPTANCE MISMATCH: FCFG only', out.getvalue())

    def test_comparison_count_difference_and_both_tree_labels(self):
        cfg = CFG.fromstring("S -> A | B\nA -> 'hello'\nB -> 'hello'")
        fcfg = FeatureGrammar.fromstring("S[SEM=<hello>] -> 'hello'")
        out = io.StringIO()
        totals = parse_file(cfg, ['example HELLO'], compare_fcfg=fcfg,
                            trees=1, output=out)
        self.assertEqual(totals['count_differences'], 1)
        self.assertEqual(totals['both'], 1)
        self.assertIn('CFG trees: 2', out.getvalue())
        self.assertIn('FCFG trees: 1', out.getvalue())
        self.assertIn('FCFG tree 1: (S[SEM=<hello>]', out.getvalue())
        self.assertNotIn('ACCEPTANCE MISMATCH', out.getvalue())

    def test_feature_count_matches_nltk_with_start_constraints(self):
        grammar = FeatureGrammar.fromstring("""
% start S[NUM=sg]
S[NUM=?n, SEM=?s] -> N[NUM=?n, SEM=?s]
N[NUM=sg, SEM=<cat>] -> 'x'
N[NUM=sg, SEM=<dog>] -> 'x'
N[NUM=pl, SEM=<cats>] -> 'x'
""")
        parser = FeatureChartParser(grammar)
        result = analyze(parser, grammar, {'x'}, ['x'], feature=True)
        expected = list(parser.parse(['x']))
        self.assertEqual(result.count, len(expected))
        self.assertEqual(result.count, 2)
        self.assertEqual([t for root in result.roots
                          for t in forest_trees(result.chart, root)], expected)

    def test_cyclic_comparison_still_reports_acceptance(self):
        cfg = CFG.fromstring("S -> S | 'x'")
        fcfg = FeatureGrammar.fromstring("S -> 'y'")
        out = io.StringIO()
        totals = parse_file(cfg, ['a X'], compare_fcfg=fcfg, output=out)
        self.assertEqual(totals['cfg_only'], 1)
        self.assertEqual(totals['counts_unavailable'], 1)
        self.assertEqual(totals['comparison_errors'], 0)

    def test_project_feature_count_matches_enumeration(self):
        grammar = FeatureGrammar.fromstring((ROOT / 'grammar/ps6_grammar_25.fcfg').read_text())
        parser = FeatureChartParser(grammar)
        for sentence in ['at least one vowel is capitalized',
                         'every glide precedes a vowel',
                         'the letter that precedes letter five is a vowel']:
            tokens = sentence.split()
            result = analyze(parser, grammar, set(tokens), tokens, feature=True)
            self.assertEqual(result.count, len(list(parser.parse(tokens))))



if __name__ == '__main__':
    unittest.main()
