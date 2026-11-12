import contextlib
import io
from pathlib import Path
import pickle
import tempfile
import unittest

from nltk.featstruct import FeatStruct
from nltk.grammar import CFG, FeatureGrammar
from nltk.sem.logic import Expression
from nltk.tree import Tree

from parse_sentences import main, parse_file


class TreeExportTests(unittest.TestCase):
    def test_records_include_failures_and_separate_storage_limit(self):
        grammar = CFG.fromstring("S -> A | B\nA -> 'hello'\nB -> 'hello'")
        records = []
        out = io.StringIO()
        parse_file(grammar, ['a HELLO', 'b HELLO HELLO', 'c UNKNOWN', 'd'],
                   trees=2, tree_limit=1, cfg_records=records, output=out)
        self.assertEqual(len(records), 4)
        record = records[0]
        self.assertEqual(record['id'], 'a')
        self.assertEqual(record['sentence'], 'hello')
        self.assertEqual(record['total_trees'], 2)
        self.assertEqual(len(record['trees']), 1)
        self.assertTrue(record['truncated'])
        self.assertIsInstance(record['trees'][0], Tree)
        self.assertIn('tree 2:', out.getvalue())
        self.assertEqual([r['status'] for r in records],
                         ['parsed', 'no_parse', 'unknown', 'invalid'])
        self.assertEqual(records[1]['total_trees'], 0)
        self.assertEqual(records[2]['trees'], [])
        self.assertEqual(records[2]['unknown_words'], ['unknown'])
        self.assertIsNone(records[3]['total_trees'])

    def test_zero_limit_and_cyclic_records(self):
        grammar = CFG.fromstring("S -> 'x'")
        records = []
        parse_file(grammar, ['a X'], tree_limit=0, cfg_records=records,
                   output=io.StringIO())
        self.assertEqual(records[0]['trees'], [])
        self.assertEqual(records[0]['total_trees'], 1)
        self.assertTrue(records[0]['truncated'])
        records = []
        parse_file(CFG.fromstring("S -> S | 'x'"), ['a X'], cfg_records=records,
                   output=io.StringIO())
        self.assertEqual(records[0]['status'], 'cyclic')
        self.assertIsNone(records[0]['total_trees'])
        self.assertEqual(records[0]['trees'], [])

    def test_cli_round_trip_preserves_feature_labels_and_semantics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg, fcfg, text = [root / name for name in ('g.cfg', 'g.fcfg', 'text')]
            cfg.write_text("S -> A | B\nA -> 'hello'\nB -> 'hello'")
            fcfg.write_text("S[SEM=<hello>] -> 'hello'")
            text.write_text('id-1 HELLO\nid-2 UNKNOWN\n')
            cfg_out, fcfg_out = root / 'cfg.pkl', root / 'fcfg.pkl'
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = main([str(cfg), str(text), '--compare-fcfg', str(fcfg),
                             '--cfg-trees', str(cfg_out), '--fcfg-trees', str(fcfg_out),
                             '--tree-limit', '1'])
            self.assertEqual(code, 0)
            with cfg_out.open('rb') as stream:
                cfg_records = pickle.load(stream)
            with fcfg_out.open('rb') as stream:
                fcfg_records = pickle.load(stream)
            self.assertEqual(cfg_records[0]['total_trees'], 2)
            self.assertEqual(len(cfg_records[0]['trees']), 1)
            tree = fcfg_records[0]['trees'][0]
            self.assertIsInstance(tree, Tree)
            self.assertIsInstance(tree.label(), FeatStruct)
            self.assertIsInstance(tree.label()['SEM'], Expression)
            self.assertEqual(str(tree.label()['SEM']), 'hello')
            self.assertEqual(tree.leaves(), ['hello'])
            self.assertEqual(fcfg_records[1]['trees'], [])

    def test_cli_requires_comparison_and_distinct_paths(self):
        for args in [ ['g.cfg', 'text', '--fcfg-trees', 'f.pkl'],
                      ['g.cfg', 'text', '--compare-fcfg', 'g.fcfg',
                       '--cfg-trees', 'same.pkl', '--fcfg-trees', 'same.pkl'],
                      ['g.cfg', 'text', '--cfg-trees', 'text'],
                      ['g.cfg', 'text', '--tree-limit', '-1'] ]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(args)
            self.assertEqual(error.exception.code, 2)

    def test_cfg_only_export_and_input_limit(self):
        records = []
        parse_file(CFG.fromstring("S -> 'hello'"), ['HELLO', 'HELLO'], plain=True,
                   limit=1, cfg_records=records, output=io.StringIO())
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['id'], 'line-1')
        self.assertEqual(len(records[0]['trees']), 1)


if __name__ == '__main__':
    unittest.main()
