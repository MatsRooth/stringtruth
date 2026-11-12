import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from check_feature_types import check_consistency, main

ROOT = Path(__file__).parent


class TypeCheckingTests(unittest.TestCase):
    def test_project(self):
        grammar = ROOT / 'grammar/ps6_grammar_25.fcfg'
        schemas = json.loads(grammar.with_suffix('.types.json').read_text())
        self.assertEqual(check_consistency(grammar.read_text(), schemas), [])

    def test_all_conflicts_with_lines(self):
        errors = check_consistency("# comment\nS[TYPO=sg, NUM=dual] -> X\nS -> N[NUM=dual]",
                                   {'S': {'NUM': ['sg', 'pl']}, 'N': {'NUM': ['sg']}})
        self.assertEqual(len(errors), 4)
        self.assertEqual([e.line for e in errors], [2, 2, 2, 3])
        self.assertIn('undeclared feature', str(errors[0]))
        self.assertIn('undeclared category', str(errors[2]))

    def test_shared_variables_and_scope(self):
        schemas = {'S': {'F': ['sg']}, 'N': {'F': ['pl']}}
        errors = check_consistency('S[F=?n] -> N[F=?n]', schemas)
        self.assertEqual(len(errors), 1)
        self.assertIn('variable ?n', str(errors[0]))
        self.assertEqual(check_consistency("S[F=?n] -> 'x'\nN[F=?n] -> 'y'", schemas), [])
        schemas['N']['F'].append('sg')
        self.assertEqual(check_consistency('S[F=?n] -> N[F=?n]', schemas), [])

    def test_nested_whole_structure_variable(self):
        schemas = {'S': {'AGR': {'NUM': ['sg']}},
                   'N': {'AGR': {'NUM': ['pl']}}}
        errors = check_consistency('S[AGR=?a] -> N[AGR=?a]', schemas)
        self.assertEqual(len(errors), 1)
        errors = check_consistency("S[AGR=[NUM=pl], SEM=<foo>] -> 'x'", schemas)
        self.assertEqual(len(errors), 1)
        self.assertIn('AGR.NUM', str(errors[0]))

    def test_schema_validation_and_strict_booleans(self):
        errors = check_consistency("S -> 'x'", {'S': {'F': [], 'G': ['sg', 'sg']},
                                                   'Unused': {'H': None}})
        self.assertEqual(len(errors), 3)
        self.assertTrue(check_consistency("S[F=1] -> 'x'", {'S': {'F': [True]}}))
        self.assertEqual(check_consistency("S -> 'x'", {'S': {'F': [True]}}), [])

    def test_syntax_and_continuation(self):
        errors = check_consistency("% start S[NUM=dual]\nS -> \\\n N[NUM=dual]\nbroken\nS -> X",
                                   {'S': {'NUM': ['sg']}, 'N': {'NUM': ['sg']}})
        self.assertEqual([e.line for e in errors], [1, 2, 4, 5])

    def test_cli_exit_status_and_default_types(self):
        with tempfile.TemporaryDirectory() as folder:
            grammar = Path(folder) / 'g.fcfg'
            types = grammar.with_suffix('.types.json')
            grammar.write_text("S[F=pl] -> 'x'")
            types.write_text('{"S": {"F": ["sg"]}}')
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main([str(grammar)]), 1)
            self.assertIn(f'{grammar}:1:', out.getvalue())
            grammar.write_text("S[F=sg] -> 'x'")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(grammar), str(types)]), 0)
            types.write_text('{"S": {}, "S": {}}')
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit:
                main([str(grammar)])
            self.assertEqual(exit.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
