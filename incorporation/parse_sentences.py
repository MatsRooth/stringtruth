"""Lowercase and parse benchmark lines: ID SENTENCE (or --plain sentences)."""
import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import islice
import json
import pickle
from math import prod
from pathlib import Path
import sys
from time import perf_counter

from nltk.grammar import CFG, FeatureGrammar
from nltk.parse import ChartParser, FeatureChartParser
from nltk.featstruct import TYPE, unify
from nltk.parse.chart import LeafEdge
from nltk.tree import Tree


class CyclicForest(ValueError):
    """A successful parse has a cyclic derivation; no finite count is reported."""


def forest_count(chart, roots):
    """Count packed derivations without materializing their trees."""
    memo, active = {}, set()

    def count(edge):
        if edge in memo:
            return memo[edge]
        if edge in active:
            raise CyclicForest('cyclic parse forest; tree count is not finite')
        if isinstance(edge, LeafEdge):
            return 1
        active.add(edge)
        total = sum(prod(count(child) for child in children)
                    for children in chart.child_pointer_lists(edge))
        active.remove(edge)
        memo[edge] = total
        return total

    return sum(count(edge) for edge in roots)


def forest_trees(chart, edge):
    """Lazily unfold an acyclic forest, allowing bounded tree display."""
    if isinstance(edge, LeafEdge):
        yield chart.leaf(edge.start())
        return

    def children_trees(edges, index=0, prefix=()):
        if index == len(edges):
            yield prefix
        else:
            for child in forest_trees(chart, edges[index]):
                yield from children_trees(edges, index + 1, (*prefix, child))

    for children in chart.child_pointer_lists(edge):
        for trees in children_trees(children):
            yield Tree(edge.lhs().symbol(), list(trees))


def load_grammar(path, types_path=None):
    text = path.read_text(encoding='utf-8')
    if path.suffix.lower() != '.fcfg':
        if types_path:
            raise ValueError('--types applies to .fcfg input only')
        return CFG.fromstring(text)
    from nltk.grammar import FeatureGrammar
    from check_feature_types import check_consistency, _unique_object
    from feature_cfg import compile_cfg
    types_path = types_path or path.with_suffix('.types.json')
    schemas = json.loads(types_path.read_text(encoding='utf-8'),
                         object_pairs_hook=_unique_object)
    conflicts = check_consistency(text, schemas)
    if conflicts:
        raise ValueError('type conflicts:\n' + '\n'.join(
            f'{path}:{c.line or "?"}: {c}' for c in conflicts))
    return compile_cfg(FeatureGrammar.fromstring(text), schemas)


@dataclass
class ParseResult:
    count: int | None
    chart: object = None
    roots: tuple = ()
    unknown: tuple = ()
    cyclic: bool = False
    error: str | None = None

    @property
    def accepted(self):
        if self.error:
            return None
        return self.cyclic or bool(self.count)


def analyze(parser, grammar, vocabulary, tokens, *, feature=False):
    unknown = tuple(sorted(set(tokens) - vocabulary))
    if unknown:
        return ParseResult(0, unknown=unknown)
    try:
        chart = parser.chart_parse(tokens)
        if feature:
            roots = tuple(edge for edge in chart.select(
                start=0, end=len(tokens), is_complete=True)
                if not isinstance(edge, LeafEdge)
                and edge.lhs().get(TYPE) == grammar.start().get(TYPE)
                and unify(edge.lhs(), grammar.start(), rename_vars=True) is not None)
        else:
            roots = tuple(chart.select(start=0, end=len(tokens), lhs=grammar.start(),
                                       is_complete=True))
        try:
            return ParseResult(forest_count(chart, roots), chart, roots)
        except CyclicForest:
            return ParseResult(None, chart, roots, cyclic=True)
    except (ValueError, RecursionError) as error:
        return ParseResult(None, error=str(error))


def _print_result(label, result, trees, output):
    count = 'error' if result.error else 'cyclic' if result.cyclic else str(result.count)
    prefix = f'{label} ' if label else ''
    print(f'  {prefix}trees: {count}', file=output)
    if result.unknown:
        print(f'    unknown words: {", ".join(result.unknown)}', file=output)
    if result.error:
        print(f'    error: {result.error}', file=output)
    if trees and result.count:
        candidates = (tree for root in result.roots
                      for tree in forest_trees(result.chart, root))
        for index, tree in enumerate(islice(candidates, trees), 1):
            print(f'  {prefix}tree {index}: {tree.pformat(margin=sys.maxsize)}', file=output)
        if result.count > trees:
            print(f'  {prefix}showing {trees} of {result.count} trees', file=output)


def _compare_sentence(cfg_result, fcfg_result, totals, trees, output):
    _print_result('CFG', cfg_result, trees, output)
    _print_result('FCFG', fcfg_result, trees, output)
    if cfg_result.error or fcfg_result.error:
        totals['comparison_errors'] += 1
        print('  COMPARISON ERROR: acceptance/count comparison unavailable', file=output)
        return
    cfg_ok, fcfg_ok = cfg_result.accepted, fcfg_result.accepted
    if cfg_ok != fcfg_ok:
        which = 'CFG' if cfg_ok else 'FCFG'
        totals['cfg_only' if cfg_ok else 'fcfg_only'] += 1
        print(f'  ACCEPTANCE MISMATCH: {which} only', file=output)
    else:
        totals['both' if cfg_ok else 'neither'] += 1
    if cfg_result.count is None or fcfg_result.count is None:
        totals['counts_unavailable'] += 1
        print('  count comparison unavailable: cyclic forest', file=output)
    elif cfg_result.count != fcfg_result.count:
        totals['count_differences'] += 1
        print('  COUNT DIFFERENCE', file=output)
    else:
        totals['same_counts'] += 1


def _store_record(records, identifier, tokens, result, tree_limit, *, invalid=False):
    if records is None:
        return
    status = ('invalid' if invalid else 'error' if result.error else 'unknown'
              if result.unknown else 'cyclic' if result.cyclic else 'parsed'
              if result.count else 'no_parse')
    saved = []
    if result.count and tree_limit:
        candidates = (tree for root in result.roots
                      for tree in forest_trees(result.chart, root))
        saved = list(islice(candidates, tree_limit))
    records.append({
        'id': identifier,
        'sentence': ' '.join(tokens),
        'total_trees': result.count,
        'trees': saved,
        'status': status,
        'truncated': result.count is not None and result.count > len(saved),
        'unknown_words': list(result.unknown),
        'error': result.error,
    })


def parse_file(grammar, lines, *, plain=False, trees=0, limit=None, output=None,
               compare_fcfg=None, cfg_records=None, fcfg_records=None, tree_limit=3):
    """Print each result and a summary; return status counts.

    Tokenization is lowercase plus whitespace splitting. IDs are preserved.
    Counts distinguish all feature assignments represented in the input CFG.
    compare_fcfg is an optional original NLTK FeatureGrammar (SEM retained).
    Optional cfg_records/fcfg_records lists receive notebook-ready tree records.
    tree_limit bounds saved trees independently of the display limit trees.
    """
    if tree_limit < 0:
        raise ValueError('tree_limit must be nonnegative')
    if fcfg_records is not None and compare_fcfg is None:
        raise ValueError('FCFG tree export requires a comparison feature grammar')
    output = output or sys.stdout
    parser = ChartParser(grammar)
    vocabulary = {token for rule in grammar.productions() for token in rule.rhs()
                  if isinstance(token, str)}
    feature_parser = FeatureChartParser(compare_fcfg) if compare_fcfg is not None else None
    feature_vocabulary = ({token for rule in compare_fcfg.productions() for token in rule.rhs()
                           if isinstance(token, str)} if compare_fcfg is not None else set())
    totals = Counter()
    start = perf_counter()
    for number, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        if limit is not None and totals['sentences'] >= limit:
            break
        totals['sentences'] += 1
        parts = raw.split(None, 1)
        identifier = f'line-{number}' if plain else parts[0]
        sentence = raw.strip() if plain else (parts[1].strip() if len(parts) == 2 else '')
        tokens = sentence.lower().split()
        print(f'{identifier}\t{" ".join(tokens)}', file=output, flush=True)
        if not tokens:
            totals['invalid'] += 1
            print('  invalid: missing sentence', file=output)
            result = ParseResult(None, error='missing sentence')
            _store_record(cfg_records, identifier, tokens, result, tree_limit, invalid=True)
            _store_record(fcfg_records, identifier, tokens, result, tree_limit, invalid=True)
            continue
        cfg_result = analyze(parser, grammar, vocabulary, tokens)
        key = ('errors' if cfg_result.error else 'unknown' if cfg_result.unknown
               else 'cyclic' if cfg_result.cyclic else 'parsed' if cfg_result.count
               else 'unparsed')
        totals[key] += 1
        _store_record(cfg_records, identifier, tokens, cfg_result, tree_limit)
        if feature_parser is not None:
            fcfg_result = analyze(feature_parser, compare_fcfg, feature_vocabulary,
                                  tokens, feature=True)
            _store_record(fcfg_records, identifier, tokens, fcfg_result, tree_limit)
            _compare_sentence(cfg_result, fcfg_result, totals, trees, output)
        else:
            _print_result('', cfg_result, trees, output)
    summary_label = "Summary (CFG)" if feature_parser is not None else "Summary"
    print(f"{summary_label}: {totals['sentences']} sentences; {totals['parsed']} parsed; "
          f"{totals['unparsed']} no parse; {totals['unknown']} unknown vocabulary; "
          f"{totals['invalid']} invalid; {totals['cyclic']} cyclic; "
          f"{totals['errors']} errors; "
          f'{perf_counter() - start:.2f}s', file=output)
    if feature_parser is not None:
        print(f"Comparison: {totals['both']} both parse; {totals['neither']} neither parses; "
              f"{totals['cfg_only']} CFG only; {totals['fcfg_only']} FCFG only; "
              f"{totals['same_counts']} equal counts; "
              f"{totals['count_differences']} count differences; "
              f"{totals['counts_unavailable']} cyclic counts unavailable; "
              f"{totals['comparison_errors']} comparison errors", file=output)
    return totals


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def _nonnegative(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError('must be nonnegative')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grammar', type=Path, help='CFG, or .fcfg compiled without semantics')
    parser.add_argument('sentences', type=Path, help='UTF-8 file with ID SENTENCE lines')
    parser.add_argument('--types', type=Path, help='types for .fcfg (default: sibling .types.json)')
    parser.add_argument('--compare-fcfg', type=Path, metavar='GRAMMAR.fcfg',
                        help='also parse with original feature grammar, including semantics')
    parser.add_argument('--plain', action='store_true', help='sentences have no ID column')
    parser.add_argument('--trees', nargs='?', const=3, default=0, type=_positive,
                        metavar='N', help='print up to N labeled trees per sentence (default: 3)')
    parser.add_argument('--cfg-trees', type=Path, metavar='FILE',
                        help='save CFG tree records as a pickle list')
    parser.add_argument('--fcfg-trees', type=Path, metavar='FILE',
                        help='save FCFG tree records (requires --compare-fcfg)')
    parser.add_argument('--tree-limit', type=_nonnegative, default=3, metavar='N',
                        help='maximum trees saved per sentence per grammar (default: 3)')
    parser.add_argument('--limit', type=_positive, help='process only the first N nonblank lines')
    args = parser.parse_args(argv)
    if args.fcfg_trees and not args.compare_fcfg:
        parser.error('--fcfg-trees requires --compare-fcfg')
    inputs = {p.resolve() for p in (args.grammar, args.sentences, args.types,
                                   args.compare_fcfg) if p is not None}
    if args.grammar.suffix.lower() == '.fcfg':
        inputs.add((args.types or args.grammar.with_suffix('.types.json')).resolve())
    destinations = [p.resolve() for p in (args.cfg_trees, args.fcfg_trees) if p is not None]
    if len(set(destinations)) != len(destinations):
        parser.error('CFG and FCFG tree files must be different')
    if inputs.intersection(destinations):
        parser.error('tree files must differ from input files')
    cfg_records = [] if args.cfg_trees else None
    fcfg_records = [] if args.fcfg_trees else None
    try:
        grammar = load_grammar(args.grammar, args.types)
        feature_grammar = (FeatureGrammar.fromstring(
            args.compare_fcfg.read_text(encoding='utf-8')) if args.compare_fcfg else None)
        with args.sentences.open(encoding='utf-8') as lines:
            parse_file(grammar, lines, plain=args.plain, trees=args.trees, limit=args.limit,
                       compare_fcfg=feature_grammar, cfg_records=cfg_records,
                       fcfg_records=fcfg_records, tree_limit=args.tree_limit)
        for path, records in ((args.cfg_trees, cfg_records), (args.fcfg_trees, fcfg_records)):
            if path is not None:
                with path.open('wb') as stream:
                    pickle.dump(records, stream, protocol=pickle.HIGHEST_PROTOCOL)
                print(f'Saved {len(records)} sentence records to {path}', file=sys.stderr)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f'{parser.prog}: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
