"""Check author-defined finite feature types without expanding a grammar.

Usage: python check_feature_types.py g.fcfg [g.types.json]
Exit status: 0 consistent, 1 conflicts, 2 file/JSON errors. SEM is ignored.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from nltk.featstruct import TYPE, FeatStruct
from nltk.grammar import FeatureGrammar
from nltk.sem.logic import Variable

from feature_cfg import _erase


@dataclass(frozen=True)
class Conflict:
    line: int | None
    path: str
    message: str

    def __str__(self):
        return f'{self.path}: {self.message}'


def _atom(value):
    return type(value), value


def _intersection(left, right):
    """Intersect finite fixed-shape schemas without enumerating structures."""
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return None
        result = {}
        for key in left:
            common = _intersection(left[key], right[key])
            if common is None:
                return None
            result[key] = common
        return result
    if isinstance(left, dict) or isinstance(right, dict):
        return None
    common = [v for v in left if any(_atom(v) == _atom(w) for w in right)]
    return common or None


def check_schema(schemas):
    """Return all declaration errors, including unused malformed declarations."""
    errors = []

    def visit(schema, path):
        if not isinstance(schema, dict):
            errors.append(Conflict(None, path, 'expected a feature dictionary'))
            return
        for name, spec in schema.items():
            here = f'{path}.{name}'
            if name == 'SEM':
                errors.append(Conflict(None, here, 'SEM is excluded from syntactic types'))
            if isinstance(spec, dict):
                visit(spec, here)
            elif not isinstance(spec, list) or not spec:
                errors.append(Conflict(None, here, 'expected a nonempty list of atomic values'))
            elif any(type(v) not in (str, int, bool) for v in spec):
                errors.append(Conflict(None, here, 'values must be strings, integers or booleans'))
            elif len({_atom(v) for v in spec}) != len(spec):
                errors.append(Conflict(None, here, 'duplicate domain values'))

    if not isinstance(schemas, dict):
        return [Conflict(None, 'types', 'expected a category dictionary')]
    for category, schema in schemas.items():
        visit(schema, category)
    return errors


def _logical_lines(text):
    pending = ''
    first = None
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if first is None:
            first = number
        if line.endswith('\\'):
            pending += line[:-1].rstrip() + ' '
        else:
            yield first, pending + line
            pending, first = '', None
    if pending:
        yield first, pending + '\\'


def check_consistency(text, schemas):
    """Return conflicts with source lines; omitted declared features are valid.

    Variable domains are intersected within each production, never across rules.
    Reentrant structures are checked against every schema in which they occur.
    This checks typing, not productivity, reachability or semantic correctness.
    """
    errors = check_schema(schemas)
    if errors:
        return errors
    production_count = 0

    def check_patterns(patterns, line):
        variables = defaultdict(list)
        structures = defaultdict(list)
        active = set()

        def walk(value, schema, path):
            if isinstance(value, Variable):
                variables[value].append((schema, path))
                return
            if isinstance(schema, dict):
                if not isinstance(value, FeatStruct):
                    errors.append(Conflict(line, path, 'expected a feature structure'))
                    return
                if id(value) in active:
                    errors.append(Conflict(line, path, 'cyclic structure is outside finite fixed-shape types'))
                    return
                structures[id(value)].append((schema, path))
                active.add(id(value))
                for feature, item in value.items():
                    if feature == TYPE:
                        continue
                    here = f'{path}.{feature}'
                    if feature not in schema:
                        errors.append(Conflict(line, here, 'undeclared feature'))
                    else:
                        walk(item, schema[feature], here)
                active.remove(id(value))
            elif isinstance(value, FeatStruct) or not any(
                    type(value) is type(v) and value == v for v in schema):
                errors.append(Conflict(line, path,
                                       f'value {value!r} outside declared domain {schema!r}'))

        memo = {}
        for position, pattern in patterns:
            try:
                pattern = _erase(pattern, {'SEM'}, memo)
            except ValueError as error:
                errors.append(Conflict(line, position, str(error)))
                continue
            category = pattern.get(TYPE)
            path = f'{position} {category}'
            if category not in schemas:
                errors.append(Conflict(line, path, 'undeclared category'))
            else:
                walk(pattern, schemas[category], path)
        for label, groups in [('variable', variables), ('shared structure', structures)]:
            for identity, occurrences in groups.items():
                common = occurrences[0][0]
                for domain, path in occurrences[1:]:
                    common = _intersection(common, domain)
                    if common is None:
                        paths = ', '.join(p for _, p in occurrences)
                        name = f' {identity}' if label == 'variable' else ''
                        errors.append(Conflict(line, paths,
                                               f'{label}{name} has incompatible declared domains'))
                        break

    for line, source in _logical_lines(text):
        try:
            if source.startswith('%'):
                # Let NLTK validate directives and feature constraints on % start.
                grammar = FeatureGrammar.fromstring(source + "\n__CHECK__ -> 'x'")
                check_patterns([('start', grammar.start())], line)
            else:
                grammar = FeatureGrammar.fromstring(source)
                for rule in grammar.productions():
                    production_count += 1
                    patterns = [('lhs', rule.lhs())] + [
                        (f'rhs[{i}]', item) for i, item in enumerate(rule.rhs(), 1)
                        if isinstance(item, FeatStruct)]
                    check_patterns(patterns, line)
        except ValueError as error:
            errors.append(Conflict(line, 'syntax', str(error)))
    if not production_count:
        errors.append(Conflict(None, 'grammar', 'no productions found'))
    # Alternatives may repeat the same LHS conflict on the same source line.
    return list(dict.fromkeys(errors))


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON declaration {key!r}')
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grammar', type=Path)
    parser.add_argument('types', nargs='?', type=Path,
                        help='default: grammar path with .fcfg replaced by .types.json')
    args = parser.parse_args(argv)
    types_path = args.types or args.grammar.with_suffix('.types.json')
    try:
        text = args.grammar.read_text(encoding='utf-8')
        schemas = json.loads(types_path.read_text(encoding='utf-8'),
                             object_pairs_hook=_unique_object)
    except (OSError, ValueError) as error:
        parser.exit(2, f'{parser.prog}: {error}\n')
    conflicts = check_consistency(text, schemas)
    for conflict in conflicts:
        location = f'{args.grammar}:{conflict.line}' if conflict.line else str(types_path)
        print(f'{location}: {conflict}')
    if conflicts:
        print(f'{len(conflicts)} conflict(s).')
        return 1
    print(f'Consistent: {args.grammar} with {types_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
