"""Compile finite, typed NLTK feature grammars to ordinary CFGs.

Schemas map categories to feature dictionaries. A feature domain is a nonempty
sequence of atomic values, or another dictionary for a nested structure.
Every declared feature is present in compiled symbols; absence in a rule means
unconstrained. SEM is erased before validation and compilation.
"""
from copy import deepcopy
from itertools import product

from nltk.featstruct import TYPE, SLASH, FeatStruct
from nltk.grammar import CFG, Nonterminal, Production
from nltk.sem.logic import Variable


def _instances(schema):
    names = list(schema)
    domains = []
    for name in names:
        spec = schema[name]
        if isinstance(spec, dict):
            domains.append(list(_instances(spec)))
        else:
            values = list(spec)
            if not values or isinstance(spec, (str, bytes)):
                raise ValueError(f'{name}: expected a nonempty sequence of values')
            if any(not isinstance(v, (str, int, bool)) for v in values):
                raise ValueError(f'{name}: domains must contain strings, integers or booleans')
            domains.append(values)
    for values in product(*domains):
        yield FeatStruct(dict(zip(names, values)))


def _erase(value, ignored, memo=None):
    if memo is None:
        memo = {}
    if not isinstance(value, FeatStruct):
        return deepcopy(value)
    if id(value) in memo:
        return memo[id(value)]
    result = FeatStruct()
    memo[id(value)] = result
    for key, item in value.items():
        if key not in ignored:
            result[key] = _erase(item, ignored, memo)
    if SLASH in result:
        gap = result.pop(SLASH)
        if not isinstance(gap, FeatStruct) or TYPE not in gap:
            raise ValueError('Slash values must be category descriptions')
        if 'GAP' in result:
            raise ValueError('GAP is reserved for slash category features')
        result[TYPE] = f"{result[TYPE]}/{gap[TYPE]}"
        # Keep gap constraints (including rule variables) as nested features.
        result['GAP'] = FeatStruct({k: v for k, v in gap.items() if k != TYPE})
    return result


def _validate(value, schema, path):
    for key, item in value.items():
        if key == TYPE:
            continue
        if key not in schema:
            raise ValueError(f'{path}.{key}: undeclared feature')
        spec = schema[key]
        if isinstance(item, Variable):
            continue
        if isinstance(spec, dict):
            if not isinstance(item, FeatStruct):
                raise ValueError(f'{path}.{key}: expected a feature structure')
            _validate(item, spec, f'{path}.{key}')
        elif isinstance(item, FeatStruct) or not any(
            type(item) is type(v) and item == v for v in spec
        ):
            raise ValueError(f'{path}.{key}: value {item!r} outside declared domain')


def compile_cfg(grammar, schemas, *, ignored_features=('SEM',), max_combinations=1_000_000):
    """Return an NLTK CFG with readable, fully instantiated nonterminals.

    Variables are scoped per production, including variables whose values are
    whole nested structures. A fresh start symbol selects all instances matching
    the feature grammar's start description. Compilation is exhaustive and may
    grow exponentially; max_combinations bounds candidate rule instantiations.
    Recursive category rules are allowed; recursive feature schemas are not.
    """
    ignored = set(ignored_features)
    inventories = {}
    symbols = {}
    for category, schema in schemas.items():
        if ignored.intersection(schema):
            raise ValueError(f'{category}: ignored features must not occur in schema')
        inventories[category] = []
        for fs in _instances(schema):
            fs[TYPE] = category
            fs.freeze()
            symbol = Nonterminal(repr(fs))
            symbols[fs] = symbol
            inventories[category].append(fs)

    def candidates(pattern):
        category = pattern.get(TYPE)
        if category not in schemas:
            raise ValueError(f'Undeclared category: {category!r}')
        _validate(pattern, schemas[category], str(category))
        return [fs for fs in inventories[category] if pattern.unify(fs) is not None]

    start_pattern = _erase(grammar.start(), ignored)
    starts = candidates(start_pattern)
    start_name = '__START__'
    while Nonterminal(start_name) in symbols.values():
        start_name += '_'
    start = Nonterminal(start_name)
    productions = dict.fromkeys(Production(start, [symbols[fs]]) for fs in starts)
    attempts = 0
    for rule in grammar.productions():
        # One shared memo preserves reentrancies throughout the production.
        memo = {}
        patterns = [_erase(rule.lhs(), ignored, memo)]
        positions = []
        for index, item in enumerate(rule.rhs()):
            if isinstance(item, FeatStruct):
                positions.append(index)
                patterns.append(_erase(item, ignored, memo))
        choices = [candidates(p) for p in patterns]
        count = 1
        for choice in choices:
            count *= len(choice)
        attempts += count
        if attempts > max_combinations:
            raise ValueError('CFG expansion exceeds max_combinations')
        constraint = FeatStruct({str(i): p for i, p in enumerate(patterns)})
        for assignment in product(*choices):
            ground = FeatStruct({str(i): fs for i, fs in enumerate(assignment)})
            if constraint.unify(ground) is None:
                continue
            rhs = list(rule.rhs())
            for index, fs in zip(positions, assignment[1:]):
                rhs[index] = symbols[fs]
            productions[Production(symbols[assignment[0]], rhs)] = None
    if not productions:
        raise ValueError('Start description has no instances in the declared types')
    return CFG(start, list(productions))


def cfg_text(grammar):
    """Serialize a CFG in reloadable NLTK syntax, with a symbol legend."""
    import re
    symbols = dict.fromkeys([grammar.start()] + [
        item for rule in grammar.productions()
        for item in (rule.lhs(), *rule.rhs()) if isinstance(item, Nonterminal)
    ])
    names = {}
    for index, symbol in enumerate(symbols):
        readable = re.sub(r'[^a-zA-Z0-9_]+', '_', str(symbol)).strip('_')
        names[symbol] = f'N{index}_{readable}'
    lines = [f'% start {names[grammar.start()]}']
    lines.extend(f'# {name} = {symbol}' for symbol, name in names.items())
    for rule in grammar.productions():
        rhs = ' '.join(names[item] if isinstance(item, Nonterminal) else repr(item)
                       for item in rule.rhs())
        lines.append(f'{names[rule.lhs()]} -> {rhs}')
    return '\n'.join(lines) + '\n'


def main(argv=None):
    """Command-line conversion with explicit JSON feature schemas."""
    import argparse
    import json
    import sys
    from pathlib import Path
    from nltk.grammar import FeatureGrammar

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grammar', type=Path, help='input NLTK .fcfg grammar')
    parser.add_argument('--types', required=True, type=Path, help='JSON category schemas')
    parser.add_argument('-o', '--output', type=Path, help='output CFG (default: stdout)')
    parser.add_argument('--max-combinations', type=int, default=1_000_000)
    args = parser.parse_args(argv)
    try:
        source = FeatureGrammar.fromstring(args.grammar.read_text(encoding='utf-8'))
        schemas = json.loads(args.types.read_text(encoding='utf-8'))
        compiled = compile_cfg(source, schemas, max_combinations=args.max_combinations)
        output = cfg_text(compiled)
        # Verify the serialized artifact before writing it.
        CFG.fromstring(output)
        if args.output:
            if args.output.resolve() in (args.grammar.resolve(), args.types.resolve()):
                raise ValueError('Output must differ from the grammar and types files')
            args.output.write_text(output, encoding='utf-8')
        else:
            sys.stdout.write(output)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f'{parser.prog}: {error}\n')
    print(f'Converted {len(source.productions())} feature productions to '
          f'{len(compiled.productions())} CFG productions.', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
