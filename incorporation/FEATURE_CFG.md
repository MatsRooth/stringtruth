# Typed feature grammars to CFGs

`feature_cfg.compile_cfg` converts an NLTK `FeatureGrammar` to an NLTK `CFG`.
It erases `SEM` and incorporates every syntactic feature value into nonterminal
names. It requires NLTK, already available in the course `cl26-312` environment.

```python
from nltk.grammar import FeatureGrammar
from nltk.parse import ChartParser
from feature_cfg import compile_cfg

fg = FeatureGrammar.fromstring("""
S -> NP[NUM=?n] VP[NUM=?n]
NP[NUM=sg] -> 'she'
NP[NUM=pl] -> 'they'
VP[NUM=sg] -> 'walks'
VP[NUM=pl] -> 'walk'
""")
types = {
    'S': {},
    'NP': {'NUM': ['sg', 'pl']},
    'VP': {'NUM': ['sg', 'pl']},
}
cfg = compile_cfg(fg, types)
print(cfg)
parser = ChartParser(cfg)
list(parser.parse('she walks'.split()))
```

The sentence production expands to:

```text
S[] -> NP[NUM='sg'] VP[NUM='sg']
S[] -> NP[NUM='pl'] VP[NUM='pl']
```

A fresh start symbol selects all fully instantiated categories compatible with
the original start description, including any start-feature constraints.

The declarations are closed schemas: each category defines its appropriate
features and each feature has a finite domain. For nested structures use, for
example, `{'DP': {'AGR': {'NUM': ['sg', 'pl'], 'PER': [1, 2, 3]},
'CASE': ['nom', 'acc']}}`. No inheritance hierarchy is implemented.

An omitted feature in a grammar rule is unconstrained, so it expands over its
entire declared domain. This is distinct from an undeclared feature, which is
an error. Repeated variables are checked jointly across a production, including
variables ranging over nested structures. Variables in different productions
are independent. The converter does not modify the input grammar.

Compilation enumerates ground category instances and keeps rule instances
satisfying the joint unification constraints. Identical productions are merged.
`SEM` is removed recursively before this step; recognition therefore concerns
the syntactic projection and does not enforce constraints contributed only by
semantics. Other erased feature names can be supplied through `ignored_features`.

This initial regime covers finite, acyclic, fixed-shape feature schemas with
string, integer, or boolean leaves. It does not cover recursive feature types,
unbounded lists, arbitrary NLTK feature expressions, or general typed-feature
inheritance. Unbounded feature structures cannot in general be compiled into a
finite CFG by this construction. Category recursion itself is supported.

Expansion can be exponential. `max_combinations` bounds the number of candidate
rule instances considered (default 1,000,000); category inventories are built
first and are not covered by this limit. No productivity/reachability pruning
is currently performed.

Run the checks with:

```sh
python -m unittest -v test_feature_cfg
```

The tests compare acceptance on 162 combinations from the lecture's nested
agreement grammar, exercise the supplied semantic grammar after erasure, and
check schema errors and the expansion limit.

## Command line

From the repository root, enter `incorporation`, activate the course environment, and run:

```sh
cd incorporation
conda activate cl26-312
python feature_cfg.py grammar/ps6_grammar_25.fcfg \
  --types grammar/ps6_grammar_25.types.json \
  -o grammar/ps6_grammar_25.cfg
```

Omit `-o` to write to standard output. Conversion statistics go to standard error.
Use `python feature_cfg.py --help` for options, including the expansion limit.
The JSON file explicitly declares the finite domains; these declarations are
an initial typing proposal for the 2025 grammar, not domains inferred by NLTK.
Features omitted in the source remain unconstrained. `Adv` and `ADV` are distinct.

Slash categories are specialized by the gap category: `S/NP` has its own schema,
and constraints on the NP after the slash are represented by nested `GAP`
features. For example, `S[NUM=?b]/NP[NUM=?n]` uses the `S/NP` schema with top-level
`NUM` and `GAP.NUM`. `GAP` is reserved for this purpose. Bare categories and slash
categories are separate. The current slash support requires a fixed category
on the right of the slash, rather than a variable over gap categories.

The output uses identifiers such as `N4_NP_NUM_sg_PRED_no_STR_no` and includes a
comment legend with the original fully instantiated symbols. Numeric prefixes
ensure that distinct symbols remain distinct after punctuation is removed.
Reload it as an ordinary CFG:

```python
from pathlib import Path
from nltk.grammar import CFG
cfg = CFG.fromstring(Path('grammar/ps6_grammar_25.cfg').read_text())
```

The supplied 2025 grammar currently expands from 185 to 6,512 productions.
This retains unproductive rules and all declared feature combinations.

## Check consistency before conversion

Treat the types JSON as an author-maintained contract. Validate it independently:

```sh
python check_feature_types.py grammar/ps6_grammar_25.fcfg \
  grammar/ps6_grammar_25.types.json
```

The second argument is optional: `g.fcfg` defaults to `g.types.json` in the same
folder. The checker prints every detected conflict, with the grammar line,
LHS/RHS position, category, and feature path. For example:

```text
g.fcfg:2: lhs NP.NUM: value 'dual' outside declared domain ['sg', 'pl']
g.fcfg:3: rhs[1] VP.NMU: undeclared feature
2 conflict(s).
```

Checks cover undeclared categories/features, atomic values and nested structure
shapes, malformed or duplicate domain declarations, start descriptions, and
incompatible domains of repeated variables or reentrant structures within a
production. Variables are local to each production. Different domains may share
a variable when their intersection is nonempty; equal structures require the
same declared feature shape. All syntactic values use exact Python types, so
JSON `true` is distinct from integer `1` and string `"yes"`.

Declared features omitted from a rule remain unconstrained. `SEM` is ignored;
it should not appear in the syntactic types file. Unused declarations are allowed
but are still checked for malformed domains. The checker does not infer new
types, enumerate ground category instances, or test productivity, reachability,
semantic correctness, or agreement constraints that the author omitted entirely.

Exit statuses are **0** for consistency, **1** for conflicts, and **2** for
file/JSON errors. Duplicate JSON keys are rejected rather than silently replacing
a declaration. Grammar syntax errors are reported with other grammar conflicts.
Run the full suite with `python -m unittest -v`.

## Parse a sentence file

```sh
python parse_sentences.py grammar/ps6_grammar_25.cfg \
  ../benchmark/21/text
```

Each nonblank input line is `ID SENTENCE`. The ID is preserved; sentence text is
lowercased and split on whitespace. No punctuation is removed or split off.
Use `--plain` for files containing just one sentence per line without IDs.

Each result shows the normalized sentence and its number of trees. Unknown
vocabulary is listed separately from sentences whose words are all covered but
have no parse. The final summary counts parsed, unparsed, unknown-vocabulary,
malformed and cyclic records. Counts are exact derivation counts in the supplied
CFG, including distinct feature assignments; they need not equal the number of
syntactic shapes after feature labels are removed.

For example:

```text
aiden-a-1    at least one vowel is capitalized
  trees: 5
```

Add `--trees` to show up to three labeled bracketings per sentence, or `--trees 1`
to show one. Use `--limit 10` to check just the first ten nonblank records:

```sh
python parse_sentences.py grammar/ps6_grammar_25.cfg \
  ../benchmark/21/text --limit 10 --trees 1
```

To save a report, redirect standard output with `> report.txt`. Counts are
computed directly from the packed chart, without enumerating all trees. Tree
display is lazy and limited independently of counting. Cyclic forests (for
example, a successful unary recursion `S -> S`) are flagged instead of reporting
a misleading finite tree count. Chart construction itself may still be costly
for long or ambiguous sentences.

You can also pass `grammar/ps6_grammar_25.fcfg` directly: the utility checks its
sibling `.types.json`, then compiles without semantics once before parsing the
file. Use `--types other.types.json` to select another declaration file. Loading
the saved `.cfg` avoids that compilation step.

Exit status is 0 for a completed report, including sentences with no parse;
file, grammar, and type-loading errors exit with status 2.

## Compare CFG and original feature-grammar parses

```sh
python parse_sentences.py grammar/ps6_grammar_25.cfg \
  ../benchmark/21/text \
  --compare-fcfg grammar/ps6_grammar_25.fcfg
```

Both parsers receive the same lowercased tokens. The comparison FCFG is parsed
by NLTK's `FeatureChartParser` with its original semantics retained. For example:

```text
aiden-a-1    at least one vowel is capitalized
  CFG trees: 5
  FCFG trees: 4
  COUNT DIFFERENCE
```

A sentence recognized by only one grammar is prominently flagged with
`ACCEPTANCE MISMATCH: CFG only` or `ACCEPTANCE MISMATCH: FCFG only`. Unknown
vocabulary is checked independently for each grammar and treated as zero trees
for that grammar. Counts are computed from each packed chart; successful FCFG
roots must unify with its start description. Parser errors are reported as
comparison errors, rather than mistaken for zero trees. Cyclic successful
forests still permit acceptance comparison but have no finite count comparison.

`--trees N` displays up to N labeled bracketings **from each grammar**, labeled
`CFG tree` and `FCFG tree`. `--limit N` works as before. The final summary reports
how many sentences parse with both, neither, CFG only, or FCFG only, and how many
have equal versus different finite counts. Invalid records are not compared.

Count equality is not a requirement of this conversion: grounding omitted
features can multiply CFG trees, while erasing semantics and merging identical
productions can merge previously distinct analyses. Acceptance mismatches and
count differences are therefore separate findings. No tree-label projection or
deduplication is applied. A complete report exits 0 even when mismatches occur.

To compare a freshly compiled grammar, supply `.fcfg` as the first positional
argument as well as through `--compare-fcfg`; the positional input is compiled
using its type declarations, while the comparison input remains a feature
grammar.

## Save trees for notebook inspection

```sh
python parse_sentences.py grammar/ps6_grammar_25.cfg \
  ../benchmark/21/text \
  --compare-fcfg grammar/ps6_grammar_25.fcfg \
  --cfg-trees cfg_trees.pkl --fcfg-trees fcfg_trees.pkl \
  --tree-limit 5
```

Either pickle output is optional. `--fcfg-trees` requires `--compare-fcfg`.
`--tree-limit N` bounds the number of saved trees per sentence per grammar
(default **3**), independently of `--trees N`, which controls printed bracketings.
`--tree-limit 0` saves just metadata and counts. `--limit N` still limits the
number of input records processed. The files are written after parsing completes;
existing output files are replaced. Output paths must differ from each other and
from input paths.

Each pickle contains a Python list of dictionaries, in input order, including
sentences with zero parses:

```python
{
    'id': 'aiden-a-1',
    'sentence': 'at least one vowel is capitalized',
    'total_trees': 4,       # full count, before the storage limit
    'trees': [...],        # actual NLTK Tree objects
    'status': 'parsed',
    'truncated': True,     # some finite-count trees were not saved
    'unknown_words': [],
    'error': None,
}
```

Statuses are `parsed`, `no_parse`, `unknown`, `invalid`, `cyclic`, or `error`.
For invalid records, cyclic forests, or parser errors, `total_trees` is `None`
and no trees are stored. Blank lines are skipped. For unknown vocabulary and
ordinary parse failures the count is zero. Cyclic forests have no finite total;
`truncated` describes only finite totals. Counts and mismatch reporting remain
independent of the number of saved trees.

In an NLTK notebook using the same environment:

```python
import pickle
from IPython.display import display

# Load only trusted pickle files, such as files generated by this utility.
with open('fcfg_trees.pkl', 'rb') as stream:
    fcfg_results = pickle.load(stream)
with open('cfg_trees.pkl', 'rb') as stream:
    cfg_results = pickle.load(stream)

record = fcfg_results[0]
print(record['id'], record['sentence'], record['total_trees'])
for tree in record['trees']:
    display(tree)
    # print(tree.pformat()) also works without graphical tree rendering.

# Feature structures and semantic expressions remain objects, not strings.
if record['trees']:
    print(record['trees'][0].label())

cfg_by_id = {record['id']: record for record in cfg_results}
fcfg_by_id = {record['id']: record for record in fcfg_results}
```

Pickles preserve the NLTK objects needed for inspection; use a compatible Python
and NLTK environment when loading them. Saved tree lists are bounded, but exact
counts still refer to the complete parse forest.
