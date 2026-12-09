# Training the language model

See [student setup](../STUDENT_SETUP.md) for installation instructions and checks.

The existing `lm_text.sh` prepares benchmark transcripts; `train_lm.sh` invokes
KenLM's `lmplz` and `build_binary` to estimate a model and compile it for decoding.
Install the KenLM command-line tools and put them on PATH, or set `LMPLZ` and
`BUILD_BINARY` to their executable paths. Python's `kenlm` module alone does not
supply these commands.

From the repository root, train the benchmark trigram model with:

```sh
bash script/lm_text.sh
bash script/train_lm.sh
```

The defaults use `build/asr/lm_sentences.txt` and write
`build/asr/stringtruth.arpa` and `build/asr/stringtruth.binary`. Training replaces
these output files. The default paths work regardless of the current directory.

For the grammar-based project, save generated sentences as one sentence per
line, lowercase and separated into words by whitespace, without utterance IDs
or explicit `<s>`/`</s>` markers. Then, from the repository root:

```sh
bash script/train_lm.sh incorporation/generated_sentences.txt build/asr/generated 3
```

Explicit paths are relative to the calling directory. The final argument is the
n-gram order (default 3). The trainer uses modified Kneser-Ney smoothing and
`--discount_fallback` for small or synthetic corpora whose counts do not support
all discount estimates; KenLM reports when fallback discounts are used.

Pass the binary to the existing decoder using `--lm`, for example:

```sh
python build/asr/script/decode_one.py path/to/recording.wav \
  --tokens build/asr/tokens.txt \
  --lexicon build/asr/lexicon.txt \
  --lm build/asr/generated.binary
```

New generated words also need coverage in the decoder lexicon and tokens.
The CFG sentence generator remains part of the student project.

## Benchmark hypothesis files

Keep each model's output at `benchmark/<year>/hypotheses-<lm-name>.json`.
The JSON contains model and training provenance plus an `utterances` array.
Each utterance preserves the existing decoder fields `wav`, `utt_id`, and
`nbest` (rank, score, words), with a recording checksum. Model, lexicon, token,
and training-source checksums distinguish runs. Only active `wav/` recordings
are decoded; `unmatched/` is excluded.
Scores are raw decoder scores, not probabilities; compare ranks within an
utterance and model run.

The reference model `stringtruth-reference-trigram` is trained on all active
benchmark reference transcripts (currently 2021, 2023, 2025, and 2026). This is
an in-sample reference LM, not a held-out evaluation. Corpus preparation lowercases text, removes sentence
punctuation, and applies the spelling/number normalization in `lm_text.sh`.

```sh
python build/asr/script/train_reference_lm.py
python build/asr/script/decode_benchmark.py \
  --lm build/asr/stringtruth-reference-trigram.binary \
  --lm-name stringtruth-reference-trigram \
  --lm-metadata build/asr/stringtruth-reference-trigram.metadata.json \
  --tokens build/asr/tokens.txt --lexicon build/asr/lexicon-reference.txt
```

The reference lexicon spells every corpus word using uppercase acoustic tokens.
The training script regenerates the metadata file with training source and
artifact checksums. The batch decoder loads the acoustic model
once and checkpoints after each utterance. Re-running resumes a matching run;
use a new LM name (or move the old output aside) for a different model.
