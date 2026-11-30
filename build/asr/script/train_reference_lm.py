#!/usr/bin/env python3
"""Rebuild the named reference trigram, its lexicon, and provenance manifest."""
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[3]
    output = root / 'build/asr'
    name = 'stringtruth-reference-trigram'
    subprocess.run(['bash', 'script/lm_text.sh'], cwd=root, check=True)
    words = sorted(set((output / 'lm_sentences.txt').read_text().split()))
    tokens = set((output / 'tokens.txt').read_text().splitlines())
    unsupported = [w for w in words if not set(w.upper()) <= tokens]
    if unsupported:
        raise ValueError(f'Words unsupported by acoustic tokens: {unsupported}')
    (output / 'lexicon-reference.txt').write_text(
        ''.join(w + ' ' + ' '.join(w.upper()) + '\n' for w in words))
    subprocess.run(['bash', 'script/train_lm.sh', 'build/asr/lm_sentences.txt',
                    f'build/asr/{name}', '3'], cwd=root, check=True)
    files = [root / 'benchmark' / y / 'text' for y in ('21', '23', '25')]
    files += [output / n for n in ('lm_sentences.txt', 'lexicon-reference.txt',
              'tokens.txt', f'{name}.arpa', f'{name}.binary')]
    metadata = {
        'name': name, 'order': 3,
        'training_scope': 'All active reference transcripts from benchmark/21, '
            'benchmark/23, benchmark/25; unmatched excluded. In-sample reference '
            'LM, not a held-out evaluation.',
        'sentences': len((output / 'lm_sentences.txt').read_text().splitlines()),
        'files': {f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                  for f in files},
    }
    (output / f'{name}.metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
