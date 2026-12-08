#!/usr/bin/env python3
"""Decode each active benchmark recording once, keeping model provenance."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torchaudio
from torchaudio.models.decoder import ctc_decoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lm', type=Path, required=True)
    parser.add_argument('--tokens', type=Path, required=True)
    parser.add_argument('--lexicon', type=Path, required=True)
    parser.add_argument('--lm-name', required=True)
    parser.add_argument('--lm-metadata', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, default=Path('benchmark'))
    parser.add_argument('--nbest', type=int, default=10)
    parser.add_argument('--beam-size', type=int, default=50)
    parser.add_argument('--output-suffix', default='')
    parser.add_argument('--checkpoint-every', type=int, default=1)
    parser.add_argument('--years', nargs='+', help='benchmark year directories to decode')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        parser.error('require 0 <= shard-index < shard-count')
    if args.threads < 1:
        parser.error('--threads must be positive')
    if args.checkpoint_every < 1:
        parser.error('--checkpoint-every must be positive')
    if args.nbest < 1 or args.beam_size < args.nbest:
        parser.error('require beam-size >= nbest >= 1')
    if '/' in args.output_suffix or '\\' in args.output_suffix:
        parser.error('--output-suffix must be a filename suffix')
    if Path(args.lm_name).name != args.lm_name:
        parser.error('--lm-name must be a filename component')
    training = json.loads(args.lm_metadata.read_text())
    for name, expected in training['files'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Training manifest checksum mismatch: {name}')
    torch.set_num_threads(args.threads)
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().eval()
    decoder = ctc_decoder(tokens=str(args.tokens), lexicon=str(args.lexicon),
                          lm=str(args.lm), nbest=args.nbest, beam_size=args.beam_size,
                          beam_threshold=50)
    provenance = {
        'lm_name': args.lm_name,
        'lm_sha256': hashlib.sha256(args.lm.read_bytes()).hexdigest(),
        'training': training,
        'acoustic_model': 'WAV2VEC2_ASR_BASE_960H',
        'torch_version': torch.__version__,
        'torchaudio_version': torchaudio.__version__,
        'decoder': {'nbest': args.nbest, 'beam_size': args.beam_size, 'beam_threshold': 50},
        'tokens_sha256': hashlib.sha256(args.tokens.read_bytes()).hexdigest(),
        'lexicon_sha256': hashlib.sha256(args.lexicon.read_bytes()).hexdigest(),
    }
    for directory in sorted(args.benchmark.glob('[0-9][0-9]')):
        if args.years and directory.name not in args.years:
            continue
        if not (directory / 'text').is_file():
            continue
        year = directory.name
        shard_suffix = (f'-shard{args.shard_index}of{args.shard_count}'
                        if args.shard_count > 1 else '')
        output = directory / f'hypotheses-{args.lm_name}{args.output_suffix}{shard_suffix}.json'
        document = {'schema_version': 1, **provenance, 'utterances': []}
        if output.exists():
            document = json.loads(output.read_text())
            if any(document.get(k) != v for k, v in provenance.items()):
                raise ValueError(f'Provenance mismatch: {output}')
        done = {u['utt_id'] for u in document['utterances']}
        recordings = sorted((directory / 'wav').glob('*.wav'))[args.shard_index::args.shard_count]
        current = {p.stem: p for p in recordings}
        if len(done) != len(document['utterances']) or done - current.keys():
            raise ValueError(f'Duplicate or obsolete recording IDs: {output}')
        for utterance in document['utterances']:
            recording = current[utterance['utt_id']]
            if hashlib.sha256(recording.read_bytes()).hexdigest() != utterance['wav_sha256']:
                raise ValueError(f'Recording changed since decoding: {recording}')
        for recording in recordings:
            if recording.stem in done:
                continue
            waveform, rate = torchaudio.load(str(recording))
            if rate != bundle.sample_rate:
                waveform = torchaudio.functional.resample(waveform, rate, bundle.sample_rate)
            with torch.inference_mode():
                emissions, _ = model(waveform)
            results = decoder(emissions.cpu())[0]
            document['utterances'].append({
                'wav': recording.as_posix(), 'utt_id': recording.stem,
                'wav_sha256': hashlib.sha256(recording.read_bytes()).hexdigest(),
                'nbest': [{'rank': rank, 'score': float(h.score), 'words': list(h.words)}
                          for rank, h in enumerate(results, 1)],
            })
            if (len(document['utterances']) % args.checkpoint_every == 0
                    or len(document['utterances']) == len(recordings)):
                temporary = output.with_suffix('.json.tmp')
                temporary.write_text(json.dumps(document, separators=(',', ':')) + '\n')
                temporary.replace(output)
            print(f'{year}: {len(document["utterances"])}/{len(recordings)} {recording.stem}', flush=True)


if __name__ == '__main__':
    main()
