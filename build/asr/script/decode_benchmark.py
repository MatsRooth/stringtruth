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
    args = parser.parse_args()
    if Path(args.lm_name).name != args.lm_name:
        parser.error('--lm-name must be a filename component')
    training = json.loads(args.lm_metadata.read_text())
    for name, expected in training['files'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Training manifest checksum mismatch: {name}')
    torch.set_num_threads(4)
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().eval()
    decoder = ctc_decoder(tokens=str(args.tokens), lexicon=str(args.lexicon),
                          lm=str(args.lm), nbest=10, beam_size=50,
                          beam_threshold=50)
    provenance = {
        'lm_name': args.lm_name,
        'lm_sha256': hashlib.sha256(args.lm.read_bytes()).hexdigest(),
        'training': training,
        'acoustic_model': 'WAV2VEC2_ASR_BASE_960H',
        'torch_version': torch.__version__,
        'torchaudio_version': torchaudio.__version__,
        'decoder': {'nbest': 10, 'beam_size': 50, 'beam_threshold': 50},
        'tokens_sha256': hashlib.sha256(args.tokens.read_bytes()).hexdigest(),
        'lexicon_sha256': hashlib.sha256(args.lexicon.read_bytes()).hexdigest(),
    }
    for year in ('21', '23', '25'):
        directory = args.benchmark / year
        output = directory / f'hypotheses-{args.lm_name}.json'
        document = {'schema_version': 1, **provenance, 'utterances': []}
        if output.exists():
            document = json.loads(output.read_text())
            if any(document.get(k) != v for k, v in provenance.items()):
                raise ValueError(f'Provenance mismatch: {output}')
        done = {u['utt_id'] for u in document['utterances']}
        recordings = sorted((directory / 'wav').glob('*.wav'))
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
            temporary = output.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(document, indent=2) + '\n')
            temporary.replace(output)
            print(f'{year}: {len(document["utterances"])}/{len(recordings)} {recording.stem}', flush=True)


if __name__ == '__main__':
    main()
