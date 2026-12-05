"""One frozen MiniLM encoder for answer-only and joint question/answer features."""
from pathlib import Path
import argparse
import os
import json
import hashlib
import numpy as np
from .dataset import load_snapshot, sha256

MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'


def token_chunks(tokenizer, question, answer, representation, maximum=256):
    answer_ids = tokenizer.encode(answer, add_special_tokens=False, verbose=False)
    if not answer_ids:
        raise ValueError('Empty answer')
    if representation == 'answers':
        capacity = maximum - tokenizer.num_special_tokens_to_add(pair=False)
        return [dict(input_ids=tokenizer.build_inputs_with_special_tokens(answer_ids[i:i+capacity]))
                for i in range(0, len(answer_ids), capacity)]
    question_ids = tokenizer.encode(question, add_special_tokens=False, verbose=False)
    parts = [question_ids[i:i+96] for i in range(0, len(question_ids), 96)] or [[]]
    chunks = []
    for part in parts:
        capacity = maximum - len(part) - tokenizer.num_special_tokens_to_add(pair=True)
        if capacity < 1:
            raise ValueError('No answer token capacity')
        for i in range(0, len(answer_ids), capacity):
            answer_part = answer_ids[i:i+capacity]
            chunks.append(dict(input_ids=tokenizer.build_inputs_with_special_tokens(part, answer_part),
                               token_type_ids=tokenizer.create_token_type_ids_from_sequences(part, answer_part)))
    return chunks


def encode(snapshot, output, representation='answers', batch_size=64, device='auto'):
    data, interviews = load_snapshot(snapshot)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{representation}.npz'
    hashes = {name: sha256(Path(snapshot) / name)
              for name in ['prediction_dataset.parquet', 'interviews.parquet', 'event_splits.csv']}
    if path.exists():
        metadata = json.loads(path.with_suffix('.json').read_text())
        if metadata['input_hashes'] != hashes:
            raise ValueError('Cache belongs to a different snapshot; use a new output directory')
        print(f'Reusing {path}')
        return
    # Set before importing Hugging Face libraries; no writes to the user-wide cache.
    os.environ['HF_HOME'] = str(Path('outputs/huggingface').resolve())
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    import torch
    from sentence_transformers import SentenceTransformer
    from .device import resolve_device, describe_device
    torch.set_num_threads(4)
    device = resolve_device(device)
    print(f'Encoding on {device}', flush=True)
    model = SentenceTransformer(MODEL, revision=REVISION, device=str(device)).eval()
    chunks, owners, lengths = [], [], []
    count = 0
    for segments in interviews.segments:
        usable = [s for s in segments if s.get('answer', '').strip()]
        if not usable:
            raise ValueError('Interview contains no usable answers')
        lengths.append(len(usable))
        for segment in usable:
            pieces = token_chunks(model.tokenizer, segment.get('question', '').strip(),
                                  segment['answer'].strip(), representation, model.max_seq_length)
            chunks.extend(pieces)
            owners.extend([count] * len(pieces))
            count += 1
    sums, counts = np.zeros((count, 384), dtype=np.float64), np.zeros(count)
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]['input_ids']))
    for start in range(0, len(order), batch_size):
        selection = order[start:start+batch_size]
        batch = model.tokenizer.pad([chunks[i] for i in selection], padding=True, return_tensors='pt')
        with torch.inference_mode():
            values = model({k: v.to(device) for k, v in batch.items()})['sentence_embedding'].float().cpu().numpy()
        for i, value in zip(selection, values):
            sums[owners[i]] += value
            counts[owners[i]] += 1
        if start % (batch_size * 20) == 0:
            print(f'Encoded {min(start+batch_size, len(order))}/{len(order)} chunks', flush=True)
    responses = sums / counts[:, None]
    offsets = np.r_[0, np.cumsum(lengths)]
    means = np.stack([responses[a:b].mean(axis=0) for a, b in zip(offsets[:-1], offsets[1:])])
    np.savez_compressed(path, ids=data.interview_id.to_numpy(dtype=str), vectors=responses.astype(np.float32),
                        offsets=offsets, mean_vectors=means.astype(np.float32))
    metadata = dict(model=MODEL, revision=REVISION, representation=representation,
                    pooling='chunk mean per segment; equal segment mean for linear models',
                    chunks=len(chunks), segments=count, input_hashes=hashes, hardware=describe_device(device))
    path.with_suffix('.json').write_text(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--representation', choices=['answers', 'qa'], default='answers')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='auto', help='auto (default: CUDA if available), cpu, cuda, or cuda:N')
    args = parser.parse_args()
    encode(args.data, args.output, args.representation, args.batch_size, args.device)


if __name__ == '__main__':
    main()
