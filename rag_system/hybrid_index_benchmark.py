"""Compare frozen hybrid ranking with plain, HNSW and INT8 dense search."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time

import httpx

from .core import metrics, rrf
from .evaluate import file_hash
from .hnsw_benchmark import (DATA, PROFILE, SIZE, workload, load_vectors, write_new,
                             checked_delta, check_layout)
from .index_experiment import BASE, SOURCE, TARGET, EXPECTED, check_source, count, request, telemetry
from .quantization_benchmark import QUANT, reference_info, check_collection, check_snapshot

SPARSE_MODEL = 'Qdrant/bm25'
DEPTH = 200
K = 10
EF = 256


def profile_reference():
    """Require the existing frozen fusion settings and training report."""
    cases, hashes, profile_hash = workload()
    profile = json.loads(PROFILE.read_text(encoding='utf-8'))
    c = profile['configuration']
    if (c['mode'], c['parallel'], c['fusion'], c['rrf_constant'], c['dense_weight'],
            c['sparse_weight'], c['k'], c['rerank']) != ('hybrid', True, 'document', 10, 4, 1, K, False):
        raise RuntimeError('Frozen hybrid settings changed')
    path = Path(profile['training_report'])
    if file_hash(path) != profile['training_report_sha256']:
        raise RuntimeError('Frozen training report checksum mismatch')
    report = json.loads(path.read_text(encoding='utf-8'))
    rankings = {r['query_id']: r['top_k_document_ids'] for r in report['per_query']}
    if len(rankings) != 809 or any(q not in rankings for q, _, _ in cases):
        raise RuntimeError('Frozen training reference incomplete')
    return cases, hashes, profile_hash, rankings


def sparse_vector(indices, values):
    if (not isinstance(indices, list) or not isinstance(values, list) or not indices
            or len(indices) != len(values) or any(type(i) is not int or not 0 <= i < 2**32 for i in indices)
            or len(set(indices)) != len(indices)
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
        raise ValueError('Invalid sparse query vector')
    return {'indices': indices, 'values': values}


def prepare(path):
    cases, hashes, profile_hash, _ = profile_reference()
    # Use exactly the sparse query encoder used by Engine._sparse_search.
    # Import only here so the benchmark process does not load the model.
    from fastembed import SparseTextEmbedding
    model = SparseTextEmbedding(model_name=SPARSE_MODEL)
    rows = []
    for qid, text, _ in cases:
        v = next(iter(model.query_embed(text)))
        rows.append({'query_id': qid, **sparse_vector(v.indices.tolist(), v.values.tolist())})
        if len(rows) % 20 == 0 or len(rows) == len(cases):
            print('ENCODED_SPARSE_QUERIES', len(rows), flush=True)
    write_new(path, {'model': SPARSE_MODEL, 'dataset_sha256': hashes,
                     'profile_sha256': profile_hash, 'rows': rows})


def load_sparse(path, cases, hashes, profile_hash):
    d = json.loads(path.read_text(encoding='utf-8'))
    if (d['model'], d['dataset_sha256'], d['profile_sha256']) != (SPARSE_MODEL, hashes, profile_hash):
        raise RuntimeError('Sparse query metadata mismatch')
    if [r['query_id'] for r in d['rows']] != [q for q, _, _ in cases]:
        raise RuntimeError('Sparse query IDs mismatch')
    return {r['query_id']: sparse_vector(r['indices'], r['values']) for r in d['rows']}


def variants():
    return [('plain_hybrid', SOURCE, {'ignore': True}),
            ('float32_hybrid', TARGET, {'ignore': True}),
            ('int8_rescore2x_hybrid', QUANT, {'ignore': False, 'rescore': True, 'oversampling': 2.0})]


def branch(client, name, using, vector, quant=None):
    body = {'query': vector, 'using': using, 'limit': DEPTH,
            'with_payload': True, 'with_vector': False}
    if using == 'dense':
        body['params'] = {'exact': False, 'hnsw_ef': EF, 'quantization': quant}
    points = request(client, 'POST', f'/collections/{name}/points/query', json=body)['points']
    result = []
    for p in points:
        pid, payload, score = p['id'], p['payload'], p['score']
        doc = payload['doc_id']
        if (not isinstance(pid, str) or not pid or not isinstance(doc, str) or not doc
                or type(score) not in (int, float) or not math.isfinite(score)
                or not isinstance(payload.get('text'), str)):
            raise RuntimeError('Invalid retrieval result')
        result.append(dict(payload, point_id=pid, score=score))
    if len(result) > DEPTH or len({p['point_id'] for p in result}) != len(result):
        raise RuntimeError('Invalid or duplicate branch results')
    if using == 'dense' and len(result) != DEPTH:
        raise RuntimeError('Incomplete dense candidate list')
    return result


def fused(dense, sparse):
    return rrf([dense, sparse], constant=10, weights=[4.0, 1.0], fusion='document')[:DEPTH]


def one(client, pool, name, quant, dense, sparse):
    # Parallel branches, same fusion implementation as Engine.search.
    start = time.perf_counter()
    df = pool.submit(branch, client, name, 'dense', dense, quant)
    sf = pool.submit(branch, client, name, 'bm25', sparse)
    d, s = df.result(), sf.result()
    result = fused(d, s)
    elapsed = time.perf_counter() - start
    return {'seconds': elapsed, 'dense_point_ids': [r['point_id'] for r in d],
            'dense_doc_ids': [r['doc_id'] for r in d], 'sparse_point_ids': [r['point_id'] for r in s],
            'sparse_doc_ids': [r['doc_id'] for r in s], 'pool_doc_ids': [r['doc_id'] for r in result],
            'top_point_ids': [r['point_id'] for r in result[:K]]}


def score(row, relevance, expected):
    docs = row['pool_doc_ids']
    row.update(metrics=metrics(docs, relevance, K), pool_recall=metrics(docs, relevance, max(1, len(docs)))['recall'],
               frozen_top10_match=docs[:K] == expected)
    return row


def summary(rows):
    times = sorted(r['seconds'] for r in rows)
    return {'queries': len(rows), 'latency_seconds': {f'p{p}': times[math.ceil(len(times)*p/100)-1] for p in (50,95,99)},
            'serial_qps_from_sum_of_request_times': len(times)/sum(times),
            'metrics': {k: statistics.mean(r['metrics'][k] for r in rows) for k in rows[0]['metrics']},
            'mean_pool_recall': statistics.mean(r['pool_recall'] for r in rows),
            'frozen_top10_matches': sum(r['frozen_top10_match'] for r in rows)}


def run(client, dense_path, sparse_path, limit, rounds):
    cases, hashes, profile_hash, reference = profile_reference()
    dense, _, _ = load_vectors(dense_path)
    sparse = load_sparse(sparse_path, cases, hashes, profile_hash)
    measured, warmup = dense[:limit], dense[SIZE:]
    check_source(client)
    ref = reference_info(client)
    check_collection(client, QUANT, ref)
    all_rounds = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(rounds):
            results = {}
            order = variants() if i % 2 == 0 else list(reversed(variants()))
            for label, name, quant in order:
                print('ROUND', i+1, 'VARIANT', label, flush=True)
                for qid, _, vector in warmup:
                    one(client, pool, name, quant, vector, sparse[qid])
                before = telemetry(client, name)
                check_layout(before, SOURCE) if name == SOURCE else check_snapshot(before, name == QUANT)
                rows = []
                for qid, relevance, vector in measured:
                    row = one(client, pool, name, quant, vector, sparse[qid])
                    row['query_id'] = qid
                    rows.append(score(row, relevance, reference[qid]))
                after = telemetry(client, name)
                check_layout(after, SOURCE) if name == SOURCE else check_snapshot(after, name == QUANT)
                delta = checked_delta(before, after, 'unfiltered_plain' if name == SOURCE else 'unfiltered_hnsw', limit)
                results[label] = {'collection': name, 'quantization_params': quant, 'counter_delta': delta,
                                  'telemetry_before': before, 'telemetry_after': after, 'per_query': rows,
                                  'summary': summary(rows)}
            # Compare against the live baseline for each round as well as the saved one.
            baseline = results['plain_hybrid']['per_query']
            for label, result in results.items():
                rows = result['per_query']
                for a, b in zip(rows, baseline, strict=True):
                    if a['query_id'] != b['query_id']:
                        raise RuntimeError('Query order mismatch')
                    a['live_top10_match'] = a['pool_doc_ids'][:K] == b['pool_doc_ids'][:K]
                    a['live_sparse_doc_order_match'] = list(dict.fromkeys(a['sparse_doc_ids'])) == list(dict.fromkeys(b['sparse_doc_ids']))
                    a['live_top_point_match'] = a['top_point_ids'] == b['top_point_ids']
            all_rounds.append(results)
    check_source(client)
    check_collection(client, TARGET, ref)
    check_collection(client, QUANT, ref)
    if any(count(client,n) != EXPECTED for _,n,_ in variants()):
        raise RuntimeError('Collection count changed')
    combined = {}
    for label, _, _ in variants():
        rows = [r for rr in all_rounds for r in rr[label]['per_query']]
        combined[label] = dict(summary(rows), **{key+'es':sum(r[key] for r in rows) for key in
                              ('live_top10_match','live_sparse_doc_order_match','live_top_point_match')})
        print('COMBINED', label, json.dumps(combined[label]), flush=True)
    return {'dataset_sha256': hashes, 'profile_sha256': profile_hash, 'dense_query_sha256': file_hash(dense_path),
            'sparse_query_sha256': file_hash(sparse_path), 'platform': platform.platform(), 'rounds': rounds,
            'measured_queries': limit, 'measured_hybrid_requests': limit*rounds*3,
            'measured_branch_requests': limit*rounds*6, 'warmup_hybrid_requests': len(warmup)*rounds*3,
            'warmup_query_ids': [q for q,_,_ in warmup], 'results_by_round': all_rounds, 'combined': combined,
            'latency_scope': 'Parallel Qdrant HTTP requests, full payload decoding, weighted RRF; excludes embedding and FastAPI'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare','run'))
    p.add_argument('--dense', type=Path, default=DATA/'index_queries100.json')
    p.add_argument('--sparse', type=Path, default=DATA/'index_sparse_queries100.json')
    p.add_argument('--limit', type=int, default=100)
    p.add_argument('--rounds', type=int, choices=(1,2), default=1)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if not 1 <= a.limit <= SIZE:
        p.error('Limit must be 1 through 100')
    if a.action == 'prepare':
        if a.sparse.exists() or a.output is not None:
            p.error('Prepare requires a new --sparse path and no --output')
        prepare(a.sparse)
    else:
        if a.output is None or a.output.exists():
            p.error('Run requires a new --output filename')
        headers = {'api-key': os.environ['QDRANT_API_KEY']} if os.getenv('QDRANT_API_KEY') else {}
        with httpx.Client(base_url=BASE, headers=headers, timeout=120, trust_env=False) as client:
            report = run(client, a.dense, a.sparse, a.limit, a.rounds)
        write_new(a.output, report)
        print('TOTAL_MEASURED_HYBRID_REQUESTS', report['measured_hybrid_requests'], flush=True)
        print('TOTAL_MEASURED_BRANCH_REQUESTS', report['measured_branch_requests'], flush=True)


if __name__ == '__main__':
    main()
