"""Create an isolated INT8 index and benchmark it against float32 search."""
import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

import httpx

from .core import metrics
from .evaluate import file_hash
from .hnsw_benchmark import (load_vectors, layout, checked_delta, neighbor_recall,
                             summarize, write_new, DATA, SIZE)
from .index_experiment import (BASE, SOURCE, TARGET, EXPECTED, check_source,
                               check_target_config, request, info, count,
                               batches, comparable_point, telemetry)

QUANT = TARGET + '_int8'
QUANT_CONFIG = {'scalar': {'type': 'int8', 'quantile': 1.0, 'always_ram': False}}
DEPTH = 200
EF = 256


def check_collection(client, name, reference):
    current = info(client, name)
    cfg = current['config']
    expected = reference['config']
    if (current['status'] != 'green' or current['optimizer_status'] != 'ok'
            or count(client, name) != EXPECTED
            or any(cfg[k] != expected[k] for k in ('params', 'hnsw_config', 'optimizer_config'))
            or cfg['quantization_config'] != (QUANT_CONFIG if name == QUANT else None)
            or current['payload_schema'].get('doc_id', {}).get('data_type') != 'keyword'):
        raise RuntimeError(f'Unexpected collection configuration or readiness: {name}')
    return current


def check_snapshot(snapshot, quantized):
    # Empty appendable segments need not have a quantized HNSW index.
    segments = layout(snapshot)
    if tuple(sum(s[i] for s in segments) for i in range(3)) != (EXPECTED,) * 3:
        raise RuntimeError('Incomplete dense HNSW coverage')
    for segment in snapshot['segments']:
        if segment['info']['num_points']:
            cfg = segment['config']['vector_data']['dense']
            if (cfg['index']['type'] != 'hnsw' or cfg['quantization_config'] !=
                    (QUANT_CONFIG if quantized else None)):
                raise RuntimeError('Unexpected populated segment quantization configuration')


def reference_info(client):
    source = check_source(client)
    reference = info(client, TARGET)
    check_target_config(reference)
    if reference['config']['params'] != source['config']['params']:
        raise RuntimeError('Original and HNSW vector configurations differ')
    check_collection(client, TARGET, reference)
    check_snapshot(telemetry(client, TARGET), False)
    return reference


def create_body(reference):
    cfg = reference['config']
    p = cfg['params']
    return {'vectors': p['vectors'], 'sparse_vectors': p['sparse_vectors'],
            'shard_number': 1, 'replication_factor': 1, 'on_disk_payload': True,
            'hnsw_config': cfg['hnsw_config'],
            'optimizers_config': {'indexing_threshold': 128, 'default_segment_number': 2,
                                  'max_optimization_threads': 1},
            'quantization_config': QUANT_CONFIG}


def create(client, reference):
    names = {r['name'] for r in request(client, 'GET', '/collections')['collections']}
    if QUANT in names:
        raise RuntimeError(f'{QUANT} already exists; inspect before retrying')
    request(client, 'PUT', f'/collections/{QUANT}', json=create_body(reference))
    request(client, 'PUT', f'/collections/{QUANT}/index', params={'wait': 'true'},
            json={'field_name': 'doc_id', 'field_schema': 'keyword'})
    copied = 0
    start = time.perf_counter()
    # Copy from the verified float32 HNSW collection without embedding again.
    for batch in batches(client, TARGET):
        request(client, 'PUT', f'/collections/{QUANT}/points', params={'wait': 'true'},
                json={'points': [{k: p[k] for k in ('id', 'payload', 'vector')} for p in batch]})
        copied += len(batch)
        if copied % 1024 == 0 or copied == EXPECTED:
            print('COPIED_POINTS', copied, flush=True)
    return {'copied_points': copied, 'copy_seconds': time.perf_counter()-start}


def wait_ready(client, reference):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        d = info(client, QUANT)
        if d['status'] == 'red' or d['optimizer_status'] != 'ok':
            raise RuntimeError('INT8 optimizer failed')
        if d['status'] == 'green' and count(client, QUANT) == EXPECTED:
            d = check_collection(client, QUANT, reference)
            snap = telemetry(client, QUANT)
            check_snapshot(snap, True)
            return d, snap
        print('WAITING_FOR_OPTIMIZER', d['status'], flush=True)
        time.sleep(5)
    raise RuntimeError('INT8 collection did not become ready within 600 seconds')


def verify_copy(client):
    checked = 0
    for batch in batches(client, TARGET):
        result = request(client, 'POST', f'/collections/{QUANT}/points', json={
            'ids': [p['id'] for p in batch], 'with_payload': True, 'with_vector': True})
        by_id = {p['id']: p for p in result}
        if len(result) != len(batch) or any(p['id'] not in by_id or
                not comparable_point(p, by_id[p['id']]) for p in batch):
            raise RuntimeError('INT8 copy original vector or payload mismatch')
        checked += len(batch)
    if checked != EXPECTED or any(count(client, n) != EXPECTED for n in (SOURCE, TARGET, QUANT)):
        raise RuntimeError('Collection count mismatch')
    print('VERIFIED_POINTS', checked, flush=True)
    return checked


def variants():
    # Exact reference and quantization bypass use original float32 values.
    # The bypass still traverses the graph constructed on the INT8 collection.
    return [
        ('exact_int8_collection', QUANT, True, {'ignore': True}),
        ('float32_hnsw', TARGET, False, {'ignore': True}),
        ('int8_bypass', QUANT, False, {'ignore': True}),
        ('int8_no_rescore', QUANT, False, {'ignore': False, 'rescore': False, 'oversampling': 1.0}),
        ('int8_rescore_1x', QUANT, False, {'ignore': False, 'rescore': True, 'oversampling': 1.0}),
        ('int8_rescore_2x', QUANT, False, {'ignore': False, 'rescore': True, 'oversampling': 2.0}),
    ]


def search(client, name, vector, exact, quant_params):
    body = {'query': vector, 'using': 'dense', 'limit': DEPTH,
            'params': {'exact': exact, 'hnsw_ef': EF, 'quantization': quant_params},
            'with_payload': ['doc_id'], 'with_vector': False}
    start = time.perf_counter()
    hits = request(client, 'POST', f'/collections/{name}/points/query', json=body)['points']
    elapsed = time.perf_counter()-start
    ids, docs, scores = [], [], []
    for hit in hits:
        pid, doc, score = hit['id'], hit['payload']['doc_id'], hit['score']
        if (not isinstance(pid, str) or not pid or not isinstance(doc, str) or not doc
                or type(score) not in (float, int) or not math.isfinite(score)):
            raise RuntimeError('Invalid point identity, document ID or score')
        ids.append(pid); docs.append(doc); scores.append(score)
    if len(ids) != DEPTH or len(set(ids)) != DEPTH:
        raise RuntimeError('Unexpected search result count or duplicate point')
    return {'point_ids': ids, 'document_ids': docs, 'scores': scores, 'seconds': elapsed}


def run(client, vector_file, limit, rounds):
    rows, hashes, profile_hash = load_vectors(vector_file)
    measured, warmup = rows[:limit], rows[SIZE:]
    reference = reference_info(client)
    quant_info = check_collection(client, QUANT, reference)
    all_rounds = []
    for round_index in range(rounds):
        results = {}
        order = variants() if round_index % 2 == 0 else list(reversed(variants()))
        for label, name, exact, params in order:
            print('ROUND', round_index+1, 'VARIANT', label, flush=True)
            for _, _, vector in warmup:
                search(client, name, vector, exact, params)
            before = telemetry(client, name)
            check_snapshot(before, name == QUANT)
            details = []
            for qid, relevance, vector in measured:
                row = search(client, name, vector, exact, params)
                docs = list(dict.fromkeys(row['document_ids']))
                row.update(query_id=qid, unique_documents=len(docs), metrics=metrics(docs, relevance, 10),
                           pool_recall=metrics(docs, relevance, len(docs))['recall'])
                details.append(row)
            after = telemetry(client, name)
            check_snapshot(after, name == QUANT)
            delta = checked_delta(before, after, 'unfiltered_exact' if exact else 'unfiltered_hnsw', limit)
            print('SEARCH_COUNTER_DELTA', json.dumps(delta), flush=True)
            results[label] = {'collection': name, 'exact': exact, 'quantization_params': params,
                              'telemetry_before': before, 'telemetry_after': after,
                              'counter_delta': delta, 'per_query': details}
        exact_rows = results['exact_int8_collection']['per_query']
        for label, result in results.items():
            for row, ref in zip(result['per_query'], exact_rows, strict=True):
                if row['query_id'] != ref['query_id']:
                    raise RuntimeError('Reference query order mismatch')
                row['point_recall_vs_exact'] = neighbor_recall(row['point_ids'], ref['point_ids'])
                row['exact_order_match'] = row['point_ids'] == ref['point_ids']
            result['summary'] = summarize(result['per_query'])
            print('SUMMARY', round_index+1, label, json.dumps(result['summary']), flush=True)
        all_rounds.append(results)
    check_collection(client, TARGET, reference)
    check_collection(client, QUANT, reference)
    if count(client, SOURCE) != EXPECTED:
        raise RuntimeError('Original collection count changed')
    combined = {label: summarize([row for results in all_rounds for row in results[label]['per_query']])
                for label, *_ in variants()}
    for label, summary in combined.items():
        print('COMBINED', label, json.dumps(summary), flush=True)
    return {'dataset_sha256': hashes, 'profile_sha256': profile_hash,
            'query_vector_sha256': file_hash(vector_file), 'platform': platform.platform(),
            'depth': DEPTH, 'ef': EF, 'measured_queries': limit, 'rounds': rounds,
            'measured_requests': limit*len(variants())*rounds,
            'warmup_requests': len(warmup)*len(variants())*rounds,
            'warmup_query_ids': [r[0] for r in warmup], 'float_info': reference,
            'quant_info': quant_info, 'results_by_round': all_rounds, 'combined': combined,
            'latency_scope': 'Sequential Qdrant HTTP and JSON decoding; no embedding, hybrid fusion or FastAPI',
            'reference': 'Exact original-vector search on INT8 collection in each round'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('create', 'verify', 'run'))
    parser.add_argument('--vectors', type=Path, default=DATA/'index_queries100.json')
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--rounds', type=int, choices=(1, 2), default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.limit <= SIZE or args.output.exists():
        parser.error('Use limit 1 through 100 and a new report filename')
    headers = {'api-key': os.environ['QDRANT_API_KEY']} if os.getenv('QDRANT_API_KEY') else {}
    with httpx.Client(base_url=BASE, headers=headers, timeout=120, trust_env=False) as client:
        if args.action == 'run':
            report = run(client, args.vectors, args.limit, args.rounds)
        else:
            ref = reference_info(client)
            report = create(client, ref) if args.action == 'create' else {}
            target, snapshot = wait_ready(client, ref)
            report.update(action=args.action, float_info=ref, quant_info=target,
                          verified_points=verify_copy(client), telemetry=snapshot)
            print('INT8_SEGMENT_CONFIG_VERIFIED True', flush=True)
        write_new(args.output, report)
        if args.action == 'run':
            print('TOTAL_MEASURED_REQUESTS', report['measured_requests'], flush=True)


if __name__ == '__main__':
    main()
