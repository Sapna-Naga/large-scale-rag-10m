"""Exercise ingestion and recovery in an isolated collection using real SciFact text."""
import argparse
from contextlib import closing
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import time

from .config import Config, index_signature
from .core import document, digest, point_id, records
from .ingest import ingest, delete_document
from .index_experiment import BASE, SOURCE, EXPECTED
from .verify_title_index import hash_json

TARGET = 'rag_documents_lifecycle_v1'
WORK = Path('data/scifact/lifecycle_v1')
CORPUS = Path('data/scifact/corpus.jsonl')
CORPUS_SHA256 = 'a393a49ff5c447468f1dff507d351689f3bd0508f172d19f0994f119634b9852'


class InjectedFailure(RuntimeError):
    """A deliberate interruption after Qdrant acknowledges a mutation."""


class FaultEngine:
    def __init__(self, engine):
        self.engine = engine
        self.fail_after = None

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def upsert(self, rows):
        self.engine.upsert(rows)
        if self.fail_after == 'upsert':
            self.fail_after = None
            raise InjectedFailure('after acknowledged upsert')

    def delete(self, doc_id):
        self.engine.delete(doc_id)
        if self.fail_after == 'delete':
            self.fail_after = None
            raise InjectedFailure('after acknowledged delete')


def specimen(engine, row):
    doc_id, title, text = document(row)
    parts = list(engine.make_chunks(doc_id, title, text))
    if not parts:
        raise ValueError('Empty chunk list')
    for i, p in enumerate(parts):
        if (p['doc_id'] != doc_id or p['title'] != title or p['chunk_no'] != i
                or not 0 <= p['start'] < p['end'] <= len(text)
                or text[p['start']:p['end']] != p['text']):
            raise ValueError('Invalid chunk offsets or metadata')
    return {'row': {'id': doc_id, 'title': title, 'text': text},
            'id': doc_id, 'hash': digest(title, text), 'parts': parts}


def select(engine, source):
    """Choose one long and two single-chunk documents, in corpus order."""
    long = None
    short = []
    hashes = set()
    for row in records(source):
        s = specimen(engine, row)
        n = len(s['parts'])
        if s['hash'] in hashes:
            continue
        if n >= 3 and long is None:
            long = s
        elif n == 1 and len(short) < 2:
            short.append(s)
        else:
            continue
        hashes.add(s['hash'])
        if long and len(short) == 2:
            return long, *short
    raise RuntimeError('Could not select the required genuine documents')


def shortened(engine, original):
    # An explicitly controlled edit: a verbatim prefix, not a fabricated claim.
    row = dict(original['row'])
    row['text'] = row['text'][:200].strip()
    s = specimen(engine, row)
    if len(s['parts']) != 1 or s['hash'] == original['hash']:
        raise RuntimeError('Controlled edit must reduce the document to one chunk')
    return s


def write_input(work, name, specimens):
    path = work / (name + '.jsonl')
    with path.open('x', encoding='utf-8') as stream:
        for s in specimens:
            stream.write(json.dumps(s['row'], ensure_ascii=False) + '\n')
    return path


def expected_state(committed, pending=()):
    rows = {s['id']: (s['hash'], len(s['parts']), 0) for s in committed}
    points = {point_id(s['id'], p['chunk_no']): p for s in committed for p in s['parts']}
    # Pending entries specify the checkpoint's chunk count and the subset of
    # remote chunks that should exist at this particular failure boundary.
    for s, checkpoint_chunks, remote_chunks in pending:
        rows[s['id']] = (s['hash'], checkpoint_chunks, 1)
        points.update({point_id(s['id'], p['chunk_no']): p for p in s['parts'][:remote_chunks]})
    return rows, points


def snapshot(engine, state, expected_rows, expected_points):
    """Verify all checkpoint rows, point IDs, payloads and vector structure."""
    with closing(sqlite3.connect(state.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise RuntimeError('SQLite integrity check failed')
        if db.execute("SELECT value FROM settings WHERE key='index'").fetchone() != (index_signature(engine.cfg),):
            raise RuntimeError('Unexpected checkpoint signature')
        rows = {key: (h, n, p) for key, h, n, p in db.execute('SELECT id,hash,chunks,pending FROM docs')}
    if rows != expected_rows:
        raise RuntimeError('Checkpoint rows differ from expected lifecycle state')
    count = engine.db.count(TARGET, exact=True).count
    if count != len(expected_points):
        raise RuntimeError('Unexpected point count')
    actual = {}
    offset = None
    while True:
        points, next_offset = engine.db.scroll(collection_name=TARGET, limit=64, offset=offset,
                                               with_payload=True, with_vectors=True)
        for p in points:
            key = str(p.id)
            if key in actual or key not in expected_points or p.payload != expected_points[key]:
                raise RuntimeError('Unexpected, stale or mismatched point: ' + key)
            v = p.vector
            if not isinstance(v, dict) or set(v) != {'dense', 'bm25'}:
                raise RuntimeError('Missing vector')
            dense, sparse = v['dense'], v['bm25']
            indices, values = sparse.indices, sparse.values
            if (len(dense) != 384 or not all(math.isfinite(x) for x in dense)
                    or not math.isclose(sum(x*x for x in dense), 1.0, rel_tol=1e-4, abs_tol=1e-4)
                    or len(indices) != len(values) or len(set(indices)) != len(indices)
                    or any(not math.isfinite(x) for x in values)):
                raise RuntimeError('Invalid stored vector: ' + key)
            actual[key] = hash_json([p.payload, dense, sorted(zip(indices, values))])
        if next_offset is None:
            break
        if not points or next_offset == offset:
            raise RuntimeError('Scroll failed to advance')
        offset = next_offset
    if actual.keys() != expected_points.keys() or engine.db.count(TARGET, exact=True).count != count:
        raise RuntimeError('Missing points or collection changed during verification')
    return {'checkpoint_rows': rows, 'points': count,
            'pending_documents': sum(p != 0 for _, _, p in rows.values()),
            'point_sha256': actual}


def expect_failure(call, expected_message):
    try:
        call()
    except InjectedFailure as exc:
        if str(exc) != expected_message:
            raise
        print('EXPECTED_INJECTED_FAILURE', str(exc), flush=True)
    else:
        raise RuntimeError('Expected controlled failure was not triggered')


def run_scenario(engine, work, a, b, c):
    if engine.cfg.collection != TARGET or engine.cfg.batch != 2:
        raise ValueError('Lifecycle experiment requires its isolated collection and batch size 2')
    state = work / 'checkpoint.sqlite'
    if state.exists() or engine.db.count(TARGET, exact=True).count != 0:
        raise RuntimeError('Lifecycle scenario requires a new checkpoint and empty collection')
    edit = shortened(engine, a)
    duplicate = specimen(engine, dict(c['row'], id='lifecycle-duplicate-' + c['id']))
    if duplicate['hash'] != c['hash'] or duplicate['id'] in {a['id'], b['id'], c['id']}:
        raise RuntimeError('Invalid controlled duplicate')
    first = write_input(work, 'initial', [a, b])
    addition = write_input(work, 'addition', [c])
    duplicate_path = write_input(work, 'duplicate', [duplicate])
    updated = write_input(work, 'shortened', [edit])
    restore = write_input(work, 'restore', [a])
    fault = FaultEngine(engine)
    stages = []

    def check(name, committed, *, pending=(), stats=None, expected_stats=None, unchanged=()):
        if expected_stats is not None and any(stats[k] != v for k, v in expected_stats.items()):
            raise RuntimeError(f'{name}: unexpected ingestion statistics {stats}')
        rows, points = expected_state(committed, pending)
        snap = snapshot(engine, state, rows, points)
        if unchanged:
            previous = stages[-1]['snapshot']['point_sha256']
            for s in unchanged:
                for p in s['parts']:
                    key = point_id(s['id'], p['chunk_no'])
                    if previous.get(key) != snap['point_sha256'].get(key):
                        raise RuntimeError(f'{name}: unaffected point changed: {key}')
        stages.append({'stage': name, 'snapshot': snap, 'ingestion_stats': stats})
        print('STAGE_PASS', name, 'POINTS', snap['points'], 'PENDING', snap['pending_documents'], flush=True)

    check('initial_ingestion', [a, b], stats=ingest(fault, first, state), expected_stats={'indexed': 2, 'duplicate': 0})
    check('incremental_addition', [a, b, c], stats=ingest(fault, addition, state), expected_stats={'indexed': 1}, unchanged=[a, b])
    check('idempotent_replay', [a, b, c], stats=ingest(fault, first, state), expected_stats={'indexed': 0, 'unchanged': 2}, unchanged=[a, b, c])
    check('exact_duplicate_skipped', [a, b, c], stats=ingest(fault, duplicate_path, state), expected_stats={'indexed': 0, 'duplicate': 1}, unchanged=[a, b, c])
    check('update_removes_stale_chunks', [edit, b, c], stats=ingest(fault, updated, state), expected_stats={'indexed': 1, 'chunks': 1}, unchanged=[b, c])
    fault.fail_after = 'upsert'
    expect_failure(lambda: ingest(fault, restore, state), 'after acknowledged upsert')
    check('partial_update_detected', [b, c], pending=[(a, 0, 2)], unchanged=[b, c])
    check('update_recovered_by_replay', [a, b, c], stats=ingest(fault, restore, state), expected_stats={'indexed': 1, 'pending_documents': 0}, unchanged=[b, c])
    fault.fail_after = 'delete'
    expect_failure(lambda: delete_document(fault, state, b['id']), 'after acknowledged delete')
    check('interrupted_delete_detected', [a, c], pending=[(b, len(b['parts']), 0)], unchanged=[a, c])
    delete_document(fault, state, b['id'])
    check('delete_recovered_by_retry', [a, c], unchanged=[a, c])
    delete_document(fault, state, b['id'])
    check('idempotent_delete', [a, c], unchanged=[a, c])
    return {'documents': [{'id': s['id'], 'source_sha256': s['hash'], 'chunks': len(s['parts'])} for s in (a,b,c)],
            'controlled_edit': {'id': edit['id'], 'sha256': edit['hash'], 'chunks': 1, 'method': 'verbatim first 200 characters, stripped'},
            'controlled_duplicate_id': duplicate['id'], 'stages': stages}


def preflight(engine, work, output):
    if engine.cfg.collection != TARGET or engine.cfg.url != BASE:
        raise RuntimeError('Unexpected experiment destination')
    if work.exists() or output.exists() or engine.db.collection_exists(TARGET):
        raise RuntimeError('Experiment state, output or collection already exists; inspect before retrying')
    if engine.db.count(SOURCE, exact=True).count != EXPECTED:
        raise RuntimeError('Original collection count differs from baseline')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from .engine import Engine
    with CORPUS.open('rb') as f:
        actual_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual_hash != CORPUS_SHA256:
        raise RuntimeError('SciFact corpus checksum mismatch')
    # Do not inherit an experimental collection, batch size or embedding mode.
    cfg = Config(url=BASE, collection=TARGET, embedding='BAAI/bge-small-en-v1.5',
                  revision=None, device='cpu', chunk_size=384, overlap=32, batch=2,
                  embedding_input='chunk', shards=1, replicas=1)
    engine = Engine(cfg)
    try:
        preflight(engine, WORK, args.output)
        a,b,c = select(engine, CORPUS)
        # Confirm that the controlled edit works before any database mutation.
        shortened(engine, a)
        WORK.mkdir(parents=True, exist_ok=False)
        start = time.perf_counter()
        engine.initialize(quantize=False)
        report = run_scenario(engine, WORK, a,b,c)
        if engine.db.count(SOURCE, exact=True).count != EXPECTED:
            raise RuntimeError('Original collection count changed')
        report.update(timestamp_ist=datetime.now(timezone(timedelta(hours=5,minutes=30))).isoformat(),
                      collection=TARGET, corpus_sha256=actual_hash, config_signature=index_signature(cfg),
                      elapsed_seconds=time.perf_counter()-start, source_collection_count=EXPECTED,
                      scope='Real SciFact documents; controlled prefix edit and duplicate; exceptions after acknowledged writes; single writer; API stopped')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print('TOTAL_LIFECYCLE_STAGES', len(report['stages']), flush=True)
        print('FINAL_PENDING_DOCUMENTS', report['stages'][-1]['snapshot']['pending_documents'], flush=True)
        print('REPORT', args.output, flush=True)
    finally:
        engine.db.close()


if __name__ == '__main__':
    main()
