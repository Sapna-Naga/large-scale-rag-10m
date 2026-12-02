"""Unit-test lifecycle checks with an in-memory double; not benchmark evidence."""
import json
from types import SimpleNamespace

import pytest

from rag_system.lifecycle_experiment import (TARGET, BASE, SOURCE, EXPECTED,
    FaultEngine, InjectedFailure, expected_state, expect_failure, preflight,
    run_scenario, select, snapshot, specimen)


class FakeEngine:
    def __init__(self):
        self.cfg = SimpleNamespace(collection=TARGET, url=BASE, embedding='test', revision=None,
                                   chunk_size=384, overlap=32, batch=2, embedding_input='chunk')
        self.db = self
        self.points = {}
        self.exists = False

    def make_chunks(self, doc_id, title, text):
        for i, start in enumerate(range(0, len(text), 220)):
            end = min(start+220, len(text))
            yield {'doc_id': doc_id, 'title': title, 'text': text[start:end],
                   'start': start, 'end': end, 'chunk_no': i}

    def upsert(self, rows):
        from rag_system.core import point_id
        for p in rows:
            key = point_id(p['doc_id'], p['chunk_no'])
            self.points[key] = SimpleNamespace(id=key, payload=dict(p), vector={
                'dense': [1.0]+[0.0]*383, 'bm25': SimpleNamespace(indices=[1], values=[1.0])})

    def delete(self, doc_id):
        self.points = {k:v for k,v in self.points.items() if v.payload['doc_id'] != doc_id}

    def count(self, name, exact=True):
        assert name in (SOURCE, TARGET)
        return SimpleNamespace(count=EXPECTED if name == SOURCE else len(self.points))

    def collection_exists(self, name):
        assert name == TARGET
        return self.exists

    def scroll(self, **kwargs):
        assert kwargs['collection_name'] == TARGET and kwargs['with_vectors']
        return list(self.points.values()), None


@pytest.fixture
def inputs():
    e = FakeEngine()
    docs = [specimen(e, {'id': i, 'title': 'fixture', 'text': t})
            for i,t in [('a','a'*700),('b','b'*120),('c','c'*110)]]
    return e, docs


def test_full_scenario(tmp_path, inputs):
    e, docs = inputs
    report = run_scenario(e, tmp_path, *docs)
    stages = report['stages']
    assert len(stages) == 10
    assert [s['snapshot']['points'] for s in stages] == [5,6,6,6,3,4,6,5,5,5]
    assert [s['snapshot']['pending_documents'] for s in stages] == [0,0,0,0,0,1,0,1,0,0]
    assert set(stages[-1]['snapshot']['checkpoint_rows']) == {'a','c'}


def test_select_from_source(tmp_path, inputs):
    e, docs = inputs
    path = tmp_path/'source.jsonl'
    path.write_text('\n'.join(json.dumps(s['row']) for s in reversed(docs)), encoding='utf-8')
    assert [s['id'] for s in select(e,path)] == ['a','c','b']


@pytest.mark.parametrize('blocker', ['work','output','collection','destination'])
def test_preflight_protection(tmp_path, inputs, blocker):
    e,_ = inputs
    work, output = tmp_path/'work', tmp_path/'output.json'
    preflight(e,work,output)
    if blocker == 'work': work.mkdir()
    elif blocker == 'output': output.touch()
    elif blocker == 'collection': e.exists = True
    else: e.cfg.collection = SOURCE
    with pytest.raises(RuntimeError): preflight(e,work,output)


def test_failure_must_be_expected():
    with pytest.raises(RuntimeError, match='not triggered'):
        expect_failure(lambda: None, 'after acknowledged delete')
    def actual_failure(): raise ValueError('real failure')
    with pytest.raises(ValueError, match='real failure'):
        expect_failure(actual_failure, 'after acknowledged delete')


@pytest.mark.parametrize('problem', ['payload','vector','missing','checkpoint'])
def test_snapshot_rejects_corruption(tmp_path, inputs, problem):
    from rag_system.ingest import ingest
    import sqlite3
    e, docs = inputs
    a = docs[0]
    path = tmp_path/'input.jsonl'
    path.write_text(json.dumps(a['row']),encoding='utf-8')
    state = tmp_path/'state.sqlite'
    ingest(e,path,state)
    rows, points = expected_state([a])
    snapshot(e,state,rows,points)
    key = next(iter(e.points))
    if problem == 'payload': e.points[key].payload['text'] = 'changed'
    elif problem == 'vector': e.points[key].vector['dense'] = [0.0]*384
    elif problem == 'missing': del e.points[key]
    else:
        with sqlite3.connect(state) as db: db.execute('UPDATE docs SET pending=1')
    with pytest.raises(RuntimeError): snapshot(e,state,rows,points)
