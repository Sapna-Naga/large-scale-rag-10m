
import pytest

from rag_system import quantization_benchmark as q


def reference():
    return {'config': {'params': {'vectors': {'dense': {'size': 384}}, 'sparse_vectors': {'bm25': {}}},
                       'hnsw_config': {'m': 16, 'ef_construct': 100}}}


def test_create_body():
    ref = reference()
    body = q.create_body(ref)
    assert body['quantization_config'] == {'scalar': {'type': 'int8', 'quantile': 1.0, 'always_ram': False}}
    assert body['vectors'] == ref['config']['params']['vectors']
    assert body['hnsw_config'] == ref['config']['hnsw_config']
    assert 'quantization_config' not in ref['config']


def test_existing_collection_protected(monkeypatch):
    calls = []
    def request(client, method, path, **kw):
        calls.append((method, path))
        return {'collections': [{'name': q.QUANT}]}
    monkeypatch.setattr(q, 'request', request)
    with pytest.raises(RuntimeError, match='already exists'):
        q.create(None, reference())
    assert calls == [('GET', '/collections')]


def snapshot(quant):
    return {'segments': [{'info': {'num_points': q.EXPECTED, 'vector_data': {'dense': {
        'num_vectors': q.EXPECTED, 'num_indexed_vectors': q.EXPECTED}}},
        'config': {'vector_data': {'dense': {'index': {'type': 'hnsw'},
                                              'quantization_config': quant}}}}]}


@pytest.mark.parametrize('quantized', [False, True])
def test_segment_config(quantized):
    q.check_snapshot(snapshot(q.QUANT_CONFIG if quantized else None), quantized)


def test_missing_quantization_rejected():
    with pytest.raises(RuntimeError, match='quantization'):
        q.check_snapshot(snapshot(None), True)


def test_incomplete_index_rejected():
    d = snapshot(q.QUANT_CONFIG)
    d['segments'][0]['info']['vector_data']['dense']['num_indexed_vectors'] -= 1
    with pytest.raises(RuntimeError, match='coverage'):
        q.check_snapshot(d, True)


def test_variants():
    variants = q.variants()
    assert len(variants) == len({v[0] for v in variants}) == 6
    assert variants[0][1:] == (q.QUANT, True, {'ignore': True})
    assert variants[1][1] == q.TARGET
    assert variants[-1][3] == {'ignore': False, 'rescore': True, 'oversampling': 2.0}


@pytest.mark.parametrize('failure', [None, 'duplicate', 'short', 'nan'])
def test_search_request(monkeypatch, failure):
    def request(client, method, path, **kw):
        assert method == 'POST' and path == f'/collections/{q.QUANT}/points/query'
        assert kw['json']['limit'] == 200
        assert kw['json']['params'] == {'exact': False, 'hnsw_ef': 256, 'quantization': {'ignore': False, 'rescore': False}}
        hits = [{'id': str(i), 'payload': {'doc_id': str(i)}, 'score': 0.5} for i in range(200)]
        if failure == 'duplicate': hits[-1]['id'] = hits[0]['id']
        if failure == 'short': hits.pop()
        if failure == 'nan': hits[0]['score'] = float('nan')
        return {'points': hits}
    monkeypatch.setattr(q, 'request', request)
    args = (None, q.QUANT, [0.0]*384, False, {'ignore': False, 'rescore': False})
    if failure:
        with pytest.raises(RuntimeError): q.search(*args)
    else:
        assert len(q.search(*args)['point_ids']) == 200


def test_run_round_order_and_totals(monkeypatch, tmp_path):
    # Small synthetic fixture for unit testing only, not benchmark evidence.
    vector_file = tmp_path / 'vectors.json'
    vector_file.write_text('{}')
    cases = [(str(i), {'0': 1}, [0.0]*384) for i in range(103)]
    monkeypatch.setattr(q, 'load_vectors', lambda p: (cases, {}, 'profile'))
    monkeypatch.setattr(q, 'reference_info', lambda c: {})
    monkeypatch.setattr(q, 'check_collection', lambda *a: {})
    monkeypatch.setattr(q, 'count', lambda *a: q.EXPECTED)
    monkeypatch.setattr(q, 'telemetry', lambda *a: {})
    monkeypatch.setattr(q, 'check_snapshot', lambda *a: None)
    monkeypatch.setattr(q, 'checked_delta', lambda *a: {a[2]: a[3]})
    def fake_search(*args):
        ids = [str(i) for i in range(200)]
        return {'point_ids': ids, 'document_ids': ids, 'scores': [0.5]*200, 'seconds': 0.01}
    monkeypatch.setattr(q, 'search', fake_search)
    result = q.run(None, vector_file, 2, 2)
    labels = [v[0] for v in q.variants()]
    assert list(result['results_by_round'][0]) == labels
    assert list(result['results_by_round'][1]) == labels[::-1]
    assert result['measured_requests'] == 24
    assert result['warmup_requests'] == 36
    assert all(s['queries'] == 4 and s['mean_point_overlap_with_exact'] == 1
               for s in result['combined'].values())
