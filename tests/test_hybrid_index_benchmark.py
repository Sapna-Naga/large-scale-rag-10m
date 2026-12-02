"""Unit tests use small fixtures, not fabricated benchmark data."""
import pytest
from rag_system import hybrid_index_benchmark as h


@pytest.mark.parametrize('indices,values', [([1,1],[1.,2.]),([-1],[1.]),([1],[float('nan')]),([],[]),([1,2],[1.])])
def test_invalid_sparse_vector(indices, values):
    with pytest.raises(ValueError):
        h.sparse_vector(indices, values)


def test_sparse_vector():
    assert h.sparse_vector([0, 42], [1., 2.]) == {'indices':[0,42], 'values':[1.,2.]}


def test_fusion_and_representative():
    def hit(doc, point): return {'doc_id': doc, 'point_id': point, 'score': 1.}
    dense = [hit('a','a0'), hit('a','a1'), hit('b','b0')]
    sparse = [hit('b','b1'), hit('c','c0')]
    out = h.fused(dense, sparse)
    assert [x['doc_id'] for x in out] == ['b','a','c']
    assert out[0]['point_id'] == 'b0'
    assert len(out) == 3


@pytest.mark.parametrize('using', ['dense', 'bm25'])
def test_branch_request(monkeypatch, using):
    def request(client, method, path, **kw):
        body = kw['json']
        assert method == 'POST' and path.endswith('/points/query')
        assert body['using'] == using and body['with_payload'] is True and body['limit'] == 200
        if using == 'dense':
            assert body['params']['quantization']['oversampling'] == 2.0
        else:
            assert 'params' not in body
        return {'points':[{'id':str(i),'payload':{'doc_id':str(i),'text':'fixture'},'score':1.} for i in range(200 if using=='dense' else 2)]}
    monkeypatch.setattr(h, 'request', request)
    assert len(h.branch(None,h.QUANT,using,[],{'oversampling':2.0})) == (200 if using=='dense' else 2)


def test_reject_incomplete_dense(monkeypatch):
    monkeypatch.setattr(h,'request',lambda *a,**kw:{'points':[]})
    with pytest.raises(RuntimeError,match='Incomplete'):
        h.branch(None,h.SOURCE,'dense',[],{})


def test_round_order_and_counts(monkeypatch, tmp_path):
    path=tmp_path/'vectors.json'; path.write_text('{}')
    cases=[(str(i),'fixture',{'a':1}) for i in range(103)]
    dense=[(q,rel,[0.0]*384) for q,_,rel in cases]
    monkeypatch.setattr(h,'profile_reference',lambda:(cases,{},'profile',{q:['a'] for q,_,_ in cases}))
    monkeypatch.setattr(h,'load_vectors',lambda p:(dense,{},'profile'))
    monkeypatch.setattr(h,'load_sparse',lambda *a:{q:{} for q,_,_ in cases})
    for name in ('check_source','reference_info','check_collection','check_layout','check_snapshot','telemetry'):
        monkeypatch.setattr(h,name,lambda *a:{})
    monkeypatch.setattr(h,'count',lambda *a:h.EXPECTED)
    monkeypatch.setattr(h,'checked_delta',lambda *a:{a[2]:a[3]})
    monkeypatch.setattr(h,'one',lambda *a:{'seconds':.01,'pool_doc_ids':['a'],'top_point_ids':['p'],'sparse_doc_ids':['a']})
    report=h.run(None,path,path,2,2)
    labels=[v[0] for v in h.variants()]
    assert list(report['results_by_round'][0])==labels
    assert list(report['results_by_round'][1])==labels[::-1]
    assert report['measured_hybrid_requests']==12 and report['measured_branch_requests']==24
    assert report['warmup_hybrid_requests']==18
    assert report['combined'][labels[-1]]['live_top10_matches']==4
    assert report['combined'][labels[-1]]['metrics']['recall']==1
