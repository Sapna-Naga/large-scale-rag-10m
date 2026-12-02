"""Local journal tests; remote writes are represented by a test double."""
import sqlite3
from types import SimpleNamespace
import pytest
from rag_system.mutation_journal import Journal,TARGET
from rag_system.lifecycle_experiment import FaultEngine,InjectedFailure,specimen
from rag_system.journal_experiment import scenario
from test_lifecycle_experiment import FakeEngine

class JournalEngine(FakeEngine):
    def __init__(self):
        super().__init__()
        self.cfg.collection=TARGET
        self.exists=True
        self.calls=0
    def collection_exists(self,name):
        assert name==TARGET
        return self.exists
    def count(self,name,exact=True):
        assert name==TARGET
        return SimpleNamespace(count=len(self.points))
    def scroll(self,**kwargs):
        assert kwargs['collection_name']==TARGET and kwargs['with_vectors']
        return list(self.points.values()),None
    def upsert(self,rows):
        self.calls+=1
        super().upsert(rows)
    def delete(self,doc_id):
        self.calls+=1
        super().delete(doc_id)

@pytest.fixture
def setup(tmp_path):
    e=JournalEngine()
    p=tmp_path/'journal.sqlite'
    return e,p,{'id':'a','title':'test','text':'a'*700}

def test_scenario(setup):
    e,p,a=setup
    docs=[specimen(e,x) for x in (a,{'id':'b','text':'b'*100},{'id':'c','text':'c'*120})]
    r=scenario(e,p,*docs)
    assert len(r['stages'])==13
    assert [s['snapshot']['pending'] for s in r['stages']]==[0,0,0,0,1,0,0,1,0,0,0,0,0]
    final=r['stages'][-1]['snapshot']
    assert final['points']==5 and final['rows']['b']['operation']=='delete' and final['rows']['b']['version']==4

def test_noop_and_conflict(setup):
    e,p,a=setup
    j=Journal(e,p,create=True)
    assert j.submit('a',1,row=a)=='applied'
    calls=e.calls
    assert j.submit('a',1,row=a)=='replay'
    assert j.submit('a',2,row=a)=='unchanged'
    assert j.submit('a',1)=='stale'
    with pytest.raises(ValueError,match='Conflicting'): j.submit('a',2)
    with pytest.raises(ValueError,match='Duplicate'): j.submit('b',1,row=dict(a,id='b'))
    assert e.calls==calls
    assert j.rows()['a']['version']==2

@pytest.mark.parametrize('boundary',['upsert','delete'])
def test_recovery(setup,boundary):
    e,p,a=setup
    f=FaultEngine(e)
    j=Journal(f,p,create=True)
    if boundary=='delete': j.submit('a',1,row=a)
    f.fail_after=boundary
    with pytest.raises(InjectedFailure):
        j.submit('a',2,**({'row':a} if boundary=='upsert' else {}))
    assert j.rows()['a']['pending']==1
    with pytest.raises(RuntimeError,match='Recover pending'): j.submit('b',1)
    with sqlite3.connect(p) as db:
        op,title,text,pending=db.execute('SELECT operation,title,text,pending FROM mutations').fetchone()
        assert op==boundary and pending==1
        assert (title,text)==(('test',a['text']) if boundary=='upsert' else (None,None))
    recovered=Journal(e,p)
    assert recovered.recover()==1 and recovered.recover()==0
    assert len(e.points)==(4 if boundary=='upsert' else 0)
    assert recovered.rows()['a']['pending']==0
    with sqlite3.connect(p) as db: assert db.execute('SELECT title,text FROM mutations').fetchone()==(None,None)

def test_corrupt_intent(setup):
    e,p,a=setup
    f=FaultEngine(e); j=Journal(f,p,create=True); f.fail_after='upsert'
    with pytest.raises(InjectedFailure): j.submit('a',1,row=a)
    with sqlite3.connect(p) as db: db.execute("UPDATE mutations SET text='corrupted'")
    calls=e.calls
    with pytest.raises(RuntimeError,match='checksum'): Journal(e,p).recover()
    assert e.calls==calls

@pytest.mark.parametrize('version',[0,-1,True,2**63,1.5])
def test_invalid_revision(setup,version):
    e,p,a=setup; j=Journal(e,p,create=True)
    with pytest.raises(ValueError): j.submit('a',version,row=a)
    assert not j.rows() and not e.points

def test_protection(setup):
    e,p,a=setup
    with pytest.raises(sqlite3.OperationalError): Journal(e,p)
    assert not p.exists()
    j=Journal(e,p,create=True)
    with pytest.raises(FileExistsError): Journal(e,p,create=True)
    e.cfg.embedding='other'
    with pytest.raises(ValueError,match='configuration mismatch'): Journal(e,p)
    e.cfg.collection='rag_documents_v1'
    with pytest.raises(ValueError,match='isolated'): Journal(e,p)

def test_nonempty_collection_protected(setup):
    e,p,a=setup
    e.upsert(list(e.make_chunks('a','test',a['text'])))
    with pytest.raises(RuntimeError,match='empty'): Journal(e,p,create=True)
    assert not p.exists()


def test_failure_before_remote_write(setup):
    e,p,a=setup
    j=Journal(e,p,create=True)
    original=e.delete
    def unavailable(doc_id):
        raise ConnectionError('controlled failure before remote write')
    e.delete=unavailable
    with pytest.raises(ConnectionError): j.submit('a',1,row=a)
    assert not e.points and j.rows()['a']['pending']==1
    e.delete=original
    assert Journal(e,p).recover()==1 and len(e.points)==4


def test_failure_after_final_batch(setup):
    e,p,a=setup
    a=dict(a,text='short genuine-style unit-test fixture')
    f=FaultEngine(e); j=Journal(f,p,create=True); f.fail_after='upsert'
    with pytest.raises(InjectedFailure): j.submit('a',1,row=a)
    assert len(e.points)==1 and j.rows()['a']['pending']==1
    ids=set(e.points)
    assert Journal(e,p).recover()==1 and set(e.points)==ids
