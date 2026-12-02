"""Verify version-aware recovery on real SciFact documents in a new collection."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
from .config import Config, index_signature
from .core import point_id
from .index_experiment import BASE, SOURCE, EXPECTED
from .lifecycle_experiment import CORPUS, CORPUS_SHA256, select, shortened, FaultEngine, expect_failure
from .mutation_journal import Journal, TARGET
from .verify_title_index import hash_json

WORK = Path('data/scifact/lifecycle_v2')


def snapshot(engine, journal, expected, committed, partial=()):
    rows = journal.rows()
    if rows != expected:
        raise RuntimeError('Unexpected journal rows')
    points = {point_id(s['id'],p['chunk_no']):p for s in committed for p in s['parts']}
    for s,n in partial:
        points.update({point_id(s['id'],p['chunk_no']):p for p in s['parts'][:n]})
    actual = {}
    offset = None
    while True:
        page,next_offset = engine.db.scroll(collection_name=TARGET, limit=64, offset=offset, with_payload=True, with_vectors=True)
        for p in page:
            key = str(p.id)
            if key in actual or key not in points or p.payload != points[key]:
                raise RuntimeError('Unexpected or stale payload')
            if not isinstance(p.vector,dict) or set(p.vector) != {'dense','bm25'}:
                raise RuntimeError('Missing vectors')
            dense,sparse = p.vector['dense'],p.vector['bm25']
            if (len(dense)!=384 or not all(math.isfinite(x) for x in dense)
                or not math.isclose(sum(x*x for x in dense),1,rel_tol=1e-4,abs_tol=1e-4)
                or len(sparse.indices)!=len(sparse.values) or len(set(sparse.indices))!=len(sparse.indices)
                or not all(math.isfinite(x) for x in sparse.values)):
                raise RuntimeError('Invalid vectors')
            actual[key] = hash_json([p.payload,dense,sorted(zip(sparse.indices,sparse.values))])
        if next_offset is None: break
        if not page or next_offset == offset: raise RuntimeError('Scroll did not advance')
        offset = next_offset
    if actual.keys()!=points.keys() or engine.db.count(TARGET,exact=True).count!=len(points):
        raise RuntimeError('Missing or unexpected points')
    return {'rows':rows,'points':len(actual),'pending':sum(r['pending'] for r in rows.values()),'point_sha256':actual}


def scenario(engine, path, a,b,c):
    fault = FaultEngine(engine)
    journal = Journal(fault,path,create=True)
    edit = shortened(engine,a)
    expected,stages = {},[]
    def row(s,v,op='upsert',pending=0):
        expected[s['id']]={'version':v,'operation':op,'hash':s['hash'] if op=='upsert' else None,
                           'pending':pending,'chunks':0 if pending or op=='delete' else len(s['parts'])}
    def check(name,committed,partial=(),unchanged=()):
        snap=snapshot(engine,journal,expected,committed,partial)
        if unchanged:
            prev=stages[-1]['snapshot']['point_sha256']
            for s in unchanged:
                for p in s['parts']:
                    key=point_id(s['id'],p['chunk_no'])
                    if prev[key]!=snap['point_sha256'][key]: raise RuntimeError('Unaffected point changed')
        stages.append({'stage':name,'snapshot':snap})
        print('STAGE_PASS',name,'POINTS',snap['points'],'PENDING',snap['pending'],flush=True)
    def put(s,v,result='applied'):
        if journal.submit(s['id'],v,row=s['row'])!=result: raise RuntimeError('Unexpected mutation result')
    for s in (a,b,c): put(s,1); row(s,1)
    check('initial', [a,b,c])
    put(a,1,'replay'); check('same_revision_replay',[a,b,c],unchanged=[a,b,c])
    put(a,2,'unchanged'); row(a,2); check('new_revision_same_content',[a,b,c],unchanged=[a,b,c])
    put(edit,3); row(edit,3); check('shortened',[edit,b,c],unchanged=[b,c])
    fault.fail_after='upsert'
    expect_failure(lambda:put(a,4),'after acknowledged upsert')
    row(a,4,pending=1); check('pending_update',[b,c],[(a,2)],unchanged=[b,c])
    # Reopen the journal and recover from its durable content, not the source file.
    journal=Journal(fault,path)
    if journal.recover()!=1: raise RuntimeError('Update was not recovered')
    row(a,4); check('recovered_update',[a,b,c],unchanged=[b,c])
    put(edit,3,'stale'); check('stale_update_rejected',[a,b,c],unchanged=[a,b,c])
    fault.fail_after='delete'
    expect_failure(lambda:journal.submit(b['id'],2),'after acknowledged delete')
    row(b,2,'delete',1); check('pending_delete',[a,c],unchanged=[a,c])
    journal=Journal(fault,path)
    if journal.recover()!=1: raise RuntimeError('Deletion was not recovered')
    row(b,2,'delete'); check('recovered_delete',[a,c],unchanged=[a,c])
    put(b,1,'stale'); check('stale_resurrection_rejected',[a,c],unchanged=[a,c])
    if journal.submit(b['id'],2)!='replay' or journal.recover()!=0: raise RuntimeError('Expected no-op')
    check('delete_and_recovery_replay',[a,c],unchanged=[a,c])
    put(b,3); row(b,3); check('explicit_new_revision_restore',[a,b,c],unchanged=[a,c])
    if journal.submit(b['id'],4)!='applied': raise RuntimeError('Expected deletion')
    row(b,4,'delete'); check('final_delete',[a,c],unchanged=[a,c])
    return {'stages':stages,'documents':[{'id':s['id'],'hash':s['hash'],'chunks':len(s['parts'])} for s in (a,b,c)]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    from .engine import Engine
    with CORPUS.open('rb') as f: checksum=hashlib.file_digest(f,'sha256').hexdigest()
    if checksum!=CORPUS_SHA256: raise RuntimeError('Corpus checksum mismatch')
    cfg=Config(url=BASE,collection=TARGET,embedding='BAAI/bge-small-en-v1.5',revision=None,device='cpu',chunk_size=384,overlap=32,batch=2,embedding_input='chunk',shards=1,replicas=1)
    engine=Engine(cfg)
    try:
        if WORK.exists() or args.output.exists() or engine.db.collection_exists(TARGET):
            raise RuntimeError('Experiment state already exists; inspect before retrying')
        protected=[SOURCE,SOURCE+'_hnsw',SOURCE+'_hnsw_int8','rag_documents_lifecycle_v1']
        before={n:engine.db.count(n,exact=True).count for n in protected}
        if list(before.values()) != [EXPECTED,EXPECTED,EXPECTED,4]: raise RuntimeError('Protected collection count mismatch')
        a,b,c=select(engine,CORPUS); shortened(engine,a)
        WORK.mkdir(parents=True,exist_ok=False)
        engine.initialize(quantize=False)
        report=scenario(engine,WORK/'journal.sqlite',a,b,c)
        after={n:engine.db.count(n,exact=True).count for n in protected}
        if before!=after: raise RuntimeError('Protected collection count changed')
        report.update(collection=TARGET,config_signature=index_signature(cfg),corpus_sha256=checksum,protected_before=before,protected_after=after,
                      timestamp_ist=datetime.now(timezone(timedelta(hours=5,minutes=30))).isoformat(),scope='Single writer, controlled exceptions, reopened journal in same process; API stopped')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
        print('TOTAL_JOURNAL_STAGES',len(report['stages']),flush=True)
        print('FINAL_PENDING',report['stages'][-1]['snapshot']['pending'],flush=True)
        print('REPORT',args.output,flush=True)
    finally: engine.db.close()

if __name__=='__main__': main()
