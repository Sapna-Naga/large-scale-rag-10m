"""Experimental versioned write journal. Use only the isolated v2 collection."""
from contextlib import closing, contextmanager
from itertools import islice
import sqlite3
from pathlib import Path

from .config import index_signature
from .core import document, digest
from .index_experiment import BASE

TARGET = 'rag_documents_lifecycle_v2'


class Journal:
    """Keep a durable mutation intent before any remote write.

    One writer; readers must not use this collection while a mutation is pending.
    The latest version is retained even for deleted documents.
    """
    def __init__(self, engine, path, *, create=False):
        self.engine, self.path = engine, Path(path)
        if engine.cfg.collection != TARGET or engine.cfg.url != BASE or engine.cfg.batch < 1:
            raise ValueError('Journal requires the isolated v2 collection')
        if not engine.db.collection_exists(TARGET):
            raise RuntimeError('Journal collection does not exist')
        if create:
            if engine.db.count(TARGET, exact=True).count != 0:
                raise RuntimeError('New journal requires an empty collection')
            # Exclusive creation prevents replacing a previous journal.
            with self.path.open('xb'):
                pass
            with closing(sqlite3.connect(self.path)) as db:
                db.execute('PRAGMA journal_mode=WAL')
                db.execute('PRAGMA synchronous=FULL')
                with db:
                    db.execute('CREATE TABLE settings (signature TEXT NOT NULL)')
                    db.execute('INSERT INTO settings VALUES (?)', (index_signature(engine.cfg),))
                    db.execute('''CREATE TABLE mutations (
                        id TEXT PRIMARY KEY, version INTEGER NOT NULL,
                        operation TEXT NOT NULL CHECK(operation IN ('upsert','delete')),
                        hash TEXT, title TEXT, text TEXT,
                        pending INTEGER NOT NULL CHECK(pending IN (0,1)),
                        chunks INTEGER NOT NULL CHECK(chunks>=0))''')
                    db.execute('CREATE INDEX mutations_hash ON mutations(hash)')
        with self.connection() as db:
            if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
                raise RuntimeError('Journal integrity check failed')

    @contextmanager
    def connection(self):
        # mode=rw refuses to create a missing journal during recovery.
        with closing(sqlite3.connect(self.path.resolve().as_uri()+'?mode=rw', uri=True, timeout=120)) as db:
            db.execute('PRAGMA synchronous=FULL')
            if db.execute('SELECT signature FROM settings').fetchall() != [(index_signature(self.engine.cfg),)]:
                raise ValueError('Journal configuration mismatch')
            with db:
                yield db

    def rows(self):
        with self.connection() as db:
            return {i: {'version': v, 'operation': o, 'hash': h, 'pending': p, 'chunks': n}
                    for i,v,o,h,p,n in db.execute('SELECT id,version,operation,hash,pending,chunks FROM mutations')}

    def submit(self, doc_id, version, *, row=None):
        """row=None means delete; source revisions must be monotonic per ID."""
        if not isinstance(doc_id,str) or not doc_id.strip() or type(version) is not int or not 1 <= version <= 2**63-1:
            raise ValueError('Invalid document ID or revision')
        op, h, title, text = 'delete', None, None, None
        if row is not None:
            i,title,text = document(row)
            if i != doc_id:
                raise ValueError('Document ID mismatch')
            op, h = 'upsert', digest(title,text)
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT 1 FROM mutations WHERE pending=1 LIMIT 1').fetchone():
                raise RuntimeError('Recover pending operation before submitting another')
            old = db.execute('SELECT version,operation,hash,chunks FROM mutations WHERE id=?',(doc_id,)).fetchone()
            if old:
                if version < old[0]:
                    return 'stale'
                if version == old[0]:
                    if (op,h) != old[1:3]:
                        raise ValueError('Conflicting operation at the same revision')
                    return 'replay'
            if op == 'upsert' and db.execute("SELECT 1 FROM mutations WHERE hash=? AND operation='upsert' AND id<>?",(h,doc_id)).fetchone():
                raise ValueError('Duplicate content belongs to another document')
            if old and (op,h) == old[1:3]:
                # A newer revision with identical content does not need re-embedding.
                db.execute('UPDATE mutations SET version=? WHERE id=?',(version,doc_id))
                return 'unchanged'
            db.execute('INSERT OR REPLACE INTO mutations VALUES (?,?,?,?,?,?,1,0)',(doc_id,version,op,h,title,text))
        # The pending intent is committed before entering the remote-write phase.
        self.recover()
        return 'applied'

    def recover(self):
        """Resume the saved intent; no original JSONL or manual ID is required."""
        with self.connection() as db:
            # Hold a local write lock while executing remote mutations. This is
            # not a distributed lock; direct Qdrant writers remain unsupported.
            db.execute('BEGIN IMMEDIATE')
            pending = db.execute('SELECT id,version,operation,hash,title,text FROM mutations WHERE pending=1').fetchall()
            if not pending:
                return 0
            if len(pending) != 1:
                raise RuntimeError('Expected at most one pending operation')
            i,v,op,h,title,text = pending[0]
            count = 0
            if op == 'upsert':
                if not isinstance(title,str) or not isinstance(text,str) or digest(title,text) != h:
                    raise RuntimeError('Pending content checksum mismatch')
                parts = iter(self.engine.make_chunks(i,title,text))
                first = list(islice(parts,self.engine.cfg.batch))
                if not first:
                    raise ValueError('No tokens in pending document')
                # Replay removes any partial previous write. This is not an
                # atomic replacement: the document may be temporarily absent.
                self.engine.delete(i)
                batch = first
                while batch:
                    self.engine.upsert(batch)
                    count += len(batch)
                    batch = list(islice(parts,self.engine.cfg.batch))
            elif op == 'delete':
                if any(x is not None for x in (h,title,text)):
                    raise RuntimeError('Invalid deletion intent')
                self.engine.delete(i)
            else:
                raise RuntimeError('Invalid operation')
            # Only clear the intent after every remote operation succeeds.
            db.execute('UPDATE mutations SET pending=0,chunks=?,title=NULL,text=NULL WHERE id=? AND version=?',(count,i,v))
            return 1
