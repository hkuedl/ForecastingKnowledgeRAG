"""SQLite graph records; one transaction replaces one paper's initial subgraph."""
import json
from pathlib import Path
import sqlite3
from ..models import stable_id
from ..runtime.artifacts import atomic_write_text

DB_VERSION = 2


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


class GraphStore:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute('PRAGMA foreign_keys = ON')
        version = self.connection.execute('PRAGMA user_version').fetchone()[0]
        if version not in (0, 1, DB_VERSION):
            self.connection.close()
            raise ValueError(f'Unsupported graph database version: {version}')
        if version == 0:
            self.connection.executescript("""
                BEGIN;
                CREATE TABLE papers (
                    paper_id TEXT PRIMARY KEY,
                    source_sha256 TEXT NOT NULL,
                    extraction_version TEXT NOT NULL,
                    record_fingerprint TEXT NOT NULL,
                    data_json TEXT NOT NULL
                );
                CREATE TABLE nodes (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL CHECK(kind IN ('paper','raw','normalized')),
                    category TEXT CHECK(category IN ('Scenario','Challenge','Method','Technique')),
                    paper_id TEXT REFERENCES papers(paper_id) ON DELETE CASCADE,
                    data_json TEXT NOT NULL,
                    CHECK((kind='paper' AND category IS NULL AND paper_id IS NOT NULL)
                       OR (kind='raw' AND category IS NOT NULL AND paper_id IS NOT NULL)
                       OR (kind='normalized' AND category IS NOT NULL AND paper_id IS NULL))
                );
                CREATE TABLE edges (
                    id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    relation TEXT NOT NULL,
                    target_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL CHECK(kind IN ('domain','provenance','normalization')),
                    paper_id TEXT REFERENCES papers(paper_id) ON DELETE CASCADE,
                    data_json TEXT NOT NULL,
                    UNIQUE(source_id,relation,target_id)
                );
                CREATE INDEX nodes_paper ON nodes(paper_id);
                CREATE INDEX nodes_kind_category ON nodes(kind,category);
                CREATE INDEX edges_source ON edges(source_id);
                CREATE INDEX edges_target ON edges(target_id);
                CREATE INDEX edges_relation ON edges(relation);
                CREATE INDEX edges_paper ON edges(paper_id);
                PRAGMA user_version = 1;
                COMMIT;
            """)

        if self.connection.execute('PRAGMA user_version').fetchone()[0] == 1:
            self.connection.executescript("""
                BEGIN;
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
                    section_id TEXT NOT NULL,
                    data_json TEXT NOT NULL
                );
                CREATE INDEX chunks_paper ON chunks(paper_id);
                CREATE TABLE chunk_concept_links (
                    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                    concept_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    raw_concept_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
                    validation_status TEXT NOT NULL CHECK(validation_status IN ('located','candidate','verified')),
                    link_method TEXT NOT NULL CHECK(link_method IN ('source_span','quote','semantic','inherited')),
                    similarity REAL,
                    data_json TEXT NOT NULL,
                    PRIMARY KEY(chunk_id,concept_id,raw_concept_id)
                );
                CREATE INDEX links_concept ON chunk_concept_links(concept_id);
                CREATE INDEX links_raw ON chunk_concept_links(raw_concept_id);
                CREATE INDEX links_paper ON chunk_concept_links(paper_id);
                PRAGMA user_version = 2;
                COMMIT;
            """)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()

    def replace_paper(self, paper, concepts, relations, extraction_version, record_fingerprint):
        paper_id = paper['id']
        paper_node_id = stable_id('paper', paper_id)
        with self.connection:
            # Replacing raw nodes would invalidate existing normalized memberships.
            if self.connection.execute("SELECT 1 FROM nodes WHERE kind='normalized' LIMIT 1").fetchone():
                raise ValueError('Initial graph rebuild requires a run without normalized nodes')
            self.connection.execute('DELETE FROM papers WHERE paper_id=?', (paper_id,))
            self.connection.execute('INSERT INTO papers VALUES (?,?,?,?,?)',
                                    (paper_id, paper['source_sha256'], extraction_version,
                                     record_fingerprint, encode(paper)))
            self.connection.execute('INSERT INTO nodes VALUES (?,?,?,?,?)',
                                    (paper_node_id, 'paper', None, paper_id, encode(paper)))
            for concept in concepts:
                self.connection.execute('INSERT INTO nodes VALUES (?,?,?,?,?)',
                                        (concept['id'], 'raw', concept['category'], paper_id, encode(concept)))
            for concept in concepts:
                relation = {'id': stable_id('relation', concept['id'], 'reported_in', paper_node_id, paper_id),
                            'source_id': concept['id'], 'relation': 'reported_in',
                            'target_id': paper_node_id, 'kind': 'provenance',
                            'paper_id': paper_id, 'evidence': concept['evidence']}
                self._insert_edge(relation)
            for relation in relations:
                self._insert_edge(relation)
        return paper_node_id

    def replace_normalization(self, groups):
        raw = {node['id']: node['data'] for node in self.nodes('raw')}
        members, group_ids = [], set()
        for group in groups:
            if group['id'] in group_ids or not group['member_ids']:
                raise ValueError('Normalized groups require unique IDs and nonempty membership')
            group_ids.add(group['id'])
            if group['adjudication'] != ('singleton' if len(group['member_ids']) == 1 else 'equivalent'):
                raise ValueError('Normalized group status and membership disagree')
            for member in group['member_ids']:
                if member not in raw or raw[member]['category'] != group['category']:
                    raise ValueError('Normalized members must reference same-category raw nodes')
                members.append(member)
        if len(members) != len(set(members)) or set(members) != set(raw):
            raise ValueError('Every raw concept must belong to exactly one normalized group')
        with self.connection:
            self.connection.execute("DELETE FROM edges WHERE kind='normalization'")
            self.connection.execute("DELETE FROM nodes WHERE kind='normalized'")
            for group in groups:
                self.connection.execute('INSERT INTO nodes VALUES (?,?,?,?,?)',
                                        (group['id'], 'normalized', group['category'], None, encode(group)))
                for member in group['member_ids']:
                    for source, relation, target in [(member, 'normalized_as', group['id']),
                                                     (group['id'], 'has_instance', member)]:
                        self._insert_edge({'id': stable_id('relation', source, relation, target),
                                           'source_id': source, 'relation': relation, 'target_id': target,
                                           'kind': 'normalization', 'paper_id': raw[member]['paper_id'],
                                           'evidence': []})

    def replace_mapping(self, chunks, links):
        with self.connection:
            self.connection.execute('DELETE FROM chunk_concept_links')
            self.connection.execute('DELETE FROM chunks')
            for chunk in chunks:
                self.connection.execute('INSERT INTO chunks VALUES (?,?,?,?)',
                                        (chunk['id'], chunk['paper_id'], chunk['section_id'], encode(chunk)))
            for link in links:
                self.connection.execute('INSERT INTO chunk_concept_links VALUES (?,?,?,?,?,?,?,?)',
                                        (link['chunk_id'], link['concept_id'], link['raw_concept_id'],
                                         link['paper_id'], link['validation_status'], link['link_method'],
                                         link['similarity'], encode(link)))

    def links(self, *, chunk_ids=None, concept_ids=None, include_candidates=False):
        clauses, parameters = [], []
        for column, ids in [('chunk_id', chunk_ids), ('concept_id', concept_ids)]:
            if ids is not None:
                ids = list(ids)
                if not ids:
                    return []
                clauses.append(column + ' IN (' + ','.join('?' for _ in ids) + ')')
                parameters.extend(ids)
        if not include_candidates:
            clauses.append("validation_status IN ('located','verified')")
        query = 'SELECT data_json FROM chunk_concept_links'
        if clauses:
            query += ' WHERE ' + ' AND '.join(clauses)
        query += ' ORDER BY chunk_id,concept_id,raw_concept_id'
        return [json.loads(row[0]) for row in self.connection.execute(query, parameters)]

    def chunk_to_concepts(self, chunk_ids, *, include_candidates=False):
        return self.links(chunk_ids=chunk_ids, include_candidates=include_candidates)

    def concept_to_chunks(self, concept_ids, *, include_candidates=False):
        return self.links(concept_ids=concept_ids, include_candidates=include_candidates)

    def _insert_edge(self, relation):
        self.connection.execute('INSERT INTO edges VALUES (?,?,?,?,?,?,?)',
                                (relation['id'], relation['source_id'], relation['relation'],
                                 relation['target_id'], relation['kind'], relation['paper_id'], encode(relation)))

    def nodes(self, kind=None):
        query = 'SELECT * FROM nodes'
        parameters = ()
        if kind is not None:
            query += ' WHERE kind=?'
            parameters = (kind,)
        return [self._decode(row) for row in self.connection.execute(query + ' ORDER BY id', parameters)]

    def edges(self, kind=None):
        query = 'SELECT * FROM edges'
        parameters = ()
        if kind is not None:
            query += ' WHERE kind=?'
            parameters = (kind,)
        return [self._decode(row) for row in self.connection.execute(query + ' ORDER BY id', parameters)]

    @staticmethod
    def _decode(row):
        result = dict(row)
        result['data'] = json.loads(result.pop('data_json'))
        return result

    def summary(self):
        db = self.connection
        if db.execute('PRAGMA foreign_key_check').fetchone() is not None:
            raise ValueError('Graph contains dangling references')
        counts = lambda table, column: dict(db.execute(
            f'SELECT {column},COUNT(*) FROM {table} GROUP BY {column}').fetchall())
        return {'db_version': DB_VERSION,
                'papers': db.execute('SELECT COUNT(*) FROM papers').fetchone()[0],
                'nodes_by_kind': counts('nodes', 'kind'),
                'concepts_by_category': dict(db.execute(
                    "SELECT category,COUNT(*) FROM nodes WHERE kind='raw' GROUP BY category").fetchall()),
                'edges_by_kind': counts('edges', 'kind'),
                'edges_by_relation': counts('edges', 'relation'),
                'chunks': db.execute('SELECT COUNT(*) FROM chunks').fetchone()[0],
                'links_by_status': counts('chunk_concept_links', 'validation_status'),
                'foreign_keys_valid': True}

    def export(self, directory):
        directory = Path(directory)
        for name, rows in [('nodes', self.nodes()), ('edges', self.edges())]:
            atomic_write_text(directory / f'{name}.jsonl', ''.join(encode(row) + '\n' for row in rows))

        chunks = [self._decode(row) for row in self.connection.execute('SELECT * FROM chunks ORDER BY id')]
        atomic_write_text(directory / 'chunks.jsonl', ''.join(encode(row) + '\n' for row in chunks))
        atomic_write_text(directory / 'links.jsonl', ''.join(encode(row) + '\n' for row in self.links(include_candidates=True)))
