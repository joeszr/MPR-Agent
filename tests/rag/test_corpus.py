"""Local-only corpus contract: merging files, stable hashes, index versions, raw manifest."""

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from rf_copilot.rag.corpus import corpus_sha256, load_corpus, verify_manifest
from rf_copilot.rag.schemas import Chunk, IndexVersion


def note(chunk_id: str, text: str = 'ACLR limit is 31 dB') -> Chunk:
    return Chunk(id=chunk_id, text=text, document_id='doc', version='v1', kind='project_note')


def write_chunks(path: Path, chunks: list[Chunk]) -> Path:
    path.write_text(''.join(c.model_dump_json() + '\n' for c in chunks), encoding='utf-8')
    return path


def index_version(**overrides) -> IndexVersion:
    fields = dict(corpus_sha256='0' * 64, embedding_model='BAAI/bge-m3',
                  embedding_revision='3c06a359', dimension=1024,
                  reranker_model='BAAI/bge-reranker-v2-m3', reranker_revision='abc',
                  tokenizer_version='bge-m3@3c06a359', chunk_tokens=250)
    return IndexVersion(**{**fields, **overrides})


def write_manifest(directory: Path, raw: Path, sha256: str) -> Path:
    entry = {'path': raw.name, 'document_id': 'ts38101-1', 'version': '17.10.0',
             'release': 'Rel-17', 'sha256': sha256,
             'source_url': 'https://www.3gpp.org/DynaReport/38101-1.htm',
             'retrieved_on': date(2026, 11, 28).isoformat()}
    manifest = directory / 'manifest.jsonl'
    manifest.write_text(json.dumps(entry) + '\n', encoding='utf-8')
    return manifest


def test_missing_local_file_is_skipped(tmp_path):
    notes = write_chunks(tmp_path / 'notes.jsonl', [note('pn-1')])
    assert [c.id for c in load_corpus([notes, tmp_path / 'absent.jsonl'])] == ['pn-1']


def test_duplicate_ids_across_files_rejected(tmp_path):
    a = write_chunks(tmp_path / 'a.jsonl', [note('x')])
    b = write_chunks(tmp_path / 'b.jsonl', [note('x')])
    with pytest.raises(ValueError, match='duplicate'):
        load_corpus([a, b])


def test_corpus_hash_ignores_order():
    assert corpus_sha256([note('a'), note('b')]) == corpus_sha256([note('b'), note('a')])


def test_corpus_hash_changes_with_text():
    assert corpus_sha256([note('a')]) != corpus_sha256([note('a', text='EVM 3.5 %')])


def test_index_suffix_changes_with_any_field():
    base = index_version()
    assert base.suffix() != index_version(embedding_revision='other').suffix()
    assert base.suffix() != index_version(chunk_tokens=125).suffix()
    assert base.suffix() == index_version().suffix()
    assert len(base.suffix()) == 12


def test_manifest_rejects_changed_raw_file(tmp_path):
    raw = tmp_path / 'spec.docx'
    raw.write_bytes(b'v1')
    manifest = write_manifest(tmp_path, raw, sha256=hashlib.sha256(b'v0').hexdigest())
    with pytest.raises(ValueError, match='sha256'):
        verify_manifest(manifest, tmp_path)


def test_manifest_rejects_missing_raw_file(tmp_path):
    manifest = write_manifest(tmp_path, tmp_path / 'gone.docx', sha256='0' * 64)
    with pytest.raises(ValueError, match='missing'):
        verify_manifest(manifest, tmp_path)


def test_manifest_accepts_matching_file(tmp_path):
    raw = tmp_path / 'spec.docx'
    raw.write_bytes(b'v1')
    manifest = write_manifest(tmp_path, raw, sha256=hashlib.sha256(b'v1').hexdigest())
    assert [s.release for s in verify_manifest(manifest, tmp_path)] == ['Rel-17']


def test_retrieval_result_defaults_report_bm25_without_warnings():
    from rf_copilot.rag.schemas import RetrievalResult
    result = RetrievalResult(status='ok')
    assert result.mode == 'bm25' and result.warnings == []
