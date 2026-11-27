"""Model download: pinned revisions only, and every byte is verified before use."""

import hashlib
import json

import httpx
import pytest

from rf_copilot.rag.models import ModelDownloadError, download

REVISION = 'a' * 40
WEIGHTS = b'pretend-weights'


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _git_blob_sha1(payload: bytes) -> str:
    return hashlib.sha1(b'blob %d\0' % len(payload) + payload).hexdigest()


def _manifest(tmp_path, *, revision: str = REVISION, files=('config.json', 'weights.bin')):
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps({'models': [
        {'repo': 'BAAI/bge-m3', 'revision': revision, 'files': list(files)}]}), encoding='utf-8')
    return path


def _transport(payload: bytes = WEIGHTS, digest: str | None = None, calls: list | None = None):
    sha = digest if digest is not None else _sha(payload)

    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(str(request.url))
        if '/api/models/' in str(request.url):
            return httpx.Response(200, json=[
                # Small files live in git, not LFS: the registry gives only the blob sha1.
                {'type': 'file', 'path': 'config.json', 'size': len(payload),
                 'oid': _git_blob_sha1(payload)},
                {'type': 'file', 'path': 'weights.bin', 'size': len(payload),
                 'lfs': {'oid': sha}},
            ])
        return httpx.Response(200, content=payload)

    return httpx.MockTransport(handler)


def test_download_writes_verified_files(tmp_path):
    target = tmp_path / 'models'
    download(target, _manifest(tmp_path), transport=_transport())
    folder = target / 'BAAI__bge-m3'
    assert (folder / 'weights.bin').read_bytes() == WEIGHTS
    assert sorted(item.name for item in folder.iterdir()) == ['config.json', 'weights.bin']


def test_hash_mismatch_is_rejected_and_discarded(tmp_path):
    target = tmp_path / 'models'
    with pytest.raises(ModelDownloadError, match='sha256 mismatch'):
        download(target, _manifest(tmp_path), transport=_transport(digest='b' * 64))
    folder = target / 'BAAI__bge-m3'
    assert not (folder / 'weights.bin').exists()
    assert not list(folder.glob('*.part'))


def test_branch_revision_is_refused_before_any_request(tmp_path):
    calls: list[str] = []
    with pytest.raises(ModelDownloadError, match='fixed 40-character commit sha'):
        download(tmp_path / 'models', _manifest(tmp_path, revision='main'),
                 transport=_transport(calls=calls))
    assert calls == []


def test_missing_registry_digest_is_refused(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if '/api/models/' in str(request.url):
            return httpx.Response(200, json=[
                {'type': 'file', 'path': 'config.json', 'size': 1},
                {'type': 'file', 'path': 'weights.bin', 'size': 1}])
        return httpx.Response(200, content=WEIGHTS)

    with pytest.raises(ModelDownloadError, match='no digest'):
        download(tmp_path / 'models', _manifest(tmp_path),
                 transport=httpx.MockTransport(handler))


def test_second_run_skips_files_that_already_match(tmp_path):
    calls: list[str] = []
    manifest = _manifest(tmp_path)
    target = tmp_path / 'models'
    download(target, manifest, transport=_transport(calls=calls))
    first = len(calls)
    download(target, manifest, transport=_transport(calls=calls))
    assert len(calls) > first
    assert not any('/resolve/' in url for url in calls[first:])


def test_git_blob_digest_mismatch_is_rejected(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if '/api/models/' in str(request.url):
            return httpx.Response(200, json=[
                {'type': 'file', 'path': 'config.json', 'size': 3, 'oid': 'c' * 40},
                {'type': 'file', 'path': 'weights.bin', 'size': 3, 'lfs': {'oid': _sha(WEIGHTS)}}])
        return httpx.Response(200, content=WEIGHTS)

    with pytest.raises(ModelDownloadError, match='git-blob-sha1 mismatch'):
        download(tmp_path / 'models', _manifest(tmp_path), transport=httpx.MockTransport(handler))
    assert not (tmp_path / 'models' / 'BAAI__bge-m3' / 'config.json').exists()
