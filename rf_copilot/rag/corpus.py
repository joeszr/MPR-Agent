"""The knowledge corpus: committed project notes plus spec chunks that stay on this machine.

3GPP specification text may not be redistributed without written permission, so the
spec chunks live under ``data/knowledge/local/`` (git- and docker-ignored) and the raw
documents under ``data/raw/``.  Only their metadata and hashes are committed, in
``data/raw/manifest.jsonl``.  A clean clone therefore loads the project notes alone.
"""

import hashlib
import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from pydantic import Field

from .schemas import Chunk, Contract

ROOT = Path(__file__).resolve().parents[2]
NOTES_PATH = ROOT / 'data' / 'knowledge' / 'chunks.jsonl'
STANDARD_PATH = ROOT / 'data' / 'knowledge' / 'local' / 'standard_chunks.jsonl'
DEFAULT_CORPUS_PATHS = (NOTES_PATH, STANDARD_PATH)


def load_chunks(path: Path) -> list[Chunk]:
    """Read one JSONL chunk file; blank lines and ``#`` comments are skipped."""
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        try:
            chunk = Chunk.model_validate(json.loads(line))
        except ValueError as exc:
            raise ValueError(f'{path}:{line_number}: invalid chunk: {exc}') from exc
        if chunk.id in seen:
            raise ValueError(f'{path}:{line_number}: duplicate chunk id {chunk.id!r}')
        seen.add(chunk.id)
        chunks.append(chunk)
    return chunks


def load_corpus(paths: Sequence[Path] = DEFAULT_CORPUS_PATHS) -> list[Chunk]:
    """Merge chunk files in order, skipping absent ones; ids must be unique across files."""
    merged: list[Chunk] = []
    origin: dict[str, Path] = {}
    for path in paths:
        if not path.exists():
            continue
        for chunk in load_chunks(path):
            if chunk.id in origin:
                raise ValueError(f'duplicate chunk id {chunk.id!r} in {origin[chunk.id]} and {path}')
            origin[chunk.id] = path
            merged.append(chunk)
    return merged


_IDENTITY_FIELDS = ('id', 'text', 'document_id', 'version', 'kind', 'release', 'clause',
                    'section', 'band', 'duplex', 'power_class', 'is_table')


def corpus_sha256(chunks: Sequence[Chunk]) -> str:
    """Order-independent fingerprint of everything that is embedded or filtered on.

    Computed from the fields themselves (not ``content_hash``), so an edited section path
    or clause number also produces a new index identity.
    """
    digest = hashlib.sha256()
    for chunk in sorted(chunks, key=lambda c: c.id):
        fields = {name: getattr(chunk, name) for name in _IDENTITY_FIELDS}
        digest.update(json.dumps(fields, ensure_ascii=False, sort_keys=True).encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


class RawSource(Contract):
    path: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    release: str = Field(min_length=1)
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    source_url: str = Field(min_length=1)
    retrieved_on: date


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(manifest: Path, raw_dir: Path) -> list[RawSource]:
    """Check every listed raw document exists under ``raw_dir`` with the recorded hash."""
    sources: list[RawSource] = []
    for line_number, raw in enumerate(manifest.read_text(encoding='utf-8').splitlines(), 1):
        if not raw.strip():
            continue
        source = RawSource.model_validate(json.loads(raw))
        target = raw_dir / source.path
        if not target.is_file():
            raise ValueError(f'{manifest}:{line_number}: raw file missing: {source.path}')
        actual = file_sha256(target)
        if actual != source.sha256:
            raise ValueError(f'{manifest}:{line_number}: sha256 mismatch for {source.path}: '
                             f'manifest {source.sha256[:12]}, file {actual[:12]}')
        sources.append(source)
    return sources
