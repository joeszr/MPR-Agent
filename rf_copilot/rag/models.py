"""Pinned model-weight download with per-file hash verification.

Weights are multi-gigabyte and never enter Git. ``download`` resolves every file at a fixed
commit, writes it to a temporary sibling, and only renames it into place when the SHA-256
matches the digest the registry reports for that commit: SHA-256 for LFS files (weights),
the git blob SHA-1 for small files stored directly in git (config.json, tokenizer files).
A truncated or tampered file is deleted and reported, never silently used.

Usage::

    python -m rf_copilot.rag.models download --target models
"""

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / 'data' / 'models' / 'manifest.json'
DEFAULT_TARGET = ROOT / 'models'
HF_API = 'https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true'
HF_FILE = 'https://huggingface.co/{repo}/resolve/{revision}/{path}'

_SHA1 = re.compile(r'^[0-9a-f]{40}$')
_CHUNK = 1 << 20


class ModelDownloadError(RuntimeError):
    """A download could not be verified and was abandoned."""


@dataclass(frozen=True)
class ModelSpec:
    """One repository pinned to one commit, with the files the project actually loads."""

    repo: str
    revision: str
    files: tuple[str, ...]

    def check(self) -> None:
        if not _SHA1.match(self.revision or ''):
            raise ModelDownloadError(
                f'{self.repo}: revision must be a fixed 40-character commit sha, '
                f'got {self.revision!r}; fill it in {DEFAULT_MANIFEST.name} before downloading')


def load_manifest(path: Path | str | None = None) -> list[ModelSpec]:
    """Read the pinned manifest; every entry must carry a commit, not a branch name."""
    target = Path(path) if path is not None else DEFAULT_MANIFEST
    payload = json.loads(target.read_text(encoding='utf-8'))
    specs = [ModelSpec(repo=item['repo'], revision=item.get('revision') or '',
                       files=tuple(item['files']))
             for item in payload.get('models', [])]
    if not specs:
        raise ModelDownloadError(f'{target} lists no models')
    return specs


def download(target: Path = DEFAULT_TARGET, manifest: Path | None = None,
             transport: httpx.BaseTransport | None = None,
             timeout_s: float = 60.0) -> None:
    """Fetch every manifest file into ``target``, verifying each digest before publishing it."""
    specs = load_manifest(manifest)
    for spec in specs:
        spec.check()
    destination = Path(target)
    destination.mkdir(parents=True, exist_ok=True)
    with httpx.Client(transport=transport, timeout=timeout_s, follow_redirects=True) as client:
        for spec in specs:
            tree = _tree(client, spec)
            folder = destination / spec.repo.replace('/', '__')
            folder.mkdir(parents=True, exist_ok=True)
            for name in spec.files:
                if name not in tree:
                    raise ModelDownloadError(f'{spec.repo}: {name} is not in the pinned commit')
                _fetch(client, spec, name, folder / name, tree[name])


Digest = tuple[str, str]  # (algorithm, hex digest): 'sha256' or 'git-blob-sha1'


def _tree(client: httpx.Client, spec: ModelSpec) -> dict[str, Digest | None]:
    response = client.get(HF_API.format(repo=spec.repo, revision=spec.revision))
    response.raise_for_status()
    entries = response.json()
    return {item['path']: _digest_of(item) for item in entries if item.get('type') == 'file'}


def _digest_of(item: dict) -> Digest | None:
    lfs = item.get('lfs') or {}
    if lfs.get('oid'):
        return ('sha256', lfs['oid'])
    if item.get('oid'):
        return ('git-blob-sha1', item['oid'])
    return None


def _hasher(algorithm: str, size: int | None):
    if algorithm == 'sha256':
        return hashlib.sha256()
    if size is None:
        raise ModelDownloadError('a git blob digest needs the file size')
    digest = hashlib.sha1()
    digest.update(f'blob {size}\0'.encode())
    return digest


def _fetch(client: httpx.Client, spec: ModelSpec, name: str, path: Path,
           expected: Digest | None) -> None:
    if not expected:
        raise ModelDownloadError(
            f'{spec.repo}: the registry reports no digest for {name}; refuse to trust it')
    algorithm, value = expected
    if path.exists() and _file_digest(path, algorithm) == value:
        return
    partial = path.with_suffix(path.suffix + '.part')
    try:
        with client.stream('GET', HF_FILE.format(repo=spec.repo, revision=spec.revision,
                                                 path=name)) as response:
            response.raise_for_status()
            payload = b''.join(response.iter_bytes(_CHUNK)) if algorithm != 'sha256' else None
            size = len(payload) if payload is not None else None
            digest = _hasher(algorithm, size)
            with partial.open('wb') as handle:
                if payload is not None:
                    digest.update(payload)
                    handle.write(payload)
                for block in (response.iter_bytes(_CHUNK) if payload is None else ()):
                    digest.update(block)
                    handle.write(block)
        actual = digest.hexdigest()
        if actual != value:
            raise ModelDownloadError(
                f'{spec.repo}/{name}: {algorithm} mismatch, expected {value}, got {actual}; '
                'the file was discarded')
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def _file_digest(path: Path, algorithm: str) -> str:
    digest = _hasher(algorithm, path.stat().st_size)
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(_CHUNK), b''):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='python -m rf_copilot.rag.models')
    parser.add_argument('command', choices=['download'])
    parser.add_argument('--target', type=Path, default=DEFAULT_TARGET)
    parser.add_argument('--manifest', type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        download(args.target, args.manifest)
    except (ModelDownloadError, httpx.HTTPError) as exc:
        print(f'download failed: {exc}', file=sys.stderr)
        return 1
    print(f'models verified in {args.target}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
