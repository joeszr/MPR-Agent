"""RF abbreviation glossary used to expand queries before lexical retrieval.

Entries carry only the abbreviation, its English expansion (both from TR 21.905) and
Chinese aliases written for this project; no definition text is copied, so the file can
be committed.  Expansion appends ``TERM Expansion`` for every match, which lets a Chinese
question ("邻道泄漏比的限值") reach English spec text through BM25.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

from pydantic import Field

from .schemas import Contract

# A term must not touch letters, digits or hyphens: "MPR" does not match in "MPRS" or "A-MPR".
_EDGE = r'A-Za-z0-9\-'


class GlossaryEntry(Contract):
    term: str = Field(min_length=1)
    expansion: str = Field(min_length=1)
    zh_aliases: list[str] = Field(default_factory=list)
    source: str = Field(min_length=1)


class ExpandedQuery(Contract):
    text: str
    matched: list[str] = Field(default_factory=list)


class Glossary:
    def __init__(self, entries: Sequence[GlossaryEntry]):
        self.entries = list(entries)
        self._patterns: list[tuple[re.Pattern, GlossaryEntry]] = []
        for entry in self.entries:
            self._patterns.append((re.compile(
                rf'(?<![{_EDGE}]){re.escape(entry.term)}(?![{_EDGE}])', re.I), entry))
            for alias in entry.zh_aliases:
                self._patterns.append((re.compile(re.escape(alias)), entry))

    @cached_property
    def sha256(self) -> str:
        canonical = json.dumps([e.model_dump() for e in self.entries], ensure_ascii=False,
                               sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(canonical.encode('utf-8')).hexdigest()

    def expand(self, query: str) -> ExpandedQuery:
        spans = sorted(((m.start(), m.end(), entry)
                        for pattern, entry in self._patterns
                        for m in pattern.finditer(query)),
                       key=lambda s: (s[0], -(s[1] - s[0])))
        matched: list[GlossaryEntry] = []
        covered_until = -1
        for start, end, entry in spans:
            if start < covered_until:  # inside a longer match ("最大功率回退" in "附加最大功率回退")
                continue
            covered_until = end
            if entry not in matched:
                matched.append(entry)
        if not matched:
            return ExpandedQuery(text=query)
        suffix = ' '.join(f'{e.term} {e.expansion}' for e in matched)
        return ExpandedQuery(text=f'{query} {suffix}', matched=[e.term for e in matched])


def load_glossary(path: Path) -> Glossary:
    entries = []
    for line_number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not raw.strip():
            continue
        try:
            entries.append(GlossaryEntry.model_validate(json.loads(raw)))
        except ValueError as exc:
            raise ValueError(f'{path}:{line_number}: invalid glossary entry: {exc}') from exc
    return Glossary(entries)
