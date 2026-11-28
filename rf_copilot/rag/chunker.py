"""Turn a 3GPP docx into clause- and table-aware chunk drafts.

The drafts are reviewed by a person against the Word original before they become
``data/knowledge/local/standard_chunks.jsonl``; this tool never writes the reviewed file.

Rules (phase-three plan, decision 1):

* only clauses under the requested prefixes are kept (prefix match on whole components);
* paragraphs under one heading accumulate to about ``target_tokens``; consecutive parts
  share one sentence;
* a table is its own chunk carrying its caption, header row, units and any NOTE lines
  that follow it; an oversized table is split by rows, each part repeating the header;
* ``section`` holds the heading path, e.g. ``6.5.2.4 > 6.5.2.4.1 NR ACLR``;
* ``band`` and ``power_class`` are filled only when the heading or the table caption/header
  names exactly one value.

Usage::

    python -m rf_copilot.rag.chunker --docx data/raw/38101-1-<ver>.docx --document-id ts38101-1 \\
        --version 17.10.0 --release Rel-17 --source-url https://www.3gpp.org/DynaReport/38101-1.htm \\
        --clauses 6.2 6.4.2 6.5.2 --out data/knowledge/local/drafts/r17.jsonl
"""

import argparse
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .schemas import Chunk

_CLAUSE = re.compile(r'^\s*(\d+(?:\.\d+)*)\s+(.*)$', re.S)
_CAPTION = re.compile(r'^\s*Table\s+[\dA-Z][\w.\-]*', re.I)
_NOTE = re.compile(r'^\s*NOTE\s*\d*\s*:', re.I)
_SENTENCE = re.compile(r'(?<=[.;])\s+(?=[A-Z0-9(])')
_HEADING_STYLE = re.compile(r'^(?:Heading\s*|H)(\d)$', re.I)
_BAND = re.compile(r'\bn\d{1,3}[A-Z]?\b')
_POWER_CLASS = re.compile(r'\b(?:PC\s*|power class\s+)(\d(?:\.\d)?)\b', re.I)


@dataclass
class Block:
    kind: Literal['heading', 'paragraph', 'table']
    level: int = 0
    text: str = ''
    rows: list[list[str]] = field(default_factory=list)


def docx_blocks(path: Path) -> list[Block]:
    """Headings, paragraphs and tables in document order."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    blocks: list[Block] = []
    for element in document.element.body.iterchildren():
        tag = element.tag.rsplit('}', 1)[-1]
        if tag == 'p':
            paragraph = Paragraph(element, document)
            text = paragraph.text.strip()
            if not text:
                continue
            match = _HEADING_STYLE.match(paragraph.style.name if paragraph.style else '')
            if match:
                blocks.append(Block('heading', level=int(match.group(1)), text=text))
            else:
                blocks.append(Block('paragraph', text=text))
        elif tag == 'tbl':
            blocks.append(Block('table', rows=_table_rows(Table(element, document))))
    return blocks


def _table_rows(table) -> list[list[str]]:
    rows: list[list[str]] = []
    for row in table.rows:
        cells, seen = [], set()
        for cell in row.cells:  # merged cells repeat the same element
            if id(cell._tc) in seen:
                continue
            seen.add(id(cell._tc))
            cells.append(' '.join(cell.text.split()))
        if any(cells):
            rows.append(cells)
    return rows


@dataclass
class _Section:
    clause: str
    title: str
    path: str
    paragraphs: list[str] = field(default_factory=list)


def _wanted(clause: str, prefixes: Sequence[str]) -> bool:
    return any(clause == p or clause.startswith(p + '.') for p in prefixes)


def _single(pattern: re.Pattern, text: str, fmt: Callable[[str], str]) -> str | None:
    values = {fmt(m.group(1) if m.groups() else m.group(0)) for m in pattern.finditer(text)}
    return values.pop() if len(values) == 1 else None


def chunk_blocks(blocks: Sequence[Block], *, document_id: str, version: str, release: str,
                 source_url: str, clauses: Sequence[str], count_tokens: Callable[[str], int],
                 target_tokens: int = 250) -> list[Chunk]:
    release_no = re.sub(r'\D', '', release) or release
    chunks: list[Chunk] = []
    stack: list[tuple[int, str, str]] = []  # (level, clause, title)
    section: _Section | None = None
    counters: dict[tuple[str, str], int] = {}
    caption: str | None = None
    pending_table: tuple[_Section, str, list[list[str]]] | None = None
    table_notes: list[str] = []

    def next_id(clause: str, kind: str) -> str:
        counters[(clause, kind)] = counters.get((clause, kind), 0) + 1
        return f'{document_id}-r{release_no}-{clause}-{kind}{counters[(clause, kind)]}'

    def make(sec: _Section, text: str, is_table: bool, context: str) -> Chunk:
        return Chunk(id=next_id(sec.clause, 't' if is_table else 'p'), text=text,
                     document_id=document_id, version=version, kind='standard',
                     release=release, clause=sec.clause, section=sec.path,
                     source_url=source_url, is_table=is_table,
                     band=_single(_BAND, context, str),
                     power_class=_single(_POWER_CLASS, context, lambda v: f'PC{v}'))

    def flush_paragraphs(sec: _Section | None) -> None:
        if sec is None or not sec.paragraphs or not _wanted(sec.clause, clauses):
            return
        head = f'{sec.clause} {sec.title}'.strip()
        sentences = [s for p in sec.paragraphs for s in _SENTENCE.split(p) if s.strip()]
        current: list[str] = []
        for sentence in sentences:
            if current and count_tokens(' '.join(current + [sentence])) > target_tokens:
                chunks.append(make(sec, head + '\n' + ' '.join(current), False, head))
                current = [current[-1]]
            current.append(sentence)
        if current:
            chunks.append(make(sec, head + '\n' + ' '.join(current), False, head))
        sec.paragraphs.clear()

    def flush_table() -> None:
        nonlocal pending_table, table_notes
        if pending_table is None:
            return
        sec, title, rows = pending_table
        pending_table, notes, table_notes = None, table_notes, []
        if not _wanted(sec.clause, clauses) or not rows:
            return
        header, body = rows[0], rows[1:]
        head = '\n'.join([title, ' | '.join(header)]) if title else ' | '.join(header)
        tail = '\n'.join(notes)
        context = f'{sec.clause} {sec.title} {title} {" ".join(header)}'
        lines = [' | '.join(r) for r in body] or ['']
        parts: list[list[str]] = [[]]
        for line in lines:
            candidate = '\n'.join([head, *parts[-1], line, tail])
            if parts[-1] and count_tokens(candidate) > target_tokens:
                parts.append([])
            parts[-1].append(line)
        for part in parts:
            text = '\n'.join(x for x in [head, *part, tail] if x)
            chunks.append(make(sec, text, True, context))

    for block in blocks:
        if block.kind != 'paragraph' or not _NOTE.match(block.text):
            flush_table()
        if block.kind == 'heading':
            match = _CLAUSE.match(block.text)
            if not match:
                continue
            flush_paragraphs(section)
            clause, title = match.group(1), ' '.join(match.group(2).split())
            stack = [s for s in stack if s[0] < block.level] + [(block.level, clause, title)]
            path = ' > '.join([s[1] for s in stack[:-1] if clause.startswith(s[1] + '.')][-1:]
                              + [f'{clause} {title}'])
            section = _Section(clause, title, path)
            caption = None
        elif block.kind == 'paragraph':
            if section is None:
                continue
            if pending_table is not None and _NOTE.match(block.text):
                table_notes.append(block.text)
            elif _CAPTION.match(block.text):
                caption = block.text
            else:
                if caption:
                    section.paragraphs.append(caption)
                    caption = None
                section.paragraphs.append(block.text)
        elif block.kind == 'table' and section is not None:
            pending_table = (section, caption or '', block.rows)
            caption = None
    flush_table()
    flush_paragraphs(section)
    return chunks


def _tokenizer_counter(model_dir: Path) -> Callable[[str], int]:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def main(argv: list[str] | None = None) -> int:
    from .corpus import ROOT

    parser = argparse.ArgumentParser(prog='python -m rf_copilot.rag.chunker')
    parser.add_argument('--docx', type=Path, required=True)
    parser.add_argument('--document-id', required=True)
    parser.add_argument('--version', required=True)
    parser.add_argument('--release', required=True)
    parser.add_argument('--source-url', required=True)
    parser.add_argument('--clauses', nargs='+', required=True)
    parser.add_argument('--target-tokens', type=int, default=250)
    parser.add_argument('--tokenizer', type=Path, default=ROOT / 'models' / 'BAAI__bge-m3')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    chunks = chunk_blocks(docx_blocks(args.docx), document_id=args.document_id,
                          version=args.version, release=args.release,
                          source_url=args.source_url, clauses=args.clauses,
                          count_tokens=_tokenizer_counter(args.tokenizer),
                          target_tokens=args.target_tokens)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(''.join(c.model_dump_json(exclude_none=True) + '\n' for c in chunks),
                        encoding='utf-8')
    print(f'{len(chunks)} chunks ({sum(c.is_table for c in chunks)} tables) -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
