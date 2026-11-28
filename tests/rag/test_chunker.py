"""docx → clause- and table-aware chunks.  The fixture is a synthetic spec built on the fly;
no real 3GPP text is committed."""

from pathlib import Path

import pytest

docx = pytest.importorskip('docx')

from rf_copilot.rag.chunker import chunk_blocks, docx_blocks  # noqa: E402

SOURCE = 'https://www.3gpp.org/DynaReport/38101-1.htm'


def _heading(document, text: str, level: int) -> None:
    document.add_paragraph(text, style=f'Heading {level}')


def _build(path: Path, table_rows: int) -> Path:
    document = docx.Document()
    _heading(document, '6\tTransmitter characteristics', 1)
    _heading(document, '6.2\tTransmitter power', 2)
    document.add_paragraph('The UE maximum output power is defined for power class 3. '
                           'It applies to all bands.')
    _heading(document, '6.5\tOutput RF spectrum emissions', 2)
    _heading(document, '6.5.2\tOut-of-band emission', 3)
    _heading(document, '6.5.2.4\tAdjacent channel leakage ratio', 4)
    _heading(document, '6.5.2.4.1\tNR ACLR', 5)
    document.add_paragraph('NR ACLR is the ratio of the filtered mean power centred on the '
                           'assigned channel frequency to the filtered mean power centred on '
                           'an adjacent channel frequency. The requirement applies for PC3.')
    document.add_paragraph('Table 6.5.2.4.1-1: NR ACLR requirement')
    table = document.add_table(rows=1 + table_rows, cols=2)
    table.rows[0].cells[0].text = 'Channel bandwidth (MHz)'
    table.rows[0].cells[1].text = 'NR ACLR (dB)'
    for index in range(table_rows):
        table.rows[index + 1].cells[0].text = str(5 * (index + 1))
        table.rows[index + 1].cells[1].text = '30'
    document.add_paragraph('NOTE 1: The limit applies to power class 3.')
    _heading(document, '7\tReceiver characteristics', 1)
    _heading(document, '7.3\tReference sensitivity', 2)
    document.add_paragraph('The reference sensitivity power level is the minimum mean power.')
    document.save(path)
    return path


@pytest.fixture
def synthetic_docx(tmp_path) -> Path:
    return _build(tmp_path / 'spec.docx', table_rows=3)


@pytest.fixture
def synthetic_docx_long_table(tmp_path) -> Path:
    return _build(tmp_path / 'long.docx', table_rows=30)


def chunk(path: Path, clauses=('6', '7'), target_tokens: int = 250):
    return chunk_blocks(docx_blocks(path), document_id='ts38101-1', version='17.10.0',
                        release='Rel-17', source_url=SOURCE, clauses=list(clauses),
                        count_tokens=lambda s: len(s.split()), target_tokens=target_tokens)


def test_table_becomes_its_own_chunk_with_header(synthetic_docx):
    chunks = chunk(synthetic_docx, clauses=['6.5.2'])
    tables = [c for c in chunks if c.is_table]
    assert tables and all('Table 6.5.2.4.1-1' in c.text and 'dB' in c.text for c in tables)
    assert all('NOTE 1' in c.text for c in tables)
    assert not any('Table 6.5.2.4.1-1' in c.text for c in chunks if not c.is_table)


def test_long_table_repeats_header_on_every_part(synthetic_docx_long_table):
    parts = [c for c in chunk(synthetic_docx_long_table, clauses=['6.5.2'], target_tokens=40)
             if c.is_table]
    assert len(parts) > 1 and all(c.text.count('Channel bandwidth') == 1 for c in parts)
    assert len({c.id for c in parts}) == len(parts)


def test_only_requested_clauses_are_kept(synthetic_docx):
    chunks = chunk(synthetic_docx, clauses=['6.5.2'])
    assert {c.clause.split('.')[0] for c in chunks} == {'6'}
    assert all(c.clause.startswith('6.5.2') for c in chunks)


def test_clause_prefix_matches_whole_components(synthetic_docx):
    assert chunk(synthetic_docx, clauses=['6.5.2.4.10']) == []


def test_ids_are_stable_across_runs(synthetic_docx):
    assert [c.id for c in chunk(synthetic_docx)] == [c.id for c in chunk(synthetic_docx)]
    assert 'ts38101-1-r17-6.5.2.4.1-t1' in {c.id for c in chunk(synthetic_docx)}


def test_chunks_are_standard_with_source(synthetic_docx):
    assert all(c.kind == 'standard' and c.source_url and c.release == 'Rel-17'
               for c in chunk(synthetic_docx))


def test_section_holds_heading_path(synthetic_docx):
    table = next(c for c in chunk(synthetic_docx) if c.is_table)
    assert table.section == '6.5.2.4 > 6.5.2.4.1 NR ACLR'


def test_long_paragraphs_split_with_one_sentence_overlap(tmp_path):
    document = docx.Document()
    _heading(document, '6.2\tTransmitter power', 2)
    document.add_paragraph(' '.join(f'Sentence number {i} is here.' for i in range(12)))
    parts = chunk(document.save(tmp_path / 'p.docx') or tmp_path / 'p.docx', target_tokens=20)
    assert len(parts) > 1
    for first, second in zip(parts, parts[1:]):
        last_sentence = first.text.rstrip().rsplit('. ', 1)[-1]
        assert last_sentence.rstrip('.') in second.text


def test_power_class_only_filled_when_heading_says_so(synthetic_docx):
    by_clause = {c.clause: c for c in chunk(synthetic_docx)}
    assert by_clause['7.3'].power_class is None and by_clause['7.3'].band is None
