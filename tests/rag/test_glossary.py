"""Chinese/English RF glossary: query expansion for the lexical leg."""

import pytest

from rf_copilot.rag.corpus import ROOT
from rf_copilot.rag.glossary import Glossary, GlossaryEntry, load_glossary


@pytest.fixture
def glossary() -> Glossary:
    return Glossary([
        GlossaryEntry(term='ACLR', expansion='Adjacent Channel Leakage Ratio',
                      zh_aliases=['邻道泄漏比', '邻道泄露比'], source='TR 21.905'),
        GlossaryEntry(term='MPR', expansion='Maximum Power Reduction',
                      zh_aliases=['最大功率回退'], source='TR 21.905'),
        GlossaryEntry(term='A-MPR', expansion='Additional Maximum Power Reduction',
                      zh_aliases=['附加最大功率回退'], source='TR 21.905'),
    ])


def test_zh_alias_expands_to_abbreviation_and_full_name(glossary):
    q = glossary.expand('邻道泄漏比的限值是多少')
    assert 'ACLR' in q.text and 'Adjacent Channel Leakage' in q.text and q.matched == ['ACLR']
    assert q.text.startswith('邻道泄漏比的限值是多少')


def test_expand_is_case_insensitive(glossary):
    assert glossary.expand('what is the aclr limit').matched == ['ACLR']


def test_abbreviation_inside_word_is_not_matched(glossary):
    assert glossary.expand('MPRS configuration').matched == []


def test_hyphenated_term_does_not_also_match_its_tail(glossary):
    assert glossary.expand('A-MPR for NS_04').matched == ['A-MPR']


def test_matches_are_ordered_and_deduplicated(glossary):
    assert glossary.expand('MPR vs ACLR, and mpr again').matched == ['MPR', 'ACLR']


def test_unknown_terms_leave_query_unchanged(glossary):
    q = glossary.expand('功率回退的要求')
    assert q.text == '功率回退的要求' and q.matched == []


def test_hash_changes_with_entries(glossary):
    other = Glossary(glossary.entries[:1])
    assert glossary.sha256 != other.sha256 and len(glossary.sha256) == 64


def test_shipped_glossary_loads_and_has_sources():
    g = load_glossary(ROOT / 'data/knowledge/glossary.jsonl')
    assert len(g.entries) >= 60 and all(e.source for e in g.entries)
    required = {'ACLR', 'EVM', 'SEM', 'MPR', 'A-MPR', 'IBE', 'SCS', 'RB', 'PC3', 'CBW', 'UE',
                'FR1', 'DFT-s-OFDM', 'CP-OFDM', 'PAPR'}
    assert required <= {e.term for e in g.entries}
    assert len({e.term.lower() for e in g.entries}) == len(g.entries)
