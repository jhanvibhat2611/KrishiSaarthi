"""Synthetic-only checks of private review-sheet sampling; no source excerpts."""
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('review_sample', Path(__file__).resolve().parents[1]/'scripts/prepare_review_sample.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    d={'groups':[], 'queries':[], 'candidate_evidence':{}}
    for crop in ['a','b','c','d','e']:
        for i in range(8):
            gid=f'{crop}-{i}'; positive=i<6; ids=[f'{gid}-one',f'{gid}-two'] if positive else []
            qs={l:f'Synthetic question {gid} {l}' for l in module.LANGUAGES}
            d['groups'].append(dict(group_id=gid,crop=crop,proposed_answerable=positive,required_evidence_ids=ids,evidence_requirement='ALL',queries=qs))
            for l,text in qs.items():
                d['queries'].append(dict(query_id=f'{gid}-{l}',group_id=gid,crop=crop,language=l,text=text))
            for eid in ids:
                d['candidate_evidence'][eid]={'pages':[{'page_number':1}],'span':{'document_id':'synthetic','start_char':0,'end_char':4},'exact_text':'test'}
    return d


def test_balanced_deterministic_and_input_unchanged():
    import copy
    d=fixture(); before=copy.deepcopy(d)
    chosen=module.select_queries(d)
    assert len(chosen)==60
    assert chosen==module.select_queries(d)
    assert chosen!=module.select_queries(d,43)
    assert d==before
    assert sum(next(g for g in d['groups'] if g['group_id']==q['group_id'])['proposed_answerable'] for q in chosen)==45


def test_blank_verdicts_all_spans_and_negative_rows():
    d=fixture(); rows=module.make_rows(d,module.select_queries(d))
    assert all(list(r)==module.FIELDS and r['reviewer_verdict']==r['reviewer_notes']=='' for r in rows)
    assert sum(not r['candidate passage text'] for r in rows)==15
    assert all(r['candidate passage text'].count('ALL required')==2 for r in rows if r['candidate passage text'])


def test_missing_language_rejected():
    d=fixture(); chosen=module.select_queries(d)
    d['queries']=[q for q in d['queries'] if q['query_id']!=chosen[0]['query_id']]
    with pytest.raises(ValueError):module.select_queries(d)


def test_changed_question_rejected():
    d=fixture(); chosen=module.select_queries(d); chosen[0]['text']='changed'
    with pytest.raises(ValueError,match='Question/group'):module.make_rows(d,chosen)


def test_missing_evidence_rejected():
    d=fixture(); chosen=module.select_queries(d);d['candidate_evidence'].clear()
    with pytest.raises(KeyError):module.make_rows(d,chosen)
