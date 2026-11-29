import pytest
from krishisaarthi.evaluation.answer_metrics import evaluate_answers,exact_and_f1

def row(i=1,status='answer',answerable=True):
    return dict(query_id=str(i),arm='rag',language='en',status=status,answerable=answerable,
        answer='fictional blue samples' if status=='answer' else None,
        references=['fictional blue samples'] if answerable else [],
        review_provenance='human_verified',review_id='SYNTHETIC-REVIEW')

def test_failures_are_in_denominators():
    r=evaluate_answers([row(),row(2,'error'),row(3,'abstain',False),row(4,'uncertain',False)])['by_arm']['rag']
    assert r['qa_exact_match']==.5 and r['qa_token_f1']==.5
    assert r['answerability_accuracy_all_attempts']==.5
    assert r['answerability_accuracy_decided_only']==1 and r['decision_coverage']==.5
    assert r['generation_failures']==1 and r['uncertain']==1

def test_confusion_counts():
    r=evaluate_answers([row(),row(2,'answer',False),row(3,'abstain',False),row(4,'abstain')])['by_arm']['rag']
    assert set(r['answerability_confusion'].values())=={1}
    assert r['answerability_precision']==r['answerability_recall_decided_only']==r['answerability_f1_decided_only']==.5

def test_provisional_opt_in_and_label():
    r=row();r['review_provenance']='ai_provisional'
    with pytest.raises(ValueError):evaluate_answers([r])
    assert evaluate_answers([r],allow_provisional=True)['annotation_status']=='provisional_AI_assessed'

@pytest.mark.parametrize('key,value',[('review_provenance','pending'),('references',[]),('review_id',''),('answerable',None)])
def test_missing_review_fails(key,value):
    r=row();r[key]=value
    with pytest.raises(ValueError):evaluate_answers([r])

def test_duplicate_fails():
    with pytest.raises(ValueError):evaluate_answers([row(),row()])

def test_unicode_and_multiple_references():
    assert exact_and_f1('नीले नमूने',['नीले नमूने'])==(1.,1.)
    assert exact_and_f1('blue samples',['other wording','blue samples'])==(1.,1.)
    assert exact_and_f1('blue',['blue samples'])==(0.,2/3)


def test_hindi_vowel_marks_are_not_dropped():
    assert exact_and_f1('नीले',['नाले'])==(0.,0.)
