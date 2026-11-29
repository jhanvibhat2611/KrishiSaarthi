"""Synthetic checks; no experimental records or model inference."""
import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('saved_analysis',Path(__file__).resolve().parents[1]/'scripts/analyze_saved_rankings.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_confusion_and_failure_denominators():
 r=m.binary_metrics([True,True,False,False],[True,False,True,False])
 assert r['confusion']=={'TP':1,'FP':1,'TN':1,'FN':1}
 assert all(r[k]==.5 for k in ['accuracy','precision','recall','f1'])
 assert m.binary_metrics([False],[False])['precision']==0


def test_threshold_boundary_and_tie_policy():
 t,r=m.choose_threshold([.9,.7,.4,.1],[True,True,False,False])
 assert t==.7 and r['accuracy']==1
 # Same score prevents splitting identical predictions; fewer FP breaks accuracy tie.
 t,r=m.choose_threshold([0.,0.],[True,False])
 assert t>0 and r['confusion']=={'TP':0,'FP':0,'TN':1,'FN':1}


@pytest.mark.parametrize('scores', [[],[float('nan')],[float('inf')]])
def test_invalid_scores_fail(scores):
 with pytest.raises(ValueError):m.choose_threshold(scores,[True]*len(scores))


def test_standard_passage_metrics_do_not_require_all_targets():
 r=m.passage_metrics(['wrong','a','other'],['a','b'],3)
 assert r=={'precision_at_k':1/3,'hit_rate_at_k':1.,'passage_mrr_at_k':.5}
 assert m.passage_metrics(['a'],['a'],5)['precision_at_k']==.2
 assert m.passage_metrics(['wrong','a'],['a'],1)['hit_rate_at_k']==0


def test_duplicate_and_negative_targets_rejected():
 with pytest.raises(ValueError):m.passage_metrics(['a','a'],['a'],3)
 with pytest.raises(ValueError):m.passage_metrics(['a'],[],1)


def fixture():
 d={'groups':[],'queries':[],'candidate_evidence':{'e':{'passage_id':'p0'}}};rows=[]
 for i in range(120):
  positive=i<100;g=f'g{i}';qs={l:f'Synthetic {g} {l}' for l in m.LANGUAGES}
  d['groups'].append({'group_id':g,'queries':qs,'proposed_answerable':positive,'required_evidence_ids':['e'] if positive else []})
  for lang,q in qs.items():
   qid=g+'-'+lang;d['queries'].append({'query_id':qid,'group_id':g,'language':lang,'text':q})
   rows.append({'query_id':qid,'language':lang,'proposed_answerable':positive,'required_evidence_ids':['e'] if positive else [],'rankings':[{'passage_id':f'p{j}','rank':j+1,'score':(.9 if positive else .1)-j*.0001} for j in range(153)]})
 return d,{'dataset_sha256':'fixture','corpus_fingerprint':'fixture'},{'fixture':{'dataset_sha256':'fixture','corpus_fingerprint':'fixture','per_query':rows}}


def test_all_queries_in_detector_negatives_excluded_from_standard_metrics():
 d,manifest,runs=fixture();result,export=m.analyze(d,manifest,runs);r=result['methods']['fixture']
 assert r['answerability']['overall']['n']==360
 assert r['standard_metrics']['all']['included']==300 and r['standard_metrics']['all']['excluded_unanswerable']==60
 assert r['answerability']['per_language']['hi']['n']==120
 assert r['threshold']==.9
 assert all(set(e)=={'query_id','language','query_text','answerable','target_passage_ids'} for e in export)
 assert all(e['target_passage_ids']==[] for e in export if not e['answerable'])


def test_missing_rankings_or_changed_binding_fails():
 d,manifest,runs=fixture();runs['fixture']['dataset_sha256']='altered'
 with pytest.raises(ValueError,match='fingerprint'):m.analyze(d,manifest,runs)
