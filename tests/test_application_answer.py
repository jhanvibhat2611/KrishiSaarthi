"""Synthetic-only application QA contracts."""
from types import SimpleNamespace
import pytest
from krishisaarthi.rag.application_answer import parse, prompt, ApplicationAnswer
from krishisaarthi.rag.handles import OutputFailure

S=[{'handle':'E1','text':'SYNTHETIC: There are 12 fictional blue samples.','scope':{}},
   {'handle':'E2','text':'SYNTHETIC: There are 7 fictional green samples.','scope':{}}]

def test_multisource_claim_and_numbers():
    x=parse('There are 12 blue and 7 green fictional samples. [E1][E2]','en',S)
    assert x['status']=='review_required' and x['claims'][0]['verification_status']=='unverified'
    assert x['claims'][0]['evidence_handles']==['E1','E2']

@pytest.mark.parametrize('raw,category',[
 ('Unknown samples. [E3]','invalid_citation'),('There are 99 samples. [E1]','unsupported_number'),
 ('Uncited claim','invalid_citation'),('A claim. [E1][E1]','invalid_citation'),
 ('A claim [e1]','invalid_citation'),('A claim. [E1]\nUncited conclusion.','invalid_citation'),
 ('','empty_output')])
def test_reject_without_repair(raw,category):
    with pytest.raises(OutputFailure) as exc:parse(raw,'en',S)
    assert exc.value.category==category

@pytest.mark.parametrize('language',['en','hi','hinglish'])
def test_abstention_is_explicit_localized(language):
    x=parse('INSUFFICIENT',language,S)
    assert x['answer'] is None and not x['claims'] and x['reason']


def test_wrong_script_rejected():
    with pytest.raises(OutputFailure,match='Hindi'):parse('There are 12 samples. [E1]','hi',S)
    assert parse('काल्पनिक नमूने १२ हैं। [E1]','hi',S)['status']=='review_required'


def test_prompt_input_isolation():
    x=prompt('Which samples?','hinglish',S)
    assert len(x)==2 and 'natural Romanized Hindi' in x[0]['content']
    assert 'gold' not in x[1]['content'] and 'reference_answer' not in x[1]['content']

class Retrieval:
    def __init__(self,document,passages):
        self.documents={document.document_id:document};self.passages={p.passage_id:p for p in passages}
        self.notices=[]
    def search(self,payload):
        return {'corpus_fingerprint':'synthetic','availability_notices':self.notices,'results':[
            {'document_id':p.document_id,'passage_id':p.passage_id,'text':p.text,'evidence_span':p.evidence_span.model_dump()}
            for p in self.passages.values()]}

class Decoder:
    def decode(self,messages,budget):
        assert budget==512
        return 'Synthetic source description. [E1]'


def test_real_source_resolution(document,passages):
    r=ApplicationAnswer(Retrieval(document,passages),Decoder()).answer({'query':'Synthetic?','language':'en'})['qa']
    assert r['status']=='review_required' and r['confidence'] is None
    c=r['citations'][0]
    assert c['provenance']['evidence_span']==passages[0].evidence_span.model_dump()
    assert c['text']==passages[0].text and r['factual_support']=='not_verified'


def test_generator_error_is_not_abstention(document,passages):
    class Broken:
        def decode(self,*a):raise RuntimeError('sensitive details not leaked')
    r=ApplicationAnswer(Retrieval(document,passages),Broken()).answer({'query':'Synthetic?','language':'en'})['qa']
    assert r['status']=='generation_error' and r['answer'] is None
    assert 'sensitive' not in str(r)


def test_live_request_never_calls_model(document,passages):
    class Never:
        def decode(self,*a):raise AssertionError('not called')
    retrieval=Retrieval(document,passages);retrieval.notices=[{'code':'live_prices'}]
    r=ApplicationAnswer(retrieval,Never()).answer({'query':'Live price?','language':'en'})['qa']
    assert r['status']=='insufficient_evidence' and not r['diagnostics']['generator_called']


def test_tampered_span_rejected(document,passages):
    retrieval=Retrieval(document,passages);original=retrieval.search
    def bad(payload):
        x=original(payload);x['results'][0]['text']='tampered';return x
    retrieval.search=bad
    with pytest.raises(ValueError,match='binding'):ApplicationAnswer(retrieval,Decoder()).answer({'query':'Synthetic?','language':'en'})


def test_hash_numbers_cannot_authorize_claim():
    sources=[{**S[0],'scope':{'source_hash':'99'}}]
    with pytest.raises(OutputFailure,match='Numeric'):parse('There are 99 samples. [E1]','en',sources)


def test_prompt_keeps_conditions_but_not_hashes():
    sources=[{**S[0],'scope':{'document':{'publication_date':'2020','content_sha256':'privatehash'},'passage':{'conditions_and_limitations':{'conditions':'SYNTHETIC wet setup only'}}},'provenance':{'canonical_offsets':[0,25]}}]
    p=prompt('Synthetic?','en',sources)[1]['content']
    assert 'wet setup only' in p and '2020' in p
    assert 'privatehash' not in p and 'canonical_offsets' not in p


def test_worker_busy_and_timeout_do_not_become_answers(tmp_path,monkeypatch):
    import subprocess
    from krishisaarthi.rag.application_worker import LocalDecoder
    python=tmp_path/'.venv-rag/bin/python';python.parent.mkdir(parents=True);python.touch()
    decoder=LocalDecoder(tmp_path)
    decoder.lock.acquire()
    with pytest.raises(OutputFailure) as e:decoder.decode([],512)
    assert e.value.category=='busy'
    decoder.lock.release()
    def timeout(*a,**k):raise subprocess.TimeoutExpired('synthetic',180)
    monkeypatch.setattr(subprocess,'run',timeout)
    with pytest.raises(OutputFailure) as e:decoder.decode([],512)
    assert e.value.category=='timeout' and not decoder.lock.locked()


def test_inline_claims_are_parsed_without_content_repair():
    raw='There are 12 blue samples. [E1] There are 7 green samples. [E2]'
    r=parse(raw,'en',S)
    assert [c['text'] for c in r['claims']]==['There are 12 blue samples.','There are 7 green samples.']
    assert [c['evidence_handles'] for c in r['claims']]==[['E1'],['E2']]


def test_uncited_trailing_or_malformed_content_rejected():
    for raw in ['There are 12 samples. [E1] Extra conclusion.', 'Wrong [E0] next claim. [E1]', 'Wrong [E1.0] next claim. [E1]']:
        with pytest.raises(OutputFailure):parse(raw,'en',S)


def test_unit_absence_is_a_necessary_condition_not_confidence(document,passages):
    from krishisaarthi.rag.application_answer import missing_requested_units
    assert missing_requested_units('How many RPM?',S)==['rotation_rate']
    assert missing_requested_units('How many RPM?',[{'text':'SYNTHETIC 50 revolutions per minute.'}])==[]
    class Never:
        def decode(self,*a):raise AssertionError('unit missing; do not invent')
    r=ApplicationAnswer(Retrieval(document,passages),Never()).answer({'query':'Synthetic speed in RPM?','language':'en'})['qa']
    assert not r['diagnostics']['generator_called']
    assert 'missing_requested_unit:rotation_rate' in r['restriction_codes']


def test_explicit_leading_refusal_never_exposes_unverified_explanation():
    r=parse('INSUFFICIENT. Unverified explanation. [E1]','en',S)
    assert r['status']=='insufficient_evidence' and r['answer'] is None and not r['claims']
    assert 'Unverified explanation' not in str(r)


def test_entirely_english_output_is_not_hinglish():
    with pytest.raises(OutputFailure,match='Romanized Hindi'):
        parse('There are 12 fictional samples. [E1]','hinglish',S)


@pytest.mark.parametrize('language',['hi','hinglish'])
def test_failed_language_readiness_does_not_masquerade_as_unanswerable(document,passages,language):
    class Never:
        def decode(self,*a):raise AssertionError('unreliable language not automatically generated')
    r=ApplicationAnswer(Retrieval(document,passages),Never()).answer({'query':'Synthetic?','language':language})['qa']
    assert r['status']=='generation_unavailable' and r['answerability']=='not_established'
    assert not r['diagnostics']['generator_called'] and r['answer'] is None


def test_busy_request_does_not_inherit_previous_generation_metrics(document, passages):
    class Busy:
        last_metrics = {'generated_tokens': 123, 'prompt_tokens': 456}
        def decode(self, *args):
            raise OutputFailure('busy', 'Another generation is running')
    result = ApplicationAnswer(Retrieval(document, passages), Busy()).answer(
        {'query': 'Synthetic?', 'language': 'en'})['qa']
    assert result['status'] == 'generation_error'
    assert result['failure_category'] == 'busy'
    assert result['diagnostics']['generator_called'] is False
    assert 'generated_tokens' not in result['diagnostics']
    assert 'prompt_tokens' not in result['diagnostics']
