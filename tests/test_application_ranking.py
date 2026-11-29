"""Synthetic ranking fixtures; no private passages, annotations or model loading."""
from types import SimpleNamespace
import copy
import threading
import pytest
from krishisaarthi.ui.ranking import facets,prepare,rerank,WINDOW

@pytest.mark.parametrize('question,topic',[
 ('What row spacing should I use?','row spacing'),
 ('कतारों की दूरी कितनी होनी चाहिए?','row spacing'),
 ('line ki doori kitni rakhein?','row spacing'),
 ('बीज दर कितनी है?','seed rate'),
 ('beej kitna chahiye?','seed rate'),
 ('सिंचाई कब करनी चाहिए?','irrigation'),
 ('pehla paani kab dena chahiye?','irrigation'),
 ('When should spring maize be planted?','sowing time'),
 ('चने की बुवाई कब करनी चाहिए?','sowing time'),
 ('chana kab ugaana chahiye','sowing time'),
 ('कौन सी किस्म अच्छी है?','varieties'),
 ('mitti kaisi honi chahiye?','soil suitability'),
 ('cutting readiness and storage','storage'),
])
def test_topics_in_three_languages(question,topic):
 assert topic in facets(question)

@pytest.mark.parametrize('question',['soil without irrigation','sarson nahi toria','मिट्टी उपयुक्त नहीं है','unknown vocabulary'])
def test_uncertain_negated_or_unknown_queries_keep_plain_ranking(question):
 assert facets(question)==[]


def test_irrigation_after_sowing_not_mistaken_for_sowing_calendar():
 assert facets('When should wheat be watered after planting?')==['irrigation']
 assert facets('बुवाई के बाद पानी कब देना चाहिए?')==['irrigation']


def test_preserves_whole_query_numbers_units_and_conditions():
 q='If fixture A is present, use 42 cm?'
 t={'original_query':q,'search_query':q,'replacements':[]}
 assert prepare(t,False)['search_query']==q
 t['original_query']='पंजाब में बीज दर 42 kg से कम है?'
 t['search_query']=t['original_query']
 r=prepare(t)
 assert r['search_query'].startswith(t['original_query'])
 assert t['search_query']==t['original_query']
 assert '42 kg' in r['search_query']


def example(texts):
 hits=[SimpleNamespace(passage_id=str(i),rank=i+1,score=.9-i*.01) for i in range(len(texts))]
 passages={str(i):SimpleNamespace(text='SYNTHETIC '+t,domain_metadata={'topic':'row spacing and seed rate'}) for i,t in enumerate(texts)}
 return hits,passages


def test_body_required_headings_cannot_prove_requested_topic():
 hits,ps=example(['A fictional observation.', 'Rows spaced 42 cm apart in this invented experiment.'])
 before=copy.deepcopy(hits)
 ranked,matches=rerank(hits,ps,['row spacing'])
 assert ranked[0] is hits[1] and matches['0']==[]
 assert [(h.rank,h.score) for h in hits]==[(h.rank,h.score) for h in before]


def test_multi_part_preference_and_stable_dense_ties():
 hits,ps=example(['Seed rate for a fictional crop is 7 kg.', 'Rows spaced 42 cm apart; seed rate is 7 kg in this synthetic example.', 'Rows spaced 13 cm apart; seed rate is 8 kg in this synthetic example.'])
 ranked,_=rerank(hits,ps,['row spacing','seed rate'])
 assert [h.passage_id for h in ranked]==['1','2','0']


def test_irrigation_does_not_match_isolated_soil_or_spacing():
 hits,ps=example(['The soil observation is fictional.', 'The invented irrigation schedule was documented.'])
 ranked,_=rerank(hits,ps,['irrigation'])
 assert ranked[0].passage_id=='1'


def test_bounded_window_no_candidate_insertion_or_unknown_topics():
 hits,ps=example(['Unrelated fixture.']*WINDOW+['Rows spaced 42 cm apart.'])
 ranked,_=rerank(hits,ps,['row spacing'])
 assert ranked==hits
 assert rerank(hits,ps,[])[0]==hits
 with pytest.raises(ValueError):rerank(hits,ps,['invented topic'])


def test_application_opt_out_and_pilot_isolation(tmp_path):
 from test_application_collection import fixture,construct
 from krishisaarthi.ui.local import LocalRetrieval,ApplicationRetrieval
 from krishisaarthi.schemas import RetrievalResult
 d,plan=fixture(tmp_path);ps=construct([d],[],plan)
 # Pure synthetic service tests exercise ranking after crop filtering.
 ps[0].text='SYNTHETIC unrelated heading';ps[1].text='SYNTHETIC rows spaced 42 cm apart.'
 seen=[]
 class Retriever:
  _query_vectors={};token_lengths={}
  def search(self,q,k):
   seen.append(q.text)
   return [RetrievalResult(query_id=q.query_id,passage_id=p.passage_id,document_id=p.document_id,rank=i+1,score=.9-i*.1,evidence_span=p.evidence_span,retriever_id='synthetic') for i,p in enumerate(ps)]
 def service(cls):
  s=cls.__new__(cls);s.documents={d.document_id:d};s.passages={p.passage_id:p for p in ps};s.retriever=Retriever();s.lock=threading.Lock();s.collection_info={'crop_counts':{'barley':len(ps)}}
  return s
 q={'query':'कतारों की दूरी कितनी हो?','language':'hi','crop':'barley'}
 app=service(ApplicationRetrieval)
 r=app.search(q)
 assert r['results'][0]['passage_id']==ps[1].passage_id
 assert r['results'][0]['evidence_span']==ps[1].evidence_span.model_dump()
 assert r['results'][0]['ranking_diagnostics']['e5_rank']==2
 assert r['ranking']['enabled'] and 'Requested topics:' in seen[-1]
 assert app.search({**q,'rank_assistance':False})['results'][0]['passage_id']==ps[0].passage_id
 pilot=service(LocalRetrieval);r=pilot.search({**q,'rank_assistance':True})
 assert r['results'][0]['passage_id']==ps[0].passage_id and not r['ranking']['enabled']
 assert seen[-1]==q['query']


def test_invalid_option_rejected():
 from krishisaarthi.ui.server import validate_payload
 with pytest.raises(ValueError):validate_payload({'query':'synthetic','language':'hi','rank_assistance':'yes'})


def test_filters_applied_before_reranking_and_provenance_checked(tmp_path):
 from test_application_collection import fixture,construct
 from krishisaarthi.ui.local import ApplicationRetrieval
 from krishisaarthi.schemas import RetrievalResult
 d,plan=fixture(tmp_path);ps=construct([d],[],plan)
 ps[0].domain_metadata['crop']='wheat';ps[0].text='SYNTHETIC rows spaced 42 cm apart.'
 ps[1].text='SYNTHETIC unrelated barley note.'
 class Retriever:
  _query_vectors={};token_lengths={};bad=False
  def search(self,q,k):
   return [RetrievalResult(query_id=q.query_id,passage_id=p.passage_id,document_id='wrong' if self.bad else p.document_id,rank=i+1,score=.9-i*.1,evidence_span=p.evidence_span,retriever_id='synthetic') for i,p in enumerate(ps)]
 s=ApplicationRetrieval.__new__(ApplicationRetrieval);s.documents={d.document_id:d};s.passages={p.passage_id:p for p in ps};s.retriever=Retriever();s.lock=threading.Lock();s.collection_info={'crop_counts':{'wheat':1,'barley':len(ps)-1}}
 q={'query':'row spacing','language':'en','crop':'barley'}
 r=s.search(q)
 assert all(x['metadata']['crop']=='barley' for x in r['results'])
 assert ps[0].passage_id not in [x['passage_id'] for x in r['results']]
 s.retriever.bad=True
 with pytest.raises(ValueError,match='provenance'):s.search(q)

@pytest.mark.parametrize('q,topic',[
 ('How far apart should barley rows be?','row spacing'),
 ('spring makai kab boni chahiye?','sowing time'),
 ('क्या भुट्टों को सुखाना चाहिए?','cob drying'),
 ('bhutte sukhane chahiye?','cob drying'),
 ('Should the cobs be dried?','cob drying'),
])
def test_additional_wording(q,topic):
 assert topic in facets(q)


def test_incidental_irrigated_condition_not_irrigation_evidence():
 hits,ps=example(['Seed rate under irrigated conditions.', 'Irrigation differs between dry districts and other districts.'])
 ranked,matches=rerank(hits,ps,['irrigation'])
 assert ranked[0] is hits[1] and matches['0']==[]


def test_region_and_cultivation_conflicts_use_passage_scope():
 from krishisaarthi.ui.ranking import context_compatible
 hits,ps=example(['Seed rate fixture.']*4)
 for p,scope in zip(ps.values(),['Tamil Nadu; synthetic','Punjab; synthetic','Punjab; oats intercropping, not sole crop','Unknown scope']):
  p.domain_metadata['conditions_and_limitations']={'conditions':scope}
 assert not context_compatible(ps['0'],'पंजाब में बीज दर')
 assert context_compatible(ps['1'],'Punjab seed rate')
 assert context_compatible(ps['3'],'Punjab seed rate')
 assert not context_compatible(ps['2'],'Punjab sole crop seed rate')
 assert context_compatible(ps['0'],'Compare Punjab and Tamil Nadu')
 ranked,_=rerank(hits,ps,['seed rate'],'Punjab sole crop seed rate')
 assert [h.passage_id for h in ranked]==['1','3']
 assert rerank(hits,ps,['seed rate'])[0]==hits


def test_scope_filter_precedes_window_and_preserves_original_hits():
 hits,ps=example(['Seed rate fixture.']*(WINDOW+1))
 for p in list(ps.values())[:WINDOW]:p.domain_metadata['conditions_and_limitations']={'conditions':'Tamil Nadu synthetic'}
 ps[str(WINDOW)].domain_metadata['conditions_and_limitations']={'conditions':'Punjab synthetic'}
 ranked,_=rerank(hits,ps,['seed rate'],'Punjab seed rate')
 assert ranked==[hits[-1]] and len(hits)==WINDOW+1


def test_negative_geographic_disclaimer_not_positive_scope():
 from krishisaarthi.ui.ranking import context_compatible
 _,ps=example(['Synthetic.'])
 ps['0'].domain_metadata['conditions_and_limitations']={'conditions':'Uttar Pradesh; not Punjab-specific guidance.'}
 assert not context_compatible(ps['0'],'Punjab irrigation')
 ps['0'].domain_metadata['conditions_and_limitations']={'conditions':'Punjab; historical advisory.'}
 ps['0'].domain_metadata['topic']='Nursery and transplanting'
 assert not context_compatible(ps['0'],'sole crop seed rate')


def test_dry_husks_not_cob_drying_instruction():
 hits,ps=example(['Harvest when husks have dried. Shell ears later.', 'Harvesting: ears should preferably be dried before shelling.'])
 ranked,matches=rerank(hits,ps,['harvesting','cob drying'])
 assert 'cob drying' not in matches['0']
 assert 'cob drying' in matches['1']
 assert ranked[0] is hits[1]


def test_english_up_is_not_a_state_abbreviation():
 from krishisaarthi.ui.ranking import regions
 assert regions('When is earthing up done in Punjab?') == {'Punjab'}
 assert regions('UP irrigation') == {'Uttar Pradesh'}
 assert regions('up mein pani kab?') == {'Uttar Pradesh'}
 assert regions('Plants dry up before cutting') == set()


def test_literal_cultivar_code_matching_preserves_provenance():
 hits, ps = example(['The fictional ZX 19 matures early.', 'The fictional ZX-73 has a different trait.'])
 ranked,_ = rerank(hits,ps,[], 'Describe ZX 73')
 assert ranked == [hits[1],hits[0]]
 assert ranked[0].score == hits[1].score and ranked[0].rank == 2
 # Numeric quantities alone and explicitly negated names do not promote codes.
 assert rerank(hits,ps,[], 'What about 73 cm?')[0] == hits
 assert rerank(hits,ps,[], 'Not ZX 73')[0] == hits


@pytest.mark.parametrize('query,topic',[
 ('Weather during early growth and maturity', 'climate'),
 ('पकने के समय मौसम कैसा हो?', 'climate'),
 ('jau ki growth aur pakne pe mausam?', 'climate'),
 ('हाथ से निराई कब करनी है?', 'manual weeding'),
 ('haath se gudai kab?', 'manual weeding'),
 ('मिट्टी कब चढ़ानी चाहिए?', 'earthing up'),
 ('mitti kab chadhani hai?', 'earthing up'),
])
def test_general_management_topics(query,topic):
 assert topic in facets(query)
