"""Synthetic evidence only; private agricultural cards are never test fixtures."""
import hashlib
import json
import pytest
from krishisaarthi.rag.language_cards import LanguageCards
from krishisaarthi.rag.application_answer import ApplicationAnswer
from test_application_answer import Retrieval

@pytest.fixture
def cards(tmp_path, document, passages):
    p = passages[0]
    entry = {'scope_labels':dict.fromkeys(['en','hi','hinglish'],'SYNTHETIC. '), 'id':'synthetic', 'crop':'synthetic', 'questions':['Which samples?', 'कौन से नमूने?', 'kaunse samples hain'],
             'answers':{'en':'Fictional blue samples.', 'hi':'काल्पनिक नीले नमूने।', 'hinglish':'Kalpanik neele samples hain.'},
             'review_status':'pending_human_review', 'passage_id':p.passage_id,
             'evidence_span':p.evidence_span.model_dump(), 'text_sha256':hashlib.sha256(p.text.encode()).hexdigest()}
    path=tmp_path/'cards.json';path.write_text(json.dumps({'version':1,'entries':[entry]}))
    return LanguageCards(path)

@pytest.mark.parametrize('language,question', [('en','Which samples?'),('hi','कौन से नमूने?'),('hinglish','kaunse samples hain')])
def test_localized_card_no_generator(cards,document,passages,language,question):
    result=ApplicationAnswer(Retrieval(document,passages),None,language_cards=cards).answer({'query':question,'language':language})['qa']
    assert result['status']=='review_required'
    assert result['factual_support']=='not_verified'
    assert not result['diagnostics']['generator_called']
    assert result['citations'][0]['provenance']['passage_id']==passages[0].passage_id
    assert cards.entries[0]['answers'][language] in result['answer']

@pytest.mark.parametrize('question',['Which samples in Rajasthan?', 'Which samples and how much?', 'Which samples are not blue?', 'Which samples 20 kg?'])
def test_unmatched_constraints_never_generalized(cards,document,passages,question):
    result=ApplicationAnswer(Retrieval(document,passages),None,language_cards=cards).answer({'query':question,'language':'en'})['qa']
    assert result['status']=='insufficient_evidence' and result['answer'] is None


def test_missing_retrieved_source(cards):
    assert cards.answer('Which samples?','hi',[])['status']=='insufficient_evidence'


def test_card_source_tampering_rejected(cards,document,passages):
    cards.entries[0]['text_sha256']='altered'
    with pytest.raises(ValueError,match='fingerprint'):
        ApplicationAnswer(Retrieval(document,passages),None,language_cards=cards).answer({'query':'Which samples?','language':'en'})

from krishisaarthi.rag.card_matching import match

GRAMMAR_ENTRIES=[{'id':crop+'-'+topic,'crop':crop,'topic':topic}
    for crop in ['wheat','barley','maize','chickpea','mustard']
    for topic in ['sowing','soil','irrigation','harvest','storage','climate','seed_rate','plant_spacing','earthing']]

@pytest.mark.parametrize('question,crop,topic',[
 ('When is barley watered?','barley','irrigation'),
 ('What kind of soil does barley need?','barley','soil'),
 ('गेहूं की सिंचाई कब करें?','wheat','irrigation'),
 ('chana ko pani kab dena chahiye','chickpea','irrigation'),
 ('sarso ki katai kab karein','mustard','harvest'),
 ('spring makai kab ugaaye','maize','sowing'),
 ('How much seed for chickpea per acre?','chickpea','seed_rate'),
 ('जौ के लिए कितना बीज चाहिए?','barley','seed_rate'),
 ('How far between plants for spring maize?','maize','plant_spacing'),
 ('When to earth up spring maize?','maize','earthing'),
 ('गेहूँ का भंडारण कैसे करें?','wheat','storage'),
])
def test_controlled_paraphrases(question,crop,topic):
    result=match(question,GRAMMAR_ENTRIES,crop)
    assert [e['id'] for e in result]==[crop+'-'+topic]

@pytest.mark.parametrize('question',[
 'When should wheat be planted in Rajasthan?',
 'When should wheat not be planted?',
 'When should wheat be planted after flood damage?',
 'What pesticide for wheat?', 'When should wheat be planted in 50 degree heat?',
 'गेहूँ कब नहीं बोना चाहिए?', 'gehu kab bona chahiye bina paani',
 'How much seed for PBW 869 wheat?', 'When to harvest kharif maize?',
 'Which soil for wheat versus barley?',
])
def test_unknown_conditions_and_negation_not_discarded(question):
    assert match(question,GRAMMAR_ENTRIES)==[]


def test_crop_filter_conflict():
    assert match('When to harvest chickpea?',GRAMMAR_ENTRIES,'wheat')==[]


def test_all_required_intents():
    result=match('When to harvest and store wheat?',GRAMMAR_ENTRIES,'wheat')
    assert {e['topic'] for e in result}=={'harvest','storage'}
    incomplete=[e for e in GRAMMAR_ENTRIES if e['topic']!='storage']
    assert match('When to harvest and store wheat?',incomplete,'wheat')==[]


def test_additional_question_scaffolding():
    assert match('jau ke liye kaisa mausam chahiye',GRAMMAR_ENTRIES,'barley')[0]['topic']=='climate'
    assert match('वसंतकालीन मक्का में पौधे से पौधे की दूरी कितनी होनी चाहिए?',GRAMMAR_ENTRIES,'maize')[0]['topic']=='plant_spacing'

def test_everyday_cut_detects_harvest_topic():
    from krishisaarthi.ui.ranking import facets
    assert facets('When should I cut spring maize?')==['harvesting']


def test_temporal_relation_not_reduced_to_two_topics():
    assert match('Should I irrigate before harvesting wheat?',GRAMMAR_ENTRIES,'wheat')==[]

def test_missing_second_source_prevents_partial_complete_answer(cards):
    first=cards.entries[0]
    first.update(crop='wheat',topic='harvest')
    second={**first,'id':'second','topic':'storage','passage_id':'missing-second'}
    cards.entries.append(second)
    sources=[{'handle':'E1','text':'synthetic','provenance':{'passage_id':first['passage_id']}}]
    result=cards.answer('When to harvest and store wheat?','en',sources,'wheat')
    assert result['status']=='insufficient_evidence' and result['claims']==[]


def test_general_hinglish_climate_topic():
    from krishisaarthi.ui.ranking import facets
    assert facets('jau ke liye kaisa mausam chahiye')==['climate']

@pytest.mark.parametrize('question,crop,topic',[
 ('Would you explain how to store wheat grains safely?','wheat','storage'),
 ('गेहूँ की कटाई किस समय करनी चाहिए?','wheat','harvest'),
 ('Gehun ke liye kis tarah ki mitti theek rehti hai?','wheat','soil'),
 ('Punjab mein gehu bone ka waqt bata dijiye','wheat','sowing'),
 ('Which type of ground suits barley?','barley','soil'),
 ('जौ की बुवाई के लिए प्रति एकड़ बीज की मात्रा बताइए।','barley','seed_rate'),
 ('Jau ki fasal kaatne ka time kya hai?','barley','harvest'),
 ('How much distance should I leave between plants of spring corn?','maize','plant_spacing'),
 ('वसंतकालीन मक्का में मिट्टी चढ़ाने का समय बताइए।','maize','earthing'),
 ('वसंतकालीन मक्का की सिंचाई का सामान्य कार्यक्रम बताइए।','maize','irrigation'),
 ('Channe ke beej ki maatra per acre kitni honi chahiye?','chickpea','seed_rate'),
 ('What weather conditions suit mustard cultivation?','mustard','climate'),
])
def test_natural_question_scaffolding(question,crop,topic):
    assert [e['topic'] for e in match(question,GRAMMAR_ENTRIES,crop)]==[topic]

@pytest.mark.parametrize('question',[
 'How much seed and when should barley be sown?',
 'जौ में बीज की मात्रा और बुवाई का समय क्या है?',
])
def test_explicit_seed_and_calendar_preserve_both_intents(question):
    assert {e['topic'] for e in match(question,GRAMMAR_ENTRIES,'barley')}=={'seed_rate','sowing'}

@pytest.mark.parametrize('question',[
 'How much distance for barley irrigation?',
 'Tell me the soil conditions for mustard storage',
 'When should wheat be harvested before the rain?',
 'क्या जौ को बिना पानी के उगा सकते हैं?',
 'Channe ke liye 100 kg beej chahiye kya?',
])
def test_contextual_words_cannot_hide_missing_constraints(question):
    assert match(question,GRAMMAR_ENTRIES)==[]
