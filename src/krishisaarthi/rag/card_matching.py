"""Conservative application intent grammar, independent of research ranking.

Recognizes only declared crop/topic phrases plus question scaffolding. Unknown
conditions, numbers, negation and locations are not dropped by fuzzy matching.
"""
import re
import regex
from .language_cards import normalize

CROPS = {
 'wheat': r'wheat|gehun|gehu|gehoon|गेहूँ|गेहूं',
 'barley': r'barley|jau|जौ',
 'maize': r'spring\s+(?:maize|corn|makka|makai)|वसंतकालीन\s+मक्का|वसंत\s+मक्का',
 'chickpea': r'chickpeas?|chana|channa|chane|channe|gram|चना|चने',
 'mustard': r'mustard|rapeseed|sarson|sarso|सरसों|सरसो',
}
TOPICS = {
 'soil': r'soil(?:s|\s+type)?|ground|mitti|मिट्टी|मृदा',
 'sowing': r'sow(?:ing|n)?|plant(?:ing|ed)?|grow|buwai|buai|buaai|ugana|ugaana|ugaye|ugaaye|boye|bona|bone|बुवाई|बुआई|बोना|बोने|उगाना|बोएं|बोएँ',
 'irrigation': r'irrigat(?:ion|e|ed|ing)|water(?:ing|ed)?|paani|pani|sinchai|sichai|सिंचाई|सिचाई|पानी',
 'harvest': r'harvest(?:ing|ed)?|cut(?:ting)?|katai|kaatna|kaatne|kaate|kaatein|katna|कटाई|काटना|काटें|काटने',
 'storage': r'stor(?:age|e|ing)|bhandaran|bhandaaran|rakhna|rakhein|भंडारण|भण्डारण|रखना',
 'climate': r'climate|weather|mausam|jalvayu|मौसम|जलवायु',
 'seed_rate': r'seed\s+(?:rate|amount|quantity)|(?:how\s+much|kitna|kitne)\s+(?:seed|beej)|beej\s+(?:kitna|kitne|ki\s+maa?tra)|बीज\s+(?:की\s+मात्रा|कितना|कितने)|कितना\s+बीज',
 'plant_spacing': r'plant.to.plant\s+(?:spacing|distance|gap)|between\s+(?:the\s+)?plants|paudhe\s+se\s+paudhe\s+(?:ki\s+)?(?:doori|duri)|पौधे\s+से\s+पौधे\s+(?:की\s+)?दूरी',
 'earthing': r'earth(?:ing|ed)?\s+up|mitti\s+chadha(?:na|ni|yein)|मिट्टी\s+चढ़ा(?:ना|नी|ने|एँ)',
}
# Only grammatical scaffolding: no cultivation conditions, geography (except
# the explicitly scoped Punjab), negation, diagnosis, quantities or cultivar IDs.
SCAFFOLD = set('''a an the is are was be do does should can could would i we you my our it its for of in at to on and both please tell me about how what when which much many far best good suitable right ideal time month season need needs needed use used give given get ready per acre punjab crop crops farming cultivation information explain general usually normally kind type requirements requirement suit suits
kab kaise kaisi kaisa kaunsa kaunsi kaunse kya kitna kitni kitne kis ke ki ka ko mein me mai par se aur liye hai hain hota hoti hona hone chahiye chahie chahiya batao bataye bataiye bata dijiye mujhe hum apni apne fasal achhi acchi acha achha sahi theek rehti tarah samay waqt mahina prati ekad karein karna karni karte honi dena dein dene hoti
क्या कब कैसे कैसी कैसा कौन सी सा कौनसी कितना कितनी कितने किस के की का को में पर से और लिए है हैं होता होती होना होनी चाहिए बताओ बताइए मुझे फसल अच्छा अच्छी सही समय महीना प्रति एकड़ पंजाब जानकारी करें करना करते देना दें देने उपयुक्त उचित करनी सामान्य कार्यक्रम'''.split())

def _replace(pattern, text):
    # Unicode word boundaries also protect embedded Latin crop names.
    return re.sub(r'(?<!\w)(?:'+pattern+r')(?!\w)', ' ', text, flags=re.I)

def match(question, entries, requested_crop=None):
    text=normalize(question)
    found_crops=[]
    for crop,pattern in CROPS.items():
        changed=_replace(pattern,text)
        if changed!=text:found_crops.append(crop);text=changed
    if len(found_crops)>1:return []
    crop=found_crops[0] if found_crops else requested_crop
    if crop not in CROPS or (requested_crop not in (None,'all',crop)):return []
    topics=[]
    # Match specific compounds before general soil/sowing vocabulary.
    for topic in ('earthing','plant_spacing','seed_rate','irrigation','harvest','storage','climate','soil','sowing'):
        changed=_replace(TOPICS[topic],text)
        if changed!=text:topics.append(topic);text=changed
    # Irrigation after sowing is one intent, but sowing+irrigation is ambiguous:
    # do not silently suppress either. Require all detected topic cards.
    # 'Seed quantity for sowing' is a quantity question, not a sowing-calendar
    # question. Keep BOTH intents when an explicit time question is present.
    if 'seed_rate' in topics and 'sowing' in topics and not re.search(
            r'\b(?:when|time|month|season|kab|samay|waqt|mahina)\b|कब|समय|महीना', question, re.I):
        topics.remove('sowing')
    contextual = set()
    if topics == ['plant_spacing']:
        contextual.update(('distance', 'leave', 'maintain', 'gap'))
    if topics == ['storage']:
        contextual.update(('grain', 'grains', 'safely'))
    if topics == ['climate']:
        contextual.add('conditions')
    remaining=set(regex.findall(r'[\p{L}\p{M}\p{N}]+',text))
    if remaining-SCAFFOLD-contextual or not topics or len(topics)>2:return []
    if crop=='maize' and not found_crops:return [] # spring scope must be explicit
    selected=[]
    for topic in topics:
        matches=[e for e in entries if e.get('crop')==crop and e.get('topic')==topic]
        if len(matches)!=1:return []
        selected.extend(matches)
    return selected
