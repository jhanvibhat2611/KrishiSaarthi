"""Optional application-only topic reranking. Never an entailment/answerability test.

The fixed vocabulary has no query IDs, source IDs, labels, answers or quantities.
Only the first 20 E5 candidates *after explicit filters* can move. Remaining
candidates retain order. Original E5 ordering breaks all ties. No thresholds are
learned from research labels and no cosine score is presented as confidence.
"""
import re

VERSION = 'application-topic-ranking-v3'
WINDOW = 20
# (canonical topic, explicit query expressions, passage-text expressions)
TOPICS = (
 ('row spacing', r'how\s+far\s+apart.{0,35}rows?|row\s+(?:spacing|gap|distance)|rows?\s+apart|between\s+(?:the\s+)?rows|line\s+(?:se\s+line|ki\s+(?:doori|duri)|spacing)|(?:कतार\w*|पंक्ति\w*).{0,35}(?:दूरी|अंतर)|(?:दूरी|अंतर).{0,35}(?:कतार\w*|पंक्ति\w*)', r'row.{0,65}(?:spac|apart|distance|\bcm\b)|spac.{0,55}(?:rows?|\bcm\b)|\bcm\b.{0,20}apart'),
 ('plant spacing', r'plant.to.plant|between\s+(?:the\s+)?plants|paudh\w*\s+se\s+paudh\w*|पौध\w*.{0,25}(?:दूरी|अंतर)', r'plant.to.plant|plants?.{0,35}(?:distance|spac)|distance.{0,35}plants?'),
 ('seed rate', r'seed\s+(?:rate|quantity|amount)|(?:amount|quantity).{0,15}seed|how\s+much\s+seed|beej.{0,35}(?:kitn|matra|maatra|dar)|(?:बीज|बीजों).{0,30}(?:दर|मात्रा|कितन)|कितन\w*.{0,20}बीज', r'seed\s+rate|\d[\d.\-– ]*\s*kg.{0,25}seed|seed.{0,25}\d[\d.\-– ]*\s*kg'),
 ('irrigation', r'irrigat\w*|watering|watered|(?:paani|pani).{0,30}(?:kab|den|kitn)|(?:kab|pehla).{0,30}(?:paani|pani)|sinchai|sichai|सिंचाई|सिचाई|पानी', r'\birrigation\b|\birrigations\b|\birrigate\b'),
 ('sowing time', r'(?:when|time|month|season).{0,55}(?:sow|plant)|(?:sow|plant).{0,55}(?:when|time|month)|kab.{0,35}(?:ugaa?na|ugaa?ye|bo(?:na|ne|ni)|bu[wv]a?i)|(?:बुवाई|बुआई|बोना|बोने|उगाना).{0,35}(?:कब|समय|महीन)|कब.{0,35}(?:बो|बुवाई|बुआई|उगा)', r'(?:sow|plant).{0,100}(?:january|february|march|april|may|june|july|august|september|october|november|december|fortnight|season)|(?:time of sowing|sowing time)'),
 ('harvesting', r'harvest\w*|(?:when|time).{0,45}\bcut\b|ready.{0,25}cut|kaat\w*|kat[aā][iy]\w*|कटाई|काटने|काटना', r'harvest\w*|thresh\w*'),
 ('cob drying', r'cobs?.{0,40}dr(?:y|ied)|dr(?:y|ied).{0,40}cobs?|भुट्ट.{0,40}सुख|bhutt.{0,40}sukh', r'\b(?:ears?|cobs?)\b[^.!?]{0,50}(?:should|must|need|are to)[^.!?]{0,35}dri(?:ed|ying)|\bdry\s+(?:the\s+)?(?:ears?|cobs?)\b'),
 ('storage', r'stor(?:e|age|ing)|damp|bhandar\w*|भंडार\w*|भण्डार\w*|संग्रह|रखने', r'stor(?:e|age|ing)'),
 ('soil suitability', r'soil|mitti|मिट्टी|मृदा', r'soil'),
 ('varieties', r'variet\w*|cultivar\w*|kism\w*|kisam\w*|किस्म\w*|प्रजाति\w*', r'variet\w*|cultivar\w*'),
 ('climate', r'climat\w*|जलवायु|\bmausam\b|मौसम|weather.{0,50}(?:growth|maturity)|(?:growth|maturity).{0,50}weather|mausam.{0,30}(?:pak|growth)|(?:growth|pakne).{0,30}mausam|(?:बढ़वार|पकने).{0,40}मौसम', r'climatic requirements|climate|weather.{0,70}(?:growth|maturity)|(?:growth|maturity).{0,70}weather'),
 ('manual weeding', r'hand.hoe|manual.hoe|निराई|गुड़ाई|गुडाई|\bgudai\b|\bhoeing\b', r'hoeings?|hand.weeding|weed control'),
 ('earthing up', r'earthing\s+up|earthed\s+up|मिट्टी.{0,15}चढ़|mitti.{0,20}chadh', r'earth(?:ing|ed)\s+up'),
 ('nutrient deficiency', r'deficien\w*|kami|कमी|अभाव', r'deficien\w*'),
)
NEGATION = r'\b(?:not|without|except|nahi|nahin|bina|mat)\b|नहीं|नही|बिना|छोड़कर'


def facets(question):
    """Conservative explicit-topic detection, not logical or semantic parsing."""
    # Negated/complement questions can reverse intent; retain plain E5 rather
    # than interpret exclusions as positive preferences.
    if re.search(NEGATION, question, re.I):
        return []
    found=[name for name, pattern, _ in TOPICS if re.search(pattern,question,re.I)]
    # 'When to irrigate after sowing' asks irrigation timing, not a sowing date.
    # Ambiguous combined sowing/watering timing is left to E5 rather than adding
    # a possibly incorrect sowing-date preference.
    if 'irrigation' in found and 'sowing time' in found:
        found.remove('sowing time')
    return found


def prepare(transformation, enabled=True):
    # Keep the full question and all numbers, negation, entities and conditions.
    original=transformation['original_query']
    topics=facets(original) if enabled else []
    base=transformation['search_query']
    search=base+ ('\nRequested topics: '+', '.join(topics) if topics else '')
    return {**transformation,'search_query':search,
            'applied':search!=original,'ranking_version':VERSION,
            'ranking_topics':topics,'ranking_enabled':enabled}


REGIONS = {
 'Punjab': r'\bpunjab\b|पंजाब',
 'Uttar Pradesh': r'uttar\s+pradesh|उत्तर\s*प्रदेश',
 'Haryana': r'haryana|हरियाणा',
 'Delhi': r'delhi|दिल्ली',
 'Tamil Nadu': r'tamil\s*nadu|तमिल\s*नाडु',
}

def regions(text):
    found = {name for name, pattern in REGIONS.items() if re.search(pattern,text,re.I)}
    # Upper-case state abbreviation is distinct from the English preposition.
    if re.search(r'\bUP\b', text) or re.search(r'\bup\s+(?:mein|me|में|ki|ke)\b', text):
        found.add('Uttar Pradesh')
    return found

def context_compatible(passage, question):
    """Exclude explicit scope conflicts; unknown scope is not certified as a match.

    Use passage-level conditions, never a multi-region document's aggregate list.
    Only single-region requests are enforced; comparisons retain both scopes.
    """
    requested = regions(question)
    conditions = passage.domain_metadata.get('conditions_and_limitations', {})
    scope = conditions.get('conditions', '') if isinstance(conditions, dict) else ''
    declared = regions(scope.split(';', 1)[0])
    if len(requested) == 1 and declared and requested.isdisjoint(declared):
        return False
    sole = re.search(r'sole\s+crop|अकेली\s+फसल',question,re.I)
    if sole and re.search(r'intercrop|nursery|transplant',scope+' '+passage.domain_metadata.get('topic', ''),re.I):
        return False
    return True


def cultivar_codes(text):
    """Observable letter-number identifiers; never bare quantities or label IDs."""
    return {re.sub(r'[\s-]+', '', m.group()).casefold()
            for m in re.finditer(r'(?<!\w)[A-Za-z]{2,10}[ -]*[0-9]{1,5}(?!\w)', text)}


def rerank(hits, passages, topics, question=''):
    """Prefer explicit body-topic matches inside a bounded E5 candidate pool.

    Passage titles alone cannot supply a match. A lexical topic match does not
    establish the requested quantities, applicability or factual support.
    Results themselves are not rewritten: callers retain original score/rank
    diagnostics and resolve citations exclusively through trusted passages.
    """
    patterns={name:pattern for name,_,pattern in TOPICS}
    if any(t not in patterns for t in topics):
        raise ValueError('Unknown ranking topic')
    hits=[h for h in hits if context_compatible(passages[h.passage_id], question)]
    pool=list(hits[:WINDOW]);matches={}
    for hit in pool:
        p=passages[hit.passage_id]
        text=re.sub(r'\s+',' ',p.text)
        matches[hit.passage_id]=[t for t in topics if re.search(patterns[t],text,re.I)]
    # Stable sort preserves deterministic E5 ties and provenance; scores remain
    # cosine scores, never overwritten by lexical counts.
    codes = set() if re.search(NEGATION, question, re.I) else cultivar_codes(question)
    def priority(hit):
        named_matches = len(codes & cultivar_codes(passages[hit.passage_id].text))
        return (-named_matches, -len(matches[hit.passage_id]))
    ordered=sorted(pool,key=priority) if topics or codes else pool
    return ordered+list(hits[WINDOW:]), matches
