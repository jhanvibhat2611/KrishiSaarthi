"""Private, bounded multilingual answer cards; never a model or gold-label source."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path


def normalize(question):
    # Preserve words, numbers and negation. Only presentation is normalized.
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', question).casefold()).strip().rstrip('?.!।').strip()


class LanguageCards:
    def __init__(self, path):
        data = json.loads(Path(path).read_text())
        if data.get('version') != 1:
            raise ValueError('Unsupported language card version')
        self.entries = data['entries']
        self.lookup = {}
        for entry in self.entries:
            if set(entry['scope_labels']) != {'en', 'hi', 'hinglish'} or set(entry['answers']) != {'en', 'hi', 'hinglish'} or entry['review_status'] != 'pending_human_review':
                raise ValueError('Invalid language card')
            for question in entry['questions']:
                key = normalize(question)
                if key in self.lookup:
                    raise ValueError('Ambiguous card question')
                self.lookup[key] = entry

    def answer(self, question, language, sources, requested_crop=None):
        from .card_matching import match
        exact = self.lookup.get(normalize(question))
        entries = [exact] if exact else match(question, self.entries, requested_crop)
        if exact and requested_crop not in (None, 'all', exact.get('crop')):
            entries = []
        table = {s['provenance']['passage_id']: s for s in sources}
        if not entries or any(e['passage_id'] not in table for e in entries):
            reasons = {
                'en': 'No matching source-linked answer card is available covering all recognized parts of this question in the retrieved evidence. This does not mean the entire collection lacks the information. Read the evidence below.',
                'hi': 'इस प्रश्न के लिए मिले साक्ष्य में उपयुक्त स्रोत-आधारित उत्तर कार्ड उपलब्ध नहीं है। इसका अर्थ यह नहीं कि पूरे संग्रह में जानकारी नहीं है। नीचे मूल स्रोत देखें।',
                'hinglish': 'Is sawaal ke liye retrieved evidence mein matching source-linked jawab card nahi mila. Iska matlab poore collection mein jaankari na hona nahi hai. Neeche sources dekhein.'}
            return {'status': 'insufficient_evidence', 'answerability': 'not_established', 'answer': None,
                    'claims': [], 'reason': reasons[language], 'method': 'bounded_language_cards'}
        for entry in entries:
            source = table[entry['passage_id']]
            if (source['provenance']['evidence_span'] != entry['evidence_span'] or
                    hashlib.sha256(source['text'].encode()).hexdigest() != entry['text_sha256']):
                raise ValueError('Language card source fingerprint mismatch')
        note = {'en': 'AI-prepared translation/summary; human review pending. Limited topic coverage; not personalized advice.',
                'hi': 'यह AI द्वारा तैयार सार/अनुवाद है; मानव समीक्षा बाकी है। यह व्यक्तिगत कृषि सलाह नहीं है।',
                'hinglish': 'Yeh AI se taiyar summary/translation hai; human review abhi baaki hai. Yeh personal kheti ki salah nahi hai.'}[language]
        claims = [{'text': e['scope_labels'][language] + e['answers'][language],
                   'evidence_handles': [table[e['passage_id']]['handle']],
                   'verification_status': 'unverified'} for e in entries]
        return {'status': 'review_required', 'answerability': 'candidate_supported',
                'answer': '\n'.join(c['text'] for c in claims), 'claims': claims,
                'reason': note, 'method': 'bounded_language_cards',
                'card_ids': [e['id'] for e in entries],
                'matching': 'declared_question' if exact else 'controlled_intent_grammar'}
