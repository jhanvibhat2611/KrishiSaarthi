"""Bounded script/vocabulary language suggestion; users can override it.

No probability is assigned. Romanized Hindi is inherently ambiguous; this is
application convenience, never a research language-label replacement.
"""
import re

HINDI_WORDS={'kya','kab','kaise','kaisi','kitna','kitni','kitne','kaunsa','kaunsi','kaunse',
             'mein','mai','ke','ki','ka','liye','hai','hain','hota','hoti','chahiye','batao',
             'gehu','gehun','makka','makai','chana','jau','sarson','mitti','paani','sinchai',
             'beej','buwai','fasal','katai','khet','achhi','baad','pehle'}

def detect_language(text):
    if not isinstance(text,str) or not text.strip():raise ValueError('Empty question')
    if re.search(r'[\u0900-\u097f]',text):return 'hi'
    words=set(re.findall(r'[a-z]+',text.casefold()))
    if len(words & HINDI_WORDS)>=2:return 'hinglish'
    return 'en'
