import pytest
from krishisaarthi.ui.language import detect_language

@pytest.mark.parametrize('text,expected',[
 ('Which soil is suitable?','en'),('कौन सी मिट्टी उपयुक्त है?','hi'),
 ('Chana kab ugana chahiye?','hinglish'),('Jau ke liye kaisi mitti?','hinglish'),
 ('गेहूँ के लिए soil कैसी हो?','hi'),('Maize soil','en')])
def test_language_suggestion(text,expected):assert detect_language(text)==expected

@pytest.mark.parametrize('text',['',None,[]])
def test_invalid(text):
    with pytest.raises(ValueError):detect_language(text)
