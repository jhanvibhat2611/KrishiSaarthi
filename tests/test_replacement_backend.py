import hashlib
import pytest
from krishisaarthi.rag.replacement_backend import verify,MODEL,REVISION

def config(path):
    payload=b'synthetic checkpoint fixture'
    names=['config.json','model.safetensors','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','special_tokens_map.json','added_tokens.json']
    for name in names:(path/name).write_bytes(payload)
    return {'model_id':MODEL,'revision':REVISION,'tokenizer_revision':REVISION,
            'inference':{'enable_thinking':False},'files':{n:{'size':len(payload),'sha256':hashlib.sha256(payload).hexdigest()} for n in names}}


def test_exact_pinned_content(tmp_path):
    c=config(tmp_path);assert verify(tmp_path,c)==tmp_path
    (tmp_path/'config.json').write_bytes(b'x'*c['files']['config.json']['size'])
    with pytest.raises(ValueError,match='hash'):verify(tmp_path,c)

@pytest.mark.parametrize('field',['model_id','revision','tokenizer_revision'])
def test_replacement_identity_rejected(tmp_path,field):
    c=config(tmp_path);c[field]='wrong'
    with pytest.raises(ValueError,match='identity'):verify(tmp_path,c)

def test_thinking_required_off(tmp_path):
    c=config(tmp_path);c['inference']['enable_thinking']=True
    with pytest.raises(ValueError,match='thinking'):verify(tmp_path,c)

def test_missing_file(tmp_path):
    c=config(tmp_path);(tmp_path/'config.json').unlink()
    with pytest.raises(ValueError,match='missing'):verify(tmp_path,c)
