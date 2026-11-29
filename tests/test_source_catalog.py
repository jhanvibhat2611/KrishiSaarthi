"""Catalog exports allowlisted metadata only, never source text or local paths."""
from types import SimpleNamespace as NS
import json
from krishisaarthi.ui.catalog import source_catalog


def test_catalog_metadata_isolation_and_loaded_counts():
    doc = NS(document_id='synthetic-doc', original_filename='synthetic.txt',
             source_url='https://example.invalid/source', language='en',
             canonical_text='PRIVATE CANONICAL TEXT', original_file_path='/private/source',
             domain_metadata={'publisher':'Synthetic publisher','license_status':'unknown',
                              'private_notes':'PRIVATE NOTES'})
    passage = NS(text='PRIVATE PASSAGE', domain_metadata={'crop':'wheat','topic':'soil'})
    service = NS(documents={'d':doc},passages={'p':passage},corpus_fingerprint='synthetic',
                 collection_info={'version':'Synthetic','passage_count':1,
                                  'crop_counts':{'wheat':1},'coverage_notes':{'wheat':'Limited'}})
    result = source_catalog(service)
    assert result['passage_count']==1 and result['crops'][0]['topics']==['soil']
    assert result['documents'][0]['license_status']=='unknown'
    assert 'PRIVATE' not in json.dumps(result) and '/private/' not in json.dumps(result)
    assert source_catalog(None)=={'available':False}
