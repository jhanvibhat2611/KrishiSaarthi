"""Metadata-only view of the already validated, loaded application collection."""

def source_catalog(service):
    if service is None or not hasattr(service, 'collection_info'):
        return {'available': False}
    info = service.collection_info
    crops = []
    for crop, count in info['crop_counts'].items():
        topics = sorted({p.domain_metadata['topic'] for p in service.passages.values()
                         if p.domain_metadata.get('crop') == crop
                         and isinstance(p.domain_metadata.get('topic'), str)})
        crops.append({'id': crop, 'passage_count': count, 'topics': topics,
                      'coverage': info.get('coverage_notes', {}).get(crop, 'Coverage not recorded.')})
    documents = []
    for d in service.documents.values():
        metadata = d.domain_metadata
        documents.append({'document_id': d.document_id, 'filename': d.original_filename,
                          'source_url': d.source_url, 'language': d.language,
                          **{key: metadata.get(key) for key in (
                              'publisher', 'publication_date', 'geographic_applicability',
                              'license_status', 'copyright_restrictions', 'source_date_note')}})
    return {'available': True, 'version': info['version'],
            'passage_count': info['passage_count'], 'curation': info.get('curation', ''),
            'corpus_fingerprint': service.corpus_fingerprint,
            'crops': crops, 'documents': documents}
