"""Read-only frozen PAU/E5 access. No annotation or gold-label access."""
import hashlib
import json
import os
import threading
from pathlib import Path
import numpy as np
from ..config import fingerprint
from ..schemas import Document, Passage, Query
from ..ingestion.storage import read_jsonl
from ..evaluation.labels import validate_corpus
from ..retrieval.dense import HFEncoder, normalized
from ..retrieval.e5 import E5Retriever
from ..retrieval.application_e5 import ApplicationE5

CORPUS = 'a919560be507b862be119a236fd1d2501f8d7c32d8fe6ea4951114b205f8c88a'

def require(ok, message):
    if not ok: raise ValueError(message)

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def ledger(directory):
    for name, expected in json.loads((directory/'integrity.json').read_text()).items():
        path = (directory/name).resolve()
        require(path.is_relative_to(directory.resolve()) and sha(path) == expected, 'Frozen file integrity mismatch')

class CachedE5(E5Retriever):
    expected_count = 15
    def index(self, passages):
        ordered = sorted(passages, key=lambda p:p.passage_id)
        require(len(ordered) == self.expected_count and len({p.passage_id for p in ordered}) == self.expected_count, 'Wrong unique passage count for bound collection')
        self.check_tokens([p.passage_id for p in ordered], [p.text for p in ordered], 'passage')
        binding = {'model_fingerprint':self.model_fingerprint, 'corpus_fingerprint':self.corpus_fingerprint,
                   'passages':fingerprint([p.model_dump() for p in ordered])}
        key = fingerprint(binding)
        cache = self.cache_dir/key
        meta = json.loads((cache/'manifest.json').read_text())
        require(meta['binding'] == binding and meta['passage_ids'] == [p.passage_id for p in ordered], 'Cache provenance mismatch')
        require(sha(cache/'embeddings.npy') == meta['array_sha256'], 'Cache bytes mismatch')
        matrix = np.load(cache/'embeddings.npy', allow_pickle=False)
        normalized(matrix, len(ordered), self.spec['dimension'])
        require(np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5), 'Cache vectors are not normalized')
        self._passages, self._vectors = ordered, matrix
        self.cache_hit, self.cache_key = True, key

class LocalRetrieval:
    normalize_hinglish = False
    rank_assistance = False
    corpus_fingerprint = CORPUS
    collection_info = {'version':'PAU Pilot v0.1','passage_count':15,'crop_counts':{'wheat':15},'curation':'Previously selected research pilot'}
    def __init__(self, root):
        root = Path(root).resolve()
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        corpus = root/'data/pilot-v0.1'
        ledger(corpus)
        manifest = json.loads((corpus/'manifest.json').read_text())
        require(manifest['corpus_fingerprint'] == CORPUS, 'Wrong corpus fingerprint')
        docs = read_jsonl(corpus/'documents.jsonl', Document)
        passages = read_jsonl(corpus/'passages.jsonl', Passage)
        self.documents, self.passages = validate_corpus(docs, passages)
        require(len(docs) == 1 and docs[0].document_id == 'pau-rabi-2025-26' and len(passages) == 15, 'Wrong pilot size or source')
        require(fingerprint([p.model_dump() for p in passages]) == manifest['passages_fingerprint'] == '757436adcc6bb0244f92daaac56888637bd679ae2bcbd4e8dc5c8d518ebb6125', 'Frozen passage collection mismatch')
        encoder, spec = load_encoder(root)
        self.retriever = CachedE5(encoder, spec, CORPUS, root/'data/embeddings')
        self.retriever.index(passages)  # Read-only override; never encodes passages.
        self.lock = threading.Lock()

    def search(self, payload):
        from .server import validate_payload
        question, language = validate_payload(payload)
        crop = payload.get('crop', 'all')
        source = payload.get('source', 'all')
        region = payload.get('region', 'all')
        require(source == 'all' or source in self.documents, 'Source unavailable')
        available_regions = {r for d in self.documents.values() for r in d.domain_metadata.get('geographic_applicability', [])}
        require(region == 'all' or region in available_regions, 'Applicability unavailable')
        require(crop == 'all' or crop in self.collection_info['crop_counts'], 'Crop unavailable in this collection')
        from .availability import notices
        from .hinglish import normalize
        transformation = normalize(question, language,
            self.normalize_hinglish and payload.get('normalize_hinglish', True), crop=crop)
        from .search_terms import expand
        transformation = expand(transformation, language,
            self.normalize_hinglish and payload.get('expand_terms', True))
        from .ranking import prepare, rerank, VERSION, WINDOW
        ranking_enabled = self.rank_assistance and payload.get('rank_assistance', True)
        if ranking_enabled:
            transformation = prepare(transformation)
        topics = transformation.get('ranking_topics', [])
        query = Query(query_id='local-request', text=transformation['search_query'], language=language)
        with self.lock:
            try:
                hits = self.retriever.search(query, 5 if not ranking_enabled and crop == source == region == 'all' else len(self.passages))
            finally:
                self.retriever._query_vectors.clear()  # No retained query cache/history.
                self.retriever.token_lengths.pop('query:local-request', None)
        eligible = []
        for rank, hit in enumerate(hits, 1):
            p = self.passages.get(hit.passage_id)
            require(p is not None and hit.document_id == p.document_id and hit.evidence_span == p.evidence_span and hit.rank == rank, 'Returned provenance mismatch')
            if crop != 'all' and p.domain_metadata.get('crop', 'wheat') != crop:
                continue
            if source != 'all' and p.document_id != source:
                continue
            if region != 'all' and region not in self.documents[p.document_id].domain_metadata.get('geographic_applicability', []):
                continue
            eligible.append(hit)
        matches = {}
        if ranking_enabled:
            eligible, matches = rerank(eligible, self.passages, topics, question)
        results = []
        for hit in eligible[:5]:
            p = self.passages[hit.passage_id]
            doc = self.documents[p.document_id]
            pages = [x.page_number for x in p.page_references]
            results.append({'rank':len(results)+1, 'score':hit.score, 'score_type':'E5 cosine similarity', 'passage_id':p.passage_id, 'document_id':p.document_id,
                'ranking_diagnostics':{'e5_rank':hit.rank,'topic_matches':matches.get(hit.passage_id, [])},
                'title':p.domain_metadata.get('topic', doc.original_filename), 'text':p.text, 'pages':pages, 'source_url':doc.source_url,
                'section':'Physical PDF pages: '+', '.join(map(str,pages)),
                'citation':f"{doc.original_filename} · PDF page(s) {', '.join(map(str,pages))} · {p.passage_id}",
                'evidence_span':p.evidence_span.model_dump(), 'metadata':{k:p.domain_metadata.get(k) for k in ('region_id','printed_page_label','applicability','conditions_and_limitations','context_references','source_qualifications','crop','curation','human_review')},
                'document_metadata':doc.domain_metadata})
        return {'mode':'local_e5', 'live_available':True, 'corpus_fingerprint':self.corpus_fingerprint, 'collection':self.collection_info,
                'query_transformation':transformation,
                'ranking':{'enabled':ranking_enabled,'version':VERSION if ranking_enabled else None,'topics':topics,'candidate_window':WINDOW if ranking_enabled else None,'notice':'Explicit passage-region and sole-crop conflicts are excluded when recognized. Unknown scope is retained; topic matches are not proof of a complete answer.'},
                'availability_notices':notices(question, crop, multisource=len(self.documents)>1),
                'results':results, 'warning':'Sources differ in region, season and publication date. Read each citation and condition; retrieved evidence is not verified advice.'}


def load_encoder(root):
    """Validate the existing pinned local checkpoint; never download."""
    spec = json.loads((root/'configs/dense-models.json').read_text())['e5']
    directory = root/'data/models/e5'/spec['revision']
    downloaded = json.loads((directory/'download-manifest.json').read_text())
    require(downloaded['model'] == spec, 'Wrong checkpoint specification')
    for name, expected in downloaded['files_sha256'].items():
        path = (directory/name).resolve()
        require(path.is_relative_to(directory.resolve()) and sha(path) == expected, 'Checkpoint integrity mismatch')
    spec = {**spec, 'checkpoint_files_fingerprint':fingerprint(downloaded['files_sha256'])}
    encoder = HFEncoder(directory, spec, device='cpu', batch_size=2)
    return encoder, spec


class ApplicationCachedE5(ApplicationE5):
    def index(self, passages):
        self.bind_context(passages)
        self.expected_count = len(passages)
        return CachedE5.index(self, passages)


class ApplicationRetrieval(LocalRetrieval):
    """Explicit application-only snapshot; never substitutes for the frozen pilot."""
    normalize_hinglish = True
    rank_assistance = True
    def __init__(self, root, directory):
        from ..corpus.application import load
        root = Path(root).resolve()
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        docs, passages, manifest = load(directory)
        self.documents, self.passages = validate_corpus(docs, passages)
        self.corpus_fingerprint = manifest['corpus_fingerprint']
        self.collection_info = {k:manifest[k] for k in ('version','passage_count','crop_counts')}
        self.collection_info['coverage_notes'] = manifest.get('coverage_notes', {})
        self.collection_info['sources'] = {d.document_id: d.domain_metadata.get('title', d.original_filename) for d in docs}
        self.collection_info['regions'] = sorted({r for d in docs for r in d.domain_metadata.get('geographic_applicability', [])})
        self.collection_info['multisource'] = len(docs)>1
        self.collection_info['curation'] = 'Expanded source selection; not human-verified. Original pilot review retained for inherited wheat passages.'
        encoder, spec = load_encoder(root)
        if len(docs)>1:
            spec = {**spec, 'application_context': 'source-metadata-v2'}
        self.retriever = ApplicationCachedE5(encoder, spec, self.corpus_fingerprint, root/'data/application-embeddings')
        self.retriever.expected_count = len(passages)
        self.retriever.index(passages)  # Existing bound cache only; no encoding on startup.
        self.lock = threading.Lock()
