"""Loopback-only evidence server with explicit synthetic fallback."""
import argparse
import json
import regex
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .qa import answer_question

STATIC = Path(__file__).with_name('static')
ASSETS = {'/': ('index.html', 'text/html'), '/app.js': ('app.js', 'text/javascript'), '/style.css': ('style.css', 'text/css'), '/field-hero.jpg': ('field-hero.jpg', 'image/jpeg')}
ASSETS.update({'/sources': ('sources.html', 'text/html'), '/sources.js': ('sources.js', 'text/javascript')})
DOCUMENTS = [
    {'passage_id': 'synthetic-water-01', 'document_id': 'demo-notebook-water', 'title': 'Water observations', 'section': 'Notebook A · entry 1', 'text': 'SYNTHETIC: An invented wheat research notebook compares two fictional irrigation observation plots. This example contains no irrigation schedule or watering recommendation.', 'terms': 'water irrigation wheat pani paani sinchai gehu gehun पानी सिंचाई गेहूँ गेहूं'},
    {'passage_id': 'synthetic-soil-02', 'document_id': 'demo-notebook-soil', 'title': 'Soil sample records', 'section': 'Notebook B · entry 2', 'text': 'SYNTHETIC: A fictional researcher labels wheat soil samples Cedar and Willow before recording observations. These invented labels are not soil classes or fertilizer advice.', 'terms': 'soil sample fertilizer wheat mitti khaad gehu gehun मिट्टी खाद उर्वरक गेहूँ गेहूं'},
    {'passage_id': 'synthetic-seed-03', 'document_id': 'demo-notebook-seed', 'title': 'Seed observation notes', 'section': 'Notebook C · entry 3', 'text': 'SYNTHETIC: An invented seed notebook records the appearance of two fictional wheat seed batches, Aster and Fern. It specifies no variety, seed rate or sowing recommendation.', 'terms': 'seed sowing wheat beej buwai gehu gehun बीज बुवाई गेहूँ गेहूं'},
]

def validate_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError('Send a question and language.')
    q, language = payload.get('query'), payload.get('language')
    if not isinstance(q, str) or not q.strip() or len(q) > 1000:
        raise ValueError('Enter a question between 1 and 1,000 characters.')
    if language not in ('en', 'hi', 'hinglish'):
        raise ValueError('Choose English, Hindi or Hinglish.')
    if payload.get('crop', 'all') not in ('all', 'wheat', 'barley', 'maize', 'chickpea', 'mustard'):
        raise ValueError('Choose an available crop.')
    for field in ('source', 'region'):
        if not isinstance(payload.get(field, 'all'), str) or len(payload.get(field, 'all')) > 500:
            raise ValueError('Invalid source/applicability filter.')
    if type(payload.get('normalize_hinglish', True)) is not bool:
        raise ValueError('Hinglish assistance must be true or false.')
    if type(payload.get('rank_assistance', True)) is not bool:
        raise ValueError('Ranking assistance must be true or false.')
    if type(payload.get('expand_terms', True)) is not bool:
        raise ValueError('Search terminology assistance must be true or false.')
    return q, language

def search(payload):
    q, language = validate_payload(payload)
    # UI fixture matching only: not BM25, dense retrieval, or a research experiment.
    tokens = set(regex.findall(r'[\p{L}\p{M}\p{N}]+', q.casefold()))
    matches = [(len(tokens & set(regex.findall(r'[\p{L}\p{M}\p{N}]+', d['terms']))), d) for d in DOCUMENTS]
    ranked = sorted((x for x in matches if x[0]), key=lambda x: (-x[0], x[1]['passage_id']))
    return {'mode': 'synthetic', 'live_available': False, 'results': [dict({k: v for k, v in d.items() if k != 'terms'}, rank=i, citation=f"DEMO · {d['document_id']} · {d['section']}") for i, (_, d) in enumerate(ranked, 1)]}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass  # Never log questions, responses or research text.

    def reply(self, status, body, content_type='application/json'):
        self.send_response(status)
        self.send_header('Content-Type', content_type + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def allowed_host(self):
        return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'

    def do_GET(self):
        if not self.allowed_host():
            self.reply(403, b'{"error":"Host not allowed"}'); return
        if self.path == '/api/sources':
            from .catalog import source_catalog
            self.reply(200, json.dumps(source_catalog(getattr(self.server, 'retrieval', None))).encode())
            return
        if self.path == '/api/status':
            service = getattr(self.server, 'retrieval', None)
            status = {'live_available':service is not None, 'generation_available':getattr(self.server, 'answer_service', None) is not None}
            if service is not None and hasattr(service, 'collection_info'):
                status['collection'] = service.collection_info
            self.reply(200, json.dumps(status).encode()); return
        asset = ASSETS.get(self.path)
        if not asset:
            self.reply(404, b'{"error":"Not found"}')
            return
        name, kind = asset
        self.reply(200, (STATIC / name).read_bytes(), kind)

    def do_POST(self):
        if self.path not in ('/api/search', '/api/answer', '/api/retrieve', '/api/answer-real'):
            self.reply(404, b'{"error":"Not found"}')
            return
        if not self.allowed_host():
            self.reply(403, b'{"error":"Host not allowed"}'); return
        # Prevent cross-origin browser requests; no CORS is enabled.
        if self.headers.get('Origin') not in (None, f'http://{self.headers.get("Host")}'):
            self.reply(403, b'{"error":"Origin not allowed"}')
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 8192:
                raise ValueError('Request is too large or empty.')
            payload = json.loads(self.rfile.read(length))
            detected = None
            if isinstance(payload, dict) and payload.get('language') == 'auto':
                from .language import detect_language
                detected = detect_language(payload.get('query'))
                payload = {**payload, 'language': detected}
            if self.path in ('/api/retrieve', '/api/answer-real'):
                validate_payload(payload)
                service = getattr(self.server, 'retrieval', None)
                if service is None:
                    self.reply(503, b'{"error":"Local E5 unavailable; choose the synthetic fallback explicitly."}'); return
                try:
                    if self.path == '/api/answer-real':
                        answer_service = getattr(self.server, 'answer_service', None)
                        if answer_service is None:
                            self.reply(503, b'{"error":"Local answer generation is not enabled. Evidence search remains available."}'); return
                        result = answer_service.answer(payload)
                    else:
                        result = service.search(payload)
                except Exception:
                    self.reply(503, b'{"error":"Local retrieval failed. No fallback was substituted."}'); return
            else:
                result = search(payload)
            if self.path == '/api/answer':
                result['qa'] = answer_question(payload['query'], payload['language'], result['results']).model_dump()
            if detected is not None:
                result['language_detection'] = {'language': detected, 'method': 'script-and-vocabulary-heuristic', 'confidence': None, 'user_override_available': True}
            self.reply(200, json.dumps(result, ensure_ascii=False).encode())
        except (ValueError, UnicodeError):
            self.reply(400, b'{"error":"Enter a valid question (up to 1,000 characters) and language."}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--language-cards', type=Path, help='Private bounded multilingual answer catalogue; no generator')
    parser.add_argument('--answers', action='store_true', help='Enable explicit local Qwen draft requests; no automatic generation')
    parser.add_argument('--real', action='store_true', help='Require frozen PAU/E5 artifacts; fail rather than rebuild')
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--collection', type=Path, help='Explicit private application snapshot; requires --real and an existing E5 cache')
    args = parser.parse_args()
    if (args.answers or args.language_cards) and not args.real:
        parser.error('--answers requires --real')
    if args.collection and not args.real:
        parser.error('--collection requires --real')
    retrieval = None
    if args.real:
        from .local import LocalRetrieval
        if args.collection:
            from .local import ApplicationRetrieval
            retrieval = ApplicationRetrieval(args.root, args.collection)
        else:
            retrieval = LocalRetrieval(args.root)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.retrieval = retrieval
    if args.language_cards:
        from ..rag.application_answer import ApplicationAnswer
        from ..rag.language_cards import LanguageCards
        server.answer_service = ApplicationAnswer(retrieval, None, language_cards=LanguageCards(args.language_cards))
    elif args.answers:
        from ..rag.application_answer import ApplicationAnswer
        from ..rag.application_worker import LocalDecoder
        server.answer_service = ApplicationAnswer(retrieval, LocalDecoder(args.root))
    print(f'KrishiSaarthi local evidence: http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == '__main__':
    main()
