#!/usr/bin/env python3
"""Prepare a private, blank review sheet; never approve or export gold labels."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter

FIELDS = ['query_id', 'query', 'candidate passage text', 'reviewer_verdict', 'reviewer_notes']
LANGUAGES = ('en', 'hi', 'hinglish')


def select_queries(dataset, seed=42):
    """Select three positive and one negative group per crop, retaining all languages.

    Hash ordering is stable across Python versions and independent of model scores.
    Language variants of a selected group stay together for equivalence review.
    """
    crops = sorted({g['crop'] for g in dataset['groups']})
    if len(crops) != 5:
        raise ValueError('Expected five crop strata')
    selected = set()
    for crop in crops:
        for answerable, count in ((True, 3), (False, 1)):
            pool = [g for g in dataset['groups'] if g['crop'] == crop and g['proposed_answerable'] is answerable]
            if len(pool) < count:
                raise ValueError('Insufficient groups in a stratum')
            pool.sort(key=lambda g: hashlib.sha256(f"{seed}:{g['group_id']}".encode()).hexdigest())
            selected.update(g['group_id'] for g in pool[:count])
    queries = sorted([q for q in dataset['queries'] if q['group_id'] in selected], key=lambda q: q['query_id'])
    if len({q['query_id'] for q in queries}) != 60 or len(queries) != 60:
        raise ValueError('Expected 60 unique query variants')
    for gid in selected:
        variants = [q for q in queries if q['group_id'] == gid]
        if Counter(q['language'] for q in variants) != Counter(LANGUAGES):
            raise ValueError('Each selected group must have exactly three languages')
    if Counter((q['crop'], q['language']) for q in queries) != Counter({(c,l):4 for c in crops for l in LANGUAGES}):
        raise ValueError('Crop/language balance failed')
    return queries


def make_rows(dataset, queries):
    groups = {g['group_id']:g for g in dataset['groups']}
    evidence = dataset['candidate_evidence']
    rows = []
    for q in queries:
        g = groups[q['group_id']]
        if q['text'] != g['queries'][q['language']] or q['crop'] != g['crop']:
            raise ValueError('Question/group mismatch')
        ids = g['required_evidence_ids']
        if bool(ids) != g['proposed_answerable'] or (ids and g['evidence_requirement'] != 'ALL'):
            raise ValueError('Inconsistent candidate evidence mapping')
        parts = []
        for eid in ids:
            e = evidence[eid]
            pages = ','.join(str(p['page_number']) for p in e['pages'])
            s = e['span']
            parts.append(f"[{eid} | {s['document_id']} | PDF page(s) {pages} | canonical [{s['start_char']},{s['end_char']}) | ALL required]\n{e['exact_text']}")
        rows.append(dict(zip(FIELDS, [q['query_id'], q['text'], '\n\n'.join(parts), '', ''])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    root = args.root.resolve(); output = args.output.resolve()
    if root/'data' not in output.parents:
        raise ValueError('Output must be under private repository data/')
    sidecar = output.with_suffix('.sampling.json')
    for path in (output, sidecar):
        if path.exists():
            raise FileExistsError('Refusing to overwrite review material')
        if subprocess.run(['git','check-ignore','-q',str(path)],cwd=root).returncode:
            raise ValueError('Output must be Git-ignored')
    sys.path.insert(0,str(root/'src'))
    from krishisaarthi.corpus.application import load
    dataset_path = root/'data/expanded-evaluation-v1/dataset.json'
    raw = dataset_path.read_bytes(); dataset = json.loads(raw)
    manifest = json.loads((dataset_path.parent/'dataset-manifest.json').read_text())
    if hashlib.sha256(raw).hexdigest() != manifest['dataset_sha256']:
        raise ValueError('Annotation hash mismatch')
    docs, passages, corpus = load(root/'data/application-coverage-v2/final-snapshot')
    if corpus['corpus_fingerprint'] != dataset['corpus_fingerprint'] or corpus['corpus_fingerprint'] != manifest['corpus_fingerprint']:
        raise ValueError('Corpus fingerprint mismatch')
    by_id = {p.passage_id:p for p in passages}; by_doc = {d.document_id:d for d in docs}
    for e in dataset['candidate_evidence'].values():
        p = by_id[e['passage_id']]; s = e['span']; d = by_doc[s['document_id']]
        if p.evidence_span.model_dump() != s or p.text != e['exact_text'] or hashlib.sha256(p.text.encode()).hexdigest() != e['text_sha256']:
            raise ValueError('Candidate evidence binding mismatch')
        if d.canonical_text[s['start_char']:s['end_char']] != e['exact_text']:
            raise ValueError('Canonical interval mismatch')
        if [x.model_dump() for x in p.page_references] != e['pages']:
            raise ValueError('Page references mismatch')
    queries = select_queries(dataset,args.seed); rows = make_rows(dataset,queries)
    os.umask(0o077); output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader(); writer.writerows(rows)
    sidecar.write_text(json.dumps({'status':'PENDING HUMAN REVIEW; no judgments recorded','seed':args.seed,
        'selection':'3 proposed answerable + 1 proposed unanswerable group per crop; all language variants',
        'dataset_sha256':manifest['dataset_sha256'],'corpus_fingerprint':corpus['corpus_fingerprint'],
        'csv_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
        'query_ids':[q['query_id'] for q in queries], 'group_ids':sorted({q['group_id'] for q in queries}),
        'crop_language_counts':{f'{c}/{l}':n for (c,l),n in Counter((q['crop'],q['language']) for q in queries).items()}},indent=2))
    print('Prepared 60 private rows: 4 per crop/language; all verdicts and notes blank.')

if __name__ == '__main__':
    main()
