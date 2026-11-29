#!/usr/bin/env python3
"""Read-only development analyses and text-free export from saved rankings.

No model loading, retrieval, annotation editing or verified-gold export occurs.
ANSWERABLE is the positive class. A global threshold per method maximizes accuracy
on the same 360 development variants. Ties prefer fewer false positives, then the
larger threshold. Per-language reports reuse that threshold without refitting.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

METHODS=('bm25','e5','bge-m3','bm25-e5-rrf','bm25-e5-gated','bm25-bge-m3-rrf','bm25-bge-m3-gated')
LANGUAGES=('en','hi','hinglish')
KS=(1,3,5)


def binary_metrics(labels, predictions):
    if not labels or len(labels)!=len(predictions) or any(type(x) is not bool for x in [*labels,*predictions]):
        raise ValueError('Nonempty, aligned boolean labels and predictions required')
    tp=sum(y and p for y,p in zip(labels,predictions));fp=sum(not y and p for y,p in zip(labels,predictions))
    tn=sum(not y and not p for y,p in zip(labels,predictions));fn=sum(y and not p for y,p in zip(labels,predictions))
    return {'n':len(labels),'answerable':sum(labels),'unanswerable':len(labels)-sum(labels),
        'accuracy':(tp+tn)/len(labels),'precision':tp/(tp+fp) if tp+fp else 0.0,
        'recall':tp/(tp+fn) if tp+fn else 0.0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
        'confusion':{'TP':tp,'FP':fp,'TN':tn,'FN':fn}}


def choose_threshold(scores, labels):
    if not scores or len(scores)!=len(labels) or not all(math.isfinite(s) for s in scores):
        raise ValueError('Finite, aligned top-1 scores required')
    candidates=sorted(set(scores))+[math.nextafter(max(scores),math.inf)]
    if not math.isfinite(candidates[-1]):raise ValueError('Score too large to represent an all-negative threshold')
    def key(t):
        c=binary_metrics(labels,[s>=t for s in scores])['confusion']
        return c['TP']+c['TN'],-c['FP'],t
    threshold=max(candidates,key=key)
    return threshold,binary_metrics(labels,[s>=threshold for s in scores])


def passage_metrics(ranked_ids, target_ids, k):
    if k not in KS or not target_ids:raise ValueError('Positive targets and K=1,3,5 required')
    if len(ranked_ids)!=len(set(ranked_ids)):raise ValueError('Duplicate passage IDs in ranking')
    targets=set(target_ids);hits=[i for i,p in enumerate(ranked_ids[:k],1) if p in targets]
    return {'precision_at_k':len(hits)/k,'hit_rate_at_k':float(bool(hits)),
            'passage_mrr_at_k':1/hits[0] if hits else 0.0}


def validate_inputs(dataset, manifest, runs):
    qs={q['query_id']:q for q in dataset['queries']};gs={g['group_id']:g for g in dataset['groups']}
    if len(qs)!=360 or len(dataset['queries'])!=360 or len(gs)!=120:raise ValueError('Wrong cohort size')
    targets={};answerable={}
    for qid,q in qs.items():
        g=gs[q['group_id']];ids=g['required_evidence_ids']
        if q['text']!=g['queries'][q['language']] or type(g['proposed_answerable']) is not bool:raise ValueError('Query/label mismatch')
        if bool(ids)!=g['proposed_answerable']:raise ValueError('Inconsistent answerability')
        targets[qid]=sorted({dataset['candidate_evidence'][eid]['passage_id'] for eid in ids})
        answerable[qid]=g['proposed_answerable']
    if sum(answerable.values())!=300:raise ValueError('Wrong answerability denominator')
    aligned={}
    for method,run in runs.items():
        if run['dataset_sha256']!=manifest['dataset_sha256'] or run['corpus_fingerprint']!=manifest['corpus_fingerprint']:
            raise ValueError('Saved run fingerprint mismatch')
        rows={r['query_id']:r for r in run['per_query']}
        if len(rows)!=len(run['per_query']) or set(rows)!=set(qs):raise ValueError('Missing/duplicate query rankings')
        for qid,r in rows.items():
            q=qs[qid];g=gs[q['group_id']];ranking=r['rankings']
            if r['proposed_answerable']!=answerable[qid] or r['required_evidence_ids']!=g['required_evidence_ids'] or r['language']!=q['language']:
                raise ValueError('Saved query mapping differs')
            if len(ranking)!=153 or [x['rank'] for x in ranking]!=list(range(1,154)):
                raise ValueError('Expected complete saved 153-passage order')
            if len({x['passage_id'] for x in ranking})!=153 or any(not math.isfinite(x['score']) for x in ranking):
                raise ValueError('Malformed ranking scores or IDs')
            if not set(targets[qid])<=set(x['passage_id'] for x in ranking):raise ValueError('Unknown target passage')
        aligned[method]=rows
    return qs,targets,answerable,aligned


def analyze(dataset, manifest, runs):
    qs,targets,labels,aligned=validate_inputs(dataset,manifest,runs)
    result={'status':'DEVELOPMENT ONLY; threshold fitted and evaluated on same data; labels provisional',
        'dataset_sha256':manifest['dataset_sha256'],'corpus_fingerprint':manifest['corpus_fingerprint'],
        'threshold_policy':'predict ANSWERABLE iff saved top-1 score >= threshold; maximize overall accuracy; ties fewer FP then higher threshold; no language refit',
        'headline_method':'bge-m3 (selected from existing unfiltered retrieval result, not new detector score)',
        'positive_class':'ANSWERABLE','zero_division':0,'metric_policy':'Exact designated passage-ID relevance; 300 answerable variants only; Precision divides by K; saved order incl. zero-score ties retained',
        'always_answerable':binary_metrics(list(labels.values()),[True]*len(labels)), 'methods':{}}
    for method,rows in aligned.items():
        ids=sorted(qs);scores=[rows[q]['rankings'][0]['score'] for q in ids]
        threshold,overall=choose_threshold(scores,[labels[q] for q in ids])
        obj={'threshold':threshold,'answerability':{'overall':overall,'per_language':{}},'standard_metrics':{},'predictions':[]}
        for scope in ['all',*LANGUAGES]:
            subset=[q for q in ids if scope=='all' or qs[q]['language']==scope]
            predictions=[rows[q]['rankings'][0]['score']>=threshold for q in subset]
            if scope!='all':obj['answerability']['per_language'][scope]=binary_metrics([labels[q] for q in subset],predictions)
            positives=[q for q in subset if labels[q]]
            obj['standard_metrics'][scope]={'included':len(positives),'excluded_unanswerable':len(subset)-len(positives),'metrics':{}}
            for k in KS:
                each=[passage_metrics([x['passage_id'] for x in rows[q]['rankings']],targets[q],k) for q in positives]
                obj['standard_metrics'][scope]['metrics'][str(k)]={m:sum(v[m] for v in each)/len(each) for m in each[0]}
        obj['predictions']=[{'query_id':q,'language':qs[q]['language'],'proposed_answerable':labels[q],
            'top1_score':rows[q]['rankings'][0]['score'],'prediction':'ANSWERABLE' if rows[q]['rankings'][0]['score']>=threshold else 'UNANSWERABLE'} for q in ids]
        obj['zero_score_diagnostics']={'top1_nonpositive':sum(s<=0 for s in scores),
            'note':'Standard passage metrics preserve saved tie ranks; this does not establish meaningful lexical evidence or factual answerability.'}
        result['methods'][method]=obj
    export=[{'query_id':q,'language':qs[q]['language'],'query_text':qs[q]['text'],'answerable':labels[q],'target_passage_ids':targets[q]} for q in sorted(qs)]
    return result,export


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve();out=args.output.resolve()
    if root/'data' not in out.parents or out.exists():raise ValueError('Use a new private data/ output directory')
    if subprocess.run(['git','check-ignore','-q',str(out)],cwd=root).returncode:raise ValueError('Output is not Git-ignored')
    base=root/'data/expanded-evaluation-v1';paths=[base/'dataset.json',base/'dataset-manifest.json']+[base/'runs'/f'{m}.json' for m in METHODS]
    before={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    dataset=json.loads(paths[0].read_text());manifest=json.loads(paths[1].read_text())
    if before[str(paths[0].relative_to(root))]!=manifest['dataset_sha256']:raise ValueError('Dataset hash mismatch')
    result,export=analyze(dataset,manifest,{m:json.loads((base/'runs'/f'{m}.json').read_text()) for m in METHODS})
    result['input_sha256']=before
    os.umask(0o077);out.mkdir(parents=True)
    (out/'analysis.json').write_text(json.dumps(result,indent=2))
    (out/'queries.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in export))
    with (out/'standard-metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','scope','K','included','excluded_unanswerable','precision_at_k','hit_rate_at_k','passage_mrr_at_k'])
        for m,s in result['methods'].items():
            for scope,d in s['standard_metrics'].items():
                for k,metrics in d['metrics'].items():w.writerow([m,scope,k,d['included'],d['excluded_unanswerable'],*metrics.values()])
    with (out/'answerability.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','scope','threshold','n','accuracy','precision','recall','f1','TP','FP','TN','FN'])
        for m,s in result['methods'].items():
            for scope,d in [('all',s['answerability']['overall']),*s['answerability']['per_language'].items()]:
                w.writerow([m,scope,s['threshold'],d['n'],d['accuracy'],d['precision'],d['recall'],d['f1'],*d['confusion'].values()])
    (out/'EXPORT-NOTES.md').write_text('# Dataset export\n\nProvisional AI-authored labels; human review pending. Boolean answerable fields are candidate annotations, not verified gold. No source passages or reference answers are exported. Targets are whole-passage IDs; original groups, hashes and provenance remain in the protected source dataset. Negative flags are corpus-relative. This development export must remain Git-ignored.\n')
    if any(hashlib.sha256((root/p).read_bytes()).hexdigest()!=h for p,h in before.items()):raise RuntimeError('Input changed during analysis')
    print('Saved seven-method development analysis and 360 text-free-of-source query records. No inputs changed.')

if __name__=='__main__':main()
