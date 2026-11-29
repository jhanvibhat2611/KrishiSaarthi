"""Separate QA and answerability scoring with explicit annotation provenance.

No default review, inference-time labels, invented ratings or silent failure drops.
The caller provides a separately reviewed evaluation export. Provisional AI review
requires explicit opt-in and is never labeled human-verified accuracy.
"""
from collections import Counter
import regex
import unicodedata


def tokens(text):
    # Unicode-preserving, deterministic normalization; no English-only stop words.
    return regex.findall(r'[\p{L}\p{M}\p{N}]+', unicodedata.normalize('NFKC', text).casefold())


def exact_and_f1(prediction, references):
    if not references or any(not isinstance(r,str) or not r.strip() for r in references):
        raise ValueError('Require nonempty independently reviewed reference answers')
    p=tokens(prediction)
    def score(reference):
        r=tokens(reference);overlap=sum((Counter(p)&Counter(r)).values())
        return float(p==r), (2*overlap/(len(p)+len(r)) if p and r else float(p==r))
    values=[score(r) for r in references]
    return max(v[0] for v in values), max(v[1] for v in values)


def evaluate_answers(rows, *, allow_provisional=False):
    if not rows:raise ValueError('Empty evaluation')
    keys=[(r['query_id'],r['arm']) for r in rows]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate query/arm')
    for r in rows:
        if r['language'] not in ('en','hi','hinglish'):raise ValueError('Unknown language')
        if r['status'] not in ('answer','abstain','uncertain','error'):raise ValueError('Unknown outcome')
        if type(r['answerable']) is not bool:raise ValueError('Missing answerability label')
        provenance=r.get('review_provenance')
        if provenance not in ('human_verified','ai_provisional'):raise ValueError('Pending or missing review')
        if provenance=='ai_provisional' and not allow_provisional:raise ValueError('Provisional review requires explicit opt-in')
        if not isinstance(r.get('review_id'),str) or not r['review_id'].strip():raise ValueError('Missing traceable review record')
        if r['status']=='answer' and not r.get('answer','').strip():raise ValueError('Empty answer')
        if r['status']!='answer' and r.get('answer'):raise ValueError('Non-answer outcome contains answer')
        if r['answerable'] and not r.get('references'):raise ValueError('Missing reference for answerable query')
        if not r['answerable'] and r.get('references'):raise ValueError('Unanswerable with positive reference')
    def summary(items):
        tp=fp=tn=fn=0;qa=[];failures=uncertain=0
        for r in items:
            outcome=r['status'];positive=r['answerable']
            if outcome=='error':failures+=1
            elif outcome=='uncertain':uncertain+=1
            elif outcome=='answer':
                tp+=positive;fp+=not positive
            else:fn+=positive;tn+=not positive
            if positive:
                qa.append(exact_and_f1(r['answer'],r['references']) if outcome=='answer' else (0.,0.))
        divide=lambda a,b: a/b if b else None
        decided=tp+fp+tn+fn
        return {'attempted':len(items),'answerable':sum(r['answerable'] for r in items),
            'unanswerable':sum(not r['answerable'] for r in items),'generation_failures':failures,
            'uncertain':uncertain,'decided':decided,'decision_coverage':divide(decided,len(items)),
            'answerability_confusion':{'true_answerable':tp,'false_answerable':fp,'true_unanswerable':tn,'false_unanswerable':fn},
            'answerability_accuracy_all_attempts':divide(tp+tn,len(items)),
            'answerability_accuracy_decided_only':divide(tp+tn,decided),
            'answerability_precision':divide(tp,tp+fp),'answerability_recall_decided_only':divide(tp,tp+fn),
            'answerability_f1_decided_only':divide(2*tp,2*tp+fp+fn),
            'qa_reference_count':len(qa),'qa_exact_match':divide(sum(v[0] for v in qa),len(qa)),
            'qa_token_f1':divide(sum(v[1] for v in qa),len(qa))}
    arms=sorted({r['arm'] for r in rows})
    return {'annotation_status':'provisional_AI_assessed' if any(r['review_provenance']=='ai_provisional' for r in rows) else 'human_verified',
        'metric_notes':['Token overlap is not factual correctness or faithfulness.',
                        'Errors and uncertain outcomes stay in all-attempt accuracy and QA denominators.',
                        'Binary precision/recall/F1 cover decided outcomes only; inspect coverage and failures.'],
        'by_arm':{a:summary([r for r in rows if r['arm']==a]) for a in arms},
        'by_language':{l:{a:summary([r for r in rows if r['arm']==a and r['language']==l]) for a in arms}
                       for l in sorted({r['language'] for r in rows})}}
