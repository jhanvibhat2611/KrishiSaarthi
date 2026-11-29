#!/usr/bin/env python3
"""Score an explicit reviewed QA export; never load models or create labels."""
import argparse
import hashlib
import json
from pathlib import Path
from krishisaarthi.evaluation.answer_metrics import evaluate_answers
from krishisaarthi.evaluation.qa_adapters import save_private


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviews',type=Path,required=True)
    parser.add_argument('--output-name',required=True,help='New JSON filename under Git-ignored data/')
    parser.add_argument('--allow-provisional',action='store_true',help='Explicitly permit AI-assessed labels; output remains provisional')
    args=parser.parse_args()
    raw=args.reviews.read_bytes();export=json.loads(raw)
    result=evaluate_answers(export['rows'],allow_provisional=args.allow_provisional)
    result['review_export_sha256']=hashlib.sha256(raw).hexdigest()
    result['reference_scoring_basis']='Explicit supplied review export; not inferred from generated output'
    save_private(Path.cwd(),args.output_name,result)
    print('Saved private QA metrics:',args.output_name,'(',result['annotation_status'],')')

if __name__=='__main__':main()
