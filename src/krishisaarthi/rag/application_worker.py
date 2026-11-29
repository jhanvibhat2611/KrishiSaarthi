"""One bounded local MLX process per request; private pipes, no source/query logs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from .handles import OutputFailure


class LocalDecoder:
    def __init__(self, root, model="4b"):
        if model not in ("4b", "8b"):raise ValueError("Unapproved generator")
        self.model = model
        self.root = Path(root).resolve()
        self.python = self.root/'.venv-rag/bin/python'
        if not self.python.is_file():
            raise ValueError('Existing pinned MLX environment unavailable')
        self.lock = threading.Lock()
        self.last_metrics = {}
        self.last_output_text = ""

    def decode(self, messages, max_tokens):
        if not self.lock.acquire(blocking=False):
            raise OutputFailure('busy', 'Another local generation is running')
        self.last_metrics = {}
        self.last_output_text = ""
        try:
            env = {**os.environ, 'PYTHONPATH': str(self.root/'src'), 'HF_HUB_OFFLINE': '1',
                   'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
            try:
                run = subprocess.run([str(self.python), '-m', 'krishisaarthi.rag.application_worker', str(self.root), self.model],
                    input=json.dumps({'messages': messages, 'max_tokens': max_tokens}),
                    capture_output=True, text=True, timeout=180, env=env, cwd=self.root)
            except subprocess.TimeoutExpired as exc:
                raise OutputFailure('timeout', 'Local generation exceeded the time limit') from exc
            if run.returncode:
                raise OutputFailure('worker_failure', 'Local model process failed')
            try:
                result = json.loads(run.stdout)
            except ValueError as exc:
                raise OutputFailure('worker_protocol', 'Invalid local worker response') from exc
            self.last_metrics = result.get('metrics', {})
            self.last_output_text = result.get('raw', '')
            if result.get('error'):
                raise OutputFailure(result['error'], 'Local generation failed')
            return result['raw']
        finally:
            self.lock.release()


def main():
    # Not an HTTP endpoint. The parent creates this private stdin/stdout channel.
    root = Path(sys.argv[1]).resolve()
    backend = None
    try:
        request = json.loads(sys.stdin.read(200000))
        if request['max_tokens'] != 512:
            raise ValueError('Unsupported output budget')
        model = sys.argv[2] if len(sys.argv)>2 else '4b'
        if model == '8b':
            from .replacement_backend import ReplacementBackend
            config = json.loads((root/'configs/mlx-generator-8b.json').read_text())
            backend = ReplacementBackend(root/'data/models/qwen3-8b-mlx'/config['revision'], config)
        elif model == '4b':
            config = json.loads((root/'configs/mlx-generator.json').read_text())
            if config['revision'] != '50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b':
                raise ValueError('Unapproved checkpoint')
            from .two_stage import MLXTextBackend
            backend = MLXTextBackend(root/'data/models/qwen3-4b-mlx'/config['revision'], config)
        else:
            raise ValueError('Unapproved checkpoint')
        ids = backend.tokenizer.apply_chat_template(request['messages'], tokenize=True, add_generation_prompt=True)
        if len(ids) + 512 > config['inference']['context_limit']:
            raise OutputFailure('context_overflow', 'Prompt exceeds context; no truncation')
        raw = backend.decode(request['messages'], 512)
        if backend.last_metrics['mlx_peak_bytes'] > 6*1024**3:
            raise OutputFailure('resource_limit', 'Memory budget exceeded')
        output = {'raw': raw, 'metrics': {**backend.last_metrics, 'load_seconds': backend.load_seconds,
                                        'model_revision': config['revision']}}
    except Exception as exc:
        output = {'error': getattr(exc, 'category', 'model_runtime_error'), 'raw': getattr(backend, 'last_output_text', ''),
                  'metrics': getattr(backend, 'last_metrics', {})}
    print(json.dumps(output, ensure_ascii=False))

if __name__ == '__main__':
    main()
