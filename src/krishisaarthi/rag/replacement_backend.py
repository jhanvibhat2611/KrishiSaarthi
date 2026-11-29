"""Explicitly approved replacement loader; historical generator code stays intact."""
import functools
import hashlib
from importlib.metadata import version
from pathlib import Path
import platform
import time
from .two_stage import MLXTextBackend

MODEL='mlx-community/Qwen3-8B-4bit'
REVISION='545dc4251c05440727734bcd94334791f6ab0192'


def verify(directory,config):
    directory=Path(directory).resolve()
    if config['model_id']!=MODEL or config['revision']!=REVISION or config['tokenizer_revision']!=REVISION:
        raise ValueError('Replacement checkpoint identity mismatch')
    required = {'config.json', 'model.safetensors', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'special_tokens_map.json', 'added_tokens.json'}
    if set(config['files']) != required:
        raise ValueError('Incomplete replacement checkpoint manifest')
    if config['inference'].get('enable_thinking') is not False:
        raise ValueError('Replacement must explicitly disable thinking')
    for name,spec in config['files'].items():
        path=(directory/name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or path.stat().st_size!=spec['size']:
            raise ValueError('Replacement checkpoint file missing or size mismatch')
        with path.open('rb') as stream:
            if 'sha256' in spec:
                actual=hashlib.file_digest(stream,'sha256').hexdigest();expected=spec['sha256']
            else:
                data=stream.read();actual=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest();expected=spec['git_blob_sha1']
        if actual!=expected:raise ValueError('Replacement checkpoint hash mismatch')
    return directory


class ReplacementBackend(MLXTextBackend):
    def __init__(self,directory,config):
        directory=verify(directory,config)
        if platform.system()!='Darwin' or platform.machine()!='arm64':raise ValueError('Apple Silicon required')
        for package,pin in config['packages'].items():
            if version(package)!=pin:raise ValueError('Pinned dependency mismatch')
        import mlx.core as mx
        from mlx_lm import load
        if not mx.metal.is_available():raise ValueError('Metal unavailable')
        self.config=config;self.mx=mx;self.memory_limit_bytes=6*1024**3
        mx.set_memory_limit(self.memory_limit_bytes);mx.set_cache_limit(256*1024**2);mx.reset_peak_memory()
        start=time.perf_counter()
        self.model,self.tokenizer=load(str(directory),tokenizer_config={'local_files_only':True,'trust_remote_code':False})
        mx.eval(self.model.parameters())
        self.tokenizer.apply_chat_template=functools.partial(self.tokenizer.apply_chat_template,enable_thinking=False)
        self.load_seconds=time.perf_counter()-start;self.load_peak_bytes=mx.get_peak_memory()
        self.last_metrics={};self.last_output_text=''
