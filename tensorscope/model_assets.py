"""Pinned Qwen3 assets: bounded verification and local-folder import."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / 'config/model-source.json').read_text(encoding='utf-8'))
MODEL_ID = SPEC['repo_id']
MODEL_REV = SPEC['revision']
DATASET_REV = 'b08601e04326c79dfdd32d625aee71d232d685c3'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def checked_file(path, record):
    return (path.is_file() and path.stat().st_size == record['size']
            and sha256(path) == record['sha256'])


def ready():
    """Fast status; imports/downloads perform the full SHA256 verification."""
    folder = ROOT / 'data/models/Qwen3-0.6B'
    try:
        source = json.loads((folder / 'source-manifest.json').read_text(encoding='utf-8'))
        return (source == SPEC and all((folder / f['file']).is_file()
                and (folder / f['file']).stat().st_size == f['size'] for f in SPEC['files']))
    except (OSError, ValueError):
        return False


def import_folder(source, progress=print, cancel=lambda: False):
    source = Path(source).expanduser().resolve()
    if not source.is_dir():
        raise ValueError('请选择包含 config.json 和 model.safetensors 的 Qwen3-0.6B 文件夹')
    target = ROOT / 'data/models/Qwen3-0.6B'
    target.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for record in SPEC['files']:
        if cancel():
            raise InterruptedError('已取消模型导入')
        name = record['file']
        path = source / name
        if not path.exists() and name in ('LICENSE', 'README.md'):
            path = ROOT / 'THIRD_PARTY' / ('Qwen3-LICENSE' if name == 'LICENSE' else 'Qwen3-MODEL-CARD.md')
        progress('校验 SHA256：' + name)
        if not checked_file(path, record):
            raise ValueError(f'{name} 缺失或与固定官方版本不一致；请下载 README 指定 revision 的原始 BF16 文件')
        paths.append((path, record))
    if source == target.resolve():
        (target / 'source-manifest.json').write_text(json.dumps(SPEC, indent=2), encoding='utf-8')
        return SPEC
    required = sum(r['size'] for _, r in paths)
    if shutil.disk_usage(target.parent).free < required + 256 * 2**20:
        raise ValueError('模型导入至少需要约 1.7 GiB 可用空间')
    with tempfile.TemporaryDirectory(prefix='model-import-', dir=target.parent) as staging:
        stage = Path(staging)
        for path, record in paths:
            progress('复制模型文件：' + record['file'])
            with path.open('rb') as src, (stage / record['file']).open('wb') as dst:
                while chunk := src.read(8 * 2**20):
                    if cancel():
                        raise InterruptedError('已取消模型导入')
                    dst.write(chunk)
            if not checked_file(stage / record['file'], record):
                raise ValueError('复制校验失败：' + record['file'])
        target.mkdir(exist_ok=True)
        for _, record in paths:
            os.replace(stage / record['file'], target / record['file'])
        (target / 'source-manifest.json').write_text(json.dumps(SPEC, indent=2), encoding='utf-8')
    return SPEC


def prepare(progress=print, cancel=lambda: False):
    """Reuse an imported model, or download the pinned upstream files."""
    target = ROOT / 'data/models/Qwen3-0.6B'
    if ready():
        progress('复用已导入的 Qwen3-0.6B 官方 BF16 权重')
    else:
        from huggingface_hub import hf_hub_download
        target.mkdir(parents=True, exist_ok=True)
        for record in SPEC['files']:
            if cancel():
                raise InterruptedError('已取消下载')
            path = target / record['file']
            if not checked_file(path, record):
                progress('下载并校验：' + record['file'])
                path = Path(hf_hub_download(MODEL_ID, record['file'], revision=MODEL_REV, local_dir=target))
                if not checked_file(path, record):
                    raise ValueError('官方文件 SHA256 校验失败：' + record['file'])
        (target / 'source-manifest.json').write_text(json.dumps(SPEC, indent=2), encoding='utf-8')
    dsdir = ROOT / 'data/datasets/wikitext'
    ds = json.loads((dsdir / 'source-manifest.json').read_text(encoding='utf-8'))
    if sha256(dsdir / ds['file']) != ds['sha256']:
        raise ValueError('WikiText-2 test 分片校验失败，请重新获取项目附带的测试语料')
    return SPEC, ds
