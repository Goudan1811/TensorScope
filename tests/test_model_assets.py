import hashlib
import json
from pathlib import Path
import pytest
from tensorscope import model_assets as assets


def test_source_install_gets_gui_dependency_guidance(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from tensorscope import server
    monkeypatch.setattr(server,'ROOT',tmp_path)
    response=TestClient(server.app).post('/api/model/jobs',json={})
    assert response.status_code==422
    assert '安装采集依赖' in response.json()['detail']
    assert not (tmp_path/'data').exists()


@pytest.fixture
def model(tmp_path, monkeypatch):
    source=tmp_path/'download';source.mkdir()
    payloads={'config.json':b'{"model_type":"qwen3"}', 'model.safetensors':b'fixture weights'}
    records=[]
    for name,payload in payloads.items():
        (source/name).write_bytes(payload)
        records.append({'file':name,'size':len(payload),'sha256':hashlib.sha256(payload).hexdigest()})
    spec={'repo_id':'Qwen/Qwen3-0.6B','revision':'test','files':records}
    monkeypatch.setattr(assets,'ROOT',tmp_path);monkeypatch.setattr(assets,'SPEC',spec)
    return source,tmp_path/'data/models/Qwen3-0.6B'


def test_import_validates_and_copies_without_changing_source(model):
    source,target=model
    assets.import_folder(source,lambda _:None)
    assert assets.ready()
    for item in assets.SPEC['files']:
        assert (target/item['file']).read_bytes()==(source/item['file']).read_bytes()
    assert json.loads((target/'source-manifest.json').read_text())==assets.SPEC


def test_bad_import_preserves_installed_model(model):
    source,target=model
    assets.import_folder(source,lambda _:None)
    original=(target/'model.safetensors').read_bytes()
    (source/'model.safetensors').write_bytes(b'wrong weights')
    with pytest.raises(ValueError,match='model.safetensors'):
        assets.import_folder(source,lambda _:None)
    assert (target/'model.safetensors').read_bytes()==original
    assert assets.ready()


def test_import_cancellation_leaves_no_partial_model(model):
    source,target=model
    with pytest.raises(InterruptedError):
        assets.import_folder(source,lambda _:None,lambda:True)
    assert not (target/'source-manifest.json').exists()


def dataset(root):
    folder=root/'data/datasets/wikitext';folder.mkdir(parents=True)
    (folder/'test.parquet').write_bytes(b'fixture dataset')
    record={'file':'test.parquet','sha256':assets.sha256(folder/'test.parquet')}
    (folder/'source-manifest.json').write_text(json.dumps(record))


def test_prepare_downloads_pinned_files_and_records_hashes(model,monkeypatch):
    import sys
    from types import SimpleNamespace
    source,target=model;dataset(assets.ROOT);calls=[]
    def download(repo,name,revision,local_dir):
        calls.append((repo,name,revision))
        path=Path(local_dir)/name;path.write_bytes((source/name).read_bytes())
        return str(path)
    monkeypatch.setitem(sys.modules,'huggingface_hub',SimpleNamespace(hf_hub_download=download))
    assets.prepare(lambda _:None)
    assert assets.ready() and len(calls)==len(assets.SPEC['files'])
    assert all(revision==assets.MODEL_REV for _,_,revision in calls)


def test_prepare_reuses_imported_model_offline(model,monkeypatch):
    import sys
    source,target=model;dataset(assets.ROOT)
    assets.import_folder(source,lambda _:None)
    monkeypatch.setitem(sys.modules,'huggingface_hub',None)
    spec,_=assets.prepare(lambda _:None)
    assert spec==assets.SPEC and assets.ready()


def test_preview_contains_only_first_block_weights():
    root=Path(__file__).resolve().parents[1]
    m=json.loads((root/'data/snapshots/qwen3-06b-block00-preview/manifest.json').read_text(encoding='utf-8'))
    ids={t['id'] for t in m['tensors']}
    assert m['structure']['blocks']==28 and m['snapshot']['mode']=='preview'
    assert len(ids)==295
    assert all(t['id'].startswith('b00.') for t in m['tensors'] if t['kind']=='weight')
    assert all(not t['id'].startswith(('embedding.','lm_head.','b01.','final.')) for t in m['tensors'])
    assert all(value in ids for t in m['tensors'] for value in (t.get('inputs') or {}).values())
    assert all('\\' not in t['path'] for t in m['tensors'])
    assert not (root/'data/models/Qwen3-0.6B/model.safetensors').exists() or assets.ready()
