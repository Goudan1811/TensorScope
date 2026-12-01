"""GUI-managed model download/import worker, without model inference."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
from tensorscope.model_assets import prepare, import_folder
import psutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--source', default='')
    args = parser.parse_args()
    if not all(c.isalnum() or c in '-_' for c in args.job):
        parser.error('invalid job')
    folder = ROOT / 'data/cache/jobs' / args.job
    folder.mkdir(parents=True, exist_ok=True)
    state = dict(id=args.job, kind='model', mode='model', status='running',
                 started=time.time(), pid=os.getpid(), process_created=psutil.Process().create_time())

    def progress(message):
        if (folder / 'cancel').exists():
            raise InterruptedError('已取消模型准备')
        state.update(message=message, elapsed_s=round(time.time()-state['started'], 1))
        temp = folder / 'state.tmp'
        temp.write_text(json.dumps(state, ensure_ascii=False), encoding='utf-8')
        temp.replace(folder / 'state.json')
        print(message, flush=True)

    try:
        progress('准备 Qwen3-0.6B 权重')
        cancelled = lambda: (folder / 'cancel').exists()
        if args.source:
            import_folder(args.source, progress, cancelled)
        prepare(progress, cancelled)
        progress('模型就绪；点击“新建采集”运行前向并保存中间量')
        state['status'] = 'complete'
    except BaseException as exc:
        state.update(status='cancelled' if isinstance(exc, InterruptedError) else 'failed',
                     message=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    (folder / 'state.json').write_text(json.dumps(state, ensure_ascii=False), encoding='utf-8')
    return 0 if state['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
