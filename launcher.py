"""Portable desktop entry point; no parent workspace or system Python dependency."""
from pathlib import Path
import json
import logging
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')


def main():
    (ROOT/'logs').mkdir(exist_ok=True)
    logfile=(ROOT/'logs'/'viewer.log').open('a',encoding='utf-8',buffering=1)
    sys.stdout=sys.stderr=logfile
    logging.basicConfig(stream=logfile,level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    state=ROOT/'.runtime'/'server.json'
    try:
        previous=json.loads(state.read_text(encoding='utf-8'))
        url=f"http://127.0.0.1:{int(previous['port'])}"
        with urllib.request.urlopen(url+'/api/health',timeout=1) as r:
            health=json.load(r)
        if health.get('project_dir')==str(ROOT):
            if '--no-browser' not in sys.argv: webbrowser.open(url)
            return
    except (OSError,ValueError,KeyError): pass
    import uvicorn
    from tensorscope import server
    logging.info('Initializing offline preview catalog.')
    server.initialize()
    sock=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
    config=uvicorn.Config(server.app,host='127.0.0.1',port=port,log_config=None,access_log=False)
    runner=uvicorn.Server(config);server.SERVER=runner
    state.parent.mkdir(exist_ok=True)
    state.write_text(json.dumps({'port':port,'pid':os.getpid(),'project_dir':str(ROOT)}),encoding='utf-8')
    url=f'http://127.0.0.1:{port}'
    logging.info('Viewer ready at %s',url)
    if '--no-browser' not in sys.argv:
        def open_when_ready():
            for _ in range(80):
                if runner.started: webbrowser.open(url);return
                time.sleep(.1)
        threading.Thread(target=open_when_ready,daemon=True).start()
    def idle_watch():
        while not runner.should_exit:
            if server.LAST_HEARTBEAT and time.monotonic()-server.LAST_HEARTBEAT>180:
                logging.info('No viewer heartbeat for 180s; stopping service.')
                runner.should_exit=True
            time.sleep(5)
    threading.Thread(target=idle_watch,daemon=True).start()
    try: runner.run(sockets=[sock])
    finally:
        sock.close()
        try:
            if json.loads(state.read_text(encoding='utf-8')).get('pid')==os.getpid(): state.unlink()
        except (OSError,ValueError): pass


if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        (ROOT/'logs').mkdir(exist_ok=True)
        (ROOT/'logs'/'startup-error.log').write_text(traceback.format_exc(),encoding='utf-8')
        if '--no-browser' not in sys.argv:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0,'启动失败。详情已写入项目 logs/startup-error.log。可双击“修复运行环境.vbs”后重试。','TensorScope',16)
        raise
