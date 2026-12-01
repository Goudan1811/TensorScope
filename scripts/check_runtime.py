"""Import the real runtime dependencies before the installer reports success."""
from pathlib import Path
import argparse
import importlib
import json
import platform
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    modules = ['numpy', 'fastapi', 'uvicorn', 'psutil', 'pydantic_core']
    if args.capture:
        modules += ['torch', 'transformers', 'tokenizers', 'pyarrow', 'huggingface_hub']
    for name in modules:
        importlib.import_module(name)
    if args.capture:
        import torch
        matrix = torch.eye(2, dtype=torch.bfloat16)
        assert torch.equal(matrix @ matrix, matrix)
    else:
        from tensorscope.server import app
        assert app.title == 'TensorScope'
        assert 'torch' not in sys.modules
    print(json.dumps({'status': 'ready', 'mode': 'capture' if args.capture else 'viewer',
                      'python': platform.python_version(), 'modules': modules}))


if __name__ == '__main__':
    main()
