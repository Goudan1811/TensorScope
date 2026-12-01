"""Asset entry point used by the isolated capture worker."""
import os
import sys
from pathlib import Path
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tensorscope.model_assets import prepare, sha256, MODEL_REV, MODEL_ID, DATASET_REV
if __name__ == '__main__':
    prepare(lambda message: print(message, flush=True))
