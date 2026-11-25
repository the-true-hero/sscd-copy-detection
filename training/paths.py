"""Input locations shared by the local fine-tuning scripts."""

import os
from pathlib import Path

TRAINING = Path(__file__).resolve().parent
ROOT = TRAINING.parent
SPLITS = TRAINING / "splits"
RUN = Path(os.environ.get("SSCD_RUN_DIR", ROOT / "output" / "danbooru")).resolve()
IMAGES = Path(os.environ.get("SSCD_IMAGES", ROOT / "data" / "images")).resolve()
PRETRAINED = ROOT / "checkpoints" / "sscd_disc_mixup.classy.pt"
INITIAL = ROOT / "checkpoints" / "linear-projection-optimized.classy.pt"
