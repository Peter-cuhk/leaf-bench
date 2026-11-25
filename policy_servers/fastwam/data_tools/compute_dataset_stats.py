"""Precompute FastWAM's dataset_stats.json once (so training ranks never race on it), with FastWAM's own code path.

Composes the training config exactly as scripts/train.py does, forces pretrained_norm_stats=null, and instantiates the
train dataset: RobotVideoDataset then calls BaseLerobotDataset.get_dataset_stats(processor) and writes
<out_dir>/dataset_stats.json (upstream behavior on the main process). No GPU, no video decoding.
usage (from policy/FastWAM/FastWAM, PYTHONPATH=src, LFF_FASTWAM_DATA set):
  python <path>/data_tools/compute_dataset_stats.py <out_dir> task=lff_uncond_2cam224_1e-4
"""
import os
import sys

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from fastwam.utils import misc
from fastwam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()
out_dir = sys.argv[1]
overrides = sys.argv[2:] + ["data.train.pretrained_norm_stats=null"]
code = os.getcwd()
with initialize_config_dir(config_dir=os.path.join(code, "configs"), version_base="1.3"):
    cfg = compose(config_name="train", overrides=overrides)
target = os.path.join(out_dir, "dataset_stats.json")
assert not os.path.exists(target), f"{target} exists; refusing to overwrite"
misc.register_work_dir(out_dir)
ds = instantiate(cfg.data.train)
print("wrote", target, "frames:", len(ds))
