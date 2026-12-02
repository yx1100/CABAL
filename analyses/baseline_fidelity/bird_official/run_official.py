"""Run an official BIRD module unmodified (seeded so offline replay is exact).

usage: BIRD_CACHE_DIR=... python run_official.py run.scenario_train --dataset_name ... [official args]
"""
import os, random, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "official_code"))
random.seed(2030)
import torch
torch.manual_seed(2030)
module = sys.argv[1]
sys.argv = [module] + sys.argv[2:]
try:
    runpy.run_module(module, run_name="__main__")
finally:
    from utils.utils import STATS
    print("LLM_STATS", STATS, flush=True)
