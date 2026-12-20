# coding: utf-8

import logging
import os
import random
import time
from datetime import datetime

import numpy as np
import torch

from data import format_ecl_sampling_stats, load_data
from parameter import parse_args
from pes_train import PES_train
from runtime_paths import get_partition_tag, namespace_root, resolve_pes_model_path


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache()
args = parse_args()


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


setup_seed(args.seed)

log_root = namespace_root(args.log, args)
model_root = namespace_root(args.model, args)
os.makedirs(log_root, exist_ok=True)
os.makedirs(model_root, exist_ok=True)

args.log = os.path.join(log_root, "pes_lr" + str(args.t_lr))
args.model = resolve_pes_model_path(model_root, args, args.fold)
os.makedirs(args.log, exist_ok=True)

timestamp = time.strftime("%Y-%m-%d %H_%M_%S", time.localtime())
partition_tag = get_partition_tag(args, args.fold)
args.log = os.path.join(args.log, partition_tag + "__" + timestamp + ".txt")

for name in logging.root.manager.loggerDict:
    if "transformers" in name:
        logging.getLogger(name).setLevel(logging.CRITICAL)

logging.basicConfig(format="%(message)s", level=logging.INFO, filename=args.log, filemode="w")
logger = logging.getLogger(__name__)


def printlog(message, printout=True):
    message = "{}: {}".format(datetime.now(), message)
    if printout:
        print(message)
    logger.info(message)


printlog("Passed args:")
printlog("log path: {}".format(args.log))
printlog("transformer model: {}".format(args.model_name))
printlog("PES backend: {}".format(args.pes_backend))
if args.pes_backend == 'bart_cpatt':
    printlog("PES transformer model: {}".format(args.pes_model_name))
    printlog("CAPPT score normalize: {}".format(args.cappt_score_normalize))
    printlog("CAPPT attention loss weight: {}".format(args.cappt_attention_loss_weight))
printlog("dataset: {}".format(args.dataset))
printlog("fold: {}".format(args.fold))
printlog("PES checkpoint: {}".format(args.model))
printlog("Loading data")

train_data, dev_data, test_data, node_event = load_data(args)
for line in format_ecl_sampling_stats(args):
    printlog(line)
print("Data loaded")

pes_init_seed = int(getattr(args, "pes_init_seed", -1))
if pes_init_seed >= 0:
    setup_seed(pes_init_seed)
    printlog(
        "PES init seed override: {} (document split stays on --seed {})".format(
            pes_init_seed, args.seed
        )
    )

PES_train(args, device, train_data, dev_data, test_data, node_event, printlog)
