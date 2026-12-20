#coding:utf-8

import logging
import os
import random
import time
from datetime import datetime

import numpy as np
import torch

from data import format_ecl_sampling_stats, load_data
from nchm_train import NCHM_train, log_mode_header
from parameter import apply_mode_settings, build_mode_tag, parse_args
from runtime_paths import (
    get_dataset_variant,
    get_partition_tag,
    namespace_root,
    resolve_pes_model_path,
)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.cuda.empty_cache()
args = parse_args()


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_stage2_model_path(model_arg, args_, fold):
    """Resolve the PES checkpoint path for stage-2 loading."""
    return resolve_pes_model_path(model_arg, args_, fold)


def build_log_path(log_dir, args_):
    """Build a stage-2 log file path: out/<dataset>/seed-<seed>/<mode-tag>/<partition>__<ts>.txt."""
    dataset_segment = get_dataset_variant(args_)
    seed_segment = 'seed-{}'.format(int(getattr(args_, 'seed', 209)))
    mode_segment = build_mode_tag(args_)
    suite_tag = str(getattr(args_, 'ablation_suite_tag', '') or '').strip()
    kg_segment = 'kg-conceptnet' if bool(getattr(args_, 'support_use_conceptnet', False)) else 'kg-none'
    if bool(getattr(args_, 'conceptnet_causal_to_main', False)):
        kg_segment += '-main'
    if suite_tag:
        run_dir = os.path.join(log_dir, dataset_segment, seed_segment, suite_tag)
    else:
        run_dir = os.path.join(log_dir, dataset_segment, seed_segment, mode_segment)
    os.makedirs(run_dir, exist_ok=True)
    timestamp = time.strftime('%Y-%m-%d %H_%M_%S', time.localtime())
    if suite_tag:
        filename = '{}__{}__{}__{}.txt'.format(
            get_partition_tag(args_, args_.fold),
            mode_segment,
            kg_segment,
            timestamp,
        )
    else:
        filename = '{}__{}.txt'.format(get_partition_tag(args_, args_.fold), timestamp)
    return os.path.join(run_dir, filename)


setup_seed(args.seed)
# Resolve the three orthogonal modes into low-level switches BEFORE we
# build the log path so the mode tag in the path matches the header.
apply_mode_settings(args)
args.model = resolve_stage2_model_path(namespace_root(args.model, args), args, args.fold)
args.log = build_log_path(args.log, args)

for name in logging.root.manager.loggerDict:
    if 'transformers' in name:
        logging.getLogger(name).setLevel(logging.CRITICAL)

logging.basicConfig(format='%(message)s', level=logging.INFO, filename=args.log, filemode='w')
logger = logging.getLogger(__name__)


def printlog(message: object, printout: object = True) -> object:
    message = '{}: {}'.format(datetime.now(), message)
    if printout:
        print(message)
    logger.info(message)


# Mode banner first -- HSL/branch/fusion before anything else.
log_mode_header(args, printlog)

printlog('Passed args:')
printlog('log path: {}'.format(args.log))
printlog('PES checkpoint: {}'.format(args.model))
printlog('transformer model: {}'.format(args.model_name))
printlog('PES backend: {}'.format(args.pes_backend))
if args.pes_backend == 'bart_cpatt':
    printlog('PES transformer model: {}'.format(args.pes_model_name))
    printlog('CAPPT score normalize: {}'.format(args.cappt_score_normalize))
    printlog('CAPPT attention loss weight: {}'.format(args.cappt_attention_loss_weight))
printlog('dataset: {}'.format(args.dataset))
if str(args.dataset).lower() in {'m', 'meci'}:
    printlog('meci languages: {}'.format(args.meci_languages))
    printlog('meci split: official train/dev/test')
else:
    printlog('fold: {}'.format(args.fold))

if not os.path.exists(args.model):
    raise FileNotFoundError('PES checkpoint not found: {}'.format(args.model))

printlog('Loading data')
train_data, dev_data, test_data, node_event = load_data(args)
for line in format_ecl_sampling_stats(args):
    printlog(line)
print('Data loaded')

if args.n_head > 1 and args.concat is True:
    args.head_number = args.n_head

printlog('\n')
printlog('===========================================================')
printlog('===========================================================')
printlog('====================Train Stage-2 Only=====================')
printlog('===========================================================')
printlog('===========================================================\n')

NCHM_train(args, device, train_data, dev_data, test_data, node_event, printlog)
