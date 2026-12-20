#coding:utf-8

# This project is for Roberta model.
import logging
import os
import random
import time

import numpy as np
import torch
from datetime import datetime
from data import format_ecl_sampling_stats, load_data
from parameter import parse_args
from nchm_train import NCHM_train
from pes_train import PES_train
from runtime_paths import get_partition_tag, namespace_root, resolve_pes_model_path

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.cuda.empty_cache()
# load parameters
args = parse_args()

# set seed for random number
def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
setup_seed(args.seed)

log_root = namespace_root(args.log, args)
model_root = namespace_root(args.model, args)
os.makedirs(log_root, exist_ok=True)
os.makedirs(model_root, exist_ok=True)

args.log = os.path.join(log_root, 'lr' + str(args.lr) + 't_lr' + str(args.t_lr) +'mlp_lr' + str(args.mlp_lr))
args.model = resolve_pes_model_path(model_root, args, args.fold)

os.makedirs(args.log, exist_ok=True)

t = time.strftime('%Y-%m-%d %H_%M_%S', time.localtime())
partition_tag = get_partition_tag(args, args.fold)
args.log = os.path.join(args.log, partition_tag + '__' + t + '.txt')

# refine
for name in logging.root.manager.loggerDict:
    if 'transformers' in name:
        logging.getLogger(name).setLevel(logging.CRITICAL)

logging.basicConfig(format='%(message)s', level=logging.INFO,
                    filename=args.log,
                    filemode='w')

logger = logging.getLogger(__name__)


def printlog(message: object, printout: object = True) -> object:
    message = '{}: {}'.format(datetime.now(), message)
    if printout:
        print(message)
    logger.info(message)


# load Roberta model
printlog('Passed args:')
printlog('log path: {}'.format(args.log))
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
printlog('PES checkpoint: {}'.format(args.model))

# load data tsv file
printlog('Loading data')

train_data, dev_data, test_data, node_event = load_data(args)
for line in format_ecl_sampling_stats(args):
    printlog(line)

print('Data loaded')

printlog('\n')
printlog('===========================================================')
printlog('===========================================================')
printlog('======================Train PES module=====================')
printlog('===========================================================')
printlog('===========================================================\n')

if getattr(args, 'joint_from_pretrained', False):
    joint_init = str(getattr(args, 'joint_pes_init_checkpoint', '') or '').strip()
    if joint_init:
        printlog(
            'Skipping PES pretraining: joint query-expert run warm-starts from '
            'the saved PES checkpoint {}.'.format(joint_init)
        )
    else:
        printlog('Skipping PES pretraining: joint query-expert run starts directly from pretrained RoBERTa.')
else:
    PES_train(args, device, train_data, dev_data, test_data, node_event, printlog)

printlog('\n')
printlog('===========================================================')
printlog('===========================================================')
printlog('======================Train NCHM module=====================')
printlog('===========================================================')
printlog('===========================================================\n')

if args.n_head > 1:
    if args.concat == True:
        args.head_number = args.n_head

NCHM_train(args, device, train_data, dev_data, test_data, node_event, printlog)


