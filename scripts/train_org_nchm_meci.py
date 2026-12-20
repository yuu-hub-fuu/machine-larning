import importlib
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
ORG_ROOT = REPO_ROOT / 'org' / 'NCHM-realorg'

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data import load_data
from parameter import parse_args
from runtime_paths import get_partition_tag, namespace_root, resolve_pes_model_path


def _normalize_dataset_name(dataset_name):
    dataset_name = str(dataset_name).lower()
    if dataset_name == 'm':
        return 'meci'
    if dataset_name == 'e':
        return 'ecl'
    return dataset_name


def _normalize_document(document):
    doc_array = np.array(document, dtype=object)
    if doc_array.ndim == 1:
        doc_array = np.expand_dims(doc_array, axis=0)
    return doc_array


def _convert_documents_for_org(documents):
    return np.array([_normalize_document(document) for document in documents], dtype=object)


def _resolve_source_pes_path(args):
    if str(args.model).endswith('.pth'):
        return args.model
    return resolve_pes_model_path(namespace_root(args.model, args), args, args.fold)


def _build_log_path(args):
    log_root = namespace_root(args.log, args)
    run_dir = os.path.join(
        log_root,
        'org-original-nchm',
        'lr{}t_lr{}mlp_lr{}'.format(args.lr, args.t_lr, args.mlp_lr),
    )
    os.makedirs(run_dir, exist_ok=True)
    timestamp = time.strftime('%Y-%m-%d %H_%M_%S', time.localtime())
    partition_tag = get_partition_tag(args, args.fold)
    return os.path.join(run_dir, '{}__{}.txt'.format(partition_tag, timestamp))


def _load_org_nchm_train():
    if str(ORG_ROOT) not in sys.path:
        sys.path.insert(0, str(ORG_ROOT))

    for module_name in ('nchm_train', 'model', 'utils'):
        sys.modules.pop(module_name, None)

    return importlib.import_module('nchm_train').NCHM_train


def main():
    os.chdir(REPO_ROOT)
    args = parse_args()
    args.dataset = _normalize_dataset_name(getattr(args, 'dataset', 'meci'))
    if args.dataset != 'meci':
        raise ValueError('This bridge script only supports MECI. Got dataset={}'.format(args.dataset))

    source_pes_path = _resolve_source_pes_path(args)
    if not os.path.exists(source_pes_path):
        raise FileNotFoundError('PES checkpoint not found: {}'.format(source_pes_path))

    args.model = source_pes_path
    args.log = _build_log_path(args)

    for name in logging.root.manager.loggerDict:
        if 'transformers' in name:
            logging.getLogger(name).setLevel(logging.CRITICAL)

    logging.basicConfig(format='%(message)s', level=logging.INFO, filename=args.log, filemode='w')
    logger = logging.getLogger(__name__)

    def printlog(message, printout=True):
        message = '{}: {}'.format(datetime.now(), message)
        if printout:
            print(message)
        logger.info(message)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    printlog('Passed args:')
    printlog('dataset: {}'.format(args.dataset))
    printlog('meci languages: {}'.format(args.meci_languages))
    printlog('meci split: official train/dev/test')
    printlog('transformer model: {}'.format(args.model_name))
    printlog('PES checkpoint: {}'.format(args.model))
    printlog('log path: {}'.format(args.log))
    printlog('Loading MECI data for original org NCHM')

    train_documents, dev_documents, test_documents, node_event = load_data(args)
    train_data = _convert_documents_for_org(train_documents)
    dev_data = _convert_documents_for_org(dev_documents)
    test_data = _convert_documents_for_org(test_documents)

    printlog(
        'Prepared org-format MECI documents: train={}, dev={}, test={}'.format(
            len(train_data), len(dev_data), len(test_data)
        )
    )

    org_nchm_train = _load_org_nchm_train()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.cuda.empty_cache()

    if args.n_head > 1 and args.concat is True:
        args.head_number = args.n_head

    printlog('\n')
    printlog('===========================================================')
    printlog('===========================================================')
    printlog('==================Train Original NCHM======================')
    printlog('===========================================================')
    printlog('===========================================================\n')

    org_nchm_train(args, device, train_data, dev_data, test_data, node_event, printlog)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
