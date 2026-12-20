# -*- coding: utf-8 -*-
import numpy as np
import random
from collections import Counter
from pathlib import Path

from .meci_loader import load_meci_data


def load_data(args):
    dataset = str(getattr(args, 'dataset', 'ecl')).lower()
    if dataset in {'m', 'meci'}:
        return load_meci_data(args)

    return _load_ecl_data(args)


def _load_dict_npy(path):
    """Load a dict saved either as a real .npy object array (original data) or as
    a plain pickle (augmented data written off a newer numpy, which np.load on an
    older numpy can't read due to numpy._core references)."""
    try:
        return np.load(path, allow_pickle=True, encoding='latin1').item()
    except Exception:
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)


def _load_ecl_data(args):
    database_dir = Path(getattr(args, 'ecl_database_dir', './data/database'))
    data_document = _load_dict_npy(str(database_dir / 'train_data.npy'))
    data_event = _load_dict_npy(str(database_dir / 'train_event_data.npy'))
    if getattr(args, 'ecl_split_mode', 'fold') == 'ctb_10fold':
        return _load_ctb_10fold(args, data_document, data_event)
    if getattr(args, 'ecl_split_mode', 'fold') == 'maven_ere':
        train_data = []
        dev_data = []
        test_data = []
        for topic in sorted(data_document.keys(), key=str):
            document_names = sorted(data_document[topic].keys())
            if str(topic) == '37':
                # MAVEN augmentation mirrors every split in the serialized
                # database.  Evaluation must stay on original documents only.
                dev_data.extend(data_document[topic][document] for document in document_names
                                if '#aug' not in str(document))
            elif str(topic) == '41':
                test_data.extend(data_document[topic][document] for document in document_names
                                 if '#aug' not in str(document))
            else:
                train_data.extend(data_document[topic][document] for document in document_names)
        if str(getattr(args, 'ecl_pair_sampling', 'none')) == 'cpatt_author_like':
            train_data, dev_data, test_data = _apply_cpatt_author_like_sampling(
                train_data, dev_data, test_data, args)
        else:
            _record_ecl_sampling_stats(args, 'maven_ere', data_dev=dev_data,
                                       train_data=train_data, test_data=test_data)
        return train_data, dev_data, test_data, data_event

    data_dev = []
    data_train = {}
    for topic in data_document:
        if topic != '37' and topic != '41':
            for document in data_document[topic]:
                data = data_document[topic][document].copy()
                data_train[document]= data
        else:
            for document_dev in data_document[topic]:
                if '#aug' in document_dev:
                    continue  # dev (topic 37/41) stays ORIGINAL only; never augmented copies
                data = data_document[topic][document_dev].copy()
                data_dev.append(data)
    # Only ORIGINAL docs define the folds (reproducible split; identical to the
    # no-augmentation case when no #aug docs exist). Augmented docs keyed
    # "<base>#aug<k>" are NEVER placed in dev/test and always follow their base
    # doc's fold, so they appear ONLY in training -> no augmentation leakage.
    aug_by_base = {}
    orig_docs = []
    for doc in data_train.keys():
        if '#aug' in doc:
            aug_by_base.setdefault(doc.split('#aug')[0], []).append(doc)
        else:
            orig_docs.append(doc)
    doc_name = sorted(orig_docs)
    split_rng = random.Random(int(getattr(args, 'split_seed', 209)))
    split_rng.shuffle(doc_name)
    doc_num = len(doc_name)
    fold_docs = [
        doc_name[0: int(doc_num / 5)],
        doc_name[int(doc_num / 5): int(doc_num / 5) * 2],
        doc_name[int(doc_num / 5) * 2: int(doc_num / 5) * 3],
        doc_name[int(doc_num / 5) * 3: int(doc_num / 5) * 4],
        doc_name[int(doc_num / 5) * 4:],
    ]
    test_fold = int(args.fold) - 1
    test_doc = fold_docs[test_fold]
    train_doc = [d for i, fd in enumerate(fold_docs) if i != test_fold for d in fd]
    train_aug_doc = [a for base in train_doc for a in aug_by_base.get(base, [])]
    test_data = get_fold_data(data_train, test_doc)            # originals only
    train_data = get_fold_data(data_train, train_doc) + get_fold_data(data_train, train_aug_doc)

    if getattr(args, 'ecl_pair_sampling', 'none') == 'cpatt_author_like':
        train_data, dev_data, test_data = _apply_cpatt_author_like_sampling(
            train_data,
            data_dev,
            test_data,
            args,
        )
    else:
        _record_ecl_sampling_stats(args, 'none', data_dev=data_dev, train_data=train_data, test_data=test_data)
        dev_data = data_dev

    return train_data, dev_data, test_data, data_event

def _load_ctb_10fold(args, data_document, data_event):
    """10-fold CV for Causal-TimeBank (intra-sentence only).

    --ctb_split_unit picks the partition granularity:
      'instance' (default, matches the standard benchmark
        EventCausalityIdentification/preprocess_causaltb.py: shuffle ALL intra
        candidate PAIRS and 10-fold them -> same document may appear in both
        train and test; this is the comparable literature protocol), or
      'document' (stricter, no document leakage; lower but cleaner numbers).

    The partition uses a FIXED --ctb_split_seed (independent of --seed) so the 3
    per-seed experiments share one split; only model init varies. For fold k:
        test = fold k, dev = fold (k+1)%nfold, train = the rest (+ #aug, TRAIN
        only). Augmented "<doc>#aug<k>" rows never enter dev/test. dev/test keep
        FULL negatives; only train may be down-sampled.
    """
    nfold = int(getattr(args, 'ctb_num_folds', 10))
    split_seed = int(getattr(args, 'ctb_split_seed', 1234))
    unit = str(getattr(args, 'ctb_split_unit', 'instance'))
    k = (int(args.fold) - 1) % nfold

    if unit == 'document':
        orig_keys = []
        aug_by_base = {}
        for topic in data_document:
            for doc in data_document[topic]:
                if '#aug' in doc:
                    aug_by_base.setdefault((topic, doc.split('#aug')[0]), []).append(doc)
                else:
                    orig_keys.append((topic, doc))
        orig_keys.sort()
        random.Random(split_seed).shuffle(orig_keys)
        folds = [orig_keys[i::nfold] for i in range(nfold)]
        skip = {k, (k + 1) % nfold}
        sets = {'test': folds[k], 'dev': folds[(k + 1) % nfold],
                'train': [key for i, fd in enumerate(folds) if i not in skip for key in fd]}

        def collect(keys, with_aug=False):
            out = []
            for (topic, doc) in keys:
                out.append(list(data_document[topic][doc]))
                if with_aug:
                    for adoc in aug_by_base.get((topic, doc), []):
                        out.append(list(data_document[topic][adoc]))
            return out

        train_data = collect(sets['train'], with_aug=True)
        dev_data = collect(sets['dev'])
        test_data = collect(sets['test'])
    else:
        # ---- instance (candidate-pair) level: the standard CTB protocol ----
        orig_rows = []                 # (topic, base_doc, row)
        aug_by_pair = {}               # (topic, base_doc, e1_idx, e2_idx) -> [aug rows]
        for topic in data_document:
            for doc in data_document[topic]:
                is_aug = '#aug' in doc
                base = doc.split('#aug')[0]
                for row in data_document[topic][doc]:
                    key = (topic, base, row[3], row[4])
                    if is_aug:
                        aug_by_pair.setdefault(key, []).append(row)
                    else:
                        orig_rows.append((topic, base, row))
        # deterministic order, then fixed-seed shuffle, then interleaved folds
        orig_rows.sort(key=lambda x: (str(x[0]), str(x[1]), int(x[2][3]), int(x[2][4])))
        order = list(range(len(orig_rows)))
        random.Random(split_seed).shuffle(order)
        folds = [order[i::nfold] for i in range(nfold)]
        test_ids = set(folds[k])
        dev_ids = set(folds[(k + 1) % nfold])
        train_ids = [i for i in order if i not in test_ids and i not in dev_ids]

        def group(id_list, with_aug=False):
            bydoc = {}
            for i in id_list:
                topic, base, row = orig_rows[i]
                bydoc.setdefault((topic, row[2]), []).append(row)
                if with_aug:
                    for arow in aug_by_pair.get((topic, base, row[3], row[4]), []):
                        bydoc.setdefault((topic, arow[2]), []).append(arow)
            return list(bydoc.values())

        train_data = group(train_ids, with_aug=True)
        dev_data = group(dev_ids)
        test_data = group(test_ids)

    if getattr(args, 'ecl_pair_sampling', 'none') == 'cpatt_author_like':
        neg_per_doc = max(int(getattr(args, 'ecl_neg_per_doc', 20)), 0)
        rng = random.Random(int(getattr(args, 'seed', 209)))
        train_data = _sample_documents_cpatt_author_like(train_data, neg_per_doc, rng)

    _record_ecl_sampling_stats(args, 'ctb_10fold_' + unit, data_dev=dev_data,
                               train_data=train_data, test_data=test_data)
    return train_data, dev_data, test_data, data_event


def get_fold_data(trainAndtest_doc_dict, fold_doc):
    fold = []
    for doc in fold_doc:
        fold.append(trainAndtest_doc_dict[doc])
    return fold


def _is_positive_pair(row):
    return str(row[9]) != 'NONE'


def _sample_document_cpatt_author_like(document, neg_per_doc, rng):
    positives = [row for row in document if _is_positive_pair(row)]
    negatives = [row for row in document if not _is_positive_pair(row)]
    if not positives:
        return []
    if len(negatives) > neg_per_doc:
        negatives = rng.sample(negatives, neg_per_doc)
    return positives + negatives


def _apply_cpatt_author_like_sampling(train_data, dev_data, test_data, args):
    seed = int(getattr(args, 'seed', getattr(args, 'split_seed', 209)))
    neg_per_doc = max(int(getattr(args, 'ecl_neg_per_doc', 20)), 0)
    rng = random.Random(seed)

    before = {
        'train': _summarize_documents(train_data),
        'dev': _summarize_documents(dev_data),
        'test': _summarize_documents(test_data),
    }
    sampled_train = _sample_documents_cpatt_author_like(train_data, neg_per_doc, rng)
    # Keep train/test sampling aligned with the CPATT comparison helper. Dev is
    # sampled too, but after test so it does not perturb the test negatives.
    # --ecl_sample_train_only keeps dev/test at FULL negatives (every candidate
    # pair) so the reported metric matches a full-evaluation protocol (e.g. iLIF
    # on MAVEN-ERE); only TRAIN is down-sampled to keep PES training tractable.
    if bool(getattr(args, 'ecl_sample_train_only', False)):
        sampled_test = test_data
        sampled_dev = dev_data
    else:
        sampled_test = _sample_documents_cpatt_author_like(test_data, neg_per_doc, rng)
        sampled_dev = _sample_documents_cpatt_author_like(dev_data, neg_per_doc, rng)
    after = {
        'train': _summarize_documents(sampled_train),
        'dev': _summarize_documents(sampled_dev),
        'test': _summarize_documents(sampled_test),
    }
    args.ecl_pair_sampling_stats = {
        'mode': 'cpatt_author_like',
        'seed': seed,
        'neg_per_doc': neg_per_doc,
        'before': before,
        'after': after,
    }
    return sampled_train, sampled_dev, sampled_test


def _sample_documents_cpatt_author_like(documents, neg_per_doc, rng):
    sampled_documents = []
    for document in documents:
        sampled_document = _sample_document_cpatt_author_like(document, neg_per_doc, rng)
        if sampled_document:
            sampled_documents.append(sampled_document)
    return sampled_documents


def _record_ecl_sampling_stats(args, mode, data_dev, train_data, test_data):
    args.ecl_pair_sampling_stats = {
        'mode': mode,
        'seed': int(getattr(args, 'seed', getattr(args, 'split_seed', 209))),
        'neg_per_doc': int(getattr(args, 'ecl_neg_per_doc', 20)),
        'before': {
            'train': _summarize_documents(train_data),
            'dev': _summarize_documents(data_dev),
            'test': _summarize_documents(test_data),
        },
        'after': {
            'train': _summarize_documents(train_data),
            'dev': _summarize_documents(data_dev),
            'test': _summarize_documents(test_data),
        },
    }


def _summarize_documents(documents):
    labels = Counter()
    intra = 0
    inter = 0
    rows = 0
    for document in documents:
        for row in document:
            rows += 1
            labels[str(row[9])] += 1
            if str(row[11]) == str(row[13]):
                intra += 1
            else:
                inter += 1
    positives = rows - labels.get('NONE', 0)
    return {
        'documents': len(documents),
        'rows': rows,
        'positives': positives,
        'none': labels.get('NONE', 0),
        'labels': dict(labels),
        'intra': intra,
        'inter': inter,
    }


def format_ecl_sampling_stats(args):
    stats = getattr(args, 'ecl_pair_sampling_stats', None)
    if not stats:
        return []
    lines = [
        'ECL pair sampling: mode={}, seed={}, neg_per_doc={}'.format(
            stats.get('mode', 'none'),
            stats.get('seed', ''),
            stats.get('neg_per_doc', ''),
        )
    ]
    before = stats.get('before', {})
    after = stats.get('after', {})
    for split_name in ('train', 'dev', 'test'):
        b = before.get(split_name, {})
        a = after.get(split_name, {})
        lines.append(
            'ECL pair sampling {}: docs {}->{}, rows {}->{}, pos {}->{}, NONE {}->{}, intra {}->{}, inter {}->{}'.format(
                split_name,
                b.get('documents', 0),
                a.get('documents', 0),
                b.get('rows', 0),
                a.get('rows', 0),
                b.get('positives', 0),
                a.get('positives', 0),
                b.get('none', 0),
                a.get('none', 0),
                b.get('intra', 0),
                a.get('intra', 0),
                b.get('inter', 0),
                a.get('inter', 0),
            )
        )
    return lines
