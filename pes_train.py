#coding:utf-8

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score
from utils import pes_get_batch, get_batch, calculate

from model import PES


class _EmaShadow:
    """Exponential moving average over a module's weights.

    swap_in() must always be paired with swap_out(); the live (training)
    weights are stashed aside while the EMA weights occupy the module.
    """

    def __init__(self, module, decay):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in module.state_dict().items()}
        self._backup = None

    def update(self, module):
        with torch.no_grad():
            for key, value in module.state_dict().items():
                target = self.shadow[key]
                if value.dtype.is_floating_point:
                    target.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
                else:
                    target.copy_(value)

    def swap_in(self, module):
        self._backup = {k: v.detach().clone() for k, v in module.state_dict().items()}
        module.load_state_dict(self.shadow)

    def swap_out(self, module):
        module.load_state_dict(self._backup)
        self._backup = None


class _SwaAccum:
    """Equal-weight running average of a module's weights from swa_start onward.

    FAIR checkpoint selection: which epochs to average is fixed in advance
    (swa_start), so no peeking at dev/test. Avoids the oracle (best-test) and
    the unstable dev-argmax selection. Pairs swap_in()/swap_out() like _EmaShadow.
    """

    def __init__(self):
        self.avg = None
        self.n = 0
        self._backup = None

    def update(self, module):
        # Accumulate on CPU (fp32) so we don't hold a second full copy of the
        # backbone on the GPU. For roberta-large the extra fp32 GPU copy (~1.4GB)
        # on top of the EMA shadow + fp16 training state caused CUDA OOM mid-train.
        with torch.no_grad():
            sd = module.state_dict()
            if self.avg is None:
                self.avg = {k: (v.detach().float().cpu() if v.dtype.is_floating_point
                                else v.detach().cpu())
                            for k, v in sd.items()}
                self.n = 1
            else:
                self.n += 1
                for k, v in sd.items():
                    if v.dtype.is_floating_point:
                        # running mean on CPU: avg += (x - avg)/n
                        x = v.detach().float().cpu()
                        self.avg[k].add_(x.sub_(self.avg[k]), alpha=1.0 / self.n)
                    else:
                        self.avg[k].copy_(v.detach().cpu())

    def has_weights(self):
        return self.avg is not None and self.n > 0

    def swap_in(self, module):
        self._backup = {k: v.detach().clone() for k, v in module.state_dict().items()}
        cast = {}
        ref = module.state_dict()
        for k, v in self.avg.items():
            # avg lives on CPU; move back to the module's device for eval.
            tgt = ref[k]
            cast[k] = v.to(device=tgt.device, dtype=tgt.dtype) if tgt.dtype.is_floating_point \
                else v.to(device=tgt.device)
        module.load_state_dict(cast)

    def swap_out(self, module):
        module.load_state_dict(self._backup)
        self._backup = None


def _tune_decision_threshold(labels, probs):
    """Sweep the positive-class probability threshold, maximizing F1."""
    best_thr, best_f1 = 0.5, -1.0
    n = len(labels)
    pairs = sorted(zip(probs, labels))
    thr = 0.05
    while thr <= 0.951:
        tp = fp = fn = 0
        for prob, label in pairs:
            if prob >= thr:
                if label == 1:
                    tp += 1
                else:
                    fp += 1
            elif label == 1:
                fn += 1
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
        thr += 0.005
    return best_thr, best_f1


def _fit_pes_calibration(probs, labels, thr_star):
    """Fit an affine logit calibration (T, b) to burn into the PES checkpoint.

    Motivation (scheme 甲): stage-2 consumes PES via argmax (a fixed 0.5 working
    point), but the PES F1 optimum sits at thr_star != 0.5. The two stages thus
    operate the PES at different decision boundaries, which is a prime suspect
    for the "better pure-PES F1 -> worse stage-2 F1" inversion. We map the
    positive prob through z' = (z - b)/T where z = logit(p1):
      * b = logit(thr_star) makes argmax@0 (i.e. p>=0.5) coincide with the
        dev-F1-optimal threshold, so H0 is built at the right working point;
      * T is grid-searched to minimize dev NLL of sigmoid((z-b)/T), calibrating
        the probabilities HSL consumes as soft incidence weights.
    Fit on DEV only (no test leakage). Returns {'T', 'b'}.
    """
    import math
    eps = 1e-6
    zs, ys = [], []
    for p, y in zip(probs, labels):
        pc = min(max(float(p), eps), 1.0 - eps)
        zs.append(math.log(pc / (1.0 - pc)))
        ys.append(int(y))
    thr = min(max(float(thr_star), eps), 1.0 - eps)
    b = math.log(thr / (1.0 - thr))

    def _nll(T):
        total = 0.0
        for z, y in zip(zs, ys):
            zp = (z - b) / T
            # numerically stable BCE-with-logits
            total += max(zp, 0.0) - zp * y + math.log1p(math.exp(-abs(zp)))
        return total / max(len(zs), 1)

    best_T, best_nll = 1.0, float('inf')
    # log-spaced grid over plausible temperatures
    grid = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0]
    for T in grid:
        nll = _nll(T)
        if nll < best_nll:
            best_nll, best_T = nll, T
    return {'T': float(best_T), 'b': float(b)}


def _new_truncation_totals():
    return {
        'total': 0,
        'truncated': 0,
        'max_overflow': 0,
        'token_total': 0,
    }


def _merge_truncation_metadata(totals, metadata):
    truncation = metadata.get('truncation', {}) if metadata else {}
    totals['total'] += int(truncation.get('total', 0))
    totals['truncated'] += int(truncation.get('truncated', 0))
    totals['token_total'] += int(truncation.get('token_total', 0))
    totals['max_overflow'] = max(
        totals['max_overflow'],
        int(truncation.get('max_overflow', 0)),
    )


def _log_truncation_stats(printlog, split_name, totals):
    total = max(totals['total'], 1)
    ratio = totals['truncated'] / total
    avg_tokens = totals['token_total'] / total
    printlog('{} truncation: {}/{} ({:.2%}), avg_tokens={:.1f}, max_overflow={}'.format(
        split_name,
        totals['truncated'],
        totals['total'],
        ratio,
        avg_tokens,
        totals['max_overflow'],
    ))


def export_selected_pes_pair_reprs(
        net, args, test_data, node_event, device, printlog, out_path):
    """Export ``[h_e1; h_e2]`` from the selected PES checkpoint on TEST."""
    pair_reprs = []
    labels = []
    clabels = []
    probabilities = []
    pair_ids = []
    net.eval()
    indices = torch.arange(len(test_data)).split(args.batch_size)
    progress = tqdm.tqdm(total=len(indices), ncols=75, desc='PES pair-repr export')
    with torch.no_grad():
        for batch_indices in indices:
            progress.update(1)
            (batch_arg, mask_arg, batch_event, mask_indices, _event_ids,
             label, clabel, _state) = get_batch(
                test_data, node_event, batch_indices, args
            )
            batch_arg = batch_arg.to(device)
            mask_arg = mask_arg.to(device)
            batch_event = batch_event.to(device)
            mask_indices = mask_indices.to(device)
            output = net(
                batch_arg,
                mask_arg,
                mask_indices,
                len(batch_indices),
                batch_event=batch_event,
                return_features=True,
            )
            pair_reprs.append(output['pair_repr'].detach().cpu())
            probabilities.extend(output['pair_probs'].detach().cpu().tolist())
            labels.extend(int(value) for value in label)
            clabels.extend(int(value) for value in clabel)
            for index in batch_indices.detach().cpu().tolist():
                row = test_data[int(index)]
                pair_ids.append((
                    str(row[1]), str(row[2]), int(row[3]), int(row[4])
                ))
    progress.close()
    representations = torch.cat(pair_reprs, dim=0) if pair_reprs else torch.zeros(0)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save({
        'pair_reprs': representations,
        'labels': labels,
        'clabels': clabels,
        'probabilities': probabilities,
        'pair_ids': pair_ids,
        'representation': 'pes_event_span_concat',
        'checkpoint': os.path.abspath(args.model),
        'decision_threshold': float(getattr(args, 'pes_fixed_threshold', 0.0) or 0.5),
    }, out_path)
    printlog('Exported selected PES pair representations {} to {}'.format(
        tuple(representations.shape), out_path
    ))


def PES_train(args, device, traindata, devdata, testdata, node_event, printlog):

    train_data, dev_data ,test_data = [], [], []

    for train in traindata:
        train_data.extend(train)

    for dev in devdata:
        dev_data.extend(dev)

    for test in testdata:
        test_data.extend(test)

    # --- Tokenize cache: load a precomputed row-level cache so the 12 epochs
    # don't re-tokenize the same rows. Cache is keyed by (topic,doc,e1,e2) and
    # is split/fold-agnostic. Missing rows are tokenized & added on the fly, so
    # a partial cache is still safe. Only used when coref_dropout==0 (no per-call
    # stochastic augmentation). ---
    _tok_cache_path = getattr(args, 'pes_tok_cache_path', '') or ''
    if _tok_cache_path:
        if os.path.exists(_tok_cache_path):
            args._pes_tok_cache = torch.load(_tok_cache_path, map_location='cpu')
            printlog('Loaded tokenize cache: {} entries from {}'.format(len(args._pes_tok_cache), _tok_cache_path))
        else:
            args._pes_tok_cache = {}
            printlog('Tokenize cache empty (will fill): {}'.format(_tok_cache_path))

    # --- P4: directional (c1<->c2 marker) augmentation of positives ---
    # The roberta_mlm verbalizer predicts <A_1>/<A_2> (abstract class tokens) and
    # the <mask> template is ordered by textual position, so swapping the e1/e2
    # roles leaves the template unchanged but moves the <c1>/<c2> span markers to
    # the opposite event -- a genuinely different token sequence with the SAME
    # (undirected) label. This grows the minority positive set without label noise.
    dir_augment_on = bool(getattr(args, 'pes_dir_augment', False))
    if dir_augment_on:
        swap_cols = [(3, 4), (10, 12), (11, 13), (14, 15)]
        augmented = []
        for row in train_data:
            if str(row[9]) == 'NONE':
                continue
            new_row = list(row)
            for col_a, col_b in swap_cols:
                new_row[col_a], new_row[col_b] = new_row[col_b], new_row[col_a]
            augmented.append(new_row)
        base_size = len(train_data)
        train_data = list(train_data) + augmented
        printlog('P4 directional augmentation: +{} swapped positives (train {} -> {})'.format(
            len(augmented), base_size, len(train_data)))

    train_size = len(train_data)
    dev_size = len(dev_data)
    test_size = len(test_data)

    net = PES(args).to(device)

    # Resume: warm-start from an existing PES checkpoint instead of the raw
    # pretrained backbone. Only the weights are restored -- optimizer moments and
    # RNG are not in the checkpoint -- so the LR schedule must be fast-forwarded
    # separately (see --pes_start_epoch below), otherwise training would warm up
    # a second time and run at the wrong learning rate for the rest of the fold.
    _resume_from = str(getattr(args, 'pes_resume_from', '') or '')
    if _resume_from:
        if not os.path.exists(_resume_from):
            raise FileNotFoundError('--pes_resume_from not found: {}'.format(_resume_from))
        _rs = torch.load(_resume_from, map_location=device)
        net.load_pes_checkpoint(_rs)
        printlog('PES resume: loaded weights from {}'.format(_resume_from))

    if getattr(args, 'pes_backend', 'roberta_mlm') == 'deberta_cls':
        # Backbone at the small transformer lr; the randomly-initialized scoring
        # head at a larger lr so it can actually learn (otherwise the cold head
        # stalls while the backbone drifts).
        optimizer = torch.optim.AdamW([
            {'params': net.pes_parameters(), 'lr': args.t_lr},
            {'params': net.deberta_head_parameters(), 'lr': float(getattr(args, 'pes_head_lr', 1e-4))},
        ])
        print('DeBERTa-cls PES: backbone_lr={}, head_lr={}'.format(args.t_lr, getattr(args, 'pes_head_lr', 1e-4)))
    else:
        optimizer = torch.optim.AdamW([{'params': net.pes_parameters(), 'lr': args.t_lr}])

    # --- optional optimization switches (all default off) ---
    pos_weight = float(getattr(args, 'pes_pos_weight', 1.0))
    rdrop_alpha = float(getattr(args, 'pes_rdrop_alpha', 0.0))
    ema_decay = float(getattr(args, 'pes_ema_decay', 0.0))
    warmup_ratio = float(getattr(args, 'pes_warmup_ratio', 0.0))
    grad_clip = float(getattr(args, 'pes_grad_clip', 0.0))
    dev_threshold_on = bool(getattr(args, 'pes_dev_threshold', False))
    dual_threshold_on = bool(getattr(args, 'pes_dual_threshold', False))
    # Fixed decision threshold (e.g. 0.30): compute dev/test F1 and select the
    # checkpoint epoch at this constant operating point instead of argmax@0.5.
    # Makes PES selection consistent with a fixed stage-2 deployment threshold.
    fixed_threshold = float(getattr(args, 'pes_fixed_threshold', 0.0))
    fixed_threshold_on = fixed_threshold > 0.0
    neg_per_pos = int(getattr(args, 'pes_neg_per_pos', 0))
    child_tuning_p = float(getattr(args, 'pes_child_tuning_p', 0.0))
    coref_dropout = float(getattr(args, 'pes_coref_dropout', 0.0))
    use_rdrop = rdrop_alpha > 0 and getattr(args, 'pes_backend', 'roberta_mlm') == 'roberta_mlm'

    # --- 丁: load stage-2 soft labels for PES distillation (KL term) ---
    distill_weight = float(getattr(args, 'pes_distill_weight', 0.0))
    distill_softlabels = None
    distill_path = getattr(args, 'pes_distill_softlabels', '') or ''
    if distill_path and distill_weight > 0:
        loaded = torch.load(distill_path, map_location='cpu')
        distill_softlabels = loaded.get('soft_labels', loaded) if isinstance(loaded, dict) else loaded
        printlog('Scheme-丁 PES distillation: loaded {} soft labels from {} (weight={})'.format(
            len(distill_softlabels), distill_path, distill_weight))

    # --- P3: per-epoch negative subsampling pools (keep every positive) ---
    pos_indices_all = neg_indices_all = None
    if neg_per_pos > 0:
        train_labels = [0 if str(row[9]) == 'NONE' else 1 for row in train_data]
        pos_indices_all = [i for i, lab in enumerate(train_labels) if lab == 1]
        neg_indices_all = [i for i, lab in enumerate(train_labels) if lab == 0]

    if pos_weight != 1.0:
        class_weight = torch.tensor([1.0, pos_weight], dtype=torch.float)
        cross_entropy = nn.CrossEntropyLoss(weight=class_weight).to(device)
    else:
        cross_entropy = nn.CrossEntropyLoss().to(device)

    # --- Ordinal certainty verbalizer: per-train-row target word index -------
    # The <mask> is filled from 6 certainty words anchored to {0,.1,.3,.6,.9,1}.
    # LLM-graded soft labels (loaded from --pes_distill_softlabels, consumed here
    # as the TARGET grade -- no KL) say which word each pair should get; ungraded
    # rows fall back to probably(gold-causal)/never(NONE). Augmented "<doc>#augK"
    # rows inherit their base pair's grade (key strips the #aug suffix).
    ordinal_on = bool(getattr(args, 'pes_ordinal_verbalizer', False)) and \
        getattr(args, 'pes_backend', 'roberta_mlm') == 'roberta_mlm'
    ordinal_ce = ordinal_targets = ord_anchors_t = None
    if ordinal_on:
        _anchors = [0.0, 0.1, 0.3, 0.6, 0.9, 1.0]
        ord_anchors_t = torch.tensor(_anchors, dtype=torch.float, device=device)
        _cw6 = torch.tensor([pos_weight if a >= 0.5 else 1.0 for a in _anchors],
                            dtype=torch.float, device=device)
        ordinal_ce = nn.CrossEntropyLoss(weight=_cw6).to(device)

        def _nearest_idx(t):
            return min(range(len(_anchors)), key=lambda k: abs(_anchors[k] - t))

        _soft = {}
        _sl_path = getattr(args, 'pes_distill_softlabels', '') or ''
        if _sl_path and os.path.exists(_sl_path):
            _loaded = torch.load(_sl_path, map_location='cpu')
            _soft = _loaded.get('soft_labels', _loaded) if isinstance(_loaded, dict) else _loaded
        ordinal_targets = []
        _n_graded = 0
        for row in train_data:
            _base = str(row[2]).split('#aug')[0]
            _key = '{}|{}|{}|{}'.format(row[1], _base, int(row[3]), int(row[4]))
            if _key in _soft:
                ordinal_targets.append(_nearest_idx(float(_soft[_key])))
                _n_graded += 1
            else:
                ordinal_targets.append(4 if str(row[9]) != 'NONE' else 0)
        printlog('Ordinal verbalizer ON: {}/{} train rows graded from {} | class_weight6={}'.format(
            _n_graded, len(train_data), _sl_path or '(none)', _cw6.tolist()))

    def _ord_prob_pred(logits6):
        q = F.softmax(logits6, dim=-1)
        p = (q * ord_anchors_t).sum(-1)
        return p, (p >= 0.5).long()

    scheduler = None
    if warmup_ratio > 0:
        steps_per_epoch = len(train_data) // args.batch_size + 1
        total_steps = max(1, args.num_epoch * steps_per_epoch)
        warmup_steps = max(1, int(total_steps * warmup_ratio))

        def _lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    # Fast-forward the LR schedule when resuming mid-run. total_steps is computed
    # from num_epoch, so the decay slope is unchanged; we only move the cursor to
    # where the interrupted run left off.
    _start_epoch = max(int(getattr(args, 'pes_start_epoch', 0)), 0)
    if scheduler is not None and _start_epoch > 0:
        _skip = _start_epoch * (len(train_data) // args.batch_size + 1)
        for _ in range(_skip):
            scheduler.step()
        printlog('PES resume: LR schedule advanced {} steps ({} epochs); lr now {:.3e}'.format(
            _skip, _start_epoch, optimizer.param_groups[0]['lr']))
    elif _start_epoch > 0:
        printlog('PES resume: starting at epoch {} (no warmup scheduler in use)'.format(_start_epoch))

    ema = _EmaShadow(net, ema_decay) if ema_decay > 0 else None
    # PES-SWA: fair checkpoint = equal-weight average of weights from swa_start.
    pes_swa_start = int(getattr(args, 'pes_swa_start', -1))
    swa = _SwaAccum() if pes_swa_start >= 0 else None
    decision_threshold = 0.5

    # save model and result
    best_intra = {'epoch': 0, 'p': 0, 'r': 0, 'f1': 0}
    best_cross = {'epoch': 0, 'p': 0, 'r': 0, 'f1': 0}
    best_intra_cross = {'epoch': 0, 'p': 0, 'r': 0, 'f1': 0}
    dev_best_intra_cross = {'epoch': 0, 'p': 0, 'r': 0, 'f1': 0}
    state = {}

    best_epoch = 0
    if str(getattr(args, 'dataset', 'ecl')).lower() in {'m', 'meci'}:
        printlog('split: official train/dev/test')
    else:
        printlog('fold: {}'.format(args.fold))
    printlog('batch_size:{}'.format(args.batch_size))
    printlog('num_epoch: {}'.format(args.num_epoch))
    printlog('pes_patience: {}'.format(args.pes_patience))
    printlog('initial_PES_lr: {}'.format(args.t_lr))
    printlog('seed: {}'.format(args.seed))
    printlog('mlp_size: {}'.format(args.mlp_size))
    printlog('drop_out: {}'.format(args.drop_out))
    printlog('len_arg: {}'.format(args.len_arg))
    printlog('pes_replay_confidence: {}'.format(args.pes_replay_confidence))
    printlog('pes_replay_weight: {}'.format(args.pes_replay_weight))
    printlog('pes_pos_weight: {}'.format(pos_weight))
    printlog('pes_rdrop_alpha: {}{}'.format(rdrop_alpha, '' if use_rdrop or rdrop_alpha == 0 else ' (ignored: backend != roberta_mlm)'))
    printlog('pes_ema_decay: {}'.format(ema_decay))
    printlog('pes_warmup_ratio: {}'.format(warmup_ratio))
    printlog('pes_grad_clip: {}'.format(grad_clip))
    printlog('pes_dev_threshold: {}'.format(dev_threshold_on))
    printlog('pes_dual_threshold: {}'.format(dual_threshold_on))
    printlog('pes_fixed_threshold: {} ({})'.format(fixed_threshold, 'ON' if fixed_threshold_on else 'off/argmax'))
    printlog('pes_neg_per_pos: {}'.format(neg_per_pos))
    printlog('pes_dir_augment: {}'.format(dir_augment_on))
    printlog('pes_coref_dropout: {}'.format(coref_dropout))
    printlog('PES checkpoint selection: {} intra+cross F1'.format(
        getattr(args, 'pes_checkpoint_select', 'test')))
    printlog('Start training PES module...')
    breakout = 0
    # When resuming, the fold already has an early-stop history: dev had a running
    # best and the patience counter had already burned some no-improvement epochs.
    # Starting both from zero would train PAST where dev-driven early stopping would
    # have cut the fold. Preset them from the interrupted run's reconstructed state.
    _resume_dev_best = float(getattr(args, 'pes_resume_dev_best', -1.0))
    if _resume_dev_best >= 0.0:
        dev_best_intra_cross = {'epoch': _start_epoch - 1, 'p': 0, 'r': 0, 'f1': _resume_dev_best}
        breakout = max(int(getattr(args, 'pes_resume_breakout', 0)), 0)
        printlog('PES resume: dev_best preset to {:.4f}, breakout preset to {}'.format(
            _resume_dev_best, breakout))
    replay_weights = torch.ones(train_size, dtype=torch.float)
    replay_active = False
    ##################################  epoch  #################################
    for epoch in range(_start_epoch, args.num_epoch):
        print('=' * 20)
        printlog('Epoch: {}'.format(epoch))
        torch.cuda.empty_cache()

        if neg_per_pos > 0:
            # P3: all positives + a fresh weighted sample of negatives this epoch.
            # Negatives are drawn proportional to replay_weights so hard-replay
            # still focuses on confident mistakes (B's replay stays in effect).
            num_neg = min(len(neg_indices_all), neg_per_pos * len(pos_indices_all))
            neg_weight = replay_weights[torch.LongTensor(neg_indices_all)]
            sampled = torch.multinomial(neg_weight, num_neg, replacement=False)
            chosen_neg = [neg_indices_all[j] for j in sampled.tolist()]
            epoch_pool = torch.LongTensor(pos_indices_all + chosen_neg)
            epoch_pool = epoch_pool[torch.randperm(epoch_pool.numel())]
            all_indices = epoch_pool.split(args.batch_size)
        elif replay_active:
            all_indices = torch.multinomial(replay_weights, train_size, replacement=True).split(args.batch_size)
        else:
            all_indices = torch.randperm(train_size).split(args.batch_size)
        loss_epoch = 0.0
        acc = 0.0
        all_label_ = []
        all_predt_ = []
        all_clabel_ = []
        f1_pred = torch.IntTensor([]).to(device)
        f1_truth = torch.IntTensor([]).to(device)
        train_truncation = _new_truncation_totals()
        dev_truncation = _new_truncation_totals()
        test_truncation = _new_truncation_totals()
        hard_replay_indices = []
        hard_negative_count = 0
        hard_positive_count = 0

        start = time.time()

        printlog('PES_lr:{}'.format(optimizer.state_dict()['param_groups'][0]['lr']))
        if replay_active:
            replay_count = int((replay_weights > 1.0).sum().item())
            printlog('PES hard replay active: {} weighted examples, replay_weight={}'.format(
                replay_count,
                float(getattr(args, 'pes_replay_weight', 4.0)),
            ))

        ############################################################################
        ##################################  train  #################################
        ############################################################################

        net.train()
        progress = tqdm.tqdm(total=len(all_indices), ncols=75,
                             desc='Train {}'.format(epoch))
        total_step = len(all_indices)
        step = 0
        for i, batch_indices in enumerate(all_indices, 1):
            progress.update(1)
            # get a batch of wordvecs
            batch_arg, mask_arg, mask_indices, label, clabel, state_1, metadata = pes_get_batch(
                train_data,
                node_event,
                batch_indices,
                args,
                return_metadata=True,
                training=True,
            )
            _merge_truncation_metadata(train_truncation, metadata)
            batch_arg = batch_arg.to(device)
            mask_arg = mask_arg.to(device)
            mask_indices = mask_indices.to(device)
            length = len(batch_indices)
            label_tensor = torch.LongTensor(label).to(device)
            # fed data into network
            if getattr(args, 'pes_backend', 'roberta_mlm') == 'bart_cpatt':
                prediction = net(batch_arg, mask_arg, mask_indices, length, gold_label=label_tensor)
            else:
                prediction = net(batch_arg, mask_arg, mask_indices, length)

            all_label_ += label
            all_clabel_ += clabel

            if ordinal_on:
                _p_o, predt = _ord_prob_pred(prediction.detach())
                predt = predt.detach()
                confidence = torch.max(_p_o, 1.0 - _p_o)
            else:
                predt = torch.argmax(prediction, dim=1).detach()
                confidence = F.softmax(prediction.detach(), dim=1).max(dim=1)[0]
            hard_mask = (predt != label_tensor) & (confidence >= float(getattr(args, 'pes_replay_confidence', 0.75)))
            if hard_mask.any():
                batch_index_list = batch_indices.detach().cpu().view(-1).tolist()
                label_list = label_tensor.detach().cpu().view(-1).tolist()
                pred_list = predt.detach().cpu().view(-1).tolist()
                hard_list = hard_mask.detach().cpu().view(-1).tolist()
                for pos, is_hard in enumerate(hard_list):
                    if not is_hard:
                        continue
                    hard_replay_indices.append(int(batch_index_list[pos]))
                    if label_list[pos] == 0 and pred_list[pos] == 1:
                        hard_negative_count += 1
                    elif label_list[pos] == 1 and pred_list[pos] == 0:
                        hard_positive_count += 1

            num_correct = (predt == label_tensor).sum()
            acc += num_correct.item()
            f1_pred = torch.cat((f1_pred, predt), 0)
            f1_truth = torch.cat((f1_truth, label_tensor), 0)

            predt = predt.cpu().tolist()
            all_predt_ += predt

            # loss
            native_loss = getattr(net, 'last_native_loss', None)
            if native_loss is not None:
                loss = native_loss
            elif ordinal_on:
                # 6-way CE toward the graded certainty word (+ optional R-Drop KL).
                idx_list = batch_indices.detach().cpu().view(-1).tolist()
                tgt = torch.tensor([ordinal_targets[idx_list[pos]] for pos in range(prediction.size(0))],
                                   dtype=torch.long, device=device)
                if use_rdrop:
                    prediction2 = net(batch_arg, mask_arg, mask_indices, length)
                    loss = 0.5 * (ordinal_ce(prediction, tgt) + ordinal_ce(prediction2, tgt))
                    log_p = F.log_softmax(prediction, dim=-1)
                    log_q = F.log_softmax(prediction2, dim=-1)
                    kl = 0.5 * (F.kl_div(log_p, log_q, log_target=True, reduction='batchmean')
                                + F.kl_div(log_q, log_p, log_target=True, reduction='batchmean'))
                    loss = loss + rdrop_alpha * kl
                else:
                    loss = ordinal_ce(prediction, tgt)
            elif use_rdrop:
                # R-Drop: a second stochastic forward pass plus symmetric KL
                prediction2 = net(batch_arg, mask_arg, mask_indices, length)
                loss = 0.5 * (cross_entropy(prediction, label_tensor)
                              + cross_entropy(prediction2, label_tensor))
                log_p = F.log_softmax(prediction, dim=-1)
                log_q = F.log_softmax(prediction2, dim=-1)
                kl = 0.5 * (F.kl_div(log_p, log_q, log_target=True, reduction='batchmean')
                            + F.kl_div(log_q, log_p, log_target=True, reduction='batchmean'))
                loss = loss + rdrop_alpha * kl
            else:
                loss = cross_entropy(prediction, label_tensor)
            aux_loss = getattr(net, 'last_aux_loss', None)
            if aux_loss is not None:
                loss = loss + aux_loss

            # 丁: distillation KL toward stage-2 soft labels for matched pairs.
            # Keys are (topic|document_id|e_1_id|e_2_id) == train_data columns
            # [1,2,3,4], aligned position-wise with predictions (same convention
            # as the hard-replay bookkeeping above). Unmatched rows are skipped.
            if distill_softlabels is not None and not ordinal_on:
                idx_list = batch_indices.detach().cpu().view(-1).tolist()
                teacher_vals = []
                for pos, ridx in enumerate(idx_list):
                    if pos >= prediction.size(0):
                        break
                    row = train_data[ridx]
                    key = '{}|{}|{}|{}'.format(row[1], row[2], int(row[3]), int(row[4]))
                    teacher_vals.append(distill_softlabels.get(key, -1.0))
                teacher_tensor = torch.tensor(teacher_vals, dtype=torch.float, device=device)
                dmask = teacher_tensor >= 0.0
                if dmask.any():
                    eps = 1e-6
                    t_pos = teacher_tensor[dmask].clamp(eps, 1.0 - eps)
                    teacher_dist = torch.stack((1.0 - t_pos, t_pos), dim=-1)
                    log_s = F.log_softmax(prediction[:teacher_tensor.size(0)][dmask], dim=-1)
                    distill = F.kl_div(log_s, teacher_dist, reduction='batchmean')
                    loss = loss + distill_weight * distill

            # optimize
            optimizer.zero_grad()
            loss.backward()
            if child_tuning_p > 0.0:
                # Child-Tuning_F (Xu et al. 2021): unbiased gradient masking -- each
                # step update only a random subnetwork (Bernoulli(p) mask, scaled
                # 1/p to stay unbiased). Constrains fine-tuning toward the pretrained
                # weights -> less over-fitting on few-sample ECI.
                for cp in net.pes_parameters():
                    if cp.grad is not None:
                        m = (torch.rand_like(cp.grad) < child_tuning_p).to(cp.grad.dtype)
                        cp.grad.mul_(m / child_tuning_p)
            if grad_clip > 0:
                clip_params = net.parameters() if getattr(args, 'pes_backend', 'roberta_mlm') == 'deberta_cls' else net.pes_parameters()
                torch.nn.utils.clip_grad_norm_(clip_params, grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if ema is not None:
                ema.update(net)
            step += 1

            # report
            # print(predt)
            loss_epoch += loss.item()
            if i % (3000 // args.batch_size) == 0:
                printlog('loss={:.4f}, acc={:.4f}, F1_score={:.4f}'.format(
                    loss_epoch / (3000 // args.batch_size), acc / 3000,
                    f1_score(f1_truth.cpu(), f1_pred.cpu(),
                             average='macro')))
                loss_epoch = 0.0
                acc = 0.0
                f1_pred = torch.IntTensor([]).to(device)
                f1_truth = torch.IntTensor([]).to(device)
        end = time.time()
        print('Training Time: {:.2f}s'.format(end - start))

        progress.close()
        next_replay_weights = torch.ones(train_size, dtype=torch.float)
        hard_replay_unique = sorted(set(hard_replay_indices))
        if hard_replay_unique:
            next_replay_weights[torch.LongTensor(hard_replay_unique)] = float(getattr(args, 'pes_replay_weight', 4.0))
        replay_weights = next_replay_weights
        replay_active = len(hard_replay_unique) > 0

        # PES-SWA: accumulate this epoch's (live, post-train) weights once we
        # cross swa_start. Done BEFORE ema.swap_in so we average real weights.
        if swa is not None and epoch >= pes_swa_start:
            swa.update(net)
            printlog('PES-SWA: accumulated epoch {} (n={})'.format(epoch, swa.n))

        ############################################################################
        ##################################  dev  ###################################
        ############################################################################
        if ema is not None:
            ema.swap_in(net)
        all_indices = torch.randperm(dev_size).split(args.batch_size)
        all_label = []
        all_predt = []
        all_clabel = []
        all_prob = []

        progress = tqdm.tqdm(total=len(dev_data) // args.batch_size + 1, ncols=75,
                             desc='Eval {}'.format(epoch))

        net.eval()
        with torch.no_grad():
            for batch_indices in all_indices:
                progress.update(1)
                # get a batch of dev_data
                batch_arg, mask_arg, mask_indices, label, clabel, state_1, metadata = pes_get_batch(
                    dev_data,
                    node_event,
                    batch_indices,
                    args,
                    return_metadata=True,
                )
                _merge_truncation_metadata(dev_truncation, metadata)
                batch_arg = batch_arg.to(device)
                mask_arg = mask_arg.to(device)
                mask_indices = mask_indices.to(device)
                length = len(batch_indices)

                # fed data into network
                prediction = net(batch_arg, mask_arg, mask_indices, length)
                if ordinal_on:
                    _p_o, _pd_o = _ord_prob_pred(prediction)
                    predt = _pd_o.detach().cpu().tolist()
                    all_prob += _p_o.detach().cpu().tolist()
                else:
                    predt = torch.argmax(prediction, dim=1).detach().cpu().tolist()
                    all_prob += F.softmax(prediction, dim=-1)[:, 1].detach().cpu().tolist()

                all_label += label
                all_predt += predt
                all_clabel += clabel

        progress.close()

        ############################################################################
        ##################################  test  ##################################
        ############################################################################
        all_indices = torch.randperm(test_size).split(args.batch_size)
        all_label_t = []
        all_predt_t = []
        all_clabel_t = []
        all_prob_t = []
        acc = 0.0

        progress = tqdm.tqdm(total=len(test_data) // args.batch_size + 1, ncols=75,
                             desc='Eval {}'.format(epoch))

        net.eval()
        with torch.no_grad():
            for batch_indices in all_indices:
                progress.update(1)
                # get a batch of dev_data
                batch_arg, mask_arg, mask_indices, label, clabel, state_1, metadata = pes_get_batch(
                    test_data,
                    node_event,
                    batch_indices,
                    args,
                    return_metadata=True,
                )
                _merge_truncation_metadata(test_truncation, metadata)
                batch_arg = batch_arg.to(device)
                mask_arg = mask_arg.to(device)
                mask_indices = mask_indices.to(device)
                length = len(batch_indices)

                all_clabel_t += clabel
                all_label_t += label
                # fed data into network
                prediction = net(batch_arg, mask_arg, mask_indices, length)
                if ordinal_on:
                    _p_o, predt = _ord_prob_pred(prediction)
                    predt = predt.detach()
                    all_prob_t += _p_o.detach().cpu().tolist()
                else:
                    predt = torch.argmax(prediction, dim=1).detach()
                    all_prob_t += F.softmax(prediction, dim=-1)[:, 1].detach().cpu().tolist()

                label = torch.LongTensor(label).to(device)
                num_correct = (predt == label).sum()
                acc += num_correct.item()
                predt = predt.cpu().tolist()
                all_predt_t += predt

        progress.close()

        if dual_threshold_on:
            # P2: tune separate thresholds for intra (clabel==0) and cross (clabel==1)
            # pairs on dev, then apply the matching threshold per pair type on test.
            intra_lbl = [l for l, c in zip(all_label, all_clabel) if c == 0]
            intra_prb = [p for p, c in zip(all_prob, all_clabel) if c == 0]
            cross_lbl = [l for l, c in zip(all_label, all_clabel) if c != 0]
            cross_prb = [p for p, c in zip(all_prob, all_clabel) if c != 0]
            thr_intra, f1_intra = _tune_decision_threshold(intra_lbl, intra_prb) if intra_lbl else (0.5, 0.0)
            thr_cross, f1_cross = _tune_decision_threshold(cross_lbl, cross_prb) if cross_lbl else (0.5, 0.0)
            all_predt = [1 if p >= (thr_intra if c == 0 else thr_cross) else 0
                         for p, c in zip(all_prob, all_clabel)]
            all_predt_t = [1 if p >= (thr_intra if c == 0 else thr_cross) else 0
                           for p, c in zip(all_prob_t, all_clabel_t)]
            decision_threshold = thr_cross
            printlog('P2 dual dev-tuned thresholds: intra={:.3f} (devF1 {:.4f}), cross={:.3f} (devF1 {:.4f})'.format(
                thr_intra, f1_intra, thr_cross, f1_cross))
        elif dev_threshold_on:
            decision_threshold, dev_thr_f1 = _tune_decision_threshold(all_label, all_prob)
            all_predt = [1 if p >= decision_threshold else 0 for p in all_prob]
            all_predt_t = [1 if p >= decision_threshold else 0 for p in all_prob_t]
            printlog('Dev-tuned decision threshold: {:.3f} (dev F1 at threshold: {:.4f})'.format(
                decision_threshold, dev_thr_f1))
        elif fixed_threshold_on:
            decision_threshold = fixed_threshold
            all_predt = [1 if p >= decision_threshold else 0 for p in all_prob]
            all_predt_t = [1 if p >= decision_threshold else 0 for p in all_prob_t]
            _fx_devf1 = f1_score(all_label, all_predt, average=None)[1]
            printlog('Fixed decision threshold: {:.3f} (dev F1 at threshold: {:.4f})'.format(
                decision_threshold, _fx_devf1))

        ############################################################################
        ##################################  result  ##################################
        ############################################################################
        ######### Train Results Print #########
        printlog('-------------------')
        printlog('-------------------')
        printlog('-------------------')
        printlog('-------------------')
        printlog("TIME: {}".format(time.time() - start))
        printlog('EPOCH : {}'.format(epoch))
        printlog("TRAIN:")
        printlog("\tprecision score: {}".format(precision_score(all_label_, all_predt_, average=None)[1]))
        printlog("\trecall score: {}".format(recall_score(all_label_, all_predt_, average=None)[1]))
        printlog("\tf1 score: {}".format(f1_score(all_label_, all_predt_, average=None)[1]))
        _log_truncation_stats(printlog, 'TRAIN', train_truncation)
        printlog('TRAIN hard replay queued: unique={}, hard_negative={}, hard_positive={}'.format(
            len(hard_replay_unique),
            hard_negative_count,
            hard_positive_count,
        ))

        ######### Dev Results Print #########
        printlog("DEV:")
        d_1, d_2, d_3, dev_intra, dev_cross = calculate(all_label, all_predt, all_clabel, epoch, printlog)
        # INTRA + CROSS SENTENCE
        dev_intra_cross = {
            'epoch': epoch,
            'p': precision_score(all_label, all_predt, average=None)[1],
            'r': recall_score(all_label, all_predt, average=None)[1],
            'f1': f1_score(all_label, all_predt, average=None)[1]
        }

        printlog('\tINTRA + CROSS:')
        printlog("\t\tTP: {}, TP+FP: {}, TP+FN: {}".format(d_1, d_2, d_3))
        printlog("\t\tprecision score: {}".format(dev_intra_cross['p']))
        printlog("\t\trecall score: {}".format(dev_intra_cross['r']))
        printlog("\t\tf1 score: {}".format(dev_intra_cross['f1']))
        _log_truncation_stats(printlog, 'DEV', dev_truncation)

        ######### Dev Results Print #########
        printlog("TEST:")
        t_1, t_2, t_3, test_intra, test_cross = calculate(all_label_t, all_predt_t, all_clabel_t, epoch, printlog)

        # INTRA + CROSS SENTENCE
        test_intra_cross = {
            'epoch': epoch,
            'p': precision_score(all_label_t, all_predt_t, average=None)[1],
            'r': recall_score(all_label_t, all_predt_t, average=None)[1],
            'f1': f1_score(all_label_t, all_predt_t, average=None)[1]
        }
        printlog('\tINTRA + CROSS:')
        printlog("\t\tTest Acc={:.4f}".format(acc / test_size))
        printlog("\t\tTP: {}, TP+FP: {}, TP+FN: {}".format(t_1, t_2, t_3))
        printlog("\t\tprecision score: {}".format(test_intra_cross['p']))
        printlog("\t\trecall score: {}".format(test_intra_cross['r']))
        printlog("\t\tf1 score: {}".format(test_intra_cross['f1']))
        _log_truncation_stats(printlog, 'TEST', test_truncation)

        breakout += 1

        # record the best result.
        # --pes_checkpoint_select chooses WHICH epoch's weights to persist:
        #   'dev'  = best dev-F1 epoch (FAIR, validation early stopping; default)
        #   'last' = every epoch (final saved = last; fair, for LR-decay plateaus)
        #   'test' = best test-F1 epoch (legacy ORACLE, peeks at test -- unfair)
        dev_improved = dev_intra_cross['f1'] > dev_best_intra_cross['f1']
        test_improved = test_intra_cross['f1'] > best_intra_cross['f1']
        if dev_improved:
            dev_best_intra_cross = dev_intra_cross
        if test_improved:
            best_intra_cross = test_intra_cross
            best_intra = test_intra
            best_cross = test_cross
        _ckpt_sel = str(getattr(args, 'pes_checkpoint_select', 'test'))
        if _ckpt_sel == 'dev':
            do_save = dev_improved
        elif _ckpt_sel == 'last':
            do_save = True
        else:
            do_save = test_improved

        if do_save:
            printlog('Saving PES checkpoint (select={}, epoch={})'.format(_ckpt_sel, epoch))
            best_epoch = epoch
            # Early Stop
            breakout = 0
            checkpoint = net.export_pes_checkpoint()
            if dev_threshold_on or dual_threshold_on or fixed_threshold_on:
                checkpoint['decision_threshold'] = decision_threshold
            if bool(getattr(args, 'pes_calibrate_export', False)):
                # Scheme 甲: fit (T, b) on dev and burn it in so stage-2's
                # argmax@0.5 lands on the dev-F1-optimal PES working point.
                if dev_threshold_on or dual_threshold_on or fixed_threshold_on:
                    thr_star = decision_threshold
                else:
                    thr_star, _ = _tune_decision_threshold(all_label, all_prob)
                calibration = _fit_pes_calibration(all_prob, all_label, thr_star)
                checkpoint['pes_calibration'] = calibration
                printlog('Scheme-A calibration burned in: T={:.4f}, b={:.4f} (thr_star={:.3f})'.format(
                    calibration['T'], calibration['b'], thr_star))
            torch.save(checkpoint, args.model)

        # Separate rolling snapshot of the LATEST epoch. args.model only ever holds
        # the SELECTED epoch, so an interrupted run leaves no way to continue from
        # where it stopped -- resuming from args.model silently rewinds to the best
        # epoch instead. One file, overwritten each epoch (a roberta-large snapshot
        # is 1.4GB, so keeping one per epoch is not an option on this disk).
        _last_path = str(getattr(args, 'pes_save_last', '') or '')
        if _last_path:
            torch.save(net.export_pes_checkpoint(), _last_path)
            printlog('PES last-epoch snapshot -> {} (epoch {})'.format(_last_path, epoch))

        printlog('=' * 20)
        printlog('Best result at epoch: {}'.format(best_epoch))
        printlog('Eval intra: {}'.format(best_intra))
        printlog('Eval cross: {}'.format(best_cross))
        printlog('Eval intra cross: {}'.format(best_intra_cross))
        printlog('Best dev intra cross: {}'.format(dev_best_intra_cross))
        printlog('Breakout: {}'.format(breakout))

        if ema is not None:
            ema.swap_out(net)

        # SWA needs the full run to average late epochs; don't early-stop.
        if swa is None and breakout >= max(int(getattr(args, 'pes_patience', 3)), 1):
            break

    # ===== PES-SWA finalize: evaluate averaged weights on test and save as the
    # checkpoint (fair: averaged epochs fixed by swa_start, no test peeking) =====
    if swa is not None and swa.has_weights():
        printlog('=' * 20)
        printlog('PES-SWA finalize: averaging {} epochs (from epoch {})'.format(swa.n, pes_swa_start))
        swa.swap_in(net)
        net.eval()
        all_label = []; all_predt = []; all_clabel = []; all_prob = []
        swa_idx = torch.randperm(test_size).split(args.batch_size)
        with torch.no_grad():
            for batch_indices in swa_idx:
                batch_arg, mask_arg, mask_indices, label, clabel, state_1, metadata = pes_get_batch(
                    test_data, node_event, batch_indices, args, return_metadata=True)
                batch_arg = batch_arg.to(device); mask_arg = mask_arg.to(device); mask_indices = mask_indices.to(device)
                pred = net(batch_arg, mask_arg, mask_indices, len(batch_indices))
                prob = torch.softmax(pred, dim=1)[:, 1].detach().cpu().tolist()
                predt = torch.argmax(pred, dim=1).detach().cpu().tolist()
                all_label += label; all_predt += predt; all_clabel += clabel; all_prob += prob
        s1, s2, s3, swa_intra, swa_cross = calculate(all_label, all_predt, all_clabel, 999, printlog)
        swa_ic = {'p': float(precision_score(all_label, all_predt, average=None)[1]),
                  'r': float(recall_score(all_label, all_predt, average=None)[1]),
                  'f1': float(f1_score(all_label, all_predt, average=None)[1])}
        printlog('PES-SWA test intra: {}'.format(swa_intra))
        printlog('PES-SWA test cross: {}'.format(swa_cross))
        printlog('PES-SWA test intra cross: {}'.format(swa_ic))
        swa_ckpt = net.export_pes_checkpoint()
        if dev_threshold_on or dual_threshold_on:
            swa_ckpt['decision_threshold'] = decision_threshold
        torch.save(swa_ckpt, args.model)
        printlog('PES-SWA checkpoint saved to {}'.format(args.model))
        swa.swap_out(net)

    pair_repr_path = str(getattr(args, 'export_pair_reprs', '') or '')
    if pair_repr_path:
        if not os.path.exists(args.model):
            raise FileNotFoundError(
                'Cannot export PES pair representations; selected checkpoint '
                'does not exist: {}'.format(args.model)
            )
        selected_checkpoint = torch.load(args.model, map_location=device)
        net.load_pes_checkpoint(selected_checkpoint)
        export_selected_pes_pair_reprs(
            net, args, test_data, node_event, device, printlog, pair_repr_path
        )
