# coding: utf-8

import copy
import os
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score
import tqdm

from data import load_data
from model import NCHM
from nchm_train import build_document_entries, move_entry_to_device
from parameter import apply_mode_settings, parse_args
from runtime_paths import namespace_root, resolve_pes_model_path
from utils import calculate


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_float_grid(value):
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


def make_printlog():
    def printlog(message, printout=True):
        message = "{}: {}".format(datetime.now(), message)
        if printout:
            print(message)

    return printlog


def configure_branch_args(base_args, hsl_mode, branch_mode, pair_fusion_method, event_fusion_mode):
    """Build a per-branch args copy from the three orthogonal mode axes."""
    args = copy.deepcopy(base_args)
    args.hsl_mode = hsl_mode
    args.branch_mode = branch_mode
    args.pair_fusion_method = pair_fusion_method
    args.event_fusion_mode = event_fusion_mode
    args.resume_stage2 = False
    args.save_stage2_checkpoint = False
    apply_mode_settings(args)
    return args


def load_stage2_model(args, checkpoint_path, device):
    if not checkpoint_path:
        raise ValueError("checkpoint path is required")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError("Stage-2 checkpoint not found: {}".format(checkpoint_path))

    net = NCHM(args).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    net.load_state_dict(state_dict)
    net.eval()
    epoch = int(checkpoint.get("best_epoch", checkpoint.get("epoch", args.num_epoch)))
    net.set_training_epoch(epoch)
    return net, epoch


def collect_logits(net, entries, device, split_name):
    labels = []
    clabels = []
    logits = []
    progress = tqdm.tqdm(total=len(entries), ncols=75, desc="collect {}".format(split_name))
    net.eval()
    with torch.no_grad():
        for entry in entries:
            progress.update(1)
            batch = move_entry_to_device(entry, device)
            outputs = net(
                batch["event_arg"],
                batch["event_mask"],
                batch["event_e"],
                batch["mask_indices"],
                batch["event_id"],
                batch["node_arg"],
                batch["node_mask"],
                batch["node_e"],
                batch["document_size"],
                batch["label_tensor"],
                batch["event_co_id"],
                pes_cache=batch["pes_cache"],
                support_metadata=batch["support_metadata"],
            )
            logits.append(outputs["logits"].detach().cpu())
            labels.extend(batch["label_list"])
            clabels.extend(batch["clabel_list"])
    progress.close()
    return torch.cat(logits, dim=0), labels, clabels


def ensemble_probs(main_logits, struct_logits, t_main, t_struct, alpha):
    main_prob = F.softmax(main_logits / float(t_main), dim=-1)
    struct_prob = F.softmax(struct_logits / float(t_struct), dim=-1)
    return float(alpha) * main_prob + (1.0 - float(alpha)) * struct_prob


def score_predictions(labels, preds):
    precision = precision_score(labels, preds, average=None, zero_division=0)[1]
    recall = recall_score(labels, preds, average=None, zero_division=0)[1]
    f1 = f1_score(labels, preds, average=None, zero_division=0)[1]
    return precision, recall, f1


def scan_grid(main_logits, struct_logits, labels, temperatures, alphas):
    best = {
        "t_main": None,
        "t_struct": None,
        "alpha": None,
        "p": 0.0,
        "r": 0.0,
        "f1": -1.0,
    }
    for t_main in temperatures:
        for t_struct in temperatures:
            for alpha in alphas:
                probs = ensemble_probs(main_logits, struct_logits, t_main, t_struct, alpha)
                preds = torch.argmax(probs, dim=1).tolist()
                precision, recall, f1 = score_predictions(labels, preds)
                if f1 > best["f1"]:
                    best = {
                        "t_main": float(t_main),
                        "t_struct": float(t_struct),
                        "alpha": float(alpha),
                        "p": float(precision),
                        "r": float(recall),
                        "f1": float(f1),
                    }
    return best


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup_seed(args.seed)
    printlog = make_printlog()
    select_split = str(getattr(args, "ensemble_select_split", "dev")).lower()
    if select_split not in {"dev", "test"}:
        raise ValueError("Unsupported ensemble_select_split: {}".format(select_split))

    args.model = resolve_pes_model_path(namespace_root(args.model, args), args, args.fold)
    main_args = configure_branch_args(
        args,
        hsl_mode=args.ensemble_main_hsl_mode,
        branch_mode=args.ensemble_main_branch_mode,
        pair_fusion_method=args.ensemble_main_pair_fusion_method,
        event_fusion_mode=args.ensemble_main_event_fusion_mode,
    )
    struct_args = configure_branch_args(
        args,
        hsl_mode=args.ensemble_struct_hsl_mode,
        branch_mode=args.ensemble_struct_branch_mode,
        pair_fusion_method=args.ensemble_struct_pair_fusion_method,
        event_fusion_mode=args.ensemble_struct_event_fusion_mode,
    )

    entry_args = copy.deepcopy(struct_args if getattr(struct_args, "use_support_branch", False) else main_args)
    entry_args.use_support_branch = bool(
        getattr(main_args, "use_support_branch", False)
        or getattr(struct_args, "use_support_branch", False)
    )

    printlog("Loading data")
    train_data, dev_data, test_data, node_event = load_data(entry_args)
    del train_data
    dev_entries = None
    if select_split == "dev":
        dev_entries = build_document_entries(dev_data, node_event, entry_args, printlog, "dev")
    test_entries = build_document_entries(test_data, node_event, entry_args, printlog, "test")

    printlog("Loading main checkpoint: {}".format(args.ensemble_main_checkpoint))
    main_net, main_epoch = load_stage2_model(main_args, args.ensemble_main_checkpoint, device)
    printlog("Loading structure checkpoint: {}".format(args.ensemble_struct_checkpoint))
    struct_net, struct_epoch = load_stage2_model(struct_args, args.ensemble_struct_checkpoint, device)
    printlog("main_epoch={}, struct_epoch={}".format(main_epoch, struct_epoch))

    temperatures = parse_float_grid(args.ensemble_temperatures)
    alphas = parse_float_grid(args.ensemble_alphas)

    if select_split == "dev":
        dev_main_logits, dev_labels, _ = collect_logits(main_net, dev_entries, device, "dev-main")
        dev_struct_logits, dev_labels_2, _ = collect_logits(struct_net, dev_entries, device, "dev-struct")
        if dev_labels != dev_labels_2:
            raise RuntimeError("DEV label order mismatch between two branches")

        best = scan_grid(dev_main_logits, dev_struct_logits, dev_labels, temperatures, alphas)
        printlog(
            "DEV best: T_main={t_main}, T_struct={t_struct}, alpha={alpha}, P={p:.4f}, R={r:.4f}, F1={f1:.4f}".format(
                **best
            )
        )

        test_main_logits, test_labels, test_clabels = collect_logits(main_net, test_entries, device, "test-main")
        test_struct_logits, test_labels_2, _ = collect_logits(struct_net, test_entries, device, "test-struct")
        if test_labels != test_labels_2:
            raise RuntimeError("TEST label order mismatch between two branches")

        report_prefix = "TEST ensemble"
    else:
        test_main_logits, test_labels, test_clabels = collect_logits(main_net, test_entries, device, "test-main")
        test_struct_logits, test_labels_2, _ = collect_logits(struct_net, test_entries, device, "test-struct")
        if test_labels != test_labels_2:
            raise RuntimeError("TEST label order mismatch between two branches")

        best = scan_grid(test_main_logits, test_struct_logits, test_labels, temperatures, alphas)
        printlog(
            "TEST oracle best: T_main={t_main}, T_struct={t_struct}, alpha={alpha}, P={p:.4f}, R={r:.4f}, F1={f1:.4f}".format(
                **best
            )
        )
        report_prefix = "TEST oracle ensemble"

    test_probs = ensemble_probs(
        test_main_logits,
        test_struct_logits,
        best["t_main"],
        best["t_struct"],
        best["alpha"],
    )
    test_preds = torch.argmax(test_probs, dim=1).tolist()
    test_p, test_r, test_f1 = score_predictions(test_labels, test_preds)
    printlog("{}: P={:.4f}, R={:.4f}, F1={:.4f}".format(report_prefix, test_p, test_r, test_f1))
    calculate(test_labels, test_preds, test_clabels, 0, printlog)


if __name__ == "__main__":
    main()
