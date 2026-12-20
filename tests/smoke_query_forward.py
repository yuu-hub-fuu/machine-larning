# coding: UTF-8

from __future__ import absolute_import, division, print_function

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import load_data
from model import NCHM
from nchm_train import build_optimizer, move_entry_to_device, prepare_document_entry
from parameter import apply_mode_settings, parse_args


def log(message, printout=True):
    if printout:
        print(message)


def require_finite_nonzero_grad(name, parameter):
    grad = parameter.grad
    if grad is None:
        raise RuntimeError("{} received no gradient".format(name))
    grad = grad.detach().float()
    if not torch.isfinite(grad).all():
        raise RuntimeError("{} received a non-finite gradient".format(name))
    norm = float(grad.norm().item())
    if norm <= 0.0:
        raise RuntimeError("{} received a zero gradient".format(name))
    return norm


def main():
    args = parse_args()
    apply_mode_settings(args)
    train_data, _, _, node_event = load_data(args)
    budget = int(args.joint_live_pair_budget)
    candidates = [document for document in train_data if len(document) > budget]
    if not candidates:
        candidates = [document for document in train_data if len(document) > 0]
    document = min(candidates, key=len)
    entry = prepare_document_entry(document, node_event, args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = NCHM(args).to(device)
    optimizer = build_optimizer(args, net)
    batch = move_entry_to_device(entry, device)
    net.train()
    optimizer.zero_grad(set_to_none=True)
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
    if not torch.isfinite(outputs["loss_total"]):
        raise RuntimeError("non-finite loss")
    outputs["loss_total"].backward()
    lm_dense_weight = net.pes_model.roberta_model.lm_head.dense.weight
    shared_query_weight = (
        net.roberta_model1.encoder.layer[0].attention.self.query.weight
    )
    query_gate_bias = net.query_experts.mixer.gate_out.bias
    lm_dense_grad_norm = require_finite_nonzero_grad(
        "PES lm_head.dense.weight", lm_dense_weight
    )
    shared_query_grad_norm = require_finite_nonzero_grad(
        "shared RoBERTa layer-0 query weight", shared_query_weight
    )
    query_gate_grad_norm = require_finite_nonzero_grad(
        "query expert gate output bias", query_gate_bias
    )
    query_grad_count = sum(
        1
        for parameter in net.query_experts.parameters()
        if parameter.requires_grad
        and parameter.grad is not None
        and bool(torch.isfinite(parameter.grad).all().item())
    )
    shared_grad_count = sum(
        1
        for parameter in net.roberta_model1.parameters()
        if parameter.requires_grad
        and parameter.grad is not None
        and bool(torch.isfinite(parameter.grad).all().item())
    )
    lm_head_grad_count = sum(
        1
        for parameter in net.pes_model.roberta_model.lm_head.parameters()
        if parameter.requires_grad
        and parameter.grad is not None
        and bool((parameter.grad.detach().abs().sum() > 0).item())
    )
    if query_grad_count == 0:
        raise RuntimeError("query experts received no gradients")
    if shared_grad_count == 0:
        raise RuntimeError("shared RoBERTa received no gradients")
    if lm_head_grad_count == 0:
        raise RuntimeError("live PES proposer/MLM head received no nonzero gradients")
    lm_dense_before = lm_dense_weight.detach().clone()
    query_gate_bias_before = query_gate_bias.detach().clone()
    optimizer.step()
    lm_dense_update_max = float(
        (lm_dense_weight.detach() - lm_dense_before).abs().max().item()
    )
    query_gate_update_max = float(
        (query_gate_bias.detach() - query_gate_bias_before).abs().max().item()
    )
    if lm_dense_update_max <= 0.0:
        raise RuntimeError("PES lm_head.dense.weight did not update")
    if query_gate_update_max <= 0.0:
        raise RuntimeError("query expert gate output bias did not update")

    stats = outputs["stats"]
    expected_scale = float(stats["joint_total_pairs"]) / max(
        float(stats["joint_live_pairs"]), 1.0
    )
    if abs(stats["joint_proposer_gradient_scale"] - expected_scale) > 1e-6:
        raise RuntimeError("incorrect proposer gradient scale")
    print("FORWARD_SMOKE_OK")
    print("document_id={}".format(entry["document_id"]))
    print("pairs={}".format(int(batch["event_id"].size(0))))
    print("events={}".format(int(batch["event_co_id"].size(1))))
    print("loss_total={:.6f}".format(float(outputs["loss_total"].detach().item())))
    print("joint_live_pairs={}".format(int(stats["joint_live_pairs"])))
    print("joint_total_pairs={}".format(int(stats["joint_total_pairs"])))
    print("query_grad_tensors={}".format(query_grad_count))
    print("shared_grad_tensors={}".format(shared_grad_count))
    print("lm_head_nonzero_grad_tensors={}".format(lm_head_grad_count))
    print("lm_dense_grad_norm={:.9g}".format(lm_dense_grad_norm))
    print("shared_query_grad_norm={:.9g}".format(shared_query_grad_norm))
    print("query_gate_grad_norm={:.9g}".format(query_gate_grad_norm))
    print("lm_dense_update_max={:.9g}".format(lm_dense_update_max))
    print("query_gate_update_max={:.9g}".format(query_gate_update_max))
    print("proposer_gradient_scale={:.6f}".format(stats["joint_proposer_gradient_scale"]))
    print("seal_edges={}".format(int(stats["query_seal_causal_edges"])))
    print("transfer_valid={:.6f}".format(stats["query_transfer_valid_fraction"]))
    print("gate_base={:.6f}".format(stats["query_gate_base_mean"]))
    if torch.cuda.is_available():
        print("peak_allocated_mb={:.1f}".format(
            float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        ))


if __name__ == "__main__":
    main()
