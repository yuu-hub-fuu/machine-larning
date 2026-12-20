# coding: UTF-8

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BartForConditionalGeneration, BartTokenizer, RobertaForMaskedLM, RobertaModel
try:
    from transformers import AutoModel as _AutoModel
except Exception:  # pragma: no cover
    _AutoModel = None

from event_processing import extract_event_pair
from hgnn import HypergraphConv, LegacyHypergraphConv
from hgnn import discourse_incidence as _discourse_incidence_core
from hgnn import llm_causal_incidence as _llm_causal_incidence_core
from hgnn import hyperedge_quality as _hyperedge_quality_core
try:
    from dhgnn_dyn import DHGNNEncoder
except ModuleNotFoundError:  # optional graph encoder
    DHGNNEncoder = None
try:
    from allset_dyn import AllSetEncoder
except ModuleNotFoundError:  # optional graph encoder
    AllSetEncoder = None
try:
    from hyperops import HyperOpEncoder
except ModuleNotFoundError:  # optional graph encoder
    HyperOpEncoder = None
from .structure_learning import (
    HypergraphStructureLearner,
    compose_refined_incidence,
    compute_incidence_pos_weight,
    hypergraph_contrastive_loss,
    incidence_prf,
    structure_edge_labels_from_gold,
    structure_losses,
)
from node_processing import extract_node
from .query_experts import QueryExpertFramework


embedding_size = 768


def _set_embedding_size(dim):
    """Set the module-wide hidden dimension from the active backbone (768 for
    roberta-base, 1024 for roberta-large). Must run BEFORE any nn.Linear that
    captures `embedding_size` is constructed. All layer definitions read this
    global at construction time, so mutating it early rescales the whole model.
    """
    global embedding_size
    embedding_size = int(dim)
    return embedding_size


EPS = 1e-6
FUSION_NORM_EPS = 1e-2
MIN_INCIDENCE = 1e-3

# Switch A (--hg_pair_struct_feats): number of raw per-pair structural features
# produced by pair_structure_features() when include_struct=True. Layout:
#   [0]  direct edge H0[u,v]>0 flag
#   [1]  direct edge H0[v,u]>0 flag
#   [2]  common-neighbour count (log1p / log1p(N))
#   [3]  Adamic-Adar score      (log1p / log1p(N))
#   [4]  shared-hyperedge count (log1p / log1p(N))
#   [5..8] shortest-path bucket one-hot {1-hop, 2-hop, 3-hop, farther/disconnected}
#   [9]  deg(u) (log1p / log1p(N))
#   [10] deg(v) (log1p / log1p(N))
#   [11] same-sentence flag
#   [12] |sentence diff| == 1 flag
#   [13] coref co-occurrence flag
#   [14] participant co-occurrence flag
#   [15] dependency co-occurrence flag
#   --- negative-evidence triangles (--hg_pair_neg_feats) ---
#   [16] |N-(u) & N-(v)| (log1p / log1p(N))
#   [17] |N-(u) & N-(v)| / #valid k        <- the strong one (gold AUC 0.852)
#   [18] |N+(u) & N+(v)| / #valid k        <- positive control (gold AUC 0.614)
# Measured on ESL gold labels (scratchpad/transitivity.py, neg_vs_degree.py):
# double-NEGATIVE triangles cover 85.4% of all triples and carry 3.9x the total
# structural information of double-positive ones, and survive conditioning on
# degree (within-degree-stratum AUC 0.745). The existing [2] common-neighbour
# feature only ever counted POSITIVE edges, i.e. the weaker half.
PAIR_STRUCT_RAW_DIM = 19
# Switch B (--hg_direct_logit_feat): 2 raw features per pair
#   sigmoid(direct_A_logits[u,v]), sigmoid(direct_A_logits[v,u]).
PAIR_DIRECT_LOGIT_RAW_DIM = 2


def pair_structure_features(
    H0,
    mapped_pairs,
    node_sentence_sets=None,
    group_node_sets=None,
    direct_probs=None,
    include_struct=True,
    include_direct=False,
    return_components=False,
    pair_prob_matrix=None,
    neg_threshold=0.5,
):
    """Labeling-trick style per-pair structural features for the pair classifier.

    Computes, for every (u, v) row in ``mapped_pairs`` (merged-node ids), a raw
    feature vector describing the pair's position in the document graph. All
    structural quantities come from ``H0`` (the injected, pre-dropedge, pre-HSL
    incidence -- PES + discourse/ConceptNet metadata, NEVER the gold H*), so the
    features carry no label leakage. ``H0`` is detached internally: these are
    discrete structural signals, no gradient should flow back into graph
    construction. ``direct_probs`` (switch B) keeps its gradient so the
    gold-supervised CausalSymScorer trains through the classifier too.

    Args:
        H0 (torch.Tensor): Dense incidence [N, N].
        mapped_pairs (torch.Tensor): Merged-node pair indices [P, 2].
        node_sentence_sets (list[set[int]] or None): per-node sentence-id sets.
        group_node_sets (dict or None): keys 'coref'/'participant'/'dependency',
            each a list of node-id sets (mentions already merged to nodes).
        direct_probs (torch.Tensor or None): sigmoid(CausalSymScorer logits) [N, N].
        include_struct (bool): emit the 16 structural features (switch A).
        include_direct (bool): emit the 2 direct-logit features (switch B).
        return_components (bool): also return a dict of raw intermediate tensors
            (for unit testing); does not affect the returned feature tensor.

    Returns:
        torch.Tensor [P, raw_dim]  (or (tensor, components) if return_components).
    """
    device = H0.device
    N = int(H0.size(0))
    P = int(mapped_pairs.size(0))
    raw_dim = (PAIR_STRUCT_RAW_DIM if include_struct else 0) + (
        PAIR_DIRECT_LOGIT_RAW_DIM if include_direct else 0
    )
    if P == 0 or N == 0 or raw_dim == 0:
        empty = H0.new_zeros((P, raw_dim))
        return (empty, {}) if return_components else empty

    u = mapped_pairs[:, 0].long().clamp(0, N - 1)
    v = mapped_pairs[:, 1].long().clamp(0, N - 1)
    cols = []
    components = {}

    if include_struct:
        Hd = H0.detach()
        Hb = Hd > MIN_INCIDENCE
        Hf = Hb.to(Hd.dtype)
        eye = torch.eye(N, dtype=torch.bool, device=device)
        # Symmetric simple adjacency (no self-loops) for neighbourhood features.
        Ab = (Hb | Hb.t()) & (~eye)
        Af = Ab.to(Hd.dtype)
        deg = Af.sum(dim=1)                       # [N]
        A2 = Af @ Af                              # length-2 walk counts == common neighbours
        A3 = A2 @ Af
        A2b = A2 > 0.5
        A3b = A3 > 0.5
        # Adamic-Adar: weight each shared neighbour w by 1/log(1+deg(w)).
        logd = torch.log1p(deg)                   # log(1 + deg)
        wdeg = torch.where(deg > 0, 1.0 / logd.clamp(min=1e-6), torch.zeros_like(logd))
        AA = (Af * wdeg.unsqueeze(0)) @ Af        # AA[u,v] = sum_w Af[u,w] wdeg[w] Af[w,v]
        # Shared hyperedges: columns (anchors) both nodes are members of.
        shared = Hf @ Hf.t()
        denom = math.log1p(max(N, 1))

        cn = A2[u, v]
        aa = AA[u, v]
        sh = shared[u, v]
        deg_u = deg[u]
        deg_v = deg[v]
        direct_uv = Ab[u, v]
        two_uv = A2b[u, v]
        three_uv = A3b[u, v]

        flag_uv = (Hf[u, v] > 0.5).to(Hd.dtype)
        flag_vu = (Hf[v, u] > 0.5).to(Hd.dtype)
        cn_feat = torch.log1p(cn.clamp(min=0.0)) / denom
        aa_feat = torch.log1p(aa.clamp(min=0.0, max=1e4)) / denom
        sh_feat = torch.log1p(sh.clamp(min=0.0)) / denom
        b0 = direct_uv.to(Hd.dtype)
        b1 = ((~direct_uv) & two_uv).to(Hd.dtype)
        b2 = ((~direct_uv) & (~two_uv) & three_uv).to(Hd.dtype)
        b3 = ((~direct_uv) & (~two_uv) & (~three_uv)).to(Hd.dtype)
        degu_feat = torch.log1p(deg_u.clamp(min=0.0)) / denom
        degv_feat = torch.log1p(deg_v.clamp(min=0.0)) / denom

        # Discourse + group co-occurrence flags (python-level, per pair).
        same_sent = torch.zeros(P, dtype=Hd.dtype, device=device)
        adj_sent = torch.zeros(P, dtype=Hd.dtype, device=device)
        coref_co = torch.zeros(P, dtype=Hd.dtype, device=device)
        part_co = torch.zeros(P, dtype=Hd.dtype, device=device)
        dep_co = torch.zeros(P, dtype=Hd.dtype, device=device)
        u_list = u.tolist()
        v_list = v.tolist()
        coref_groups = (group_node_sets or {}).get("coref", [])
        part_groups = (group_node_sets or {}).get("participant", [])
        dep_groups = (group_node_sets or {}).get("dependency", [])
        for p in range(P):
            uu = u_list[p]
            vv = v_list[p]
            if node_sentence_sets is not None and uu < len(node_sentence_sets) and vv < len(node_sentence_sets):
                su = node_sentence_sets[uu]
                sv = node_sentence_sets[vv]
                if su and sv:
                    if any((a == b) for a in su for b in sv):
                        same_sent[p] = 1.0
                    if any(abs(a - b) == 1 for a in su for b in sv):
                        adj_sent[p] = 1.0
            if any((uu in g and vv in g) for g in coref_groups):
                coref_co[p] = 1.0
            if any((uu in g and vv in g) for g in part_groups):
                part_co[p] = 1.0
            if any((uu in g and vv in g) for g in dep_groups):
                dep_co[p] = 1.0

        # ---- negative-evidence triangles ----------------------------------
        # A pair position holds prob 0 BOTH when PES thinks it is very unlikely
        # AND when the pair simply is not a candidate, so a validity mask built
        # from mapped_pairs is required -- without it every non-existent pair
        # would be counted as negative evidence.
        neg_cn_feat = H0.new_zeros(P)
        neg_frac = H0.new_zeros(P)
        pos_frac = H0.new_zeros(P)
        if pair_prob_matrix is not None:
            ppm = pair_prob_matrix.detach().to(device=device, dtype=Hd.dtype)
            valid = torch.zeros((N, N), dtype=torch.bool, device=device)
            valid[u, v] = True
            valid[v, u] = True
            valid = valid & (~eye)
            vf = valid.to(Hd.dtype)
            neg_adj = (valid & (ppm < float(neg_threshold))).to(Hd.dtype)
            pos_adj = (valid & (ppm >= float(neg_threshold))).to(Hd.dtype)
            # walk counts: [u,v] = #k with both legs of the given polarity
            nn_cnt = (neg_adj @ neg_adj)[u, v]
            pp_cnt = (pos_adj @ pos_adj)[u, v]
            nk = (vf @ vf)[u, v].clamp(min=1.0)     # #k where both legs are candidates
            neg_cn_feat = torch.log1p(nn_cnt.clamp(min=0.0)) / denom
            neg_frac = nn_cnt / nk
            pos_frac = pp_cnt / nk

        cols.extend([
            flag_uv, flag_vu, cn_feat, aa_feat, sh_feat,
            b0, b1, b2, b3, degu_feat, degv_feat,
            same_sent, adj_sent, coref_co, part_co, dep_co,
            neg_cn_feat, neg_frac, pos_frac,
        ])
        if return_components:
            components.update(dict(
                cn=cn, aa=aa, shared=sh, deg_u=deg_u, deg_v=deg_v, deg=deg,
                path_bucket=torch.stack([b0, b1, b2, b3], dim=-1),
                same_sent=same_sent, adj_sent=adj_sent,
                coref_co=coref_co, part_co=part_co, dep_co=dep_co,
                flag_uv=flag_uv, flag_vu=flag_vu,
            ))

    if include_direct:
        if direct_probs is not None:
            dp = direct_probs
            cols.append(dp[u, v])
            cols.append(dp[v, u])
        else:
            cols.append(H0.new_zeros(P))
            cols.append(H0.new_zeros(P))

    feats = torch.stack(cols, dim=-1)
    return (feats, components) if return_components else feats


SUPPORT_EDGE_TYPES = ("semantic", "conceptnet_semantic")
SUPPORT_HYPEREDGE_TYPES = (
    "sentence",
    "coref",
    "participant",
    "dependency",
    "semantic",
    "conceptnet_semantic",
)
SUPPORT_RGAT_EDGE_TYPES = SUPPORT_HYPEREDGE_TYPES
CAUSAL_CONCEPTNET_RELATION_TYPES = (
    "Causes",
    "CausesDesire",
    "HasPrerequisite",
    "MotivatedByGoal",
    "HasSubevent",
    "HasFirstSubevent",
    "HasLastSubevent",
)
SOURCE_DENSITY_TYPES = (
    "base_pes",
    "conceptnet_causal",
    "merged_support",
    "hsl_delta",
    # Scheme 5 (--hg_discourse_edges): same-/adjacent-sentence bridging edges.
    # Appended last so existing source ids 0-3 stay unchanged (off-state
    # numerics for the optional source-density/attention modules are preserved).
    "discourse",
    # --hg_llm_causal_edges: DeepSeek-proposed causal pairs/chains injected into
    # H0. Appended after "discourse" so existing source ids 0-4 stay unchanged.
    "llm_causal",
)


def pair_classification_loss(pair_logits, label, label_smoothing=0.0,
                             focal_gamma=0.0, focal_alpha=-1.0,
                             logit_adjust=None, sample_weight=None):
    """Cross-entropy on pair logits with optional label smoothing, focal and
    alpha (class-weight) reweighting.

    - ``label_smoothing > 0`` smooths the target distribution.
    - ``focal_gamma > 0`` enables (1 - p_t)^gamma reweighting.
    - ``focal_alpha`` in [0, 1] gives a per-class weight (alpha for the positive
      class, 1-alpha for the negative); set <0 to disable alpha weighting.

    ``focal_alpha`` now applies **independently** of ``focal_gamma`` (previously
    alpha was dead code whenever gamma<=0, so "alpha as a class weight" never ran).
    When any reweighting is active the loss is normalized by the **sum of sample
    weights** rather than the sample count, so the loss magnitude stays on the
    same scale as plain CE -- otherwise turning on alpha silently rescales
    loss_pair relative to the structure losses (lambda_edge/lambda_inc/...) and
    contaminates ablations of the class weight with a loss-balance shift.
    """
    target = label.long()
    # #7 Logit adjustment (Menon et al. 2020): subtract tau*log(prior) from the
    # logits during training so the Bayes-optimal decision boundary accounts for
    # class imbalance. A principled alternative to focal/alpha heuristics.
    if logit_adjust is not None:
        pair_logits = pair_logits + logit_adjust.to(pair_logits.device).view(1, -1)
    use_focal = float(focal_gamma) > 0.0
    use_alpha = focal_alpha is not None and float(focal_alpha) >= 0.0
    use_sample_weight = sample_weight is not None
    if not use_focal and not use_alpha and not use_sample_weight:
        return F.cross_entropy(pair_logits, target, label_smoothing=float(label_smoothing))

    log_probs = F.log_softmax(pair_logits, dim=-1)
    num_classes = pair_logits.size(-1)
    if label_smoothing > 0.0:
        smooth = float(label_smoothing)
        with torch.no_grad():
            true_dist = pair_logits.new_full(pair_logits.shape, smooth / max(num_classes - 1, 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - smooth)
        ce_per_sample = -(true_dist * log_probs).sum(dim=-1)
    else:
        ce_per_sample = F.nll_loss(log_probs, target, reduction="none")

    weight = ce_per_sample.new_ones(ce_per_sample.shape)
    if use_focal:
        probs = log_probs.exp()
        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1).clamp(min=1e-8, max=1.0)
        weight = weight * (1.0 - pt).pow(float(focal_gamma))
    if use_alpha:
        alpha = float(focal_alpha)
        pos_w = weight.new_full((), alpha)
        neg_w = weight.new_full((), 1.0 - alpha)
        weight = weight * torch.where(target == 1, pos_w, neg_w)
    if use_sample_weight:
        sample_weight = sample_weight.to(weight.device, dtype=weight.dtype).view(-1).clamp_min(0.0)
        weight = weight * sample_weight

    loss = weight * ce_per_sample
    return loss.sum() / weight.sum().clamp_min(1e-8)


def jcl_transitivity_loss(pair_logits, mapped_pairs, thresh=0.5, max_triples=20000):
    """招2 Joint Constrained Learning: soft transitivity penalty.

    For every candidate causal triple (a, b, c) where the undirected event pairs
    {a,b}, {b,c} and {a,c} are all candidate pairs in this document, penalize
    violations of the implication  causal(a,b) & causal(b,c) => causal(a,c)
    using the Lukasiewicz t-norm residual  relu(p_ab + p_bc - 1 - p_ac).

    The consequent is pushed up (or the antecedents down) only when the two
    antecedents are jointly confident (> ``thresh``), which keeps the constraint
    from firing on the sea of NONE pairs. Returns a scalar tensor (0 if no
    triples exist). Differentiable through ``pair_logits``.
    """
    device = pair_logits.device
    P = int(pair_logits.size(0))
    if P < 3:
        return pair_logits.new_zeros(())
    p = torch.softmax(pair_logits, dim=-1)[:, 1]
    mp = mapped_pairs.detach().cpu().long().tolist()
    from collections import defaultdict as _dd
    pair_lookup = {}
    neighbors = _dd(list)
    for idx, (u, v) in enumerate(mp):
        if u == v:
            continue
        key = (u, v) if u < v else (v, u)
        if key not in pair_lookup:
            pair_lookup[key] = idx
        neighbors[u].append((v, idx))
        neighbors[v].append((u, idx))
    ab, bc, ac = [], [], []
    stop = False
    for b, nbrs in neighbors.items():
        m = len(nbrs)
        for i in range(m):
            a, iab = nbrs[i]
            for j in range(i + 1, m):
                c, ibc = nbrs[j]
                if a == c:
                    continue
                key = (a, c) if a < c else (c, a)
                iac = pair_lookup.get(key)
                if iac is None:
                    continue
                ab.append(iab); bc.append(ibc); ac.append(iac)
                if len(ab) >= max_triples:
                    stop = True
                    break
            if stop:
                break
        if stop:
            break
    if not ab:
        return pair_logits.new_zeros(())
    ab = torch.as_tensor(ab, device=device, dtype=torch.long)
    bc = torch.as_tensor(bc, device=device, dtype=torch.long)
    ac = torch.as_tensor(ac, device=device, dtype=torch.long)
    p_ab, p_bc, p_ac = p[ab], p[bc], p[ac]
    viol = torch.relu(p_ab + p_bc - 1.0 - p_ac)
    if thresh > 0.0:
        gate = ((p_ab.detach() > thresh) & (p_bc.detach() > thresh)).to(viol.dtype)
        denom = gate.sum().clamp_min(1.0)
        return (viol * gate).sum() / denom
    return viol.mean()


def _stage2_epoch_ramp(args, current_epoch, warmup_name):
    warmup_epochs = max(int(getattr(args, warmup_name, 0)), 0)
    if warmup_epochs <= 0:
        return 1.0
    if current_epoch is None:
        current_epoch = int(getattr(args, "current_epoch", 0))
    return max(0.0, min(float(current_epoch) / float(warmup_epochs), 1.0))


def build_stage2_pair_sample_weight(pes_pair_probs, label, args, current_epoch=None):
    """Stage-2-only data weighting from frozen PES probabilities.

    This never updates PES. It only changes the pair-classification loss weights
    during stage-2 training so the fused model spends gradient on pairs PES is
    unsure about or gets wrong, plus optional hard-negative mining.
    """
    target = label.long().view(-1)
    pes_prob = pes_pair_probs.to(label.device, dtype=torch.float32).view(-1).clamp(EPS, 1.0 - EPS)
    y = target.to(dtype=pes_prob.dtype)
    weight = torch.ones_like(pes_prob)
    keep = torch.ones_like(pes_prob, dtype=torch.bool)

    residual = (y - pes_prob).abs()
    uncertainty = 1.0 - (2.0 * pes_prob - 1.0).abs()
    focus_scale = _stage2_epoch_ramp(args, current_epoch, "stage2_pes_focus_warmup_epochs")
    residual_w = max(float(getattr(args, "stage2_pes_residual_focus_weight", 0.0)), 0.0) * focus_scale
    uncertainty_w = max(float(getattr(args, "stage2_pes_uncertainty_focus_weight", 0.0)), 0.0) * focus_scale
    if residual_w > 0.0:
        weight = weight + residual_w * residual
    if uncertainty_w > 0.0:
        weight = weight + uncertainty_w * uncertainty

    neg_mask = target == 0
    pos_mask = target == 1
    neg_total = int(neg_mask.sum().item())
    pos_total = int(pos_mask.sum().item())
    neg_ratio = float(getattr(args, "stage2_neg_pos_ratio", -1.0))
    hard_thr = float(getattr(args, "stage2_hard_neg_threshold", -1.0))
    if hard_thr >= 0.0 and neg_total > 0:
        keep = keep & (~neg_mask | (pes_prob >= hard_thr))
    if neg_ratio > 0.0 and neg_total > 0:
        max_neg = int(max(1, round(neg_ratio * max(pos_total, 1))))
        if neg_total > max_neg:
            neg_indices = torch.nonzero(neg_mask, as_tuple=False).view(-1)
            # Hard negatives are the false-positive-shaped negatives PES scores
            # highest. They are the cheap version of residual-focused sampling.
            scores = pes_prob.index_select(0, neg_indices)
            topk = torch.topk(scores, k=max_neg, largest=True).indices
            selected_neg = neg_indices.index_select(0, topk)
            keep = keep & ~neg_mask
            keep[selected_neg] = True
            keep = keep | pos_mask

    if not keep.any():
        keep = torch.ones_like(keep)
    weight = weight * keep.to(dtype=weight.dtype)

    min_w = float(getattr(args, "stage2_pes_focus_min_weight", 0.0))
    max_w = float(getattr(args, "stage2_pes_focus_max_weight", 0.0))
    active = weight > 0
    if active.any() and (residual_w > 0.0 or uncertainty_w > 0.0):
        if min_w > 0.0:
            weight = torch.where(active, weight.clamp_min(min_w), weight)
        if max_w > 0.0:
            weight = torch.where(active, weight.clamp_max(max_w), weight)
    if bool(getattr(args, "stage2_pes_focus_normalize", True)) and active.any():
        weight = torch.where(active, weight / weight[active].mean().clamp_min(1e-8), weight)

    kept_neg = int((keep & neg_mask).sum().item())
    stats = {
        "stage2_pair_weight_mean": float(weight[active].mean().item()) if active.any() else 0.0,
        "stage2_pair_weight_max": float(weight.max().item()) if weight.numel() > 0 else 0.0,
        "stage2_pair_keep_ratio": float(keep.float().mean().item()) if keep.numel() > 0 else 1.0,
        "stage2_hard_neg_kept": float(kept_neg),
        "stage2_hard_neg_total": float(neg_total),
        "stage2_pes_residual_mean": float(residual.mean().item()) if residual.numel() > 0 else 0.0,
        "stage2_pes_uncertainty_mean": float(uncertainty.mean().item()) if uncertainty.numel() > 0 else 0.0,
        "stage2_pes_focus_scale": float(focus_scale),
    }
    return weight.detach(), stats


def apply_stage2_residual_boost(stage2_logits, pes_logits, label, args):
    """Use stage-2 logits as a frozen-PES residual correction."""
    alpha = max(float(getattr(args, "stage2_residual_boost_alpha", 0.0)), 0.0)
    zero = stage2_logits.new_tensor(0.0)
    stats = {
        "stage2_residual_boost_alpha": float(alpha),
        "stage2_residual_correction_abs": 0.0,
        "stage2_residual_target_loss": 0.0,
    }
    if alpha <= 0.0:
        return stage2_logits, zero, stats

    pes_logits = pes_logits.to(stage2_logits.device, dtype=stage2_logits.dtype).detach()
    correction = stage2_logits - stage2_logits.mean(dim=-1, keepdim=True)
    final_logits = pes_logits + alpha * correction
    corr_margin = correction[:, 1] - correction[:, 0]
    stats["stage2_residual_correction_abs"] = float(corr_margin.detach().abs().mean().item())

    target_weight = max(float(getattr(args, "stage2_residual_boost_target_weight", 0.0)), 0.0)
    if target_weight <= 0.0 or label is None:
        return final_logits, zero, stats

    target = label.to(stage2_logits.device, dtype=stage2_logits.dtype).view(-1)
    eps = stage2_logits.new_tensor(1e-3)
    target_prob = target.clamp(eps.item(), 1.0 - eps.item())
    target_margin = torch.log(target_prob / (1.0 - target_prob))
    pes_margin = pes_logits[:, 1] - pes_logits[:, 0]
    residual_target = target_margin - pes_margin
    clip = max(float(getattr(args, "stage2_residual_boost_target_clip", 5.0)), 0.0)
    if clip > 0.0:
        residual_target = residual_target.clamp(-clip, clip)
    residual_loss = F.smooth_l1_loss(alpha * corr_margin, residual_target.detach())
    stats["stage2_residual_target_loss"] = float(residual_loss.detach().item())
    return final_logits, target_weight * residual_loss, stats


def symmetric_kl_for_logits(left_logits, right_logits):
    left_logp = F.log_softmax(left_logits, dim=-1)
    right_logp = F.log_softmax(right_logits, dim=-1)
    left_p = left_logp.exp()
    right_p = right_logp.exp()
    return 0.5 * (
        F.kl_div(left_logp, right_p.detach(), reduction="batchmean")
        + F.kl_div(right_logp, left_p.detach(), reduction="batchmean")
    )


def total_loss_fn(
    loss_pair,
    loss_edge,
    loss_inc,
    loss_cl,
    loss_coord,
    loss_pes_graph_align,
    loss_source_density,
    lambda_edge,
    lambda_inc,
    lambda_cl,
    lambda_coord,
    lambda_pes_graph_align,
    lambda_source_density,
):
    """Compose the overall stage-2 objective.

    Args:
        loss_pair (torch.Tensor): Pair classification loss.
        loss_edge (torch.Tensor): Hyperedge supervision loss.
        loss_inc (torch.Tensor): Incidence supervision loss.
        loss_cl (torch.Tensor): Contrastive loss.
        loss_coord (torch.Tensor): Support/causal coordination loss.
        loss_pes_graph_align (torch.Tensor): PES-to-graph alignment loss.
        lambda_edge (float): Edge loss coefficient.
        lambda_inc (float): Incidence loss coefficient.
        lambda_cl (float): Contrastive loss coefficient.
        lambda_coord (float): Coordination loss coefficient.
        lambda_pes_graph_align (float): PES-to-graph alignment coefficient.

    Returns:
        torch.Tensor: Scalar total loss.
    """
    return (
        loss_pair
        + lambda_edge * loss_edge
        + lambda_inc * loss_inc
        + lambda_cl * loss_cl
        + lambda_coord * loss_coord
        + lambda_pes_graph_align * loss_pes_graph_align
        + lambda_source_density * loss_source_density
    )


def isotropize(x, whiten=False, eps=1e-6):
    """Remove the document-shared component from event node features.

    Measured on this data: the mean pairwise cosine between event vectors in a
    document is 0.89-0.98 and the shared component carries ~95% of the vector
    norm, so only ~5% of each vector is event-specific. Any similarity/attention
    based operator is therefore dominated by the shared part, which is identical
    for every event. Centering per document drops the mean pairwise cosine to
    about -0.13, i.e. the event-specific residual becomes the whole signal.
    """
    if x is None or x.numel() == 0 or x.size(0) < 2:
        return x
    xc = x - x.mean(dim=0, keepdim=True)
    if whiten:
        xc = xc / (x.std(dim=0, keepdim=True) + eps)
    return xc


def branch_decorrelation_loss(a, b, eps=1e-6):
    """Barlow-Twins-style redundancy penalty between the causal-branch and
    support-branch node representations.

    Motivation (measured): the two graphs are almost disjoint
    (Jaccard(causal, semantic)=0.038) yet the two branches end up producing
    near-identical predictions (agreement 98.75%, prob corr 0.985) -- i.e. the
    support branch is redundant. This loss pushes the cross-correlation matrix
    between the two (standardised) representations towards ZERO on every entry,
    forcing the support branch to encode what the causal branch does not.
    """
    if a is None or b is None or a.numel() == 0 or b.numel() == 0:
        return a.new_zeros(()) if a is not None else torch.zeros(())
    if a.size(0) != b.size(0) or a.size(0) < 2:
        return a.new_zeros(())
    az = (a - a.mean(0)) / (a.std(0) + eps)
    bz = (b - b.mean(0)) / (b.std(0) + eps)
    cc = (az.transpose(0, 1) @ bz) / float(a.size(0))   # [Da, Db] cross-correlation
    return cc.pow(2).mean()


def weighted_average_similarity(*weighted_terms):
    """Combine similarity matrices without changing the expected [0, 1] scale."""
    total = None
    total_weight = 0.0
    for similarity, weight in weighted_terms:
        weight = float(weight)
        if similarity is None or weight <= 0.0:
            continue
        total = similarity * weight if total is None else total + similarity * weight
        total_weight += weight
    if total is None:
        return None
    return total / max(total_weight, EPS)


def _normalize_event_group(group):
    normalized = tuple(sorted({int(index) for index in group}))
    if len(normalized) < 2:
        return None
    return normalized


def _add_symmetric_edge(relation_adj, relation_name, left_idx, right_idx, score):
    if left_idx == right_idx:
        return
    adj = relation_adj[relation_name]
    if torch.is_tensor(score):
        score_tensor = score.to(device=adj.device, dtype=adj.dtype)
    else:
        score_tensor = torch.tensor(float(score), device=adj.device, dtype=adj.dtype)
    # Clone the read views so subsequent in-place writes do not invalidate
    # the autograd version, while gradients still flow into score_tensor
    # (and thus into the learned U_k/U_q projections).
    left_view = adj[left_idx, right_idx].clone()
    right_view = adj[right_idx, left_idx].clone()
    adj[left_idx, right_idx] = torch.maximum(left_view, score_tensor)
    adj[right_idx, left_idx] = torch.maximum(right_view, score_tensor)


def _group_average_similarity(similarity_matrix, members):
    if len(members) < 2:
        return 0.0
    scores = []
    for left_pos in range(len(members)):
        for right_pos in range(left_pos + 1, len(members)):
            scores.append(float(similarity_matrix[members[left_pos], members[right_pos]].item()))
    if not scores:
        return 0.0
    return sum(scores) / float(len(scores))


class SupportEdgeEncoder(nn.Module):
    """Encode typed pairwise support edges without changing the causal backbone."""

    def __init__(self, input_dim, dropout, relation_names, args=None):
        super().__init__()
        self.args = args
        self.relation_names = tuple(relation_names)
        self.use_relation_gat = bool(getattr(args, "use_relation_gat", False))
        self.use_relation_edge_gate = bool(getattr(args, "use_relation_edge_gate", self.use_relation_gat))
        self.num_heads = max(int(getattr(args, "relation_gat_heads", 2)), 1)
        if input_dim % self.num_heads != 0:
            self.num_heads = 1
        self.head_dim = input_dim // self.num_heads
        self.negative_slope = float(getattr(args, "relation_gat_negative_slope", 0.2))
        self.self_linear = nn.Linear(input_dim, input_dim, bias=False)
        self.relation_linears = nn.ModuleDict({
            relation_name: nn.Linear(input_dim, input_dim, bias=False)
            for relation_name in self.relation_names
        })
        self.relation_embedding = nn.Embedding(len(self.relation_names), input_dim)
        self.relation_attention = nn.Parameter(torch.empty(len(self.relation_names), self.num_heads, self.head_dim * 3))
        self.edge_gate = nn.Linear(input_dim * 3, 1)
        self.relation_gate = nn.Linear(input_dim * 2, 1)
        self.output_proj = nn.Linear(input_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
        self.last_relation_attention_mean = 0.0
        self.last_relation_gate_mean = 0.0
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.relation_attention)
        nn.init.xavier_uniform_(self.relation_embedding.weight)
        nn.init.xavier_uniform_(self.edge_gate.weight)
        nn.init.zeros_(self.edge_gate.bias)
        nn.init.xavier_uniform_(self.relation_gate.weight)
        nn.init.zeros_(self.relation_gate.bias)

    def _forward_mean(self, x, relation_adj):
        support = self.self_linear(x)
        active = False
        active_weights = []
        for relation_name in self.relation_names:
            adjacency = relation_adj.get(relation_name)
            if adjacency is None or adjacency.numel() == 0 or adjacency.sum().item() <= 0:
                continue
            active = True
            normalized = adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
            active_weights.append(adjacency[adjacency > 0].detach().mean())
            support = support + self.relation_linears[relation_name](normalized.matmul(x))
        if not active:
            self.last_relation_attention_mean = 0.0
            self.last_relation_gate_mean = 0.0
            return x.new_zeros(x.size(0), x.size(1))
        if active_weights:
            self.last_relation_attention_mean = float(torch.stack(active_weights).mean().item())
            self.last_relation_gate_mean = 1.0
        support = F.relu(support)
        support = self.dropout(support)
        return self.output_proj(support)

    def _forward_rgat(self, x, relation_adj):
        num_nodes = x.size(0)
        if num_nodes == 0:
            self.last_relation_attention_mean = 0.0
            self.last_relation_gate_mean = 0.0
            return x.new_zeros(x.size(0), x.size(1))

        relation_outputs = []
        relation_gates = []
        attention_means = []
        for relation_id, relation_name in enumerate(self.relation_names):
            adjacency = relation_adj.get(relation_name)
            if adjacency is None or adjacency.numel() == 0 or adjacency.sum().item() <= 0:
                continue

            adjacency = adjacency.to(device=x.device, dtype=x.dtype)
            transformed = self.relation_linears[relation_name](x).view(num_nodes, self.num_heads, self.head_dim)
            rel = self.relation_embedding.weight[relation_id].to(dtype=x.dtype).view(self.num_heads, self.head_dim)
            src = transformed.unsqueeze(0).expand(num_nodes, num_nodes, self.num_heads, self.head_dim)
            dst = transformed.unsqueeze(1).expand(num_nodes, num_nodes, self.num_heads, self.head_dim)
            rel_pair = rel.view(1, 1, self.num_heads, self.head_dim).expand(num_nodes, num_nodes, self.num_heads, self.head_dim)
            score_input = torch.cat((dst, src, rel_pair), dim=-1)
            logits = (score_input * self.relation_attention[relation_id].to(dtype=x.dtype)).sum(dim=-1)
            logits = F.leaky_relu(logits, negative_slope=self.negative_slope)
            logits = logits + torch.log(adjacency.clamp_min(MIN_INCIDENCE)).unsqueeze(-1)
            logits = logits.masked_fill(adjacency.unsqueeze(-1) <= MIN_INCIDENCE, torch.finfo(x.dtype).min)

            has_neighbor = (adjacency > MIN_INCIDENCE).any(dim=-1)
            alpha = torch.softmax(logits, dim=1)
            alpha = torch.where(
                has_neighbor.view(num_nodes, 1, 1),
                alpha,
                torch.zeros_like(alpha),
            )

            if self.use_relation_edge_gate:
                gate_input = torch.cat((dst, src, rel_pair), dim=-1).reshape(num_nodes, num_nodes, -1)
                edge_gate = torch.sigmoid(self.edge_gate(gate_input)).to(dtype=x.dtype)
                edge_gate = torch.where(
                    adjacency.unsqueeze(-1) > MIN_INCIDENCE,
                    edge_gate,
                    torch.zeros_like(edge_gate),
                )
                alpha = alpha * edge_gate

            alpha = self.dropout(alpha)
            relation_message = (alpha.unsqueeze(-1) * src).sum(dim=1).reshape(num_nodes, -1)
            rel_context = self.relation_embedding.weight[relation_id].to(dtype=x.dtype).view(1, -1).expand(num_nodes, -1)
            relation_gate = torch.sigmoid(self.relation_gate(torch.cat((x, rel_context), dim=-1)))
            relation_outputs.append(relation_gate * relation_message)
            relation_gates.append(relation_gate.detach().mean())
            positive_mask = (adjacency.unsqueeze(-1) > MIN_INCIDENCE).expand_as(alpha)
            positive_alpha = alpha.detach()[positive_mask]
            if positive_alpha.numel() > 0:
                attention_means.append(positive_alpha.mean())

        if not relation_outputs:
            self.last_relation_attention_mean = 0.0
            self.last_relation_gate_mean = 0.0
            return x.new_zeros(x.size(0), x.size(1))

        support = self.self_linear(x) + torch.stack(relation_outputs, dim=0).sum(dim=0)
        self.last_relation_attention_mean = float(torch.stack(attention_means).mean().item()) if attention_means else 0.0
        self.last_relation_gate_mean = float(torch.stack(relation_gates).mean().item()) if relation_gates else 0.0
        support = F.relu(support)
        support = self.dropout(support)
        return self.output_proj(support)

    def forward(self, x, relation_adj):
        if self.use_relation_gat:
            return self._forward_rgat(x, relation_adj)
        return self._forward_mean(x, relation_adj)


class LayerEmbeddingDeepFusion(nn.Module):
    """Fuse propagation-depth embeddings with a nonlinear mode-3 MLP.

    Follows LEDF paper Eq.(6) geometric shrinkage along the layer axis:
        W_k ∈ R^{(Q+1)(K-k+1)/K × (Q+1)(K-k)/K} for 1 ≤ k < K,
        W_K ∈ R^{(Q+1)/K × 1}.
    Here ``num_layers`` is (Q+1) and ``hidden_layers`` is K.

    When ``hidden_dim`` is a positive int we override the schedule with a
    constant intermediate width (kept for ablation runs and for loading
    legacy checkpoints).
    """

    def __init__(self, num_layers, hidden_layers=2, hidden_dim=None, dropout=0.0):
        super().__init__()
        K = max(int(hidden_layers), 1)
        Q_plus_1 = max(int(num_layers), 1)
        use_constant = hidden_dim is not None and int(hidden_dim) > 0
        constant_dim = int(hidden_dim) if use_constant else 0
        layers = []
        in_dim = Q_plus_1
        for k in range(1, K + 1):
            if k == K:
                out_dim = 1
            elif use_constant:
                out_dim = constant_dim
            else:
                # Paper schedule: out_dim of W_k equals (Q+1)(K-k)/K.
                out_dim = max(int(round(Q_plus_1 * (K - k) / K)), 1)
            layers.append(nn.Linear(in_dim, out_dim))
            in_dim = out_dim
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, stacked_embeddings):
        out = stacked_embeddings
        for layer_idx, layer in enumerate(self.layers):
            out = layer(out)
            if layer_idx + 1 < len(self.layers):
                out = F.relu(out)
                out = self.dropout(out)
        return out.squeeze(-1)


class DenseHypergraphLEDFConv(nn.Module):
    """Project nodes, propagate for Q dense hypergraph hops, then LEDF-fuse."""

    def __init__(self, in_dim, out_dim, hops=2, fusion_layers=2, fusion_hidden=None, dropout=0.0):
        super().__init__()
        self.hops = max(int(hops), 0)
        self.input_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.fusion = LayerEmbeddingDeepFusion(
            self.hops + 1,
            hidden_layers=fusion_layers,
            hidden_dim=fusion_hidden,
            dropout=dropout,
        )
        self.bias = nn.Parameter(torch.zeros(out_dim))

    @staticmethod
    def propagate_once(x, incidence, hyperedge_weight=None):
        if incidence.numel() == 0 or incidence.size(1) == 0:
            return x
        incidence = incidence.to(device=x.device, dtype=x.dtype)
        num_edges = int(incidence.size(1))
        if hyperedge_weight is None:
            hyperedge_weight = x.new_ones(num_edges)
        else:
            hyperedge_weight = hyperedge_weight.to(device=x.device, dtype=x.dtype)
            if hyperedge_weight.numel() < num_edges:
                padding = x.new_ones(num_edges - hyperedge_weight.numel())
                hyperedge_weight = torch.cat((hyperedge_weight, padding), dim=0)
            elif hyperedge_weight.numel() > num_edges:
                hyperedge_weight = hyperedge_weight[:num_edges]

        edge_degree = incidence.sum(dim=0).clamp_min(MIN_INCIDENCE)
        node_degree = incidence.matmul(hyperedge_weight).clamp_min(MIN_INCIDENCE)
        node_degree_inv_sqrt = torch.rsqrt(node_degree)
        edge_degree_inv = 1.0 / edge_degree

        node_scaled = node_degree_inv_sqrt.unsqueeze(-1) * x
        edge_messages = incidence.transpose(0, 1).matmul(node_scaled)
        edge_messages = edge_messages * edge_degree_inv.unsqueeze(-1)
        edge_messages = edge_messages * hyperedge_weight.unsqueeze(-1)
        out = incidence.matmul(edge_messages)
        return node_degree_inv_sqrt.unsqueeze(-1) * out

    def forward(self, x, incidence, hyperedge_weight=None):
        projected = self.input_proj(x)
        embeddings = [projected]
        propagated = projected
        for _ in range(self.hops):
            propagated = self.propagate_once(propagated, incidence, hyperedge_weight=hyperedge_weight)
            embeddings.append(propagated)
        stacked = torch.stack(embeddings, dim=-1)
        fused = self.fusion(stacked)
        return fused + self.bias


class SourceDensityModule(nn.Module):
    """Learn source-level sparsity tendencies without updating HSL structures."""

    def __init__(self, source_names):
        super().__init__()
        self.source_names = tuple(source_names)
        self.logits = nn.Parameter(torch.zeros(len(self.source_names)))

    def forward(self, incidence, source_types):
        if incidence is None or source_types is None or incidence.numel() == 0:
            zero = self.logits.sum() * 0.0
            return zero, {
                "source_density_loss": 0.0,
                "source_density_pred_mean": 0.0,
                "source_density_obs_mean": 0.0,
            }

        detached_incidence = incidence.detach()
        source_types = source_types.to(device=detached_incidence.device)
        pred = torch.sigmoid(self.logits).to(device=detached_incidence.device, dtype=detached_incidence.dtype)
        losses = []
        obs_values = []
        pred_values = []
        for source_id in range(len(self.source_names)):
            mask = source_types == source_id
            if not mask.any().item():
                continue
            observed_density = detached_incidence.masked_select(mask).mean()
            losses.append((pred[source_id] - observed_density).pow(2))
            obs_values.append(observed_density.detach())
            pred_values.append(pred[source_id].detach())

        if not losses:
            zero = self.logits.sum() * 0.0
            return zero, {
                "source_density_loss": 0.0,
                "source_density_pred_mean": 0.0,
                "source_density_obs_mean": 0.0,
            }

        loss = torch.stack(losses).mean()
        return loss, {
            "source_density_loss": float(loss.detach().item()),
            "source_density_pred_mean": float(torch.stack(pred_values).mean().item()),
            "source_density_obs_mean": float(torch.stack(obs_values).mean().item()),
        }


class PostHSLSourceAttention(nn.Module):
    """Weight messages on the kept HSL structure; never changes H_hat itself."""

    def __init__(self, input_dim, source_names, dropout=0.0):
        super().__init__()
        self.source_names = tuple(source_names)
        self.source_embedding = nn.Embedding(len(self.source_names), input_dim)
        self.node_proj = nn.Linear(input_dim, input_dim, bias=False)
        self.edge_proj = nn.Linear(input_dim, input_dim, bias=False)
        self.score = nn.Sequential(
            nn.Linear(input_dim * 3, input_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, 1),
        )
        self.last_gate_mean = 1.0

    def forward(self, incidence, source_types, node_features):
        if incidence.numel() == 0 or source_types is None:
            self.last_gate_mean = 1.0
            return incidence
        active = incidence > MIN_INCIDENCE
        if not active.any().item():
            self.last_gate_mean = 0.0
            return incidence

        source_types = source_types.to(device=incidence.device)
        safe_source_types = source_types.clamp(min=0, max=len(self.source_names) - 1)
        edge_size = incidence.sum(dim=0, keepdim=False).clamp_min(1.0).unsqueeze(-1)
        hyperedge_context = incidence.transpose(0, 1).matmul(node_features) / edge_size
        node_ctx = self.node_proj(node_features)
        edge_ctx = self.edge_proj(hyperedge_context)
        row_ids, col_ids = torch.nonzero(active, as_tuple=True)
        type_emb = self.source_embedding(safe_source_types[row_ids, col_ids].long()).to(dtype=node_features.dtype)
        score_input = torch.cat((node_ctx[row_ids], edge_ctx[col_ids], type_emb), dim=-1)
        gates = torch.sigmoid(self.score(score_input)).squeeze(-1).to(dtype=incidence.dtype)

        weighted = incidence.clone()
        weighted[row_ids, col_ids] = weighted[row_ids, col_ids] * gates
        self.last_gate_mean = float(gates.detach().mean().item()) if gates.numel() > 0 else 0.0
        return weighted


class PlainGraphConv(nn.Module):
    """Ordinary (pairwise) graph convolution used as a non-hypergraph ablation.

    Instead of the hypergraph propagation X' = D^{-1/2} H W B^{-1} H^T D^{-1/2} X W,
    this clique-expands the same node-hyperedge incidence H into an ordinary
    node-node adjacency (two nodes are linked iff they co-occur in any
    hyperedge/column of H) and then applies the standard symmetric-normalized
    GCN rule:

        A = 1[ H H^T > 0 ] + I ,   X' = D^{-1/2} A D^{-1/2} (X W)

    It accepts the exact same call signature as ``HypergraphConv`` so it can be
    dropped in for HGNN1/HGNN2 (and the support encoder's conv) when
    ``--graph_prop_mode plain`` is set, which lets us measure how much of NCHM's
    gain comes specifically from the hypergraph formulation vs. an ordinary
    graph over the same causal/support edges.
    """

    def __init__(self, in_channels, out_channels, bias=True, **kwargs):
        super().__init__()
        del kwargs  # use_attention/heads/concat/negative_slope/dropout ignored
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_attention = False
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, hyperedge_index, hyperedge_weight=None, hyperedge_attr=None, incidence_weight=None):
        del hyperedge_attr
        out = self.lin(x)
        if hyperedge_index.numel() == 0:
            if self.bias is not None:
                out = out + self.bias
            return out

        node_ids = hyperedge_index[0].long()
        edge_ids = hyperedge_index[1].long()
        num_nodes = out.size(0)
        num_edges = int(edge_ids.max().item()) + 1

        if incidence_weight is None:
            incidence_weight = out.new_ones(node_ids.size(0))
        else:
            incidence_weight = incidence_weight.to(device=out.device, dtype=out.dtype)

        incidence = out.new_zeros((num_nodes, num_edges))
        incidence[node_ids, edge_ids] = incidence_weight

        # Clique-expand the (hyper)edges into an ordinary node-node adjacency.
        adjacency = incidence.matmul(incidence.transpose(0, 1))
        adjacency = (adjacency > MIN_INCIDENCE).to(dtype=out.dtype)
        diag = torch.arange(num_nodes, device=out.device)
        adjacency[diag, diag] = 1.0  # add self-loops

        degree = adjacency.sum(dim=1)
        degree_inv_sqrt = torch.zeros_like(degree)
        valid = degree > MIN_INCIDENCE
        degree_inv_sqrt[valid] = torch.rsqrt(degree[valid])
        adjacency = degree_inv_sqrt.unsqueeze(1) * adjacency * degree_inv_sqrt.unsqueeze(0)

        out = adjacency.matmul(out)
        if self.bias is not None:
            out = out + self.bias
        return out


class SupportHypergraphEncoder(nn.Module):
    """Encode typed support hyperedges with a lightweight HGNN block."""

    def __init__(self, input_dim, dropout, hyperedge_type_names, args=None):
        super().__init__()
        self.args = args
        self.hyperedge_type_names = tuple(hyperedge_type_names)
        self.hyperedge_type_to_id = {
            hyperedge_type: idx for idx, hyperedge_type in enumerate(self.hyperedge_type_names)
        }
        self.hyperedge_type_weight = nn.Parameter(torch.ones(len(self.hyperedge_type_names)))
        self.hyperedge_type_embedding = nn.Embedding(len(self.hyperedge_type_names), input_dim)
        self.hyperedge_type_query = nn.Linear(input_dim, input_dim, bias=False)
        self.hyperedge_type_key = nn.Linear(input_dim, input_dim, bias=False)
        self.hyperedge_type_score = nn.Linear(input_dim * 2, 1)
        self.last_dynamic_type_weight_mean = 1.0
        self.use_plain_graph = str(getattr(args, "graph_prop_mode", "hypergraph")).lower() == "plain"
        # Plain-graph ablation cannot use the hypergraph LEDF operator.
        self.use_ledf = bool(getattr(args, "use_hypergraph_ledf", True)) and not self.use_plain_graph
        self.ledf = DenseHypergraphLEDFConv(
            input_dim,
            input_dim,
            hops=getattr(args, "ledf_hops", 2),
            fusion_layers=getattr(args, "ledf_layers", 2),
            fusion_hidden=getattr(args, "ledf_hidden", None),
            dropout=dropout,
        )
        if self.use_plain_graph:
            self.conv = PlainGraphConv(input_dim, input_dim)
        else:
            self.conv = HypergraphConv(
                in_channels=input_dim,
                out_channels=input_dim,
                use_attention=False,
                heads=1,
                concat=True,
                negative_slope=0.2,
                dropout=dropout,
            )
        self.output_proj = nn.Linear(input_dim, input_dim)
        self.dropout = nn.Dropout(dropout)

    def build_dense_incidence(self, num_events, hyperedges, device, dtype):
        if not hyperedges:
            return torch.zeros((num_events, 0), dtype=dtype, device=device)

        incidence = torch.zeros((num_events, len(hyperedges)), dtype=dtype, device=device)
        for hyperedge_id, members in enumerate(hyperedges):
            if not members:
                continue
            member_index = torch.tensor(list(members), dtype=torch.long, device=device)
            incidence[member_index, hyperedge_id] = 1.0
        return incidence

    def _build_hyperedge_weight(self, hyperedge_types, device, dtype, x=None, incidence=None):
        if incidence is not None:
            num_edges = int(incidence.size(1))
            hyperedge_types = list(hyperedge_types)[:num_edges]
        if not hyperedge_types:
            self.last_dynamic_type_weight_mean = 0.0
            return torch.zeros((0,), dtype=dtype, device=device)
        hyperedge_type_ids = torch.tensor(hyperedge_types, dtype=torch.long, device=device)
        static_weight = self.hyperedge_type_weight[hyperedge_type_ids].to(device=device, dtype=dtype)
        if (
            not bool(getattr(self.args, "use_dynamic_hyperedge_type_weight", True))
            or x is None
            or incidence is None
            or incidence.numel() == 0
            or incidence.size(1) == 0
        ):
            self.last_dynamic_type_weight_mean = 1.0
            return static_weight

        edge_size = incidence.sum(dim=0, keepdim=False).clamp_min(1.0).unsqueeze(-1)
        hyperedge_context = incidence.transpose(0, 1).matmul(x) / edge_size
        type_context = self.hyperedge_type_embedding(hyperedge_type_ids).to(dtype=dtype)
        query = self.hyperedge_type_query(hyperedge_context)
        key = self.hyperedge_type_key(type_context)
        dynamic_logits = self.hyperedge_type_score(torch.cat((query, key), dim=-1)).squeeze(-1)
        dynamic_weight = torch.softmax(dynamic_logits, dim=0) * float(len(hyperedge_types))
        self.last_dynamic_type_weight_mean = float(dynamic_weight.detach().mean().item())
        return static_weight * dynamic_weight

    @staticmethod
    def compact_incidence(incidence, hyperedge_types):
        hyperedge_types = list(hyperedge_types)[: int(incidence.size(1))]
        if incidence.numel() == 0 or incidence.size(1) == 0:
            return incidence, hyperedge_types

        active_columns = torch.nonzero((incidence > MIN_INCIDENCE).any(dim=0), as_tuple=False).view(-1)
        if active_columns.numel() == 0:
            return incidence[:, :0], []

        compact_incidence = incidence.index_select(1, active_columns)
        compact_types = [hyperedge_types[int(index.item())] for index in active_columns]
        return compact_incidence, compact_types

    def encode_with_incidence(self, x, incidence, hyperedge_types):
        incidence, hyperedge_types = self.compact_incidence(incidence, hyperedge_types)
        if incidence.numel() == 0 or incidence.size(1) == 0:
            self.last_dynamic_type_weight_mean = 0.0
            return x.new_zeros(x.size(0), x.size(1))
        hyperedge_types = hyperedge_types[: int(incidence.size(1))]

        nonzero = torch.nonzero(incidence > MIN_INCIDENCE, as_tuple=False)
        if nonzero.numel() == 0:
            self.last_dynamic_type_weight_mean = 0.0
            return x.new_zeros(x.size(0), x.size(1))

        hyperedge_index = nonzero.transpose(0, 1).long().contiguous()
        incidence_weight = incidence[nonzero[:, 0].long(), nonzero[:, 1].long()]
        hyperedge_weight = self._build_hyperedge_weight(
            hyperedge_types,
            x.device,
            x.dtype,
            x=x,
            incidence=incidence,
        )

        if self.use_ledf:
            support = self.ledf(x, incidence, hyperedge_weight=hyperedge_weight)
        else:
            support = self.conv(
                x,
                hyperedge_index,
                hyperedge_weight=hyperedge_weight,
                incidence_weight=incidence_weight,
            )
        support = F.relu(support)
        support = self.dropout(support)
        return self.output_proj(support)

    def encode_for_structure_learning(self, x, incidence, hyperedge_types):
        incidence, hyperedge_types = self.compact_incidence(incidence, hyperedge_types)
        node_repr = self.encode_with_incidence(x, incidence, hyperedge_types)
        if incidence.numel() == 0 or incidence.size(1) == 0:
            return node_repr, x.new_zeros((0, node_repr.size(-1)))

        edge_size = incidence.sum(dim=0, keepdim=False)
        safe_edge_size = edge_size.clamp_min(1.0).unsqueeze(-1)
        hyperedge_repr = incidence.transpose(0, 1).matmul(node_repr) / safe_edge_size
        empty = edge_size <= 0
        if empty.any():
            hyperedge_repr = hyperedge_repr.clone()
            hyperedge_repr[empty] = 0.0
        return node_repr, hyperedge_repr

    def forward(self, x, hyperedges, hyperedge_types):
        incidence = self.build_dense_incidence(x.size(0), hyperedges, x.device, x.dtype)
        return self.encode_with_incidence(x, incidence, hyperedge_types)


class SupportBranch(nn.Module):
    """Non-causal event-centric support branch for HSL-NCHM."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        edge_relation_names = SUPPORT_RGAT_EDGE_TYPES if bool(getattr(args, "use_relation_gat", False)) else SUPPORT_EDGE_TYPES
        self.edge_encoder = SupportEdgeEncoder(embedding_size, args.drop_out, edge_relation_names, args=args)
        self.hyper_encoder = SupportHypergraphEncoder(embedding_size, args.drop_out, SUPPORT_HYPEREDGE_TYPES, args=args)
        self.structure_learner = HypergraphStructureLearner(
            edge_input_dim=embedding_size,
            encoded_dim=embedding_size,
            hidden_dim=args.n_last,
            num_heads=args.sim_heads,
            use_hyperedge_sampling=args.use_hyperedge_sampling,
            use_incident_sampling=args.use_incident_sampling,
            use_delta_h=args.use_delta_h,
            similarity_mode=getattr(args, "structure_similarity", "cosine"),
            csc_gamma=getattr(args, "csc_gamma", 0.5),
        )
        self.semantic_query = nn.Linear(embedding_size, embedding_size, bias=False)
        self.semantic_key = nn.Linear(embedding_size, embedding_size, bias=False)
        self.gate = nn.Linear(embedding_size * 2, embedding_size)

    def _apply_train_dropedge(self, relation_adj, hyperedges, hyperedge_types, stats):
        rate = max(float(getattr(self.args, "stage2_support_dropedge_rate", 0.0)), 0.0)
        rate = min(rate, 1.0)
        stats["stage2_support_dropedge_rate"] = float(rate if self.training else 0.0)
        if (not self.training) or rate <= 0.0:
            return relation_adj, hyperedges, hyperedge_types

        if hyperedges:
            keep = torch.rand(len(hyperedges), device=next(self.parameters()).device) >= rate
            if not bool(keep.any().item()):
                keep[torch.randint(0, len(hyperedges), (1,), device=keep.device)] = True
            keep_list = keep.detach().cpu().tolist()
            hyperedges = [edge for edge, flag in zip(hyperedges, keep_list) if flag]
            hyperedge_types = [edge_type for edge_type, flag in zip(hyperedge_types, keep_list) if flag]

        dropped_adj = {}
        for relation_name, adjacency in relation_adj.items():
            if adjacency is None or adjacency.numel() == 0:
                dropped_adj[relation_name] = adjacency
                continue
            random_keep = (torch.rand_like(adjacency) >= rate).to(dtype=adjacency.dtype)
            upper = torch.triu(random_keep, diagonal=1)
            symmetric_keep = upper + upper.transpose(0, 1)
            dropped_adj[relation_name] = adjacency * symmetric_keep
        return dropped_adj, hyperedges, hyperedge_types

    def _build_context_similarity(self, event_repr):
        num_events = event_repr.size(0)
        if num_events <= 1:
            return event_repr.new_zeros((num_events, num_events))
        # RichGCN Eq.(1): k_i = U_k v_i, q_i = U_q v_i. We adapt the asymmetric
        # softmax attention to a symmetric cosine of the learned projections so
        # the score is directly comparable across the topk/threshold pipeline
        # below. Gradients flow back to U_k, U_q through the recorded similarity
        # values in `_add_symmetric_edge`.
        sanitized = torch.nan_to_num(event_repr, nan=0.0, posinf=1e4, neginf=-1e4)
        k = self.semantic_key(sanitized)
        q = self.semantic_query(sanitized)
        k_norm = F.normalize(k, dim=-1, eps=FUSION_NORM_EPS)
        q_norm = F.normalize(q, dim=-1, eps=FUSION_NORM_EPS)
        similarity = k_norm.matmul(q_norm.transpose(0, 1))
        similarity = 0.5 * (similarity + similarity.transpose(0, 1))
        similarity = 0.5 * (similarity + 1.0)
        eye = torch.eye(num_events, device=similarity.device, dtype=similarity.dtype)
        similarity = similarity * (1.0 - eye)
        return similarity

    @staticmethod
    def merge_mentions(event_repr, node_id_map):
        if node_id_map.numel() == 0:
            return event_repr.new_zeros((0, event_repr.size(-1)))
        num_nodes = int(node_id_map.max().item()) + 1
        merged = []
        for node_idx in range(num_nodes):
            members = torch.nonzero(node_id_map == node_idx, as_tuple=False).view(-1)
            if members.numel() == 0:
                merged.append(event_repr.new_zeros((1, event_repr.size(-1))))
            else:
                merged.append(event_repr[members].mean(dim=0, keepdim=True))
        return torch.cat(merged, dim=0) if merged else event_repr.new_zeros((0, event_repr.size(-1)))

    def _build_support_structures(self, event_repr, support_metadata):
        num_events = event_repr.size(0)
        relation_adj = {
            relation_name: event_repr.new_zeros((num_events, num_events))
            for relation_name in self.edge_encoder.relation_names
        }
        hyperedges = []
        hyperedge_types = []
        unique_hyperedges = {hyperedge_type: set() for hyperedge_type in SUPPORT_HYPEREDGE_TYPES}
        active_event_set = set()
        stats = {
            'support_sentence_hyperedges': 0.0,
            'support_coref_hyperedges': 0.0,
            'support_participant_hyperedges': 0.0,
            'support_dependency_hyperedges': 0.0,
            'support_semantic_hyperedges': 0.0,
            'support_conceptnet_semantic_hyperedges': 0.0,
            'support_semantic_edges': 0.0,
            'support_conceptnet_semantic_edges': 0.0,
            'support_rgat_relation_attention_mean': 0.0,
            'support_rgat_relation_gate_mean': 0.0,
            'support_active_nodes': 0.0,
            'support_mean_edge_keep': 0.0,
            'support_mean_inc_keep': 0.0,
            'support_delta_ratio': 0.0,
            'support_incident_active': 0.0,
            'support_delta_active': 0.0,
            'support_dynamic_type_weight_mean': 0.0,
            'stage2_support_dropedge_rate': 0.0,
        }

        if num_events == 0 or support_metadata is None:
            return relation_adj, hyperedges, hyperedge_types, stats

        sentence_ids = list(support_metadata.get('sentence_ids', []))
        if len(sentence_ids) != num_events:
            return relation_adj, hyperedges, hyperedge_types, stats

        def register_hyperedge(relation_name, group):
            normalized = _normalize_event_group(group)
            if normalized is None or normalized in unique_hyperedges[relation_name]:
                return None
            unique_hyperedges[relation_name].add(normalized)
            hyperedges.append(list(normalized))
            hyperedge_types.append(self.hyper_encoder.hyperedge_type_to_id[relation_name])
            active_event_set.update(normalized)
            stats['support_{}_hyperedges'.format(relation_name)] += 1.0
            return normalized

        def register_group_edges(relation_name, group, score=1.0):
            if relation_name not in relation_adj:
                return
            normalized = _normalize_event_group(group)
            if normalized is None:
                return
            for left_pos in range(len(normalized)):
                for right_pos in range(left_pos + 1, len(normalized)):
                    _add_symmetric_edge(
                        relation_adj,
                        relation_name,
                        normalized[left_pos],
                        normalized[right_pos],
                        score,
                    )

        def register_similarity_group_edges(relation_name, group, similarity):
            if relation_name not in relation_adj:
                return
            normalized = _normalize_event_group(group)
            if normalized is None:
                return
            for left_pos in range(len(normalized)):
                for right_pos in range(left_pos + 1, len(normalized)):
                    left_idx = normalized[left_pos]
                    right_idx = normalized[right_pos]
                    _add_symmetric_edge(
                        relation_adj,
                        relation_name,
                        left_idx,
                        right_idx,
                        similarity[left_idx, right_idx],
                    )

        def register_group_relation(relation_name, groups, enabled):
            if not enabled:
                return
            for group in groups:
                normalized = register_hyperedge(relation_name, group)
                if normalized is not None:
                    register_group_edges(relation_name, normalized)

        sentence_groups = support_metadata.get('sentence_groups')
        if not sentence_groups:
            sentence_bucket = {}
            for event_idx, sentence_id in enumerate(sentence_ids):
                sentence_bucket.setdefault(int(sentence_id), []).append(event_idx)
            sentence_groups = list(sentence_bucket.values())

        register_group_relation(
            'sentence',
            sentence_groups,
            getattr(self.args, 'support_use_sentence_hyperedges', True),
        )
        register_group_relation(
            'coref',
            support_metadata.get('coref_clusters', []),
            getattr(self.args, 'support_use_coref_hyperedges', True),
        )
        register_group_relation(
            'participant',
            support_metadata.get('participant_groups', []),
            getattr(self.args, 'support_use_participant_hyperedges', True),
        )
        register_group_relation(
            'dependency',
            support_metadata.get('dependency_groups', []),
            getattr(self.args, 'support_use_dependency_hyperedges', True),
        )

        # --hg_llm_semantic_support: route DeepSeek-proposed meaning-similar
        # groups + pairs into the EXISTING "semantic" relation channel (no new
        # hyperedge type => support-branch state_dict unchanged). llm_semantic is
        # injected in memory by nchm_train into support_metadata; its ids are
        # event-mention indices (== 0..num_events-1, same space as coref/
        # participant groups). Out-of-range / non-integer ids are filtered before
        # registration so a stray id can never index the relation tensor. Off
        # (default) => this block never runs (byte-identical support graph).
        if getattr(self.args, 'hg_llm_semantic_support', False):
            llm_semantic = support_metadata.get('llm_semantic')
            if isinstance(llm_semantic, dict):
                def _bounded_group(ids):
                    out = []
                    for raw_id in ids:
                        try:
                            value = int(raw_id)
                        except (TypeError, ValueError):
                            continue
                        if 0 <= value < num_events:
                            out.append(value)
                    return out

                llm_semantic_groups = []
                for group in llm_semantic.get('groups') or []:
                    if isinstance(group, (list, tuple)):
                        llm_semantic_groups.append(group)
                for pair in llm_semantic.get('pairs') or []:
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                        llm_semantic_groups.append([pair[0], pair[1]])
                for group in llm_semantic_groups:
                    normalized = register_hyperedge('semantic', _bounded_group(group))
                    if normalized is not None:
                        register_group_edges('semantic', normalized)

        def register_similarity_support(relation_name, similarity, threshold, topk, min_group):
            if similarity is None:
                return
            similarity = torch.nan_to_num(similarity, nan=0.0, posinf=1.0, neginf=0.0)
            similarity = similarity.clone()
            similarity.fill_diagonal_(0.0)
            edge_set = set()
            edge_stat = 'support_{}_edges'.format(relation_name)

            for anchor_idx in range(num_events):
                candidates = torch.nonzero(similarity[anchor_idx] >= threshold, as_tuple=False).view(-1)
                if candidates.numel() == 0:
                    continue

                candidate_scores = similarity[anchor_idx, candidates]
                order = torch.argsort(candidate_scores, descending=True)
                selected = candidates[order][:topk]
                selected_list = [int(index.item()) for index in selected]

                def register_edges(neighbors):
                    for neighbor_idx in neighbors:
                        edge_key = tuple(sorted((anchor_idx, neighbor_idx)))
                        if edge_key in edge_set:
                            continue
                        edge_set.add(edge_key)
                        active_event_set.add(anchor_idx)
                        active_event_set.add(neighbor_idx)
                        # Pass the tensor element so gradients can propagate
                        # back into the learned context/struct projections.
                        score = similarity[anchor_idx, neighbor_idx]
                        _add_symmetric_edge(relation_adj, relation_name, anchor_idx, neighbor_idx, score)
                        stats[edge_stat] += 1.0

                if len(selected_list) >= min_group:
                    group = [anchor_idx] + selected_list
                    if _group_average_similarity(similarity, group) >= threshold:
                        normalized = register_hyperedge(relation_name, group)
                        if normalized is not None:
                            register_similarity_group_edges(relation_name, normalized, similarity)
                    else:
                        register_edges(selected_list)
                elif len(selected_list) == 1:
                    register_edges(selected_list)

        if getattr(self.args, 'support_use_semantic_support', True):
            context_similarity = self._build_context_similarity(event_repr)
            structural_similarity = None
            if (
                getattr(self.args, 'support_use_wordnet_similarity', True)
                and support_metadata.get('wordnet_similarity') is not None
            ):
                structural_similarity = torch.tensor(
                    support_metadata['wordnet_similarity'],
                    device=event_repr.device,
                    dtype=event_repr.dtype,
                )

            combined_similarity = weighted_average_similarity(
                (context_similarity, getattr(self.args, 'support_context_weight', 1.0)),
                (structural_similarity, getattr(self.args, 'support_struct_weight', 1.0)),
            )

            register_similarity_support(
                'semantic',
                combined_similarity,
                float(getattr(self.args, 'support_semantic_threshold', 0.55)),
                max(int(getattr(self.args, 'support_semantic_topk', 3)), 1),
                max(int(getattr(self.args, 'support_semantic_min_group', 2)), 1),
            )

        if getattr(self.args, 'support_use_conceptnet', False):
            conceptnet_semantic = support_metadata.get('conceptnet_semantic_similarity')
            if conceptnet_semantic is not None:
                conceptnet_semantic = torch.tensor(
                    conceptnet_semantic,
                    device=event_repr.device,
                    dtype=event_repr.dtype,
                )
            register_similarity_support(
                'conceptnet_semantic',
                conceptnet_semantic,
                float(getattr(self.args, 'conceptnet_semantic_threshold', 0.35)),
                max(int(getattr(self.args, 'conceptnet_topk', 3)), 1),
                max(int(getattr(self.args, 'conceptnet_min_group', 2)), 1),
            )

        # --support_use_llm_semantic: LLM per-pair ordinal similarity as an extra
        # semantic edge source. Routed through the EXISTING 'conceptnet_semantic'
        # relation channel (both are external-knowledge semantic edges) so NO new
        # relation type is added and the support-branch state_dict is unchanged
        # when off. Its edges coexist/accumulate with conceptnet's in that channel
        # (ablatable independently via the two flags). nchm_train injects the N*N
        # matrix (from the per-pair edge list) in-memory. Off => never runs.
        if getattr(self.args, 'support_use_llm_semantic', False):
            llm_semantic = support_metadata.get('llm_semantic_similarity')
            if llm_semantic is not None:
                llm_semantic = torch.tensor(
                    llm_semantic,
                    device=event_repr.device,
                    dtype=event_repr.dtype,
                )
            register_similarity_support(
                'conceptnet_semantic',
                llm_semantic,
                float(getattr(self.args, 'llm_semantic_threshold', 0.30)),
                max(int(getattr(self.args, 'support_semantic_topk', 3)), 1),
                max(int(getattr(self.args, 'support_semantic_min_group', 2)), 1),
            )

        relation_adj, hyperedges, hyperedge_types = self._apply_train_dropedge(
            relation_adj,
            hyperedges,
            hyperedge_types,
            stats,
        )

        if num_events > 0:
            stats['support_active_nodes'] = float(len(active_event_set)) / float(num_events)
        return relation_adj, hyperedges, hyperedge_types, stats

    def _refine_support_hypergraph(self, event_repr, hyperedges, hyperedge_types, structure_schedule, support_metadata=None):
        refined_stats = {
            'support_mean_edge_keep': 0.0,
            'support_mean_inc_keep': 0.0,
            'support_delta_ratio': 0.0,
            'support_incident_active': 0.0,
            'support_delta_active': 0.0,
        }
        support_incidence = self.hyper_encoder.build_dense_incidence(
            event_repr.size(0),
            hyperedges,
            event_repr.device,
            event_repr.dtype,
        )
        if support_incidence.numel() == 0 or support_incidence.size(1) == 0:
            return event_repr.new_zeros((event_repr.size(0), event_repr.size(1))), refined_stats

        use_hsl = bool(getattr(self.args, 'use_hsl', True))
        if not use_hsl:
            hyper_support = self.hyper_encoder.encode_with_incidence(event_repr, support_incidence, hyperedge_types)
            refined_stats['support_mean_edge_keep'] = 1.0
            refined_stats['support_mean_inc_keep'] = 1.0
            return hyper_support, refined_stats

        schedule = structure_schedule or {}
        hyperedge_active = bool(schedule.get('hyperedge_active', False))
        incident_active = bool(schedule.get('incident_active', False))
        delta_active = bool(schedule.get('delta_active', False))

        if hyperedge_active:
            edge_logits, z_e, m, M_e, H_tilde = self.structure_learner.hyperedge_sampling(
                support_incidence,
                event_repr,
                self.args.tau_edge,
                self.training,
            )
        else:
            edge_logits = support_incidence.new_zeros(support_incidence.size(1))
            z_e = support_incidence.new_ones(support_incidence.size(1))
            m = support_incidence.new_ones(support_incidence.size(1))
            M_e = support_incidence.new_ones(support_incidence.size(0), support_incidence.size(1))
            H_tilde = support_incidence

        active_columns = torch.nonzero((H_tilde > MIN_INCIDENCE).any(dim=0), as_tuple=False).view(-1)
        if active_columns.numel() == 0:
            return event_repr.new_zeros((event_repr.size(0), event_repr.size(1))), refined_stats
        support_incidence = support_incidence.index_select(1, active_columns)
        H_tilde = H_tilde.index_select(1, active_columns)
        M_e = M_e.index_select(1, active_columns)
        m = m.index_select(0, active_columns)
        z_e = z_e.index_select(0, active_columns)
        hyperedge_types = [hyperedge_types[int(index.item())] for index in active_columns]

        x_tilde, h = self.hyper_encoder.encode_for_structure_learning(event_repr, H_tilde, hyperedge_types)
        if delta_active and h.size(0) > 0:
            csc_features = None
            if isinstance(support_metadata, dict):
                csc_features = support_metadata.get("csc_features")
            similarity = self.structure_learner.compute_node_hyperedge_similarity(
                x_tilde,
                h,
                self.args.sim_heads,
                node_discrete_features=csc_features,
                incidence=H_tilde,
            )
            delta_H = self.structure_learner.build_delta_h(support_incidence, similarity, self.args.p_add)
        else:
            similarity = support_incidence.new_zeros(support_incidence.size(0), support_incidence.size(1))
            delta_H = support_incidence.new_zeros(support_incidence.size(0), support_incidence.size(1))

        if incident_active and h.size(0) > 0:
            inc_logits, M_v = self.structure_learner.incident_node_sampling(
                x_tilde, h, self.args.tau_inc, self.training
            )
        else:
            inc_logits = support_incidence.new_zeros(support_incidence.size(0), support_incidence.size(1))
            M_v = support_incidence.new_ones(support_incidence.size(0), support_incidence.size(1))

        del edge_logits, z_e, similarity, inc_logits

        H_hat = compose_refined_incidence(
            support_incidence,
            delta_H,
            M_e,
            M_v,
            keep_diag=False,
            training=self.training,
        )
        H_hat, hyperedge_types = self.hyper_encoder.compact_incidence(H_hat, hyperedge_types)
        hyper_support = self.hyper_encoder.encode_with_incidence(event_repr, H_hat, hyperedge_types)

        existing_incidence = max(int((support_incidence > MIN_INCIDENCE).sum().item()), 1)
        refined_stats['support_mean_edge_keep'] = m.mean().item() if m.numel() > 0 else 0.0
        refined_stats['support_mean_inc_keep'] = M_v.mean().item() if M_v.numel() > 0 else 0.0
        refined_stats['support_delta_ratio'] = float(delta_H.sum().item()) / float(existing_incidence)
        refined_stats['support_incident_active'] = float(incident_active)
        refined_stats['support_delta_active'] = float(delta_active)
        return hyper_support, refined_stats

    def forward(self, event_repr, node_id_map, support_metadata, structure_schedule=None):
        relation_adj, hyperedges, hyperedge_types, stats = self._build_support_structures(event_repr, support_metadata)
        # SCD (C1/C2): expose the combined semantic adjacency (mention space) so
        # the main net can estimate each pair's topical baseline from its semantic
        # neighborhood. Detached: the deconfounder reads structure, not gradients.
        if bool(getattr(self.args, 'scd_bias_subtract', False)) or float(getattr(self.args, 'scd_hard_neg_beta', 0.0)) > 0.0:
            _sem = None
            for _name in ('semantic', 'conceptnet_semantic'):
                _adj = relation_adj.get(_name)
                if _adj is not None:
                    _sem = _adj if _sem is None else _sem + _adj
            self.last_semantic_adj = _sem.detach() if _sem is not None else None
        edge_support = self.edge_encoder(event_repr, relation_adj)
        hyper_support, refined_stats = self._refine_support_hypergraph(
            event_repr,
            hyperedges,
            hyperedge_types,
            structure_schedule,
            support_metadata=support_metadata,
        )
        stats.update(refined_stats)
        stats['support_dynamic_type_weight_mean'] = self.hyper_encoder.last_dynamic_type_weight_mean
        stats['support_rgat_relation_attention_mean'] = self.edge_encoder.last_relation_attention_mean
        stats['support_rgat_relation_gate_mean'] = self.edge_encoder.last_relation_gate_mean
        gate = torch.sigmoid(self.gate(torch.cat((edge_support, hyper_support), dim=-1)))
        support_event_repr = gate * hyper_support + (1.0 - gate) * edge_support
        support_node_repr = self.merge_mentions(support_event_repr, node_id_map)
        return support_node_repr, stats


class PES(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        # Resolve backbone hidden dim and set the module global before any layer
        # (covers standalone PES training where NCHM has not run).
        try:
            from transformers import AutoConfig
            _cfg = AutoConfig.from_pretrained(
                args.model_name, local_files_only=getattr(args, "local_files_only", True))
            _set_embedding_size(int(getattr(_cfg, "hidden_size", 768)))
        except Exception:
            pass
        self.backend = getattr(args, "pes_backend", "roberta_mlm")
        self.special_tokens = ['<A_1>', '<A_2>', '<c1>', '</c1>', '<c2>', '</c2>']
        self.roberta_model = None
        self.bart_model = None
        self.bart_tokenizer = None
        self.deberta_model = None
        self.deberta_pair_head = None
        self._cappt_prefix_ids = None
        self._cappt_causal_bridge = None
        self._cappt_none_bridge = None
        self._cappt_marker_ids = set()
        self._cappt_causal_prefix_pos = 1
        self._cappt_none_prefix_pos = 5
        self.last_aux_loss = None
        self.last_native_loss = None
        self.ordinal_verbalizer = False
        # Scheme 甲: affine logit calibration {'T','b'} loaded from a calibrated
        # checkpoint. None => no calibration (training / legacy checkpoints).
        self.pes_calibration = None

        if self.backend == "roberta_mlm":
            _pes_drop = float(getattr(args, "pes_dropout", -1.0))
            _drop_kw = {}
            if _pes_drop >= 0.0:
                _drop_kw["hidden_dropout_prob"] = _pes_drop
                _drop_kw["attention_probs_dropout_prob"] = _pes_drop
            self.roberta_model = RobertaForMaskedLM.from_pretrained(
                args.model_name,
                local_files_only=getattr(args, "local_files_only", True),
                **_drop_kw,
            )
            if int(getattr(self.roberta_model.config, "hidden_size", embedding_size)) != embedding_size:
                raise ValueError(
                    "RoBERTa PES hidden_size must be {}, got {}".format(
                        embedding_size,
                        getattr(self.roberta_model.config, "hidden_size", None),
                    )
                )
            self.roberta_model.resize_token_embeddings(args.vocab_size)
            for param in self.roberta_model.parameters():
                param.requires_grad = True
            self.ordinal_verbalizer = bool(getattr(args, "pes_ordinal_verbalizer", False))
            if self.ordinal_verbalizer:
                self._init_ordinal_verbalizer(args)
            # DPJL-style learnable label words. RoBERTa ties word_embeddings to
            # lm_head.decoder, so rows 50265/50266 (<A_1>/<A_2>) cannot be put
            # in their own optimizer group. Instead we add a zero-initialised
            # delta that IS a separate parameter -> effective label-word vector
            # = base(t_lr) + delta(pes_label_word_lr). Init is a strict no-op.
            self.label_word_lr = float(getattr(args, "pes_label_word_lr", 0.0) or 0.0)
            self.label_word_delta = None
            self.label_bias_delta = None
            if self.label_word_lr > 0.0:
                self.label_word_delta = nn.Parameter(torch.zeros(2, embedding_size))
                self.label_bias_delta = nn.Parameter(torch.zeros(2))
                print("[label-word] separate lr enabled: base_lr={} label_word_lr={} (delta init 0)".format(
                    getattr(args, "t_lr", None), self.label_word_lr))
        elif self.backend == "bart_cpatt":
            model_name = getattr(args, "pes_model_name", "") or getattr(args, "model_name", "facebook/bart-base")
            self.bart_tokenizer = BartTokenizer.from_pretrained(
                model_name,
                local_files_only=getattr(args, "local_files_only", True),
            )
            self.bart_tokenizer.add_tokens(self.special_tokens)
            self.bart_model = self._load_bart_cpatt_model(model_name, args)
            if hasattr(self.bart_model.config, "_attn_implementation"):
                self.bart_model.config._attn_implementation = "eager"
            if int(getattr(self.bart_model.config, "d_model", embedding_size)) != embedding_size:
                raise ValueError(
                    "BART-CAPPT PES d_model must be {}, got {}".format(
                        embedding_size,
                        getattr(self.bart_model.config, "d_model", None),
                    )
                )
            self.bart_model.resize_token_embeddings(max(len(self.bart_tokenizer), int(getattr(args, "vocab_size", 0))))
            for param in self.bart_model.parameters():
                param.requires_grad = True
            self._init_cappt_templates(args)
        elif self.backend == "deberta_cls":
            # DeBERTa-v3 was pretrained with replaced-token-detection (no MLM
            # head), so the roberta "fill the <mask> with a causal word" trick
            # does not transfer. We keep the SAME prompt ("e1 [MASK] e2 ." over
            # the marked sentences) -- the disentangled-attention encoder still
            # concentrates the pair relation at the mask position -- but replace
            # MLM scoring with a small discriminative head over three pooled
            # features: [mask_pos ; e1_span ; e2_span]. This feeds DeBERTa's
            # strong span representations directly into the decision, which is
            # where v3-large's advantage lives.
            if _AutoModel is None:
                raise RuntimeError("transformers AutoModel unavailable; cannot use deberta_cls backend")
            self.deberta_model = _AutoModel.from_pretrained(
                args.model_name,
                local_files_only=getattr(args, "local_files_only", True),
            )
            d_hidden = int(getattr(self.deberta_model.config, "hidden_size", embedding_size))
            if d_hidden != embedding_size:
                raise ValueError(
                    "DeBERTa PES hidden_size must be {}, got {}".format(embedding_size, d_hidden))
            # DeBERTa-v3 has a ~128k SentencePiece vocab (NOT roberta's 50271);
            # grow by the 6 added special tokens rather than using the roberta
            # vocab_size, which would truncate the embedding table.
            base_vocab = int(getattr(self.deberta_model.config, "vocab_size", 0))
            self.deberta_model.resize_token_embeddings(base_vocab + 6)
            for param in self.deberta_model.parameters():
                param.requires_grad = True
            # DeBERTa-v3-large + 3090 (24G) is tight; gradient checkpointing
            # trades compute for VRAM so the model fits without OOM.
            if bool(getattr(args, "pes_gradient_checkpointing", True)):
                try:
                    self.deberta_model.gradient_checkpointing_enable()
                except Exception:
                    pass
            # Discriminative pair head: 3*hidden -> hidden -> 2. Randomly
            # initialized => must train with a LARGER lr than the backbone
            # (see pes_train param groups / --pes_head_lr).
            head_drop = float(getattr(args, "drop_out", 0.1))
            self.deberta_pair_head = nn.Sequential(
                nn.Linear(3 * embedding_size, embedding_size),
                nn.GELU(),
                nn.LayerNorm(embedding_size),
                nn.Dropout(head_drop),
                nn.Linear(embedding_size, 2),
            )
        else:
            raise ValueError("Unknown PES backend: {}".format(self.backend))

    def _init_cappt_templates(self, args):
        prefix = getattr(args, "cappt_prefix", " causal </s></s> unrelated </s></s> ")
        self._cappt_prefix_ids = self.bart_tokenizer.encode(prefix, add_special_tokens=False)
        if not self._cappt_prefix_ids:
            raise ValueError("cappt_prefix produced no tokens")
        causal_offset = self._find_token_span(self._cappt_prefix_ids, self.bart_tokenizer.encode(" causal", add_special_tokens=False))
        if causal_offset < 0:
            causal_offset = self._find_token_span(self._cappt_prefix_ids, self.bart_tokenizer.encode("causal", add_special_tokens=False))
        none_offset = self._find_token_span(self._cappt_prefix_ids, self.bart_tokenizer.encode(" unrelated", add_special_tokens=False))
        if none_offset < 0:
            none_offset = self._find_token_span(self._cappt_prefix_ids, self.bart_tokenizer.encode("unrelated", add_special_tokens=False))
        if causal_offset >= 0:
            self._cappt_causal_prefix_pos = causal_offset + 1
        if none_offset >= 0:
            self._cappt_none_prefix_pos = none_offset + 1

        causal_template = getattr(args, "cappt_causal_template", "{e1} is the cause of {e2}")
        none_template = getattr(args, "cappt_none_template", "{e1} has no relation to {e2}")
        self._cappt_causal_bridge = self._template_bridge_ids(causal_template, " is the cause of ")
        self._cappt_none_bridge = self._template_bridge_ids(none_template, " has no relation to ")
        self._cappt_marker_ids = {
            token_id
            for token_id in self.bart_tokenizer.convert_tokens_to_ids(self.special_tokens)
            if token_id is not None and token_id >= 0
        }

    def _template_bridge_ids(self, template, fallback):
        if "{e1}" in template and "{e2}" in template:
            bridge = template.split("{e1}", 1)[1].split("{e2}", 1)[0]
        else:
            bridge = fallback
        bridge_ids = self.bart_tokenizer.encode(bridge, add_special_tokens=False)
        if not bridge_ids:
            bridge_ids = self.bart_tokenizer.encode(fallback, add_special_tokens=False)
        return bridge_ids

    @staticmethod
    def _find_token_span(ids, needle):
        if not needle:
            return -1
        width = len(needle)
        for start in range(0, len(ids) - width + 1):
            if ids[start:start + width] == needle:
                return start
        return -1

    def _load_bart_cpatt_model(self, model_name, args):
        kwargs = {
            "local_files_only": getattr(args, "local_files_only", True),
        }
        try:
            return BartForConditionalGeneration.from_pretrained(
                model_name,
                attn_implementation="eager",
                **kwargs,
            )
        except TypeError:
            return BartForConditionalGeneration.from_pretrained(model_name, **kwargs)

    def pes_parameters(self):
        if self.backend == "roberta_mlm":
            return self.roberta_model.parameters()
        if self.backend == "deberta_cls":
            return self.deberta_model.parameters()
        return self.bart_model.parameters()

    def label_word_parameters(self):
        """Label-word delta params (DPJL's 1e-4 group). Empty when disabled."""
        if self.label_word_delta is None:
            return []
        return [self.label_word_delta, self.label_bias_delta]

    def deberta_head_parameters(self):
        """Scoring-head params (deberta_cls only) -- trained with a larger lr."""
        return self.deberta_pair_head.parameters()

    def export_pes_checkpoint(self):
        if self.backend == "roberta_mlm":
            ck = {
                "pes_backend": self.backend,
                "roberta_model": self.roberta_model.state_dict(),
            }
            if self.label_word_delta is not None:
                ck["label_word_delta"] = self.label_word_delta.detach().cpu()
                ck["label_bias_delta"] = self.label_bias_delta.detach().cpu()
            return ck
        if self.backend == "deberta_cls":
            return {
                "pes_backend": self.backend,
                "deberta_model": self.deberta_model.state_dict(),
                "deberta_pair_head": self.deberta_pair_head.state_dict(),
            }
        return {
            "pes_backend": self.backend,
            "bart_model": self.bart_model.state_dict(),
        }

    def load_pes_checkpoint(self, checkpoint):
        if self.backend == "roberta_mlm":
            self._load_roberta_checkpoint(checkpoint)
            if isinstance(checkpoint, dict) and "label_word_delta" in checkpoint:
                if self.label_word_delta is None:
                    raise RuntimeError(
                        "checkpoint carries label_word_delta but this PES was built "
                        "without --pes_label_word_lr; rebuild with the same flag.")
                with torch.no_grad():
                    self.label_word_delta.copy_(checkpoint["label_word_delta"].to(self.label_word_delta.device))
                    self.label_bias_delta.copy_(checkpoint["label_bias_delta"].to(self.label_bias_delta.device))
        elif self.backend == "bart_cpatt":
            self._load_bart_checkpoint(checkpoint)
        elif self.backend == "deberta_cls":
            self._load_deberta_checkpoint(checkpoint)
        else:
            raise ValueError("Unknown PES backend: {}".format(self.backend))
        # Scheme 甲: pick up burned-in calibration if the checkpoint carries it.
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get("pes_calibration"), dict):
            calib = checkpoint["pes_calibration"]
            self.pes_calibration = {
                "T": float(calib.get("T", 1.0)),
                "b": float(calib.get("b", 0.0)),
            }

    def _apply_pes_calibration(self, pair_logits):
        """Apply affine calibration z' = (z - b)/T on the causal-vs-none logit
        gap, returning a 2-class logit tensor whose argmax@0 == dev-F1-optimal
        threshold. No-op when no calibration is loaded."""
        if self.pes_calibration is None or pair_logits is None or pair_logits.numel() == 0:
            return pair_logits
        T = self.pes_calibration.get("T", 1.0) or 1.0
        b = self.pes_calibration.get("b", 0.0)
        z = pair_logits[:, 1] - pair_logits[:, 0]
        z = (z - b) / T
        return torch.stack((torch.zeros_like(z), z), dim=-1)

    def _load_roberta_checkpoint(self, checkpoint):
        if isinstance(checkpoint, dict) and "bart_model" in checkpoint and "roberta_model" not in checkpoint:
            raise RuntimeError(
                "RoBERTa PES cannot load a BART-CAPPT checkpoint. "
                "Use --pes_backend bart_cpatt for this PES checkpoint."
            )
        if isinstance(checkpoint, dict) and "roberta_model" in checkpoint:
            compatible_state_dict = dict(checkpoint["roberta_model"])
        else:
            compatible_state_dict = dict(checkpoint)
        self._load_compatible_state_dict(self.roberta_model, compatible_state_dict)

    def _load_bart_checkpoint(self, checkpoint):
        if not isinstance(checkpoint, dict) or "bart_model" not in checkpoint:
            raise RuntimeError(
                "BART-CAPPT PES expects a checkpoint saved with key 'bart_model'. "
                "Train PES with --pes_backend bart_cpatt before stage-2."
            )
        compatible_state_dict = dict(checkpoint["bart_model"])
        self._load_compatible_state_dict(self.bart_model, compatible_state_dict)

    def _load_deberta_checkpoint(self, checkpoint):
        if not isinstance(checkpoint, dict) or "deberta_model" not in checkpoint:
            raise RuntimeError(
                "DeBERTa PES expects a checkpoint saved with key 'deberta_model'. "
                "Train PES with --pes_backend deberta_cls before stage-2.")
        self._load_compatible_state_dict(self.deberta_model, dict(checkpoint["deberta_model"]))
        if "deberta_pair_head" in checkpoint and self.deberta_pair_head is not None:
            self.deberta_pair_head.load_state_dict(checkpoint["deberta_pair_head"])

    def _load_compatible_state_dict(self, module, compatible_state_dict):
        for key in list(compatible_state_dict.keys()):
            if key.endswith("position_ids"):
                compatible_state_dict.pop(key)
        model_state = module.state_dict()
        for key in list(compatible_state_dict.keys()):
            if key in model_state and compatible_state_dict[key].shape != model_state[key].shape:
                old_value = compatible_state_dict.pop(key)
                new_value = model_state[key].clone()
                slices = tuple(slice(0, min(old_dim, new_dim)) for old_dim, new_dim in zip(old_value.shape, new_value.shape))
                new_value[slices] = old_value[slices].to(new_value.device)
                compatible_state_dict[key] = new_value

        incompatible = module.load_state_dict(compatible_state_dict, strict=False)
        unexpected_keys = [key for key in incompatible.unexpected_keys if not key.endswith("position_ids")]
        missing_keys = [key for key in incompatible.missing_keys if not key.endswith("position_ids")]
        if unexpected_keys or missing_keys:
            raise RuntimeError(
                "Error(s) in loading PES state_dict after compatibility filtering. "
                "Missing keys: {}. Unexpected keys: {}.".format(missing_keys, unexpected_keys)
            )

    # Ordinal certainty verbalizer: natural words the MLM already knows, anchored
    # to the 6 graded soft-label levels. "e1 <mask> caused e2" -> fill the adverb.
    ORDINAL_WORDS = [" never", " barely", " possibly", " likely", " probably", " certainly"]
    ORDINAL_ANCHORS = [0.0, 0.1, 0.3, 0.6, 0.9, 1.0]

    def _init_ordinal_verbalizer(self, args):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            args.model_name, local_files_only=getattr(args, "local_files_only", True))
        ids = []
        for w in self.ORDINAL_WORDS:
            enc = tok.encode(w, add_special_tokens=False)
            if len(enc) != 1:
                print("[ordinal] WARN verbalizer word '%s' -> %d subtokens %s; using first"
                      % (w, len(enc), enc))
            ids.append(int(enc[0]))
        self.register_buffer("_ord_ids", torch.tensor(ids, dtype=torch.long), persistent=False)
        self.register_buffer("_ord_anchors", torch.tensor(self.ORDINAL_ANCHORS, dtype=torch.float),
                             persistent=False)
        print("[ordinal] verbalizer words=%s ids=%s anchors=%s"
              % (self.ORDINAL_WORDS, ids, self.ORDINAL_ANCHORS))

    def _compute_target_mask_logits(self, masked_hidden_states, target_token_ids):
        """Compute logits only for selected target vocabulary ids."""
        lm_head = self.roberta_model.lm_head
        transformed = lm_head.dense(masked_hidden_states)
        transformed = F.gelu(transformed)
        transformed = lm_head.layer_norm(transformed)
        target_weight = lm_head.decoder.weight[target_token_ids]
        target_bias = lm_head.bias[target_token_ids]
        if self.label_word_delta is not None and target_token_ids.numel() == 2:
            target_weight = target_weight + self.label_word_delta
            target_bias = target_bias + self.label_bias_delta
        return F.linear(transformed, target_weight, target_bias)

    def forward(
        self,
        batch_arg,
        arg_mask,
        mask_indices,
        batch_size=None,
        batch_event=None,
        return_features=False,
        dual_pass_features=False,
        gold_label=None,
    ):
        """Run PES and optionally return pair semantic representations.

        Args:
            batch_arg (torch.Tensor): Pair input ids [P, L].
            arg_mask (torch.Tensor): Attention mask [P, L].
            mask_indices (torch.Tensor): Mask token indices [P].
            batch_size (int or None): Pair count. Defaults to batch_arg.size(0).
            batch_event (torch.Tensor or None): Event spans [P, 4].
            return_features (bool): Whether to also return pair-level features.
            dual_pass_features (bool): Whether to use a separate RoBERTa pass
                for mask logits and pair representations.

        Returns:
            torch.Tensor or dict: Mask logits [P, 2], or a dict containing
            pair_logits [P, 2], pair_probs [P], pair_repr [P, 2*768].
        """
        self.last_aux_loss = None
        self.last_native_loss = None
        if self.backend == "bart_cpatt":
            return self._forward_bart_cpatt(
                batch_arg,
                arg_mask,
                batch_size=batch_size,
                batch_event=batch_event,
                return_features=return_features,
                gold_label=gold_label,
            )
        if self.backend == "deberta_cls":
            return self._forward_deberta_cls(
                batch_arg,
                arg_mask,
                mask_indices,
                batch_size=batch_size,
                batch_event=batch_event,
                return_features=return_features,
            )

        if batch_size is None:
            batch_size = batch_arg.size(0)
        current_device = batch_arg.device
        hidden_states = self.roberta_model.roberta(batch_arg, attention_mask=arg_mask)[0]
        batch_indices = torch.arange(batch_size, device=current_device)
        if return_features and dual_pass_features:
            mask_hidden_states = self.roberta_model.roberta(batch_arg, attention_mask=arg_mask)[0]
        else:
            mask_hidden_states = hidden_states
        masked_hidden_states = mask_hidden_states[batch_indices, mask_indices]
        if self.ordinal_verbalizer:
            # 6-way logits over the certainty words. Training consumes these raw
            # (CE toward the LLM-graded word); inference collapses to a scalar
            # causal prob = expected anchor, re-expressed as a 2-logit so stage-2
            # and the pes-cache keep their [P,2] / [P] interface unchanged.
            ord_logits = self._compute_target_mask_logits(masked_hidden_states, self._ord_ids)
            if not return_features:
                return ord_logits
            q = torch.softmax(ord_logits, dim=-1)
            p = (q * self._ord_anchors).sum(-1).clamp(1e-6, 1.0 - 1e-6)
            pair_logits = torch.stack((torch.log1p(-p), torch.log(p)), dim=-1)
        else:
            target_token_ids = torch.tensor([50265, 50266], device=current_device, dtype=torch.long)
            pair_logits = self._compute_target_mask_logits(masked_hidden_states, target_token_ids)
            if not return_features:
                return self._apply_pes_calibration(pair_logits)
        pair_logits = self._apply_pes_calibration(pair_logits)

        if batch_event is None:
            raise ValueError("batch_event is required when return_features=True")
        pair_repr = []
        for idx in range(batch_size):
            pair_repr.append(extract_event_pair(hidden_states[idx], batch_event[idx], embedding_size, current_device))
        pair_repr = torch.cat(pair_repr, dim=0) if pair_repr else hidden_states.new_zeros((0, embedding_size * 2))
        return {
            "pair_logits": pair_logits,
            "pair_probs": torch.softmax(pair_logits, dim=-1)[:, 1],
            "pair_repr": pair_repr,
        }

    def _forward_deberta_cls(self, batch_arg, arg_mask, mask_indices,
                             batch_size=None, batch_event=None, return_features=False):
        """DeBERTa-v3 discriminative pair scoring.

        Same prompt as roberta (the mask sits between the two events over the
        marked sentences), but instead of MLM filling we pool three features --
        the mask-position hidden state and the two event-span means -- and run a
        small head. pair_repr is the standard [e1;e2] span concat (2*hidden),
        identical in shape/semantics to the roberta backend so stage-2 needs no
        change.

        FP16 autocast is mandatory for DeBERTa-v3-large on a 3090 (24G):
        the fp32 model + AdamW alone needs ~22G, leaving no room for activations.
        autocast runs the encoder in fp16, roughly halving the VRAM footprint.
        """
        if batch_size is None:
            batch_size = batch_arg.size(0)
        current_device = batch_arg.device
        with torch.cuda.amp.autocast():
            hidden_states = self.deberta_model(batch_arg, attention_mask=arg_mask)[0]
        batch_indices = torch.arange(batch_size, device=current_device)
        mask_hidden = hidden_states[batch_indices, mask_indices]  # [P, hidden]

        # Early return when only logits are needed (training); no batch_event or
        # span pooling needed.
        head_for_logits = torch.cat((mask_hidden, mask_hidden.new_zeros((mask_hidden.size(0), 2 * embedding_size))), dim=-1)
        pair_logits = self.deberta_pair_head(head_for_logits)
        pair_logits = self._apply_pes_calibration(pair_logits)
        if not return_features:
            return pair_logits

        # Full-path: build pair_repr [P, 2*hidden] for stage-2 consumption.
        if batch_event is None:
            raise ValueError("batch_event is required for deberta_cls backend when return_features=True")
        pair_repr = []
        for idx in range(batch_size):
            pair_repr.append(extract_event_pair(hidden_states[idx], batch_event[idx], embedding_size, current_device))
        pair_repr = torch.cat(pair_repr, dim=0) if pair_repr else hidden_states.new_zeros((0, embedding_size * 2))

        # Recompute logits with real span features for return_features mode.
        head_in_real = torch.cat((mask_hidden, pair_repr), dim=-1)
        pair_logits = self.deberta_pair_head(head_in_real)
        pair_logits = self._apply_pes_calibration(pair_logits)
        return {
            "pair_logits": pair_logits,
            "pair_probs": torch.softmax(pair_logits, dim=-1)[:, 1],
            "pair_repr": pair_repr,
        }

    def _forward_bart_cpatt(self, batch_arg, arg_mask, batch_size=None, batch_event=None, return_features=False, gold_label=None):
        if batch_size is None:
            batch_size = batch_arg.size(0)
        current_device = batch_arg.device
        source_ids, source_mask, shifted_event = self._cappt_source(batch_arg, arg_mask, batch_event)
        target_ids = self._cappt_candidate_labels(batch_arg, arg_mask, batch_event)
        if self.training and gold_label is not None:
            self._cappt_native_training_loss(source_ids, source_mask, target_ids, gold_label)

        outputs, pair_logits = self._cappt_candidate_scores(source_ids, source_mask, target_ids)
        pair_logits = self._apply_pes_calibration(pair_logits)

        if not return_features:
            return pair_logits

        encoder_hidden = outputs.encoder_last_hidden_state[::2]
        if shifted_event is None:
            marker_event = self._cappt_marker_spans(source_ids)
            if marker_event is not None:
                shifted_event = marker_event
            else:
                shifted_event = self._cappt_fallback_spans(source_ids)
        pair_repr = []
        for idx in range(batch_size):
            pair_repr.append(extract_event_pair(encoder_hidden[idx], shifted_event[idx], embedding_size, current_device))
        pair_repr = torch.cat(pair_repr, dim=0) if pair_repr else encoder_hidden.new_zeros((0, embedding_size * 2))
        return {
            "pair_logits": pair_logits,
            "pair_probs": torch.softmax(pair_logits, dim=-1)[:, 1],
            "pair_repr": pair_repr,
        }

    def _cappt_native_training_loss(self, source_ids, source_mask, target_ids, gold_label):
        """Mirror Code4CPATT ECI seq2seq_model.py: BART labels loss + CPATT regularization."""
        batch_size = source_ids.size(0)
        device = source_ids.device
        pad_id = int(self.bart_tokenizer.pad_token_id)
        gold_label = gold_label.to(device=device, dtype=torch.long).view(-1)
        gold_rows = torch.arange(batch_size, device=device)
        gold_targets = target_ids[gold_rows, gold_label]
        decoder_input_ids = gold_targets[:, :-1].contiguous()
        gold_labels = gold_targets[:, 1:].clone()
        gold_labels = gold_labels.masked_fill(gold_labels == pad_id, -100)
        attention_weight = float(getattr(self.args, "cappt_attention_loss_weight", 1.0))
        need_attention_loss = attention_weight > 0.0
        outputs = self.bart_model(
            input_ids=source_ids,
            attention_mask=source_mask,
            decoder_input_ids=decoder_input_ids,
            labels=gold_labels,
            use_cache=False,
            output_hidden_states=False,
            output_attentions=need_attention_loss,
            return_dict=True,
        )
        self.last_native_loss = outputs.loss
        if need_attention_loss:
            self.last_aux_loss = attention_weight * self._cappt_cross_attention_loss(
                outputs.cross_attentions,
                decoder_input_ids,
                gold_label,
            )

    def _cappt_candidate_scores(self, source_ids, source_mask, target_ids):
        batch_size = source_ids.size(0)
        flat_targets = target_ids.view(batch_size * 2, target_ids.size(-1))
        repeated_source = source_ids.repeat_interleave(2, dim=0)
        repeated_mask = source_mask.repeat_interleave(2, dim=0)
        decoder_input_ids = flat_targets.clone()
        decoder_input_ids[:, 0] = int(self.bart_model.config.decoder_start_token_id)
        decoder_input_ids = decoder_input_ids[:, :-2].contiguous()
        outputs = self.bart_model(
            input_ids=repeated_source,
            attention_mask=repeated_mask,
            decoder_input_ids=decoder_input_ids,
            use_cache=False,
            output_hidden_states=False,
            output_attentions=False,
            return_dict=True,
        )
        log_probs = F.log_softmax(outputs.logits, dim=-1)
        causal_targets = target_ids[:, 1, :]
        causal_lengths = (causal_targets != int(self.bart_tokenizer.pad_token_id)).sum(dim=-1).sub(2).clamp_min(1)
        score_lengths = causal_lengths.repeat_interleave(2)
        max_score_len = int(min(log_probs.size(1), max(int(score_lengths.max().item()), 1)))
        score_labels = flat_targets[:, 1:1 + max_score_len].clamp_min(0)
        position_ids = torch.arange(max_score_len, device=source_ids.device).unsqueeze(0)
        score_mask = (position_ids < score_lengths.unsqueeze(1)).float()
        score_mask = score_mask * (score_labels != int(self.bart_tokenizer.pad_token_id)).float()
        token_scores = log_probs[:, :max_score_len, :].gather(-1, score_labels.unsqueeze(-1)).squeeze(-1) * score_mask
        seq_scores = token_scores.sum(dim=-1)
        if bool(getattr(self.args, "cappt_score_normalize", False)):
            seq_scores = seq_scores / score_mask.sum(dim=-1).clamp_min(1.0)
        return outputs, seq_scores.view(batch_size, 2)

    def _cappt_source(self, batch_arg, arg_mask, batch_event):
        device = batch_arg.device
        prefix = torch.tensor(self._cappt_prefix_ids, dtype=torch.long, device=device)
        pad_id = int(self.bart_tokenizer.pad_token_id)
        bos_id = int(self.bart_tokenizer.bos_token_id)
        shifted_event = batch_event.clone().to(device) if batch_event is not None else None
        rows = []
        max_len = 0
        prefix_len = int(prefix.numel())
        for idx in range(batch_arg.size(0)):
            valid_len = int(arg_mask[idx].sum().item())
            ids = self._cappt_context_only(batch_arg[idx, :valid_len])
            event_span = shifted_event[idx] if shifted_event is not None else None
            ids, stripped_span = self._cappt_strip_markers(ids, event_span)
            if shifted_event is not None and stripped_span is not None:
                shifted_event[idx] = stripped_span
            if ids.numel() > 0 and int(ids[0].item()) == bos_id:
                row = torch.cat((ids[:1], prefix, ids[1:]), dim=0)
            else:
                row = torch.cat((torch.tensor([bos_id], dtype=torch.long, device=device), prefix, ids), dim=0)
                if shifted_event is not None:
                    shifted_event[idx] += 1
            rows.append(row)
            max_len = max(max_len, int(row.numel()))
        source = batch_arg.new_full((batch_arg.size(0), max_len), pad_id)
        source_mask = batch_arg.new_zeros((batch_arg.size(0), max_len))
        for idx, row in enumerate(rows):
            source[idx, :row.numel()] = row
            source_mask[idx, :row.numel()] = 1
        if shifted_event is not None:
            shifted_event = shifted_event + prefix_len
        return source, source_mask, shifted_event

    def _cappt_strip_markers(self, ids, event_span=None):
        if not self._cappt_marker_ids:
            return ids, event_span
        keep_positions = []
        old_to_new = {}
        for old_pos, token_id in enumerate(ids.detach().cpu().tolist()):
            if int(token_id) in self._cappt_marker_ids:
                continue
            old_to_new[old_pos] = len(keep_positions)
            keep_positions.append(old_pos)
        if len(keep_positions) == int(ids.numel()):
            return ids, event_span
        keep_index = torch.tensor(keep_positions, dtype=torch.long, device=ids.device)
        stripped = ids.index_select(0, keep_index)
        if event_span is None:
            return stripped, event_span
        span = [int(value) for value in event_span.detach().cpu().tolist()]
        remapped = [
            self._cappt_remap_span_start(span[0], old_to_new, stripped.numel()),
            self._cappt_remap_span_end(span[0], span[1], old_to_new, stripped.numel()),
            self._cappt_remap_span_start(span[2], old_to_new, stripped.numel()),
            self._cappt_remap_span_end(span[2], span[3], old_to_new, stripped.numel()),
        ]
        if remapped[1] <= remapped[0]:
            remapped[1] = min(int(stripped.numel()), remapped[0] + 1)
        if remapped[3] <= remapped[2]:
            remapped[3] = min(int(stripped.numel()), remapped[2] + 1)
        return stripped, torch.tensor(remapped, dtype=torch.long, device=ids.device)

    @staticmethod
    def _cappt_remap_span_start(start, old_to_new, stripped_len):
        for old_pos in range(int(start), int(start) + 8):
            if old_pos in old_to_new:
                return int(old_to_new[old_pos])
        return max(0, min(int(stripped_len) - 1, int(start)))

    @staticmethod
    def _cappt_remap_span_end(start, end, old_to_new, stripped_len):
        for old_pos in range(int(end) - 1, int(start) - 1, -1):
            if old_pos in old_to_new:
                return int(old_to_new[old_pos]) + 1
        return max(1, min(int(stripped_len), int(end)))

    def _cappt_context_only(self, ids):
        eos_id = int(self.bart_tokenizer.eos_token_id)
        eos_positions = (ids == eos_id).nonzero(as_tuple=False).view(-1)
        if eos_positions.numel() < 2:
            return ids
        eos_list = eos_positions.detach().cpu().tolist()
        for left, right in zip(eos_list, eos_list[1:]):
            if int(right) == int(left) + 1:
                return ids[:int(left) + 1]
        return ids

    def _cappt_cross_attention_loss(self, cross_attentions, decoder_input_ids, candidate_classes):
        if not cross_attentions or cross_attentions[0] is None:
            raise RuntimeError(
                "BART-CAPPT attention regularization needs decoder cross-attentions, "
                "but the loaded BART did not return them. Use a Transformers/PyTorch "
                "setup that supports attn_implementation='eager', or set "
                "--cappt_attention_loss_weight 0 to disable this native CAPPT loss."
            )
        attention = cross_attentions[0]
        source_len = attention.size(-1)
        causal_pos = min(max(int(self._cappt_causal_prefix_pos), 0), source_len - 1)
        none_pos = min(max(int(self._cappt_none_prefix_pos), 0), source_len - 1)
        losses = []
        temperature = 0.01
        for row_idx in range(attention.size(0)):
            eos_positions = (decoder_input_ids[row_idx] == int(self.bart_tokenizer.eos_token_id)).nonzero(as_tuple=False).view(-1)
            if eos_positions.numel() > 0:
                word_num = int(eos_positions[0].item())
            else:
                word_num = int((decoder_input_ids[row_idx] != int(self.bart_tokenizer.pad_token_id)).sum().item())
            token_positions = torch.arange(1, max(word_num, 1), device=attention.device)
            if token_positions.numel() == 0:
                continue
            if int(candidate_classes[row_idx].item()) == 0:
                pos_idx, neg_idx = none_pos, causal_pos
            else:
                pos_idx, neg_idx = causal_pos, none_pos
            att_pos = attention[row_idx, :, token_positions, pos_idx]
            att_neg = attention[row_idx, :, token_positions, neg_idx]
            boundary = att_pos.new_full((att_pos.size(0), 1), 1.0)
            pos_loss = torch.logsumexp(torch.cat((-att_pos / temperature, -boundary), dim=1), dim=1)
            neg_loss = torch.logsumexp(torch.cat((att_neg / temperature, boundary), dim=1), dim=1)
            losses.append((neg_loss + pos_loss).mean())
        if not losses:
            return attention.new_tensor(0.0)
        return torch.stack(losses).mean()

    def _cappt_candidate_labels(self, batch_arg, arg_mask, batch_event):
        device = batch_arg.device
        bos_id = int(self.bart_tokenizer.bos_token_id)
        eos_id = int(self.bart_tokenizer.eos_token_id)
        pad_id = int(self.bart_tokenizer.pad_token_id)
        candidates = []
        max_len = 0
        for idx in range(batch_arg.size(0)):
            e1_ids, e2_ids = self._event_token_ids(batch_arg[idx], arg_mask[idx], batch_event[idx] if batch_event is not None else None)
            none_ids = [bos_id] + e1_ids + self._cappt_none_bridge + e2_ids + [eos_id]
            causal_ids = [bos_id] + e1_ids + self._cappt_causal_bridge + e2_ids + [eos_id]
            pair_candidates = [none_ids, causal_ids]
            candidates.append(pair_candidates)
            max_len = max(max_len, len(none_ids), len(causal_ids))

        labels = batch_arg.new_full((batch_arg.size(0), 2, max_len), pad_id)
        for row_idx, pair_candidates in enumerate(candidates):
            for class_idx, ids in enumerate(pair_candidates):
                value = torch.tensor(ids, dtype=torch.long, device=device)
                labels[row_idx, class_idx, :value.numel()] = value
        return labels

    def _event_token_ids(self, row_ids, row_mask, event_idx):
        valid_len = int(row_mask.sum().item())
        ids = row_ids[:valid_len].detach().cpu().tolist()
        if event_idx is not None:
            event_idx = event_idx.detach().cpu().tolist()
            e1 = self._clean_template_ids(ids[int(event_idx[0]):int(event_idx[1])])
            e2 = self._clean_template_ids(ids[int(event_idx[2]):int(event_idx[3])])
        else:
            e1, e2 = self._event_token_ids_from_markers(ids)
        if not e1:
            e1 = [int(self.bart_tokenizer.unk_token_id)]
        if not e2:
            e2 = [int(self.bart_tokenizer.unk_token_id)]
        return e1, e2

    def _event_token_ids_from_markers(self, ids):
        c1_id = self.bart_tokenizer.convert_tokens_to_ids('<c1>')
        c1_end_id = self.bart_tokenizer.convert_tokens_to_ids('</c1>')
        c2_id = self.bart_tokenizer.convert_tokens_to_ids('<c2>')
        c2_end_id = self.bart_tokenizer.convert_tokens_to_ids('</c2>')
        e1 = self._ids_between_markers(ids, c1_id, c1_end_id)
        e2 = self._ids_between_markers(ids, c2_id, c2_end_id)
        return e1, e2

    def _ids_between_markers(self, ids, start_id, end_id):
        try:
            start = ids.index(start_id) + 1
            end = ids.index(end_id, start)
        except ValueError:
            return []
        return self._clean_template_ids(ids[start:end])

    def _clean_template_ids(self, ids):
        excluded = {
            int(self.bart_tokenizer.bos_token_id),
            int(self.bart_tokenizer.eos_token_id),
            int(self.bart_tokenizer.pad_token_id),
            int(self.bart_tokenizer.mask_token_id),
        }
        excluded.update(self._cappt_marker_ids)
        return [int(token_id) for token_id in ids if int(token_id) not in excluded]

    def _cappt_marker_spans(self, source_ids):
        spans = []
        found_all = True
        for row in source_ids:
            ids = row.detach().cpu().tolist()
            c1_id = self.bart_tokenizer.convert_tokens_to_ids('<c1>')
            c1_end_id = self.bart_tokenizer.convert_tokens_to_ids('</c1>')
            c2_id = self.bart_tokenizer.convert_tokens_to_ids('<c2>')
            c2_end_id = self.bart_tokenizer.convert_tokens_to_ids('</c2>')
            try:
                e1_start = ids.index(c1_id) + 1
                e1_end = ids.index(c1_end_id, e1_start)
                e2_start = ids.index(c2_id) + 1
                e2_end = ids.index(c2_end_id, e2_start)
            except ValueError:
                found_all = False
                break
            spans.append([e1_start, max(e1_end, e1_start + 1), e2_start, max(e2_end, e2_start + 1)])
        if not found_all:
            return None
        return torch.tensor(spans, dtype=torch.long, device=source_ids.device)

    def _cappt_marker_pair_repr(self, encoder_hidden, source_ids):
        pair_repr = []
        for row_idx, row in enumerate(source_ids):
            ids = row.detach().cpu().tolist()
            c1_positions = self._cappt_positions_between_markers(ids, '<c1>', '</c1>')
            c2_positions = self._cappt_positions_between_markers(ids, '<c2>', '</c2>')
            if not c1_positions or not c2_positions:
                return None
            hidden = encoder_hidden[row_idx]
            e1_embed = hidden[torch.tensor(c1_positions, dtype=torch.long, device=hidden.device)].mean(dim=0, keepdim=True)
            e2_embed = hidden[torch.tensor(c2_positions, dtype=torch.long, device=hidden.device)].mean(dim=0, keepdim=True)
            pair_repr.append(torch.cat((e1_embed, e2_embed), dim=1))
        if not pair_repr:
            return encoder_hidden.new_zeros((0, embedding_size * 2))
        return torch.cat(pair_repr, dim=0)

    def _cappt_positions_between_markers(self, ids, start_token, end_token):
        start_id = self.bart_tokenizer.convert_tokens_to_ids(start_token)
        end_id = self.bart_tokenizer.convert_tokens_to_ids(end_token)
        excluded = {
            int(self.bart_tokenizer.bos_token_id),
            int(self.bart_tokenizer.eos_token_id),
            int(self.bart_tokenizer.pad_token_id),
            int(self.bart_tokenizer.mask_token_id),
        }
        excluded.update(self._cappt_marker_ids)
        positions = []
        cursor = 0
        while cursor < len(ids):
            try:
                start = ids.index(start_id, cursor) + 1
                end = ids.index(end_id, start)
            except ValueError:
                break
            positions.extend(pos for pos in range(start, end) if int(ids[pos]) not in excluded)
            cursor = end + 1
        return positions

    def _cappt_fallback_spans(self, source_ids):
        spans = []
        for row in source_ids:
            valid_len = int((row != int(self.bart_tokenizer.pad_token_id)).sum().item())
            end = max(min(valid_len, int(row.numel())), 1)
            spans.append([0, 1, max(end - 1, 0), end])
        return torch.tensor(spans, dtype=torch.long, device=source_ids.device)

class LowRankBilinearFusion(nn.Module):
    """Compact bilinear interaction for two pair-side multimodal vectors."""

    def __init__(self, input_dim, rank, output_dim):
        super().__init__()
        self.left_proj = nn.Linear(input_dim, rank, bias=False)
        self.right_proj = nn.Linear(input_dim, rank, bias=False)
        self.output_proj = nn.Linear(rank, output_dim)

    def forward(self, left, right):
        return self.output_proj(self.left_proj(left) * self.right_proj(right))


class StableCrossAttention(nn.Module):
    """Small cross-attention block that avoids fused MHA CUDA kernels."""

    def __init__(self, dim, heads):
        super().__init__()
        self.dim = dim
        self.heads = max(int(heads), 1)
        if dim % self.heads != 0:
            self.heads = 1
        self.head_dim = dim // self.heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def _split_heads(self, tensor):
        batch_size, seq_len, _ = tensor.size()
        tensor = tensor.reshape(batch_size, seq_len, self.heads, self.head_dim)
        return tensor.transpose(1, 2)

    def forward(self, query, key, value=None):
        if value is None:
            value = key
        query = torch.nan_to_num(query, nan=0.0, posinf=1e4, neginf=-1e4)
        key = torch.nan_to_num(key, nan=0.0, posinf=1e4, neginf=-1e4)
        value = torch.nan_to_num(value, nan=0.0, posinf=1e4, neginf=-1e4)

        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(key))
        v = self._split_heads(self.v_proj(value))
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = torch.nan_to_num(scores, nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50.0, 50.0)
        attn = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        attn = torch.nan_to_num(attn, nan=0.0, posinf=1.0, neginf=0.0)
        attended = torch.matmul(attn, v)
        attended = attended.transpose(1, 2).reshape(query.size(0), query.size(1), self.dim)
        attended = self.out_proj(attended)
        attended = torch.nan_to_num(attended, nan=0.0, posinf=1e4, neginf=-1e4)
        return attended, attn


class PairFusion(nn.Module):
    """PES/graph pair classifier.

    Deprecated note: gated/attention/attn_residual/bilinear/full fusion paths
    are kept only for loading old checkpoints. New runs are forced to concat in
    parameter.apply_mode_settings(); do not build new ideas on those paths.
    """

    VALID_METHODS = {"concat", "gated", "attn", "attn_residual", "bilinear", "full"}

    def __init__(self, args, graph_dim, support_graph_dim=None):
        super().__init__()
        self.args = args
        self.graph_dim = graph_dim
        # None => default to the (possibly rescaled) backbone dim, not the
        # import-time 768.
        self.support_graph_dim = embedding_size if support_graph_dim is None else support_graph_dim
        self.fusion_dim = int(getattr(args, "fusion_dim", embedding_size))
        self.method = str(getattr(args, "pair_fusion_method", "full")).lower()
        if self.method != "concat":
            self.method = "concat"
        if self.method not in self.VALID_METHODS:
            raise ValueError("Unsupported pair_fusion_method: {}".format(self.method))

        # Switch A/B: extra per-pair structure features concatenated into the
        # classifier input. When both switches are off nothing is built and the
        # input dims below are untouched (bit-identical to the baseline).
        self.use_pair_struct_feats = bool(getattr(args, "hg_pair_struct_feats", False))
        self.use_pair_direct_logit_feat = bool(getattr(args, "hg_direct_logit_feat", False))
        self.pair_struct_out_dim = int(getattr(args, "hg_pair_struct_dim", 32))
        self.pair_struct_raw_dim = (
            (PAIR_STRUCT_RAW_DIM if self.use_pair_struct_feats else 0)
            + (PAIR_DIRECT_LOGIT_RAW_DIM if self.use_pair_direct_logit_feat else 0)
        )
        self.use_pair_struct = self.pair_struct_raw_dim > 0
        pair_struct_extra = self.pair_struct_out_dim if self.use_pair_struct else 0
        # Per-forward raw feature tensor [P, pair_struct_raw_dim], set by
        # NCHM.forward right before the pair classifier is called. None => the
        # switches are off (or empty pair set) and no concat happens.
        self._pair_struct_raw = None

        # Keep the active concat classifiers first. Deprecated feature-fusion
        # modules below are retained only for checkpoint compatibility and
        # must not consume RNG before the legacy MLP is initialized.
        #
        # align_graph_dim=True projects the [graph_dim] event embeddings up to
        # embedding_size before concatenation so the PES half (1536) does not
        # dominate the graph half (2*graph_dim) at the classifier input. With
        # graph_dim=200 the old concat had 79% PES / 21% graph; after alignment
        # it becomes 50/50.
        self.align_graph_dim = bool(getattr(args, "align_graph_dim", True))
        if self.align_graph_dim:
            self.graph_align_proj = nn.Linear(graph_dim, embedding_size)
            legacy_mlp_in_dim = 4 * embedding_size
        else:
            self.graph_align_proj = None
            legacy_mlp_in_dim = 2 * embedding_size + 2 * graph_dim
        # --eig_pair_readout: read the graph half from the refined PAIR node instead
        # of (e_i+e_j, e_i-e_j). Sized to occupy exactly the same slot as the two
        # event-derived blocks (computed BEFORE the struct-feature widening, which
        # _append_pair_struct concatenates separately), so the classifier input dim
        # and the PES/graph balance are unchanged and only the SOURCE differs.
        self._eig_pair_state = None
        if bool(getattr(args, "eig_pair_nodes", False)) and bool(getattr(args, "eig_pair_readout", True)):
            self.eig_pair_align = nn.Linear(graph_dim, legacy_mlp_in_dim - 2 * embedding_size)
        else:
            self.eig_pair_align = None
        # Switch A/B: widen the legacy concat classifier input only when on.
        legacy_mlp_in_dim += pair_struct_extra
        # --pair_poe: Product-of-Experts head. The graph gets its OWN classifier
        # over graph features only; the frozen PES log-probs are added to its
        # logits. Gradient to the graph is softmax(final)-y, which vanishes on
        # pairs PES already gets right -> the graph is trained ONLY on the
        # residual (Clark et al., EMNLP 2019, bias-product ensembling).
        if bool(getattr(args, 'pair_poe', False)):
            _gin = 2 * embedding_size if bool(getattr(args, 'align_graph_dim', True)) else 2 * graph_dim
            self.poe_mlp = nn.Sequential(
                nn.Linear(_gin, args.mlp_size), nn.ReLU(),
                nn.Dropout(args.drop_out), nn.Linear(args.mlp_size, 2))
        else:
            self.poe_mlp = None
        if bool(getattr(args, 'pair_film', False)):
            self.film_gamma = nn.Linear(2 * embedding_size, embedding_size)
            self.film_beta = nn.Linear(2 * embedding_size, embedding_size)
            nn.init.zeros_(self.film_gamma.weight); nn.init.zeros_(self.film_gamma.bias)
            nn.init.zeros_(self.film_beta.weight); nn.init.zeros_(self.film_beta.bias)
        else:
            self.film_gamma = None; self.film_beta = None
        self.legacy_mlp = nn.Sequential(
            nn.Linear(legacy_mlp_in_dim, args.mlp_size),
            nn.ReLU(),
            nn.Dropout(args.drop_out),
            nn.Linear(args.mlp_size, 2),
        )
        self.legacy_support_mlp = nn.Sequential(
            nn.Linear(6 * embedding_size, args.mlp_size),
            nn.ReLU(),
            nn.Dropout(args.drop_out),
            nn.Linear(args.mlp_size, 2),
        )

        heads = max(int(getattr(args, "fusion_attention_heads", 4)), 1)
        if self.fusion_dim % heads != 0:
            heads = 1
        self.pes_to_fusion = nn.Linear(embedding_size, self.fusion_dim)
        self.graph_to_fusion = nn.Linear(graph_dim, self.fusion_dim)
        self.support_graph_to_fusion = nn.Linear(support_graph_dim, self.fusion_dim)
        self.pes_norm = nn.LayerNorm(self.fusion_dim)
        self.graph_norm = nn.LayerNorm(self.fusion_dim)
        self.graph_cross_attn = StableCrossAttention(self.fusion_dim, heads)
        self.pes_cross_attn = StableCrossAttention(self.fusion_dim, heads)
        self.gate = nn.Linear(self.fusion_dim * 2, self.fusion_dim)
        self.bilinear = LowRankBilinearFusion(
            self.fusion_dim * 2,
            int(getattr(args, "bilinear_rank", 128)),
            self.fusion_dim,
        )

        method_input_dims = {
            # Switch A/B: the same extra struct features are concatenated into
            # the multi-method classifier input (only widened when on).
            "gated": 2 * self.fusion_dim + pair_struct_extra,
            "attn": 4 * self.fusion_dim + pair_struct_extra,
            "attn_residual": 4 * self.fusion_dim + pair_struct_extra,
            "bilinear": self.fusion_dim + pair_struct_extra,
            "full": 7 * self.fusion_dim + pair_struct_extra,
        }
        # attn_residual adds a post-attention FFN block on top of attn.
        if self.method == "attn_residual":
            self.graph_post_norm = nn.LayerNorm(self.fusion_dim)
            self.pes_post_norm = nn.LayerNorm(self.fusion_dim)
            self.graph_ffn = nn.Sequential(
                nn.Linear(self.fusion_dim, self.fusion_dim * 2),
                nn.GELU(),
                nn.Dropout(args.drop_out),
                nn.Linear(self.fusion_dim * 2, self.fusion_dim),
            )
            self.pes_ffn = nn.Sequential(
                nn.Linear(self.fusion_dim, self.fusion_dim * 2),
                nn.GELU(),
                nn.Dropout(args.drop_out),
                nn.Linear(self.fusion_dim * 2, self.fusion_dim),
            )
            self.graph_ffn_norm = nn.LayerNorm(self.fusion_dim)
            self.pes_ffn_norm = nn.LayerNorm(self.fusion_dim)
        if self.method != "concat":
            self.classifier = nn.Sequential(
                nn.Linear(method_input_dims[self.method], args.mlp_size),
                nn.ReLU(),
                nn.Dropout(args.drop_out),
                nn.Linear(args.mlp_size, 2),
            )
        else:
            self.classifier = None

        # Switch A/B: small MLP mapping the raw per-pair structure features to
        # pair_struct_out_dim, concatenated into pair_repr in BOTH classifier
        # paths (legacy concat and multi-method). Built only when a switch is on,
        # so the off path constructs no module and consumes no RNG.
        if self.use_pair_struct:
            self.pair_struct_mlp = nn.Sequential(
                nn.Linear(self.pair_struct_raw_dim, self.pair_struct_out_dim),
                nn.GELU(),
                nn.LayerNorm(self.pair_struct_out_dim),
            )
        else:
            self.pair_struct_mlp = None

    def _append_pair_struct(self, pair_repr):
        """Concatenate the projected per-pair structure features onto pair_repr.

        No-op (returns pair_repr unchanged) when both switches are off. When on,
        always concatenates pair_struct_out_dim columns -- using a zero raw
        vector if NCHM.forward did not stage one -- so the classifier input width
        stays consistent with __init__.
        """
        if self.pair_struct_mlp is None:
            return pair_repr
        raw = self._pair_struct_raw
        if raw is None:
            raw = pair_repr.new_zeros((pair_repr.size(0), self.pair_struct_raw_dim))
        raw = raw.to(dtype=pair_repr.dtype, device=pair_repr.device)
        struct_feat = self.pair_struct_mlp(raw)
        return torch.cat((pair_repr, struct_feat), dim=-1)

    def project_pes_tokens(self, PES_pair_repr):
        PES_pair_repr = torch.nan_to_num(PES_pair_repr, nan=0.0, posinf=1e4, neginf=-1e4)
        h_i_pes, h_j_pes = torch.chunk(PES_pair_repr, chunks=2, dim=-1)
        pes_tokens = torch.stack((h_i_pes, h_j_pes), dim=1)
        pes_tokens = self.pes_norm(self.pes_to_fusion(pes_tokens))
        return torch.nan_to_num(pes_tokens, nan=0.0, posinf=1e4, neginf=-1e4)

    def project_graph_events(self, graph_events, graph_is_fused):
        graph_events = torch.nan_to_num(graph_events, nan=0.0, posinf=1e4, neginf=-1e4)
        if graph_is_fused:
            graph_tokens = self.graph_norm(self.support_graph_to_fusion(graph_events))
        else:
            graph_tokens = self.graph_norm(self.graph_to_fusion(graph_events))
        return torch.nan_to_num(graph_tokens, nan=0.0, posinf=1e4, neginf=-1e4)

    def forward(self, graph_events, PES_pair_repr, pair_index, graph_is_fused=False):
        graph_events = torch.nan_to_num(graph_events, nan=0.0, posinf=1e4, neginf=-1e4)
        if bool(getattr(self.args, 'pair_center', False)):
            # e_i+e_j is ~2c (the shared component) and carries no pair signal;
            # centering makes both concat halves informative.
            graph_events = isotropize(graph_events, bool(getattr(self.args, 'node_whiten', False)))
        PES_pair_repr = torch.nan_to_num(PES_pair_repr, nan=0.0, posinf=1e4, neginf=-1e4)
        e_i = graph_events[pair_index[:, 0].long()]
        e_j = graph_events[pair_index[:, 1].long()]
        if self.method == "concat":
            if graph_is_fused:
                pair_repr = torch.cat(
                    (
                        PES_pair_repr,
                        e_i,
                        e_j,
                        e_i * e_j,
                        torch.abs(e_i - e_j),
                    ),
                    dim=-1,
                )
                logits = self.legacy_support_mlp(pair_repr)
            else:
                h_i_pes, h_j_pes = torch.chunk(PES_pair_repr, chunks=2, dim=-1)
                if self.align_graph_dim and self.graph_align_proj is not None:
                    # Project causal graph events up to embedding_size so the
                    # graph half is on equal footing with the PES half (the
                    # only place we change the original NCHM Eq.(3) concat).
                    e_i_use = self.graph_align_proj(e_i)
                    e_j_use = self.graph_align_proj(e_j)
                else:
                    e_i_use, e_j_use = e_i, e_j
                # --pair_drop_pes: diagnostic. The PES pair representation is fed
                # STRAIGHT into the classifier, bypassing the graph, and carries
                # ~98% of the discriminative power -- so the MLP can ignore the
                # graph half entirely. Zeroing it (dims unchanged) forces the
                # graph to carry the decision alone and measures what it learned.
                if bool(getattr(self.args, 'pair_drop_pes', False)):
                    h_i_pes = torch.zeros_like(h_i_pes); h_j_pes = torch.zeros_like(h_j_pes)
                # --pair_pes_scale: shrink the direct PES shortcut so the graph
                # half is not out-competed (graph-only F1 is ~0.35 vs 0.675 with
                # PES, i.e. the classifier currently rides on PES alone).
                _ps = float(getattr(self.args, 'pair_pes_scale', 1.0))
                if _ps != 1.0:
                    h_i_pes = h_i_pes * _ps; h_j_pes = h_j_pes * _ps
                # --pair_film: FiLM. The graph MODULATES the PES features
                # (scale+shift) instead of sitting beside them, so it cannot be
                # ignored by simply zeroing its slice of the concat.
                if getattr(self, 'film_gamma', None) is not None:
                    _ctx = torch.cat((e_i_use + e_j_use, e_i_use - e_j_use), dim=-1)
                    _gam = self.film_gamma(_ctx); _bet = self.film_beta(_ctx)
                    h_i_pes = h_i_pes * (1.0 + _gam) + _bet
                    h_j_pes = h_j_pes * (1.0 + _gam) + _bet
                # --eig_pair_readout: replace the graph half with the graph-refined
                # PAIR node. (e_i+e_j, e_i-e_j) is a symmetric/antisymmetric function
                # of two EVENT vectors and therefore cannot express anything specific
                # to this pair; the pair node can, because it has its own state in
                # the graph and receives messages from every pair sharing an endpoint.
                _graph_half = None
                if self.eig_pair_align is not None and self._eig_pair_state is not None:
                    _st = self._eig_pair_state
                    if _st.size(0) == e_i.size(0):
                        _graph_half = self.eig_pair_align(_st.to(dtype=e_i.dtype))
                if _graph_half is None:
                    _graph_half = torch.cat((e_i_use + e_j_use, e_i_use - e_j_use), dim=-1)
                pair_repr = torch.cat((_graph_half, h_i_pes, h_j_pes), dim=-1)
                # Switch A/B: inject per-pair structure features straight into the
                # legacy concat classifier input (no-op when both switches off).
                pair_repr = self._append_pair_struct(pair_repr)
                self.last_pair_repr = pair_repr.detach()  # 1b probing hook (legacy/concat branch)
                if self.poe_mlp is not None:
                    # graph-only expert + detached PES expert (log-space product)
                    graph_feat = torch.cat((e_i_use + e_j_use, e_i_use - e_j_use), dim=-1)
                    logits = self.poe_mlp(graph_feat)
                    if getattr(self, '_poe_pes_logits', None) is not None:
                        logits = logits + self._poe_pes_logits.to(logits.dtype)
                else:
                    logits = self.legacy_mlp(pair_repr)
            stats = {
                "pair_fusion_gate_mean": 0.0,
                "pair_fusion_attn_mean": 0.0,
                "pair_fusion_bilinear_norm": 0.0,
            }
            return logits, stats

        pes_tokens = self.project_pes_tokens(PES_pair_repr)
        projected_graph = self.project_graph_events(graph_events, graph_is_fused)
        graph_tokens = torch.stack(
            (
                projected_graph[pair_index[:, 0].long()],
                projected_graph[pair_index[:, 1].long()],
            ),
            dim=1,
        )

        features = []
        gate_mean = pes_tokens.new_tensor(0.0)
        attn_mean = pes_tokens.new_tensor(0.0)
        bilinear_norm = pes_tokens.new_tensor(0.0)

        if self.method in {"gated", "full"}:
            gate = torch.sigmoid(self.gate(torch.cat((pes_tokens, graph_tokens), dim=-1)))
            gated_tokens = gate * pes_tokens + (1.0 - gate) * graph_tokens
            features.append(gated_tokens.reshape(gated_tokens.size(0), -1))
            gate_mean = gate.detach().mean()

        if self.method in {"attn", "attn_residual", "full"}:
            graph_attended, graph_attn_weights = self.graph_cross_attn(
                graph_tokens,
                pes_tokens,
                pes_tokens,
            )
            pes_attended, pes_attn_weights = self.pes_cross_attn(
                pes_tokens,
                graph_tokens,
                graph_tokens,
            )
            graph_attended = torch.nan_to_num(graph_attended, nan=0.0, posinf=1e4, neginf=-1e4)
            pes_attended = torch.nan_to_num(pes_attended, nan=0.0, posinf=1e4, neginf=-1e4)
            if self.method == "attn_residual":
                graph_attended = self.graph_post_norm(
                    torch.nan_to_num(graph_tokens + graph_attended, nan=0.0, posinf=1e4, neginf=-1e4)
                )
                pes_attended = self.pes_post_norm(
                    torch.nan_to_num(pes_tokens + pes_attended, nan=0.0, posinf=1e4, neginf=-1e4)
                )
                graph_attended = self.graph_ffn_norm(graph_attended + self.graph_ffn(graph_attended))
                pes_attended = self.pes_ffn_norm(pes_attended + self.pes_ffn(pes_attended))
                graph_attended = torch.nan_to_num(graph_attended, nan=0.0, posinf=1e4, neginf=-1e4)
                pes_attended = torch.nan_to_num(pes_attended, nan=0.0, posinf=1e4, neginf=-1e4)
            else:
                graph_attended = torch.nan_to_num(graph_tokens + graph_attended, nan=0.0, posinf=1e4, neginf=-1e4)
                pes_attended = torch.nan_to_num(pes_tokens + pes_attended, nan=0.0, posinf=1e4, neginf=-1e4)
            features.append(graph_attended.reshape(graph_attended.size(0), -1))
            features.append(pes_attended.reshape(pes_attended.size(0), -1))
            attn_mean = 0.5 * (
                graph_attn_weights.detach().mean() + pes_attn_weights.detach().mean()
            )

        if self.method in {"bilinear", "full"}:
            left = torch.cat((pes_tokens[:, 0, :], graph_tokens[:, 0, :]), dim=-1)
            right = torch.cat((pes_tokens[:, 1, :], graph_tokens[:, 1, :]), dim=-1)
            left = F.normalize(left, dim=-1, eps=FUSION_NORM_EPS)
            right = F.normalize(right, dim=-1, eps=FUSION_NORM_EPS)
            bilinear = self.bilinear(left, right)
            bilinear = torch.nan_to_num(bilinear, nan=0.0, posinf=1e4, neginf=-1e4)
            features.append(bilinear)
            bilinear_norm = bilinear.detach().norm(dim=-1).mean()

        pair_repr = torch.cat(features, dim=-1)
        pair_repr = torch.nan_to_num(pair_repr, nan=0.0, posinf=1e4, neginf=-1e4)
        # Switch A/B: inject per-pair structure features into the multi-method
        # classifier input (no-op when both switches off).
        pair_repr = self._append_pair_struct(pair_repr)
        # 1b probing hook: expose the fused pair representation (pre-classifier).
        # Behaviour-neutral reference store; read by export_pair_reprs during eval.
        self.last_pair_repr = pair_repr.detach()
        logits = self.classifier(pair_repr)
        stats = {
            "pair_fusion_gate_mean": float(gate_mean.item()),
            "pair_fusion_attn_mean": float(attn_mean.item()),
            "pair_fusion_bilinear_norm": float(bilinear_norm.item()),
        }
        return logits, stats


class CausalSymScorer(nn.Module):
    """Directly predict a SYMMETRIC causal adjacency from document node reps.

    Replaces the frozen-PES pairwise seeding of H0. The whole document is
    encoded once into node reps X_init; this head reads out an [N, N] adjacency
    in one shot. Symmetric by construction: the elementwise features (x_i*x_j,
    |x_i-x_j|) are invariant to swapping i/j, plus an explicit symmetrization --
    matching the symmetric gold incidence this codebase uses (no direction).
    """

    def __init__(self, dim, hidden=None, dropout=0.0):
        super().__init__()
        hidden = int(hidden) if hidden else dim
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        n = x.size(0)
        if n == 0:
            return x.new_zeros((0, 0))
        xi = x.unsqueeze(1).expand(n, n, -1)
        xj = x.unsqueeze(0).expand(n, n, -1)
        feat = torch.cat((xi * xj, (xi - xj).abs()), dim=-1)
        a = self.mlp(feat).squeeze(-1)
        return 0.5 * (a + a.transpose(0, 1))


class NCHM(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        # Resolve the backbone hidden dimension (768 base / 1024 large) and set
        # the module-wide `embedding_size` BEFORE any layer is constructed, so
        # the whole model (PES + HGNN + fusion heads) scales to the backbone.
        try:
            from transformers import AutoConfig
            _cfg = AutoConfig.from_pretrained(
                args.model_name, local_files_only=getattr(args, "local_files_only", True))
            _hidden = int(getattr(_cfg, "hidden_size", 768))
        except Exception:
            _hidden = int(getattr(args, "backbone_hidden_size", 768) or 768)
        _set_embedding_size(_hidden)
        # Three orthogonal mode axes. apply_mode_settings() (in parameter.py)
        # is expected to have run already and to have populated the derived
        # low-level switches; we read those directly here.
        self.use_hsl = bool(args.use_hsl)
        self.freeze_pes = args.freeze_pes
        self.query_freeze_warm_pes = bool(
            getattr(args, "query_freeze_warm_pes", False)
        )
        self.use_support_branch = bool(getattr(args, "use_support_branch", False))
        self.use_event_cross_modal_fusion = bool(getattr(args, "use_event_cross_modal_fusion", False))
        self.use_event_gated_additive = bool(getattr(args, "use_event_gated_additive", False))
        self.use_hierarchical_support_fusion = bool(getattr(args, "use_hierarchical_support_fusion", True))
        # Plain-graph ablation: replace hypergraph propagation with an ordinary
        # clique-expanded GCN in both the main causal encoder and the support
        # encoder. Forces the hypergraph LEDF operator off (it is hypergraph-only).
        self.graph_prop_mode = str(getattr(args, "graph_prop_mode", "hypergraph")).lower()
        self.use_plain_graph = (self.graph_prop_mode == "plain")
        self.use_hypergraph_ledf = bool(getattr(args, "use_hypergraph_ledf", True)) and not self.use_plain_graph
        self.use_dtps = bool(getattr(args, "use_dtps", True))
        self.support_graph_mode = str(getattr(args, "support_graph_mode", "dual")).lower()
        self.merge_support_to_main_graph = self.support_graph_mode == "merged"
        self.use_relation_gat = bool(getattr(args, "use_relation_gat", False))
        self.use_causal_conceptnet_rgat = (
            self.use_relation_gat
            and bool(getattr(args, "use_main_causal_relation_gat", True))
            and bool(getattr(args, "support_use_conceptnet", False))
            and bool(getattr(args, "conceptnet_causal_to_main", False))
        )
        self.last_dtps_alpha_mean = 1.0
        self.last_dtps_beta_mean = 0.0
        self.last_post_hsl_source_attention_mean = 1.0
        self.last_main_causal_rgat_relation_attention_mean = 0.0
        self.last_main_causal_rgat_relation_gate_mean = 0.0
        self.last_main_causal_rgat_outer_gate_mean = 0.0
        self.last_main_causal_rgat_active_edges = 0.0
        self.ignore_diag_in_inc_loss = args.ignore_diag_in_inc_loss
        self.use_gold_struct_supervision = bool(args.use_gold_struct_supervision)
        self.use_contrastive = float(args.lambda_cl) > 0
        # branch_mode=support_only routes the pair classifier through the support
        # branch only, zeroing the causal contribution at fusion time.
        self.use_support_branch_only = (getattr(args, "branch_mode", "main_only") == "support_only")
        if self.use_support_branch_only:
            self.use_contrastive = False
            self.use_gold_struct_supervision = False
        self.use_legacy_hgnn = (
            (not self.use_hsl)
            and (not self.use_support_branch)
            and (not self.use_hypergraph_ledf)
            and (not self.use_dtps)
            and (not bool(getattr(args, "support_use_conceptnet", False)))
            and (not bool(getattr(args, "conceptnet_causal_to_main", False)))
        )
        self.current_epoch = 0

        self.pes_model = PES(args)
        self.joint_from_pretrained = bool(getattr(args, "joint_from_pretrained", False))
        self.stage2_share_pes_encoder = bool(getattr(args, "stage2_share_pes_encoder", False))
        self.joint_share_encoder = (self.joint_from_pretrained or self.stage2_share_pes_encoder) and bool(
            getattr(args, "joint_share_encoder", False)
        )
        if self.freeze_pes:
            for param in self.pes_model.parameters():
                param.requires_grad = False

        if self.joint_share_encoder:
            if getattr(self.pes_model, "backend", "") != "roberta_mlm":
                raise ValueError("--joint_share_encoder requires --pes_backend roberta_mlm")
            if self.freeze_pes and not self.query_freeze_warm_pes:
                raise ValueError(
                    "--joint_share_encoder with --freeze_pes True is supported "
                    "only by --query_freeze_warm_pes"
                )
            # One RoBERTa-large, initialized once from the public pretrained
            # checkpoint, serves both pair prompts and event-node encoding.
            # The MLM head remains owned by PES; the inner encoder is shared.
            self.roberta_model1 = self.pes_model.roberta_model.roberta
        else:
            self.roberta_model1 = RobertaModel.from_pretrained(
                args.model_name,
                local_files_only=getattr(args, "local_files_only", True),
            )
        # Joint mode needs train() for HF gradient checkpointing, while the
        # detached full proposal is evaluated without stochastic drift. Disable
        # backbone dropout once so train/eval values agree; query-expert dropout
        # remains active as a separate regularizer.
        self.joint_backbone_dropout_disabled = self.joint_share_encoder
        if self.joint_backbone_dropout_disabled:
            for module in self.pes_model.modules():
                if isinstance(module, nn.Dropout):
                    module.p = 0.0
        for param in self.roberta_model1.parameters():
            param.requires_grad = not self.freeze_pes
        # Large backbones (1024-d) blow up the 3090 at stage-2 because the
        # trainable node encoder's activations + the HGNN/structure graph all
        # live on-GPU together. Gradient checkpointing on the node encoder
        # trades a little compute for a big activation-memory saving.
        if embedding_size >= 1024 or bool(getattr(args, "stage2_grad_checkpoint", False)):
            try:
                self.roberta_model1.gradient_checkpointing_enable()
            except Exception:
                pass

        if not self.freeze_pes and not self.joint_share_encoder:
            try:
                self.pes_model.roberta_model.roberta.gradient_checkpointing_enable()
            except Exception:
                pass

        if self.use_plain_graph:
            hgnn_cls = PlainGraphConv
        else:
            hgnn_cls = LegacyHypergraphConv if self.use_legacy_hgnn else HypergraphConv
        # Hypergraph structure-enhancement switches (schemes 2/3/4) are wired ONLY
        # to the dense main-causal HypergraphConv (HGNN1/HGNN2). Legacy/plain
        # operators and the support-branch conv keep their default-off behavior.
        hg_extra = {}
        if hgnn_cls is HypergraphConv:
            hg_extra = dict(
                edge_interaction=bool(getattr(args, "hg_edge_interaction", False)),  # --hg_edge_interaction
                sheaf=bool(getattr(args, "hg_sheaf", False)),                        # --hg_sheaf
                sheaf_hidden=int(getattr(args, "hg_sheaf_hidden", 64)),              # --hg_sheaf_hidden
                heterophily=bool(getattr(args, "hg_heterophily", False)),            # --hg_heterophily
            )
        self.HGNN1 = hgnn_cls(
            in_channels=embedding_size,
            out_channels=args.n_hid,
            use_attention=False,
            heads=args.n_head,
            concat=args.concat,
            negative_slope=0.2,
            dropout=args.drop_out,
            **hg_extra,
        )
        self.HGNN2 = hgnn_cls(
            in_channels=args.head_number * args.n_hid,
            out_channels=args.n_last,
            use_attention=False,
            heads=args.n_head,
            concat=args.concat,
            negative_slope=0.2,
            dropout=args.drop_out,
            **hg_extra,
        )
        graph_dim = args.head_number * args.n_last
        hidden_dim = args.head_number * args.n_hid
        # --eig_pair_nodes: projection building a pair node from its two endpoints.
        # Registered in build_optimizer alongside HGNN1/2 -- a module that is used
        # but never optimized silently runs as random weights (see the
        # graph_align_proj orphan bug), so any new module MUST be added there too.
        self.use_eig_pair_nodes = bool(getattr(args, 'eig_pair_nodes', False))
        self.eig_coref_edges = bool(getattr(args, 'eig_coref_edges', True))
        self._coref_cluster_map = None
        if self.use_eig_pair_nodes:
            self.eig_pair_proj = nn.Linear(2 * embedding_size, embedding_size)
        else:
            self.eig_pair_proj = None
        if self.graph_prop_mode == 'dhgnn':
            if DHGNNEncoder is None:
                raise ImportError("graph_prop_mode='dhgnn' requires dhgnn_dyn.py")
            self.dhgnn = DHGNNEncoder(
                in_dim=embedding_size, hid_dim=args.n_hid, out_dim=graph_dim,
                ks=int(getattr(args,'dhgnn_ks',8)), kn=int(getattr(args,'dhgnn_kn',8)),
                kc=int(getattr(args,'dhgnn_kc',8)), n_cluster=int(getattr(args,'dhgnn_n_cluster',8)),
                n_center=int(getattr(args,'dhgnn_n_center',1)),
                dropout=float(getattr(args,'drop_out',0.4)), seed=int(getattr(args,'seed',42)))
        else:
            self.dhgnn = None
        if self.graph_prop_mode == 'allset':
            if AllSetEncoder is None:
                raise ImportError("graph_prop_mode='allset' requires allset_dyn.py")
            self.allset = AllSetEncoder(
                in_dim=embedding_size, hid_dim=args.n_hid, out_dim=graph_dim,
                heads=int(getattr(args,'allset_heads',4)),
                dropout=float(getattr(args,'drop_out',0.4)))
        else:
            self.allset = None
        if self.graph_prop_mode in ('deepsets','hyperattn','tensor'):
            if HyperOpEncoder is None:
                raise ImportError(
                    "graph_prop_mode={!r} requires hyperops.py".format(
                        self.graph_prop_mode
                    )
                )
            self.hyperop = HyperOpEncoder(self.graph_prop_mode, in_dim=embedding_size,
                hid_dim=args.n_hid, out_dim=graph_dim,
                heads=int(getattr(args,'allset_heads',4)),
                dropout=float(getattr(args,'drop_out',0.4)))
        else:
            self.hyperop = None
        # ---- 2b: direction-role fusion projections (concat cause||effect -> orig dim) ----
        # Scheme 6 (--hg_hyperedge_quality): gate the main HGNN's hyperedge_weight
        # by PES pair confidence. No new parameters; off => hyperedge_weight None
        # => original propagation exactly.
        self.hg_hyperedge_quality = bool(getattr(args, "hg_hyperedge_quality", False))
        self.use_direction_roles = bool(getattr(args, "use_direction_roles", False))
        if self.use_direction_roles:
            self.role_proj1 = nn.Linear(2 * args.n_hid, args.n_hid)
            self.role_proj2 = nn.Linear(2 * args.n_last, args.n_last)
            nn.init.xavier_uniform_(self.role_proj1.weight); nn.init.zeros_(self.role_proj1.bias)
            nn.init.xavier_uniform_(self.role_proj2.weight); nn.init.zeros_(self.role_proj2.bias)
        else:
            self.role_proj1 = None
            self.role_proj2 = None
        # Keep the active pair classifier immediately after HGNN2, matching the
        # original NCHM initialization order when HSL/branch/fusion are off.
        self.pair_fusion = PairFusion(args, graph_dim=graph_dim, support_graph_dim=embedding_size)
        self.mlp = self.pair_fusion.legacy_mlp
        self.structure_learner = HypergraphStructureLearner(
            edge_input_dim=embedding_size,
            encoded_dim=args.head_number * args.n_last,
            hidden_dim=args.n_last,
            num_heads=args.sim_heads,
            use_hyperedge_sampling=args.use_hyperedge_sampling,
            use_incident_sampling=args.use_incident_sampling,
            use_delta_h=args.use_delta_h,
            similarity_mode=getattr(args, "structure_similarity", "cosine"),
            csc_gamma=getattr(args, "csc_gamma", 0.5),
        )
        self.use_direct_causal_graph = bool(getattr(args, "direct_causal_graph", False))
        # Switch A/B pair-classifier structure features.
        self.hg_pair_struct_feats = bool(getattr(args, "hg_pair_struct_feats", False))
        self.hg_direct_logit_feat = bool(getattr(args, "hg_direct_logit_feat", False))
        # Switch B reuses the CausalSymScorer discovery head (same creation as
        # --direct_causal_graph), so build it when either is on. When both are
        # off no scorer is created (None) and nothing changes.
        if self.use_direct_causal_graph or self.hg_direct_logit_feat:
            self.causal_scorer = CausalSymScorer(embedding_size, dropout=args.drop_out)
        else:
            self.causal_scorer = None
        self.main_ledf = DenseHypergraphLEDFConv(
            hidden_dim,
            graph_dim,
            hops=getattr(args, "ledf_hops", 2),
            fusion_layers=getattr(args, "ledf_layers", 2),
            fusion_hidden=getattr(args, "ledf_hidden", None),
            dropout=args.drop_out,
        )
        self.use_source_density_module = bool(getattr(args, "use_source_density_module", False))
        self.use_post_hsl_source_attention = bool(getattr(args, "use_post_hsl_source_attention", False))
        self.source_name_to_id = {
            source_name: source_id for source_id, source_name in enumerate(SOURCE_DENSITY_TYPES)
        }
        if self.use_source_density_module:
            self.source_density_module = SourceDensityModule(SOURCE_DENSITY_TYPES)
        else:
            self.source_density_module = None
        if self.use_post_hsl_source_attention:
            self.post_hsl_source_attention = PostHSLSourceAttention(
                embedding_size,
                SOURCE_DENSITY_TYPES,
                dropout=args.drop_out,
            )
        else:
            self.post_hsl_source_attention = None
        if self.use_causal_conceptnet_rgat:
            self.main_causal_relation_gat = SupportEdgeEncoder(
                embedding_size,
                args.drop_out,
                CAUSAL_CONCEPTNET_RELATION_TYPES,
                args=args,
            )
            self.main_causal_relation_gate = nn.Linear(embedding_size * 2, 1)
            nn.init.zeros_(self.main_causal_relation_gate.weight)
            nn.init.constant_(self.main_causal_relation_gate.bias, -4.0)
        else:
            self.main_causal_relation_gat = None
            self.main_causal_relation_gate = None
        dtps_hidden = max(graph_dim // 2, 1)
        self.dtps_hidden = nn.Linear(graph_dim, dtps_hidden)
        self.dtps_score = nn.Linear(dtps_hidden, 1)
        self.dtps_initial_proj = nn.Linear(embedding_size, graph_dim, bias=False)
        attention_heads = max(int(getattr(args, "fusion_attention_heads", 4)), 1)
        if embedding_size % attention_heads != 0:
            attention_heads = 1
        self.causal_to_event = nn.Linear(graph_dim, embedding_size)
        self.event_cross_attn = StableCrossAttention(embedding_size, attention_heads)
        self.event_support_gate = nn.Linear(embedding_size * 2, embedding_size)
        self.event_fusion_norm = nn.LayerNorm(embedding_size)
        # Per-dim gated additive: g_c(X,c) and g_s(X,s) produce element-wise sigmoid
        # gates so the semantic branch can amplify dimensions where it is informative
        # without being held back by a global scalar weight.
        if self.use_event_gated_additive:
            self.event_causal_dim_gate = nn.Linear(embedding_size * 2, embedding_size)
            self.event_support_dim_gate = nn.Linear(embedding_size * 2, embedding_size)
        # cross_modal: post-attention FFN block so the fused representation has
        # at least one nonlinear refinement step (standard transformer recipe).
        if self.use_event_cross_modal_fusion:
            self.event_cross_modal_ffn = nn.Sequential(
                nn.Linear(embedding_size, embedding_size * 2),
                nn.GELU(),
                nn.Dropout(args.drop_out),
                nn.Linear(embedding_size * 2, embedding_size),
            )
            self.event_cross_modal_ffn_norm = nn.LayerNorm(embedding_size)
        self.hier_support_proj = nn.Linear(embedding_size, hidden_dim)
        self.hier_support_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.hier_support_norm = nn.LayerNorm(hidden_dim)
        if self.use_support_branch:
            self.support_branch = SupportBranch(args)
            self.event_pair_mlp = self.pair_fusion.legacy_support_mlp
            # Dual-head MoE gate: per-pair scalar in [0,1] that picks how much
            # weight to give the causal head vs the support head. Trained from
            # the PES pair representation [h_i || h_j] (2 * embedding_size).
            self.dual_head_gate = nn.Sequential(
                nn.Linear(2 * embedding_size, embedding_size),
                nn.ReLU(),
                nn.Dropout(args.drop_out),
                nn.Linear(embedding_size, 1),
            )
            self.last_dual_head_alpha_mean = 0.5
        else:
            self.support_branch = None
            self.event_pair_mlp = None
            self.dual_head_gate = None
            self.last_dual_head_alpha_mean = 0.0
        self.use_dual_head = bool(getattr(args, "use_dual_head", True))

        self.query_expert_enabled = bool(
            getattr(args, "query_expert_framework", False)
        )
        if self.query_expert_enabled:
            self.query_experts = QueryExpertFramework(
                node_dim=embedding_size,
                pair_repr_dim=2 * embedding_size,
                hidden_dim=int(getattr(args, "query_expert_hidden_dim", 128)),
                seal_hops=int(getattr(args, "query_seal_hops", 2)),
                seal_layers=int(getattr(args, "query_seal_layers", 3)),
                seal_threshold=float(getattr(args, "query_seal_threshold", 0.5)),
                dropout=float(getattr(args, "query_expert_dropout", args.drop_out)),
                gate_mode=str(getattr(args, "query_gate_mode", "moe")),
                gate_base_bias=float(getattr(args, "query_gate_base_bias", 0.0)),
                gate_detach_margins=bool(
                    getattr(args, "query_gate_detach_margins", True)
                ),
                require_structural_support=bool(
                    getattr(args, "query_require_structural_support", True)
                ),
                gate_structural_features=bool(
                    getattr(args, "query_gate_structural_features", True)
                ),
                use_transfer=bool(getattr(args, "query_use_transfer", True)),
                transfer_allow_cross_sentence_donors=bool(
                    getattr(args, "query_transfer_allow_cross_donors", False)
                ),
                transfer_require_donor_beats_query=bool(
                    getattr(args, "query_transfer_require_donor_beats_query", False)
                ),
                use_seal=bool(getattr(args, "query_use_seal", True)),
                use_aux=bool(getattr(args, "query_use_aux", True)),
                aux_variant=str(getattr(args, "query_aux_variant", "simplified")),
                aux_use_llm_causal=bool(
                    getattr(args, "query_aux_use_llm_causal", True)
                    and getattr(args, "hg_llm_causal_edges", False)
                ),
                aux_use_conceptnet_causal=bool(
                    getattr(args, "query_aux_use_conceptnet_causal", True)
                    and getattr(args, "support_use_conceptnet", False)
                ),
                aux_conceptnet_threshold=float(
                    getattr(
                        args,
                        "query_aux_conceptnet_threshold",
                        getattr(args, "conceptnet_causal_threshold", 0.25),
                    )
                ),
                aux_llm_threshold=float(
                    getattr(args, "query_aux_llm_threshold", 0.5)
                ),
                aux_llm_weight=float(
                    getattr(args, "hg_llm_causal_weight", 0.7)
                ),
                aux_use_sentence=bool(
                    getattr(args, "support_use_sentence_hyperedges", True)
                ),
                aux_use_coref=bool(
                    getattr(args, "support_use_coref_hyperedges", True)
                ),
                aux_use_participant=bool(
                    getattr(args, "support_use_participant_hyperedges", True)
                ),
                aux_use_dependency=bool(
                    getattr(args, "support_use_dependency_hyperedges", True)
                ),
                aux_use_semantic=bool(
                    getattr(args, "support_use_semantic_support", True)
                ),
                aux_use_llm_semantic=bool(
                    getattr(args, "hg_llm_semantic_support", False)
                    or getattr(args, "support_use_llm_semantic", False)
                ),
                aux_use_conceptnet_semantic=bool(
                    getattr(args, "support_use_conceptnet", False)
                ),
                aux_semantic_threshold=float(
                    getattr(args, "support_semantic_threshold", 0.55)
                ),
                aux_semantic_topk=int(
                    getattr(args, "support_semantic_topk", 3)
                ),
                aux_llm_semantic_threshold=float(
                    getattr(args, "llm_semantic_threshold", 0.30)
                ),
                aux_conceptnet_semantic_threshold=float(
                    getattr(args, "conceptnet_semantic_threshold", 0.35)
                ),
            )
        else:
            self.query_experts = None

        # SCD (C1) semantic deconfounding: subtract a LEARNED share of the pair's
        # topical baseline (mean frozen-PES prob over its semantic-neighborhood
        # candidate pairs) from the causal margin. scd_scale is zero-initialized
        # => training starts EXACTLY at the baseline model; params exist only
        # when the flag is on so the baseline state_dict is unchanged otherwise.
        self.scd_gate = None
        self.scd_scale = None
        if bool(getattr(args, "scd_bias_subtract", False)):
            self.scd_gate = nn.Linear(3, 1)
            self.scd_scale = nn.Parameter(torch.zeros(1))
        self.last_scd_delta_mean = 0.0
        self.last_scd_b_mean = 0.0
        self.last_scd_c2_weight_mean = 1.0

        # Scheme 乙: trainable residual adapter over the frozen PES pair_repr
        # (2*embedding_size). Last linear is zero-initialized so the adapter
        # starts as an exact identity (residual), keeping the first-step
        # behaviour identical to the no-adapter run.
        self.pes_repr_adapter = None
        if bool(getattr(args, "use_pes_adapter", False)):
            adapter_in = 2 * embedding_size
            adapter_hidden = int(getattr(args, "pes_adapter_hidden", embedding_size))
            adapter_dropout = float(getattr(args, "pes_adapter_dropout", -1.0))
            if adapter_dropout < 0.0:
                adapter_dropout = float(getattr(args, "drop_out", 0.1))
            last_linear = nn.Linear(adapter_hidden, adapter_in)
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)
            self.pes_repr_adapter = nn.Sequential(
                nn.LayerNorm(adapter_in),
                nn.Linear(adapter_in, adapter_hidden),
                nn.GELU(),
                nn.Dropout(adapter_dropout),
                last_linear,
            )

    @staticmethod
    def _query_legacy_stats(support_stats):
        """Full legacy stats contract for the query-mode early return."""
        stats = {
            "pair_fusion_method_id": 0.0,
            "pair_fusion_gate_mean": 0.0,
            "pair_fusion_attn_mean": 0.0,
            "pair_fusion_bilinear_norm": 0.0,
            "dtps_alpha_mean": 1.0,
            "dual_head_alpha_mean": 0.0,
            "dtps_beta_mean": 0.0,
            "conceptnet_causal_prior_edges": 0.0,
            "merged_support_prior_edges": 0.0,
            "coord_cosine": 0.0,
            "pes_graph_align_coverage": 0.0,
            "source_density_loss": 0.0,
            "source_density_pred_mean": 0.0,
            "source_density_obs_mean": 0.0,
            "stage2_pair_weight_mean": 1.0,
            "stage2_pair_weight_max": 1.0,
            "stage2_pair_keep_ratio": 1.0,
            "stage2_hard_neg_kept": 0.0,
            "stage2_hard_neg_total": 0.0,
            "stage2_pes_residual_mean": 0.0,
            "stage2_pes_uncertainty_mean": 0.0,
            "stage2_pes_focus_scale": 1.0,
            "stage2_residual_boost_alpha": 0.0,
            "stage2_residual_correction_abs": 0.0,
            "stage2_residual_target_loss": 0.0,
            "stage2_rdrop_loss": 0.0,
            "stage2_main_dropedge_actual": 0.0,
            "stage2_support_dropedge_rate": float(
                support_stats.get("stage2_support_dropedge_rate", 0.0)
            ),
            "post_hsl_source_attention_mean": 1.0,
            "main_causal_rgat_relation_attention_mean": 0.0,
            "main_causal_rgat_relation_gate_mean": 0.0,
            "main_causal_rgat_outer_gate_mean": 0.0,
            "main_causal_rgat_active_edges": 0.0,
            "mean_edge_keep": 0.0,
            "mean_inc_keep": 0.0,
            "delta_ratio": 0.0,
            "avg_h0_edge_size": 0.0,
            "avg_hhat_edge_size": 0.0,
            "avg_hstar_edge_size": 0.0,
            "inc_precision": 0.0,
            "inc_recall": 0.0,
            "inc_f1": 0.0,
            "hhat_h0_change_ratio": 0.0,
            "inc_prob_mean": 0.0,
            "inc_prob_pos_mean": 0.0,
            "inc_prob_neg_mean": 0.0,
            "inc_pos_weight": 1.0,
            "incident_active": 0.0,
            "delta_active": 0.0,
            "scd_delta_mean": 0.0,
            "scd_b_mean": 0.0,
            "scd_c2_weight_mean": 1.0,
        }
        for key in (
            "support_sentence_hyperedges",
            "support_coref_hyperedges",
            "support_participant_hyperedges",
            "support_dependency_hyperedges",
            "support_semantic_hyperedges",
            "support_conceptnet_semantic_hyperedges",
            "support_semantic_edges",
            "support_conceptnet_semantic_edges",
            "support_active_nodes",
            "support_mean_edge_keep",
            "support_mean_inc_keep",
            "support_delta_ratio",
            "support_incident_active",
            "support_delta_active",
            "support_dynamic_type_weight_mean",
            "support_rgat_relation_attention_mean",
            "support_rgat_relation_gate_mean",
        ):
            stats[key] = float(support_stats.get(key, 0.0))
        return stats

    def _forward_query_expert_mode(
        self,
        X_init,
        support_repr,
        support_stats,
        pes_outputs,
        event_id,
        node_id_map,
        mapped_pairs,
        support_metadata,
        label,
    ):
        if not isinstance(support_metadata, dict) or "sentence_ids" not in support_metadata:
            raise RuntimeError(
                "Query experts require event sentence_ids. Rebuild the stage-2 "
                "entry cache with --query_expert_framework True."
            )
        # See QueryExpertFramework.forward: keeps the 1/k weights, drops the
        # expert margins, so the mixture is base_margin / k.
        self.query_experts.shrink_only = bool(
            getattr(self.args, "query_shrink_only", False)
        )
        query = self.query_experts(
            node_features=X_init,
            # Each typed relation propagates from the clean event representation.
            # Feeding the mixed support branch here leaks every relation into
            # every typed channel and defeats relation-level isolation.
            support_features=X_init,
            base_logits=pes_outputs["pair_logits"],
            pair_probs=pes_outputs["pair_probs"],
            pair_repr=pes_outputs["pair_repr"],
            event_id=event_id,
            mention_to_concept=node_id_map,
            coref_cluster_map=getattr(self, "_coref_cluster_map", None),
            sentence_ids=support_metadata["sentence_ids"],
            mapped_pairs=mapped_pairs,
            support_metadata=support_metadata,
            labels=label,
        )
        logits = query["logits"]
        zero = logits.sum() * 0.0
        loss_pair = zero
        if label is not None:
            loss_pair = pair_classification_loss(
                logits,
                label,
                label_smoothing=float(getattr(self.args, "label_smoothing", 0.0)),
                focal_gamma=float(getattr(self.args, "focal_gamma", 0.0)),
                focal_alpha=float(getattr(self.args, "focal_alpha", -1.0)),
                logit_adjust=getattr(self, "_logit_adjust_vec", None),
            )
        query_aux_weight = float(
            getattr(self.args, "lambda_query_expert_aux", 0.2)
        )
        query_gate_kl_weight = float(
            getattr(self.args, "lambda_query_gate_kl", 0.0)
        )
        loss_total = (
            loss_pair
            + query_aux_weight * query["expert_aux_loss"]
            + query_gate_kl_weight * query["gate_kl_loss"]
        )
        stats = self._query_legacy_stats(support_stats)
        stats.update(query["stats"])
        stats["query_expert_aux_loss"] = float(
            query["expert_aux_loss"].detach().item()
        )
        stats["query_gate_kl_loss"] = float(
            query["gate_kl_loss"].detach().item()
        )
        stats["joint_live_pairs"] = float(
            getattr(self, "last_joint_live_pairs", 0)
        )
        stats["joint_total_pairs"] = float(
            getattr(self, "last_joint_total_pairs", logits.size(0))
        )
        stats["joint_live_pair_fraction"] = stats["joint_live_pairs"] / max(
            stats["joint_total_pairs"], 1.0
        )
        stats["joint_proposer_gradient_scale"] = float(
            getattr(self, "last_joint_gradient_scale", 1.0)
        )
        # PairFusion is bypassed in query-expert mode.  Keep its diagnostic hook
        # clear: expert margins are four scalar decisions, not an event-pair
        # representation and must never be exported as one.
        self.pair_fusion.last_pair_repr = None
        return {
            "logits": logits,
            # The comparable representation for PES-only and query-expert arms
            # is the same [h_e1; h_e2] span representation produced by PES.
            "pair_repr_pes": pes_outputs["pair_repr"],
            "expert_margins": query["expert_margins"],
            "expert_valid": query["expert_valid"],
            "gate_weights": query["gate_weights"],
            "expert_diagnostics": query.get("expert_diagnostics"),
            "expert_names": ("base", "transfer", "seal", "aux"),
            "loss_total": loss_total,
            "loss_pair": loss_pair,
            "loss_edge": zero,
            "loss_inc": zero,
            "loss_cl": zero,
            "loss_coord": zero,
            "loss_pes_graph_align": zero,
            "loss_source_density": zero,
            "stats": stats,
        }

    def load_pes_state_dict(self, state_dict):
        """Load pretrained PES weights into the frozen PES module."""
        self.pes_model.load_pes_checkpoint(state_dict)

    def init_node_encoder_from_pes(self, checkpoint):
        """--node_encoder_from_pes: warm-start the GRAPH branch's sentence encoder
        from the fine-tuned PES weights instead of stock RoBERTa.

        Both the original NCHM and this codebase load the PES checkpoint ONLY into
        the PES module; ``roberta_model1`` -- which encodes every event node the
        graph propagates -- stays at stock pretrained weights and has therefore
        never seen the ECI task. That is one half of why the graph branch cannot
        compete with PES inside the classifier (the other half being that it
        encodes each event in isolation, with no access to its partner).

        Two mismatches make a naive ``load_state_dict(strict=False)`` a silent
        no-op, so both are handled and the result is verified:
          * PES is a RobertaForMaskedLM => keys are ``roberta.*`` / ``lm_head.*``,
            while the node encoder is a RobertaModel wanting bare ``encoder.*``;
          * PES was resized to ``vocab_size`` (extra marker tokens), the node
            encoder never was.
        """
        sd = checkpoint.get("roberta_model") if isinstance(checkpoint, dict) else None
        if sd is None:
            print("[NODEENC] WARN checkpoint carries no 'roberta_model'; node encoder left at stock weights",
                  flush=True)
            return False
        enc = {k[len("roberta."):]: v for k, v in sd.items() if k.startswith("roberta.")}
        if not enc:
            print("[NODEENC] WARN no 'roberta.*' keys in checkpoint; node encoder left at stock weights",
                  flush=True)
            return False
        emb_key = "embeddings.word_embeddings.weight"
        if emb_key in enc:
            cur = int(self.roberta_model1.get_input_embeddings().weight.size(0))
            new = int(enc[emb_key].size(0))
            if new != cur:
                self.roberta_model1.resize_token_embeddings(new)
        probe = "encoder.layer.0.attention.self.query.weight"
        before = self.roberta_model1.state_dict()[probe].detach().clone()
        missing, unexpected = self.roberta_model1.load_state_dict(enc, strict=False)
        after = self.roberta_model1.state_dict()[probe]
        delta = float((after - before).abs().max())
        # `pooler.*` is expected to be missing: RobertaForMaskedLM builds its inner
        # RobertaModel with add_pooling_layer=False, and we never read the pooler.
        miss = [m for m in missing if not m.startswith("pooler.")]
        print("[NODEENC] loaded PES encoder into node encoder: %d tensors, "
              "missing(non-pooler)=%d unexpected=%d, |delta| on %s = %.4e"
              % (len(enc), len(miss), len(unexpected), probe, delta), flush=True)
        if delta == 0.0:
            print("[NODEENC] WARN weights did NOT change -- treat as a silent no-op, do not trust results",
                  flush=True)
        return delta > 0.0

    def run_frozen_pes_live(self, event_arg, event_mask, mask_indices, event_e):
        """Recompute frozen PES in train mode, chunked to keep RoBERTa memory bounded."""
        total_pairs = int(event_arg.size(0))
        chunk_size = max(int(getattr(self.args, "pes_chunk_size", 32)), 1)
        if total_pairs <= chunk_size:
            with torch.no_grad():
                return self.pes_model(
                    event_arg,
                    event_mask,
                    mask_indices,
                    batch_size=total_pairs,
                    batch_event=event_e,
                    return_features=True,
                    dual_pass_features=True,
                )

        chunk_outputs = {'pair_logits': [], 'pair_probs': [], 'pair_repr': []}
        with torch.no_grad():
            for start_idx in range(0, total_pairs, chunk_size):
                end_idx = min(start_idx + chunk_size, total_pairs)
                outputs = self.pes_model(
                    event_arg[start_idx:end_idx],
                    event_mask[start_idx:end_idx],
                    mask_indices[start_idx:end_idx],
                    batch_size=end_idx - start_idx,
                    batch_event=event_e[start_idx:end_idx],
                    return_features=True,
                    dual_pass_features=True,
                )
                for key in chunk_outputs:
                    chunk_outputs[key].append(outputs[key])
        return {key: torch.cat(value, dim=0) for key, value in chunk_outputs.items()}

    def _run_pes_chunks_with_optional_index(
        self, event_arg, event_mask, mask_indices, event_e, pair_index=None
    ):
        """Run live PES in bounded microbatches while preserving autograd."""
        if pair_index is not None:
            pair_index = pair_index.to(device=event_arg.device, dtype=torch.long)
            event_arg = event_arg.index_select(0, pair_index)
            event_mask = event_mask.index_select(0, pair_index)
            mask_indices = mask_indices.index_select(0, pair_index)
            event_e = event_e.index_select(0, pair_index)
        total_pairs = int(event_arg.size(0))
        chunk_size = max(
            int(getattr(self.args, "joint_pes_chunk_size", 16)), 1
        )
        chunk_outputs = {"pair_logits": [], "pair_probs": [], "pair_repr": []}
        for start_idx in range(0, total_pairs, chunk_size):
            end_idx = min(start_idx + chunk_size, total_pairs)
            outputs = self.pes_model(
                event_arg[start_idx:end_idx],
                event_mask[start_idx:end_idx],
                mask_indices[start_idx:end_idx],
                batch_size=end_idx - start_idx,
                batch_event=event_e[start_idx:end_idx],
                return_features=True,
            )
            for key in chunk_outputs:
                chunk_outputs[key].append(outputs[key])
        return {
            key: torch.cat(value, dim=0)
            for key, value in chunk_outputs.items()
        }

    def run_joint_pes(self, event_arg, event_mask, mask_indices, event_e):
        """Memory-bounded one-stage proposer update.

        A detached, chunked proposal pass covers every document pair and builds
        the graph for the current model state. A random label-independent
        subset is recomputed with autograd, so the shared proposer receives
        stochastic unbiased pair coverage across epochs without retaining
        RoBERTa activations for documents containing >1000 candidate pairs.
        """
        total_pairs = int(event_arg.size(0))
        live_budget = max(
            int(getattr(self.args, "joint_live_pair_budget", 32)), 1
        )
        if not self.training:
            with torch.no_grad():
                outputs = self._run_pes_chunks_with_optional_index(
                    event_arg, event_mask, mask_indices, event_e
                )
            self.last_joint_live_pairs = 0
            self.last_joint_total_pairs = total_pairs
            self.last_joint_gradient_scale = 1.0
            return outputs

        was_training = self.pes_model.training
        self.pes_model.eval()
        with torch.no_grad():
            proposal = self._run_pes_chunks_with_optional_index(
                event_arg, event_mask, mask_indices, event_e
            )
        self.pes_model.train(was_training)
        if total_pairs <= live_budget:
            live_index = torch.arange(total_pairs, device=event_arg.device)
        else:
            live_index = torch.randperm(
                total_pairs, device=event_arg.device
            )[:live_budget]
            live_index = torch.sort(live_index).values
        # train() keeps HF gradient checkpointing active. Backbone dropout was
        # fixed to zero at initialization, so this differentiable recomputation
        # has the same forward distribution as the eval/no-grad proposal.
        live = self._run_pes_chunks_with_optional_index(
            event_arg, event_mask, mask_indices, event_e, pair_index=live_index
        )
        gradient_scale = float(total_pairs) / float(live_index.numel())
        merged = {}
        for key in ("pair_logits", "pair_probs", "pair_repr"):
            merged_value = proposal[key].clone()
            # Forward value stays exactly the all-pair proposal. The zero-valued
            # live term is only a P/B-scaled gradient bridge into the proposer;
            # query-expert parameters remain under the ordinary all-pair mean.
            live_value = live[key]
            proposal_value = proposal[key].index_select(0, live_index)
            live_bridge = proposal_value + gradient_scale * (
                live_value - live_value.detach()
            )
            merged_value.index_copy_(0, live_index, live_bridge)
            merged[key] = merged_value
        self.last_joint_live_pairs = int(live_index.numel())
        self.last_joint_total_pairs = total_pairs
        self.last_joint_gradient_scale = gradient_scale
        return merged

    def set_training_epoch(self, epoch):
        """Record the current epoch for coarse-to-fine structure scheduling."""
        self.current_epoch = int(epoch)
        setattr(self.args, "current_epoch", self.current_epoch)

    def get_structure_schedule(self):
        """Return epoch-aware structure-module switches for the current run."""
        warmup_epochs = max(int(getattr(self.args, "coarse_warmup_epochs", 0)), 0)
        use_coarse_warmup = self.use_hsl and self.args.use_hyperedge_sampling and warmup_epochs > 0
        warmup_done = (not use_coarse_warmup) or self.current_epoch >= warmup_epochs
        # Delta gets its OWN, later warmup. delta_H adds edges via the
        # L_inc-supervised incident gate, which is noisy in early epochs (the
        # gate is not yet trained). Holding delta off until epoch
        # >= delta_warmup_epochs keeps early epochs == no-delta (== HI level), so
        # the delta can only help or tie later-epoch dev-selection rather than
        # destabilize the early-epoch dev peak that single-model selection lands
        # on (the f2 failure mode). 0 = original behavior (delta at warmup_done).
        delta_warmup = max(int(getattr(self.args, "delta_warmup_epochs", 0)), 0)
        delta_warmup_done = warmup_done and (self.current_epoch >= delta_warmup)
        return {
            "hyperedge_active": self.use_hsl and self.args.use_hyperedge_sampling,
            "incident_active": self.use_hsl and self.args.use_incident_sampling and warmup_done,
            "delta_active": self.use_hsl and self.args.use_delta_h and delta_warmup_done,
            "warmup_done": warmup_done,
        }

    @staticmethod
    def build_pair_matrices(pair_scores, pair_labels, pair_index, node_id_map, num_nodes):
        """Build dense pair score and gold matrices on document nodes.

        Args:
            pair_scores (torch.Tensor): Pair positive scores [P].
            pair_labels (torch.Tensor or None): Binary pair labels [P].
            pair_index (torch.Tensor): Original event index pairs [P, 2].
            node_id_map (torch.Tensor): Original-event to merged-node ids [E].
            num_nodes (int): Number of merged document nodes.

        Returns:
            tuple: score_matrix [N, N], label_matrix [N, N] or None, mapped_pairs [P, 2]
        """
        score_matrix = pair_scores.new_zeros((num_nodes, num_nodes))
        label_matrix = None
        if pair_labels is not None:
            label_matrix = pair_scores.new_zeros((num_nodes, num_nodes))

        mapped_pairs = torch.stack(
            (
                node_id_map[pair_index[:, 0].long()],
                node_id_map[pair_index[:, 1].long()],
            ),
            dim=-1,
        )

        for idx in range(mapped_pairs.size(0)):
            left = int(mapped_pairs[idx, 0].item())
            right = int(mapped_pairs[idx, 1].item())
            if left == right:
                continue
            score = pair_scores[idx]
            score_matrix[left, right] = torch.maximum(score_matrix[left, right], score)
            score_matrix[right, left] = torch.maximum(score_matrix[right, left], score)
            if label_matrix is not None:
                label_value = pair_labels[idx].to(dtype=label_matrix.dtype)
                label_matrix[left, right] = torch.maximum(label_matrix[left, right], label_value)
                label_matrix[right, left] = torch.maximum(label_matrix[right, left], label_value)
        return score_matrix, label_matrix, mapped_pairs

    @staticmethod
    def dense_incidence_to_hyperedge_index(incidence):
        """Convert a dense incidence matrix into sparse hyperedge_index format.

        Args:
            incidence (torch.Tensor): Dense incidence matrix [N, N].

        Returns:
            torch.Tensor: Sparse hyperedge index [2, nnz].
        """
        nonzero = torch.nonzero(incidence > MIN_INCIDENCE, as_tuple=False)
        if nonzero.numel() == 0:
            return torch.empty((2, 0), dtype=torch.long, device=incidence.device)
        return nonzero.transpose(0, 1).long()

    @staticmethod
    def build_legacy_incidence(event_id, node_id_map, pair_active, num_nodes, dtype, device):
        """Build the original NCHM anchored hyperedge incidence.

        Columns are anchored by merged event/coreference node id. Singleton
        anchors without an active causal partner remain empty; multi-mention
        anchors keep the original coreference self column behavior.
        """
        incidence = torch.zeros((num_nodes, num_nodes), dtype=dtype, device=device)
        if num_nodes <= 0 or event_id.numel() == 0:
            return incidence

        event_id = event_id.long()
        node_id_map = node_id_map.long()
        pair_active = pair_active.to(device=event_id.device, dtype=torch.bool)

        for anchor in range(num_nodes):
            members = torch.nonzero(node_id_map == anchor, as_tuple=False).view(-1)
            if members.numel() == 0:
                continue

            has_hyperedge = members.numel() > 1
            if has_hyperedge:
                incidence[anchor, anchor] = 1.0

            for member in members:
                positions = torch.nonzero(event_id == member, as_tuple=False)
                if positions.numel() == 0:
                    continue
                for position in positions:
                    pair_idx = int(position[0].item())
                    if not bool(pair_active[pair_idx].item()):
                        continue
                    if not has_hyperedge:
                        incidence[anchor, anchor] = 1.0
                        has_hyperedge = True
                    other_side = 1 - int(position[1].item())
                    other_event = int(event_id[pair_idx, other_side].item())
                    if other_event < 0 or other_event >= node_id_map.numel():
                        continue
                    other_node = int(node_id_map[other_event].item())
                    if 0 <= other_node < num_nodes:
                        incidence[other_node, anchor] = 1.0
        return incidence

    @staticmethod
    def apply_train_dense_dropedge(incidence, rate, training):
        rate = max(float(rate), 0.0)
        rate = min(rate, 1.0)
        if (not training) or rate <= 0.0 or incidence.numel() == 0:
            return incidence, 0.0
        eye = torch.eye(incidence.size(0), incidence.size(1), device=incidence.device, dtype=torch.bool)
        active = incidence > MIN_INCIDENCE
        drop_candidates = active & ~eye
        if not bool(drop_candidates.any().item()):
            return incidence, 0.0
        keep = torch.ones_like(incidence)
        random_keep = (torch.rand_like(incidence) >= rate).to(dtype=incidence.dtype)
        keep = torch.where(drop_candidates, random_keep, keep)
        dropped = incidence * keep

        # Preserve each originally active anchor column with at least its diagonal
        # entry when available, so DropEdge regularizes connectivity without
        # turning a whole hyperedge into an empty column.
        active_cols = torch.nonzero(active.any(dim=0), as_tuple=False).view(-1)
        for col in active_cols:
            col_idx = int(col.item())
            if not bool((dropped[:, col_idx] > MIN_INCIDENCE).any().item()) and col_idx < dropped.size(0):
                dropped[col_idx, col_idx] = incidence.new_tensor(1.0)
        actual_drop = ((active & (dropped <= MIN_INCIDENCE)).float().sum() / active.float().sum().clamp_min(1.0)).item()
        return dropped, float(actual_drop)

    @staticmethod
    def merge_discrete_features(event_features, node_id_map, num_nodes):
        if not event_features:
            return None
        merged = [set() for _ in range(num_nodes)]
        node_id_map = node_id_map.long()
        for event_idx, features in enumerate(event_features):
            if event_idx >= node_id_map.numel():
                break
            node_idx = int(node_id_map[event_idx].item())
            if 0 <= node_idx < num_nodes:
                merged[node_idx].update(str(feature) for feature in features)
        return [frozenset(features) for features in merged]

    @staticmethod
    def merge_event_similarity(event_similarity, node_id_map, num_nodes, device, dtype):
        if event_similarity is None:
            return None
        event_similarity = torch.tensor(event_similarity, device=device, dtype=dtype)
        if event_similarity.numel() == 0:
            return None
        node_similarity = torch.zeros((num_nodes, num_nodes), device=device, dtype=dtype)
        node_id_map = node_id_map.long()
        max_events = min(int(event_similarity.size(0)), int(node_id_map.numel()))
        for left_event in range(max_events):
            left_node = int(node_id_map[left_event].item())
            if left_node < 0 or left_node >= num_nodes:
                continue
            for right_event in range(max_events):
                right_node = int(node_id_map[right_event].item())
                if right_node < 0 or right_node >= num_nodes or left_node == right_node:
                    continue
                node_similarity[left_node, right_node] = torch.maximum(
                    node_similarity[left_node, right_node],
                    event_similarity[left_event, right_event],
                )
        return node_similarity

    def build_conceptnet_causal_incidence(self, H0, support_metadata, node_id_map):
        if (
            not bool(getattr(self.args, "support_use_conceptnet", False))
            or not bool(getattr(self.args, "conceptnet_causal_to_main", True))
            or not isinstance(support_metadata, dict)
        ):
            return H0, 0.0
        causal_similarity = NCHM.merge_event_similarity(
            support_metadata.get("conceptnet_causal_similarity"),
            node_id_map,
            H0.size(0),
            H0.device,
            H0.dtype,
        )
        if causal_similarity is None:
            return H0, 0.0
        causal_similarity = torch.nan_to_num(causal_similarity, nan=0.0, posinf=1.0, neginf=0.0)
        causal_similarity = causal_similarity.clone()
        causal_similarity.fill_diagonal_(0.0)
        threshold = float(getattr(self.args, "conceptnet_causal_threshold", 0.25))
        topk = max(int(getattr(self.args, "conceptnet_causal_topk", getattr(self.args, "conceptnet_topk", 3))), 1)
        H_aug = H0.clone()
        added = 0
        for anchor_idx in range(int(H0.size(0))):
            candidates = torch.nonzero(causal_similarity[anchor_idx] >= threshold, as_tuple=False).view(-1)
            if candidates.numel() == 0:
                continue
            scores = causal_similarity[anchor_idx, candidates]
            selected = candidates[torch.argsort(scores, descending=True)][:topk]
            if selected.numel() == 0:
                continue
            if H_aug[anchor_idx, anchor_idx] <= MIN_INCIDENCE:
                H_aug[anchor_idx, anchor_idx] = 1.0
                added += 1
            for neighbor in selected:
                neighbor_idx = int(neighbor.item())
                if neighbor_idx == anchor_idx:
                    continue
                if H_aug[neighbor_idx, anchor_idx] <= MIN_INCIDENCE:
                    H_aug[neighbor_idx, anchor_idx] = 1.0
                    added += 1
        return H_aug, float(added)

    def build_conceptnet_semantic_to_main_incidence(self, H0, support_metadata, node_id_map):
        """Inject ConceptNet SEMANTIC edges into the MAIN causal hypergraph H0.

        Asymmetric-knowledge-routing ablation (paper claim 3): mirror
        build_conceptnet_causal_incidence exactly (same anchor/topk injection,
        same default semantic threshold 0.35 used in the support pathway) but
        read conceptnet_semantic_similarity. Same knowledge, causal structural
        position; tests whether injecting semantic relations into the causal
        pathway hurts (structural position decides knowledge utility).
        """
        if (
            not bool(getattr(self.args, "support_use_conceptnet", False))
            or not bool(getattr(self.args, "conceptnet_semantic_to_main", False))
            or not isinstance(support_metadata, dict)
        ):
            return H0, 0.0
        semantic_similarity = NCHM.merge_event_similarity(
            support_metadata.get("conceptnet_semantic_similarity"),
            node_id_map,
            H0.size(0),
            H0.device,
            H0.dtype,
        )
        if semantic_similarity is None:
            return H0, 0.0
        semantic_similarity = torch.nan_to_num(semantic_similarity, nan=0.0, posinf=1.0, neginf=0.0)
        semantic_similarity = semantic_similarity.clone()
        semantic_similarity.fill_diagonal_(0.0)
        threshold = float(getattr(self.args, "conceptnet_semantic_threshold", 0.35))
        topk = max(int(getattr(self.args, "conceptnet_topk", 3)), 1)
        H_aug = H0.clone()
        added = 0
        for anchor_idx in range(int(H0.size(0))):
            candidates = torch.nonzero(semantic_similarity[anchor_idx] >= threshold, as_tuple=False).view(-1)
            if candidates.numel() == 0:
                continue
            scores = semantic_similarity[anchor_idx, candidates]
            selected = candidates[torch.argsort(scores, descending=True)][:topk]
            if selected.numel() == 0:
                continue
            if H_aug[anchor_idx, anchor_idx] <= MIN_INCIDENCE:
                H_aug[anchor_idx, anchor_idx] = 1.0
                added += 1
            for neighbor in selected:
                neighbor_idx = int(neighbor.item())
                if neighbor_idx == anchor_idx:
                    continue
                if H_aug[neighbor_idx, anchor_idx] <= MIN_INCIDENCE:
                    H_aug[neighbor_idx, anchor_idx] = 1.0
                    added += 1
        return H_aug, float(added)

    def build_discourse_incidence(self, H0, support_metadata, node_id_map):
        """Inject same-/adjacent-sentence discourse edges into the MAIN causal H0.

        Motivation: on fold1 many gold pairs the PES H0 misses sit in disjoint
        components (propagation cannot reach them). Adding same-/adjacent-sentence
        edges makes ~all of them <=2-hop reachable. Sentence ids come from the
        cache (support_metadata["sentence_ids"], indexed by event mention);
        node_id_map merges mentions into nodes. Off (default) => H0 unchanged.
        """
        if (
            not bool(getattr(self.args, "hg_discourse_edges", False))
            or not isinstance(support_metadata, dict)
        ):
            return H0, 0.0
        sentence_ids = support_metadata.get("sentence_ids")
        if not sentence_ids:
            return H0, 0.0
        return _discourse_incidence_core(
            H0,
            sentence_ids,
            node_id_map,
            int(getattr(self.args, "hg_discourse_window", 1)),
            float(getattr(self.args, "hg_discourse_weight", 0.5)),
        )

    def build_llm_causal_incidence(self, H0, support_metadata, node_id_map):
        """Inject LLM-proposed causal pairs/chains into the MAIN causal H0.

        Mirrors ``build_discourse_incidence``: consumes ``llm_causal`` that
        nchm_train injected in memory into ``support_metadata`` (never on disk),
        maps event-mention ids to merged nodes via ``node_id_map`` and writes
        symmetric member edges only into originally-zero positions (never
        overwrites PES/injected edges). Off (default) => H0 unchanged.
        """
        if (
            not bool(getattr(self.args, "hg_llm_causal_edges", False))
            or not isinstance(support_metadata, dict)
        ):
            return H0, 0.0
        llm_causal = support_metadata.get("llm_causal")
        if not isinstance(llm_causal, dict):
            return H0, 0.0
        pairs = llm_causal.get("pairs") or []
        chains = llm_causal.get("chains") or []
        if not pairs and not chains:
            return H0, 0.0
        return _llm_causal_incidence_core(
            H0,
            pairs,
            chains,
            node_id_map,
            float(getattr(self.args, "hg_llm_causal_weight", 0.7)),
            chain_hyperedge=bool(getattr(self.args, "hg_llm_causal_hyperedge", False)),
        )

    @staticmethod
    def _build_pair_struct_metadata(support_metadata, node_id_map, num_nodes):
        """Merge mention-level support metadata to node level for switch A.

        Returns:
            (node_sentence_sets, group_node_sets)
            node_sentence_sets: list[num_nodes] of sentence-id sets (per merged
                node), from support_metadata['sentence_ids'] (mention indexed).
            group_node_sets: dict with 'coref'/'participant'/'dependency' keys,
                each a list of node-id sets built from the mention-level groups
                (coref_clusters / participant_groups / dependency_groups). Only
                groups spanning >=2 distinct nodes are kept.
        """
        node_id_map = node_id_map.long()
        n_events = int(node_id_map.numel())
        node_sentence_sets = None
        sentence_ids = support_metadata.get("sentence_ids")
        if sentence_ids:
            node_sentence_sets = [set() for _ in range(num_nodes)]
            max_events = min(len(sentence_ids), n_events)
            for event_idx in range(max_events):
                node_idx = int(node_id_map[event_idx].item())
                if 0 <= node_idx < num_nodes:
                    try:
                        node_sentence_sets[node_idx].add(int(sentence_ids[event_idx]))
                    except (TypeError, ValueError):
                        continue

        def groups_to_node_sets(groups):
            out = []
            for group in groups or []:
                nodes = set()
                for event_idx in group:
                    event_idx = int(event_idx)
                    if 0 <= event_idx < n_events:
                        node_idx = int(node_id_map[event_idx].item())
                        if 0 <= node_idx < num_nodes:
                            nodes.add(node_idx)
                if len(nodes) >= 2:
                    out.append(nodes)
            return out

        group_node_sets = {
            "coref": groups_to_node_sets(support_metadata.get("coref_clusters", [])),
            "participant": groups_to_node_sets(support_metadata.get("participant_groups", [])),
            "dependency": groups_to_node_sets(support_metadata.get("dependency_groups", [])),
        }
        return node_sentence_sets, group_node_sets

    @staticmethod
    def compute_hyperedge_quality(incidence, pair_prob_matrix):
        """Per-hyperedge quality weight from PES pair probs (Scheme 6).

        Thin wrapper over ``hgnn.hyperedge_quality`` (single source of truth,
        unit-tested there). See that helper for the exact semantics.
        """
        return _hyperedge_quality_core(incidence, pair_prob_matrix)

    def build_causal_conceptnet_relation_adj(self, incidence, source_types, support_metadata, node_id_map):
        relation_adj = {
            relation_name: incidence.new_zeros((incidence.size(0), incidence.size(0)))
            for relation_name in CAUSAL_CONCEPTNET_RELATION_TYPES
        }
        if (
            not self.use_causal_conceptnet_rgat
            or self.main_causal_relation_gat is None
            or not isinstance(support_metadata, dict)
            or source_types is None
            or incidence.numel() == 0
        ):
            return relation_adj, 0.0

        relation_similarity = support_metadata.get("conceptnet_causal_relation_similarity")
        if not isinstance(relation_similarity, dict):
            return relation_adj, 0.0

        causal_source_id = self.source_name_to_id.get("conceptnet_causal", -1)
        causal_source_mask = (source_types.to(device=incidence.device) == causal_source_id)
        causal_incidence = incidence.clamp(0.0, 1.0) * causal_source_mask.to(dtype=incidence.dtype)
        if (causal_incidence > MIN_INCIDENCE).sum().item() <= 0:
            return relation_adj, 0.0

        kept_pair_weight = torch.maximum(causal_incidence, causal_incidence.transpose(0, 1))
        active_edges = 0.0
        for relation_name in CAUSAL_CONCEPTNET_RELATION_TYPES:
            node_similarity = NCHM.merge_event_similarity(
                relation_similarity.get(relation_name),
                node_id_map,
                incidence.size(0),
                incidence.device,
                incidence.dtype,
            )
            if node_similarity is None:
                continue
            node_similarity = torch.nan_to_num(node_similarity, nan=0.0, posinf=1.0, neginf=0.0)
            node_similarity = node_similarity.clone()
            node_similarity.fill_diagonal_(0.0)
            adjacency = node_similarity * kept_pair_weight
            relation_adj[relation_name] = adjacency
            active_edges += float((adjacency > MIN_INCIDENCE).sum().item())
        return relation_adj, active_edges

    def build_merged_support_incidence(self, H0, support_metadata, node_id_map):
        """Inject non-causal support/ConceptNet relations into the main graph.

        This is the single-graph ablation for ``main_with_support``: support
        evidence changes H0 directly, then the normal HSL/main classifier path
        consumes one hypergraph instead of using a separate support branch/head.
        """
        if not self.merge_support_to_main_graph or not isinstance(support_metadata, dict):
            return H0, 0.0

        node_id_map = node_id_map.long()
        H_aug = H0.clone()
        added = 0

        def event_group_to_nodes(group):
            nodes = []
            seen = set()
            for event_idx in group:
                event_idx = int(event_idx)
                if event_idx < 0 or event_idx >= node_id_map.numel():
                    continue
                node_idx = int(node_id_map[event_idx].item())
                if 0 <= node_idx < H_aug.size(0) and node_idx not in seen:
                    seen.add(node_idx)
                    nodes.append(node_idx)
            return nodes

        def add_node_group(nodes):
            nonlocal added
            if len(nodes) < 2:
                return
            for anchor_idx in nodes:
                if H_aug[anchor_idx, anchor_idx] <= MIN_INCIDENCE:
                    H_aug[anchor_idx, anchor_idx] = 1.0
                    added += 1
                for node_idx in nodes:
                    if H_aug[node_idx, anchor_idx] <= MIN_INCIDENCE:
                        H_aug[node_idx, anchor_idx] = 1.0
                        added += 1

        def add_event_groups(groups, enabled):
            if not enabled:
                return
            for group in groups or []:
                add_node_group(event_group_to_nodes(group))

        add_event_groups(
            support_metadata.get("sentence_groups", []),
            bool(getattr(self.args, "support_use_sentence_hyperedges", True)),
        )
        add_event_groups(
            support_metadata.get("coref_clusters", []),
            bool(getattr(self.args, "support_use_coref_hyperedges", True)),
        )
        add_event_groups(
            support_metadata.get("participant_groups", []),
            bool(getattr(self.args, "support_use_participant_hyperedges", True)),
        )
        add_event_groups(
            support_metadata.get("dependency_groups", []),
            bool(getattr(self.args, "support_use_dependency_hyperedges", True)),
        )

        def add_similarity_groups(similarity, threshold, topk, min_group):
            if similarity is None:
                return
            if not torch.is_tensor(similarity):
                similarity = torch.tensor(similarity, device=H_aug.device, dtype=H_aug.dtype)
            else:
                similarity = similarity.to(device=H_aug.device, dtype=H_aug.dtype)
            if similarity.numel() == 0:
                return
            similarity = torch.nan_to_num(similarity, nan=0.0, posinf=1.0, neginf=0.0)
            similarity = similarity.clone()
            similarity.fill_diagonal_(0.0)
            max_events = min(int(similarity.size(0)), int(node_id_map.numel()))
            for anchor_event in range(max_events):
                candidates = torch.nonzero(similarity[anchor_event] >= threshold, as_tuple=False).view(-1)
                if candidates.numel() == 0:
                    continue
                scores = similarity[anchor_event, candidates]
                selected = candidates[torch.argsort(scores, descending=True)][:topk]
                selected_events = [int(index.item()) for index in selected if int(index.item()) < max_events]
                if len(selected_events) >= min_group:
                    add_node_group(event_group_to_nodes([anchor_event] + selected_events))
                elif len(selected_events) == 1:
                    add_node_group(event_group_to_nodes([anchor_event, selected_events[0]]))

        if bool(getattr(self.args, "support_use_semantic_support", True)):
            # In merged mode we use static metadata-only semantics. Contextual
            # support embeddings remain exclusive to the dual-branch ablation.
            add_similarity_groups(
                support_metadata.get("wordnet_similarity"),
                float(getattr(self.args, "support_semantic_threshold", 0.55)),
                max(int(getattr(self.args, "support_semantic_topk", 3)), 1),
                max(int(getattr(self.args, "support_semantic_min_group", 2)), 1),
            )
        if bool(getattr(self.args, "support_use_conceptnet", False)):
            add_similarity_groups(
                support_metadata.get("conceptnet_semantic_similarity"),
                float(getattr(self.args, "conceptnet_semantic_threshold", 0.35)),
                max(int(getattr(self.args, "conceptnet_topk", 3)), 1),
                max(int(getattr(self.args, "conceptnet_min_group", 2)), 1),
            )

        return H_aug, float(added)

    def encode_document_nodes(self, node_arg, node_mask, node_e, event_co_id):
        """Encode document events into the initial DCS node features X_init.

        Args:
            node_arg (torch.Tensor): Node input ids [E, L].
            node_mask (torch.Tensor): Node attention masks [E, L].
            node_e (torch.Tensor): Event spans [E, 2].
            event_co_id (torch.Tensor): Event/coreference mapping [2, E].

        Returns:
            tuple: X_init [N, D], node_id_map [E], event_embeds [E, D]
        """
        current_device = node_arg.device
        sentence_embeddings = self.roberta_model1(node_arg, node_mask)[0]
        # --doc_level_nodes: node_arg is [1, L] (one document encoding) while
        # node_e is [E, 2]; every event reads its span from that shared row, so
        # events are mutually contextualised by self-attention before the graph.
        _shared_doc_row = sentence_embeddings.size(0) == 1 and node_e.size(0) > 1
        node_embeds = []
        for idx in range(node_e.size(0)):
            node_embeds.append(extract_node(
                sentence_embeddings[0 if _shared_doc_row else idx],
                node_e[idx], embedding_size, current_device))
        node_embeds = torch.cat(node_embeds, dim=0) if node_embeds else sentence_embeddings.new_zeros((0, embedding_size))

        node_id_map = event_co_id[1].long()
        # --no_coref_merge: one node per event MENTION. The coreference grouping is
        # not thrown away -- it is stashed here and re-enters the graph as coref
        # hyperedges (build_eig_graph), the way CHEER carries it as E3 edges instead
        # of averaging mentions into one vector.
        self._coref_cluster_map = node_id_map
        if bool(getattr(self.args, "no_coref_merge", False)):
            identity_map = torch.arange(
                node_embeds.size(0), device=node_embeds.device, dtype=torch.long
            )
            return node_embeds, identity_map, node_embeds

        num_new_nodes = int(node_id_map.max().item()) + 1 if node_id_map.numel() > 0 else 0
        merged_nodes = []
        for node_idx in range(num_new_nodes):
            members = torch.nonzero(node_id_map == node_idx, as_tuple=False).view(-1)
            if members.numel() == 0:
                continue
            merged_nodes.append(node_embeds[members].mean(dim=0, keepdim=True))
        x_init = torch.cat(merged_nodes, dim=0) if merged_nodes else node_embeds.new_zeros((0, embedding_size))
        return x_init, node_id_map, node_embeds

    def build_eig_graph(self, X_init, mapped_pairs):
        """Lift the event graph to CHEER's Event Interaction Graph node set.

        Node set becomes ``events ++ candidate event pairs``; the pair node for
        (i, j) is a learned projection of ``[x_i ; x_j]``. Hyperedge columns come
        from annotation only -- never from PES predictions:

          * event star ``{e} u {every pair node containing e}`` -- one column per
            event. Inside a single column the event reaches all of its pairs (E2)
            AND every pair sharing that event reaches the others (E1), which is the
            transitivity path an events-only graph has no way to express.
          * coref group -- one column per multi-mention cluster (E3), added only
            when mentions were not already merged away.

        Returns ``(X_eig [E+P, D], H_eig [E+P, M])``, or ``(X_init, None)`` when
        there are no pairs to lift.
        """
        num_events = int(X_init.size(0))
        num_pairs = int(mapped_pairs.size(0)) if mapped_pairs is not None else 0
        if num_events <= 0 or num_pairs <= 0 or self.eig_pair_proj is None:
            return X_init, None
        device = X_init.device
        left = mapped_pairs[:, 0].long().clamp(0, num_events - 1)
        right = mapped_pairs[:, 1].long().clamp(0, num_events - 1)
        pair_feats = self.eig_pair_proj(
            torch.cat((X_init.index_select(0, left), X_init.index_select(0, right)), dim=-1)
        )
        X_eig = torch.cat((X_init, pair_feats), dim=0)

        ev_idx = torch.arange(num_events, device=device)
        pair_idx = num_events + torch.arange(num_pairs, device=device)
        # Event-star columns: column e holds event e plus every pair containing e.
        rows = [ev_idx, pair_idx, pair_idx]
        cols = [ev_idx, left, right]
        num_cols = num_events

        cmap = getattr(self, "_coref_cluster_map", None)
        if (
            self.eig_coref_edges
            and bool(getattr(self.args, "no_coref_merge", False))
            and cmap is not None
            and cmap.numel() == num_events
        ):
            cmap = cmap.to(device=device).long()
            num_clusters = int(cmap.max().item()) + 1
            sizes = torch.bincount(cmap, minlength=num_clusters)
            keep = sizes[cmap] > 1  # singleton clusters add nothing over the self-loop
            if bool(keep.any()):
                rows.append(ev_idx[keep])
                cols.append(num_cols + cmap[keep])
                num_cols += num_clusters

        H_eig = X_init.new_zeros((num_events + num_pairs, num_cols))
        H_eig[torch.cat(rows), torch.cat(cols)] = 1.0
        if not getattr(self, "_eig_printed", False):
            self._eig_printed = True
            _sizes = H_eig.sum(dim=0)
            print("[EIG] nodes=%d (events=%d pairs=%d) cols=%d  mean|edge|=%.2f max|edge|=%d  "
                  "coref_cols=%d  no_coref_merge=%s"
                  % (H_eig.size(0), num_events, num_pairs, num_cols,
                     float(_sizes.mean()), int(_sizes.max()), num_cols - num_events,
                     bool(getattr(self.args, "no_coref_merge", False))), flush=True)
        return X_eig, H_eig

    def run_hypergraph_encoder(self, node_features, incidence, support_repr=None,
                               source_types=None, apply_source_attention=False,
                               causal_relation_adj=None, apply_causal_relation_gat=False,
                               pair_prob_matrix=None):
        """Run the shared DCS/HSL backbone over a dense document incidence.

        Args:
            node_features (torch.Tensor): Node features [N, D].
            incidence (torch.Tensor): Dense incidence matrix [N, N].

        Returns:
            torch.Tensor: Encoded node features [N, D_out].
        """
        if self.graph_prop_mode == 'dhgnn' and self.dhgnn is not None:
            return self.dhgnn(node_features, incidence)
        if self.graph_prop_mode == 'allset' and self.allset is not None:
            return self.allset(node_features, incidence)
        if self.hyperop is not None:
            if bool(getattr(self.args, 'node_center', False)):
                node_features = isotropize(node_features, bool(getattr(self.args, 'node_whiten', False)))
            _enc = self.hyperop(node_features, incidence)
            if bool(getattr(self.args, 'diag_smooth', False)):
                import torch.nn.functional as _F
                def _msim(x):
                    if x.size(0) < 2: return float('nan')
                    xn = _F.normalize(x.detach().float(), dim=-1)
                    m = xn @ xn.t()
                    n = x.size(0)
                    off = (m.sum() - m.diag().sum()) / (n * (n - 1))
                    return float(off)
                if not hasattr(self, '_dg'): self._dg = []
                _x = node_features.detach().float()
                _xc = _x - _x.mean(dim=0, keepdim=True)                      # per-doc centering
                _xw = _xc / (_x.std(dim=0, keepdim=True) + 1e-6)             # + per-dim scaling
                # how much of the norm is the shared component vs the event-specific residual?
                _share = float(_x.mean(dim=0).norm() / (_x.norm(dim=-1).mean() + 1e-9))
                self._dg.append((node_features.size(0), _msim(node_features), _msim(_enc),
                                 _msim(_xc), _msim(_xw), _share,
                                 float((incidence > 0).float().sum(0).mean())))
                if len(self._dg) % 40 == 0:
                    import numpy as _np
                    A = _np.array(self._dg[-40:])
                    print('[ANISO] docs=%d N=%.1f | cos raw=%.3f  centered=%.3f  whitened=%.3f | cos(E_out)=%.3f | shared/norm=%.3f | hyperedge=%.2f'
                          % (len(self._dg), A[:,0].mean(), A[:,1].mean(), A[:,3].mean(), A[:,4].mean(), A[:,2].mean(), A[:,5].mean(), A[:,6].mean()), flush=True)
            # BUGFIX: the early return used to skip the hierarchical support
            # fusion below, so the support branch (and the decorrelation views)
            # were silently dropped for the new operators.
            if (self.use_support_branch and self.use_hierarchical_support_fusion
                    and support_repr is not None and support_repr.numel() > 0
                    and support_repr.size(0) == _enc.size(0)):
                _sh = self.hier_support_proj(support_repr).to(dtype=_enc.dtype)
                if float(getattr(self.args, 'lambda_branch_decorr', 0.0)) > 0.0:
                    self._decorr_views = (_enc, _sh)
                _g = torch.sigmoid(self.hier_support_gate(torch.cat((_enc, _sh), dim=-1)))
                _enc = self.hier_support_norm(_enc + _g * _sh)
            return _enc
        if bool(getattr(self.args, 'node_center', False)):
            node_features = isotropize(node_features, bool(getattr(self.args, 'node_whiten', False)))
        effective_incidence = incidence
        effective_node_features = node_features
        if (
            apply_source_attention
            and self.post_hsl_source_attention is not None
            and source_types is not None
        ):
            effective_incidence = self.post_hsl_source_attention(incidence, source_types, node_features)
            self.last_post_hsl_source_attention_mean = self.post_hsl_source_attention.last_gate_mean
        if (
            apply_causal_relation_gat
            and self.main_causal_relation_gat is not None
            and causal_relation_adj is not None
        ):
            causal_kg_message = self.main_causal_relation_gat(node_features, causal_relation_adj)
            if causal_kg_message.numel() > 0:
                active_node_mask = None
                for adjacency in causal_relation_adj.values():
                    if adjacency is None or adjacency.numel() == 0:
                        continue
                    adjacency = adjacency.to(device=node_features.device)
                    relation_active = (
                        (adjacency > MIN_INCIDENCE).any(dim=-1)
                        | (adjacency > MIN_INCIDENCE).any(dim=0)
                    )
                    active_node_mask = relation_active if active_node_mask is None else (active_node_mask | relation_active)
                if active_node_mask is not None:
                    active_node_mask = active_node_mask.view(-1, 1).to(dtype=node_features.dtype)
                    causal_kg_message = causal_kg_message * active_node_mask
                gate = torch.sigmoid(
                    self.main_causal_relation_gate(torch.cat((node_features, causal_kg_message), dim=-1))
                ).to(dtype=node_features.dtype)
                if active_node_mask is not None:
                    gate = gate * active_node_mask
                self.last_main_causal_rgat_outer_gate_mean = float(gate.detach().mean().item())
                effective_node_features = node_features + gate * causal_kg_message
            else:
                self.last_main_causal_rgat_outer_gate_mean = 0.0
            self.last_main_causal_rgat_relation_attention_mean = (
                self.main_causal_relation_gat.last_relation_attention_mean
            )
            self.last_main_causal_rgat_relation_gate_mean = self.main_causal_relation_gat.last_relation_gate_mean
        hyperedge_index = self.dense_incidence_to_hyperedge_index(effective_incidence)
        if hyperedge_index.numel() == 0:
            incidence_weight = None
        else:
            incidence_weight = effective_incidence[hyperedge_index[0].long(), hyperedge_index[1].long()]
        # Scheme 6 (--hg_hyperedge_quality): per-hyperedge W from PES pair
        # confidence of each column's members, computed on the FINAL incidence
        # this encoder actually convolves (effective_incidence == post-HSL H_hat
        # on the refined pass), and fed as hyperedge_weight into the main HGNN.
        # None (default off, or when no PES matrix is threaded in) => original.
        hyperedge_quality = None
        if (
            self.hg_hyperedge_quality
            and pair_prob_matrix is not None
            and hyperedge_index.numel() != 0
        ):
            hyperedge_quality = self.compute_hyperedge_quality(effective_incidence, pair_prob_matrix)
        # ---- 2b: direction-role channels. effective_incidence[i,j] encodes the
        # directed pair i->j; the transpose gives the effect/incoming role. When
        # enabled we run each conv over both roles and fuse by concat->projection.
        role_idx_t = None
        role_w_t = None
        if self.use_direction_roles and effective_incidence.size(0) == effective_incidence.size(1):
            inc_t = effective_incidence.transpose(0, 1).contiguous()
            role_idx_t = self.dense_incidence_to_hyperedge_index(inc_t)
            if role_idx_t.numel() != 0:
                role_w_t = inc_t[role_idx_t[0].long(), role_idx_t[1].long()]
        if self.use_direction_roles and self.role_proj1 is not None:
            cause1 = self.HGNN1(effective_node_features, hyperedge_index, hyperedge_weight=hyperedge_quality, incidence_weight=incidence_weight)
            effect1 = self.HGNN1(effective_node_features, role_idx_t, incidence_weight=role_w_t) \
                if role_idx_t is not None and role_idx_t.numel() != 0 else torch.zeros_like(cause1)
            encoded = self.role_proj1(torch.cat((cause1, effect1), dim=-1))
        else:
            encoded = self.HGNN1(effective_node_features, hyperedge_index, hyperedge_weight=hyperedge_quality, incidence_weight=incidence_weight)
        encoded = F.relu(encoded)
        encoded = F.dropout(encoded, p=self.args.drop_out, training=self.training)
        if (
            self.use_support_branch
            and self.use_hierarchical_support_fusion
            and support_repr is not None
            and support_repr.numel() > 0
            and support_repr.size(0) == encoded.size(0)
        ):
            support_hidden = self.hier_support_proj(support_repr).to(dtype=encoded.dtype)
            # --lambda_branch_decorr: keep both pre-fusion views for the
            # redundancy penalty (no-op when the coefficient is 0).
            if float(getattr(self.args, 'lambda_branch_decorr', 0.0)) > 0.0:
                self._decorr_views = (encoded, support_hidden)
            gate = torch.sigmoid(self.hier_support_gate(torch.cat((encoded, support_hidden), dim=-1)))
            encoded = self.hier_support_norm(encoded + gate * support_hidden)
        if self.use_hypergraph_ledf:
            encoded = self.main_ledf(encoded, effective_incidence)
        elif self.use_direction_roles and self.role_proj2 is not None:
            cause2 = self.HGNN2(encoded, hyperedge_index, hyperedge_weight=hyperedge_quality, incidence_weight=incidence_weight)
            effect2 = self.HGNN2(encoded, role_idx_t, incidence_weight=role_w_t) \
                if role_idx_t is not None and role_idx_t.numel() != 0 else torch.zeros_like(cause2)
            encoded = self.role_proj2(torch.cat((cause2, effect2), dim=-1))
        else:
            encoded = self.HGNN2(encoded, hyperedge_index, hyperedge_weight=hyperedge_quality, incidence_weight=incidence_weight)
        return encoded

    def encode_for_structure_learning(self, X_init, H_tilde, support_repr=None):
        """Encode nodes and hyperedges for structure learning.

        Args:
            X_init (torch.Tensor): Initial event/node features [N, D].
            H_tilde (torch.Tensor): Current incidence matrix [N, N].

        Returns:
            tuple: x_tilde [N, D_out], h [N, D_out]
        """
        x_tilde = self.run_hypergraph_encoder(X_init, H_tilde, support_repr=support_repr)
        edge_size = H_tilde.sum(dim=0, keepdim=False)
        safe_edge_size = edge_size.clamp_min(1.0).unsqueeze(-1)
        h = H_tilde.transpose(0, 1).matmul(x_tilde) / safe_edge_size
        empty = edge_size <= 0
        if empty.any():
            h = h.clone()
            h[empty] = x_tilde[torch.nonzero(empty, as_tuple=False).view(-1)]
        return x_tilde, h

    def dcs_forward_with_refined_graph(self, X_init, H_hat, support_repr=None):
        """Run DCS on the refined incidence matrix.

        Args:
            X_init (torch.Tensor): Initial event/node features [N, D].
            H_hat (torch.Tensor): Refined incidence matrix [N, N].

        Returns:
            torch.Tensor: Document-level node embeddings E_doc [N, D_out].
        """
        return self.run_hypergraph_encoder(X_init, H_hat, support_repr=support_repr)

    def fuse_dual_topology_embeddings(self, X_init, original_repr, refined_repr):
        if not self.use_dtps:
            self.last_dtps_alpha_mean = 0.0
            self.last_dtps_beta_mean = 1.0
            return refined_repr
        original_score = self.dtps_score(F.relu(self.dtps_hidden(original_repr)))
        refined_score = self.dtps_score(F.relu(self.dtps_hidden(refined_repr)))
        weights = torch.softmax(torch.cat((original_score, refined_score), dim=-1), dim=-1)
        alpha = weights[:, 0:1]
        beta = weights[:, 1:2]
        residual_eps = float(getattr(self.args, "dtps_residual_eps", 0.1))
        residual = self.dtps_initial_proj(X_init).to(dtype=original_repr.dtype)
        fused = alpha * original_repr + beta * refined_repr + residual_eps * residual
        self.last_dtps_alpha_mean = float(alpha.detach().mean().item()) if alpha.numel() > 0 else 0.0
        self.last_dtps_beta_mean = float(beta.detach().mean().item()) if beta.numel() > 0 else 0.0
        return fused

    def _topical_baseline(self, pair_prob_matrix, mapped_pairs, node_id_map):
        """Per-pair topical baseline b_uv (+ self prob p_uv), shared by C1 & C2.

        b_uv = mean frozen-PES prob over candidate pairs between the semantic
        neighborhoods of u and v (self pair excluded; doc mean fallback). Returns
        (b, p_uv) as [P] tensors, or (None, None) if semantic structure absent.
        """
        sem = getattr(self.support_branch, 'last_semantic_adj', None) if self.support_branch is not None else None
        if sem is None or pair_prob_matrix is None or mapped_pairs.numel() == 0:
            return None, None
        device = pair_prob_matrix.device
        N = pair_prob_matrix.size(0)
        idx = node_id_map.to(device=device, dtype=torch.long).view(-1)
        E = idx.numel()
        if E == 0 or sem.size(0) != E:
            return None, None
        dt = pair_prob_matrix.dtype
        onehot = torch.zeros((E, N), device=device, dtype=dt)
        onehot[torch.arange(E, device=device), idx.clamp(0, N - 1)] = 1.0
        A = onehot.t() @ (sem.to(device=device, dtype=dt) > 0).to(dt) @ onehot
        A = ((A + A.t()) > 0).to(dt)
        eye = torch.eye(N, device=device, dtype=dt)
        A = torch.clamp(A + eye, max=1.0)   # neighborhood includes self
        u = mapped_pairs[:, 0].long().clamp(0, N - 1)
        v = mapped_pairs[:, 1].long().clamp(0, N - 1)
        M = torch.zeros((N, N), device=device, dtype=dt)
        M[u, v] = 1.0
        M[v, u] = 1.0
        Pm = pair_prob_matrix.to(device=device, dtype=dt)
        Pm = torch.max(Pm, Pm.t()) * M
        num = (A @ Pm @ A)[u, v] - Pm[u, v]
        den = (A @ M @ A)[u, v] - 1.0
        doc_mean = Pm.sum() / M.sum().clamp(min=1.0)
        b = torch.where(den > 0.5, num / den.clamp(min=1.0), doc_mean.expand_as(num))
        return b.clamp(1e-4, 1.0 - 1e-4), Pm[u, v]

    def _apply_scd_bias(self, pair_logits, pair_prob_matrix, mapped_pairs, node_id_map):
        """SCD (C1): learnable subtraction of the topical baseline from the margin."""
        b, p_uv = self._topical_baseline(pair_prob_matrix, mapped_pairs, node_id_map)
        if b is None:
            return pair_logits
        dt = pair_logits.dtype
        b = b.to(dt); p_uv = p_uv.to(dt)
        feats = torch.stack((b, p_uv, (p_uv - b).abs()), dim=-1)
        gate = torch.sigmoid(self.scd_gate(feats)).view(-1)
        delta = self.scd_scale.to(dt) * gate * torch.log(b / (1.0 - b))
        self.last_scd_delta_mean = float(delta.detach().abs().mean().item())
        self.last_scd_b_mean = float(b.detach().mean().item())
        adjusted = pair_logits.clone()
        adjusted[:, 1] = adjusted[:, 1] - delta
        return adjusted

    def pair_classifier_forward(self, E_doc, PES_pair_repr, pair_index):
        """Classify pairs with the configured PES/graph fusion module.

        Args:
            E_doc (torch.Tensor): Refined document node embeddings [N, D].
            PES_pair_repr (torch.Tensor): Pair semantic repr [P, 2*768].
            pair_index (torch.Tensor): Pair node indices [P, 2].

        Returns:
            torch.Tensor: Pair logits [P, 2].
        """
        return self.pair_fusion(E_doc, PES_pair_repr, pair_index, graph_is_fused=False)

    def set_poe_pes_logits(self, pes_logits):
        """Hand the frozen PES log-probabilities to the PoE head (detached)."""
        if pes_logits is None or self.pair_fusion.poe_mlp is None:
            return
        self.pair_fusion._poe_pes_logits = F.log_softmax(pes_logits.detach().float(), dim=-1)

    def fuse_event_representations(self, X_init, E_doc, support_repr):
        """Fuse PLM, causal-hypergraph, and support-branch event features."""
        if not self.use_support_branch:
            return X_init
        X_init = torch.nan_to_num(X_init, nan=0.0, posinf=1e4, neginf=-1e4)
        E_doc = torch.nan_to_num(E_doc, nan=0.0, posinf=1e4, neginf=-1e4)
        support_repr = torch.nan_to_num(support_repr, nan=0.0, posinf=1e4, neginf=-1e4)
        causal_repr = self.causal_to_event(E_doc)

        if self.use_event_gated_additive:
            # Per-dim sigmoid gates: each dimension of (causal, support) is
            # independently weighted in [0, 1] by a learned mix that sees both
            # X_init and the branch repr. The lambda_* scalars stay as the
            # global rebalancing knobs on top of the gate.
            gc = torch.sigmoid(self.event_causal_dim_gate(torch.cat((X_init, causal_repr), dim=-1)))
            gs = torch.sigmoid(self.event_support_dim_gate(torch.cat((X_init, support_repr), dim=-1)))
            fused = X_init + float(self.args.lambda_causal_fusion) * gc * causal_repr
            fused = fused + float(self.args.lambda_support_fusion) * gs * support_repr
            return self.event_fusion_norm(fused)

        if not self.use_event_cross_modal_fusion:
            # Deprecated additive/attention event fusion is intentionally off.
            # ConceptNet and other semantic signals should enter through graph
            # construction plus hypergraph propagation, not late feature mixing.
            return X_init

        kv = torch.stack((causal_repr, support_repr), dim=1)
        query = X_init.unsqueeze(1)
        attended, _ = self.event_cross_attn(query, kv, kv)
        attended = attended.squeeze(1)
        support_gate = torch.sigmoid(self.event_support_gate(torch.cat((causal_repr, support_repr), dim=-1)))
        gated_support = support_gate * support_repr
        fused = X_init + attended + gated_support
        fused = self.event_fusion_norm(fused)
        # Post-attention FFN refinement (residual). Without this, the cross
        # attention output is only a linear remix of {causal, support}.
        fused = self.event_cross_modal_ffn_norm(fused + self.event_cross_modal_ffn(fused))
        return fused

    def fused_pair_classifier_forward(self, fused_events, PES_pair_repr, pair_index):
        """Classify event pairs using PES semantics plus fused event representations."""
        return self.pair_fusion(fused_events, PES_pair_repr, pair_index, graph_is_fused=True)

    def recompute_pair_logits_for_rdrop(self, E_doc, support_repr, fused_events, PES_pair_repr, mapped_pairs):
        """Second stochastic pair-classifier pass for stage-2 R-Drop."""
        if self.use_support_branch_only:
            return self.fused_pair_classifier_forward(support_repr, PES_pair_repr, mapped_pairs)
        if self.use_support_branch and not self.merge_support_to_main_graph:
            if getattr(self.args, "event_fusion_mode", "off") == "off":
                causal_logits, stats = self.pair_classifier_forward(E_doc, PES_pair_repr, mapped_pairs)
                if self.use_dual_head and self.dual_head_gate is not None:
                    support_logits, _ = self.fused_pair_classifier_forward(support_repr, PES_pair_repr, mapped_pairs)
                    alpha = torch.sigmoid(self.dual_head_gate(PES_pair_repr))
                    return alpha * causal_logits + (1.0 - alpha) * support_logits, stats
                return causal_logits, stats
            return self.fused_pair_classifier_forward(fused_events, PES_pair_repr, mapped_pairs)
        return self.pair_classifier_forward(E_doc, PES_pair_repr, mapped_pairs)

    def compute_coordination_loss(self, E_doc, support_repr):
        if (
            not self.use_support_branch
            or support_repr is None
            or support_repr.numel() == 0
            or float(getattr(self.args, "lambda_coord", 0.0)) <= 0.0
        ):
            device = E_doc.device if E_doc is not None else next(self.parameters()).device
            return torch.tensor(0.0, device=device), 0.0
        causal_repr = self.causal_to_event(E_doc)
        cosine = F.cosine_similarity(support_repr, causal_repr, dim=-1)
        return (1.0 - cosine).mean(), float(cosine.detach().mean().item())

    def compute_pes_graph_alignment_loss(self, PES_pair_repr, graph_events, pair_index, graph_is_fused):
        """Pair-level PES->graph distillation via InfoNCE.

        Design intent: the frozen PES carries the discriminative causal signal;
        the graph branch is the *student* that should align to it. The previous
        implementation had three defects that made this loss inert (or harmful):
          1. it detached the *graph* side, so gradient flowed only into the PES
             projection -- pulling the strong PES adapter toward noisy untrained
             graph features, the opposite of the intended teacher->student flow;
          2. it averaged PES tokens to *node* level, washing out the pair-level
             causal signal into a per-node identity statistic;
          3. it used MSE between two independently LayerNorm'd spaces, which
             mostly matches first/second moments and carries little structure.

        Fix: detach the PES (teacher) side, build a *pair* embedding on both
        sides, and use InfoNCE so each graph pair is pulled toward its own PES
        pair and pushed away from other pairs in the same document.
        """
        # NOTE: this is gated by the dedicated --use_pes_graph_align flag (and a
        # positive lambda), NOT by pair_fusion.method. PairFusion always forces
        # method='concat' for the production line, but the projection heads
        # (pes_to_fusion / graph_to_fusion / *_norm) are always built, so this
        # loss runs as a standalone auxiliary distillation regularizer on top of
        # the concat classifier rather than requiring the deprecated 'full' path.
        if (
            not bool(getattr(self.args, "use_pes_graph_align", False))
            or PES_pair_repr.numel() == 0
            or graph_events.numel() == 0
            or float(getattr(self.args, "lambda_pes_graph_align", 0.0)) <= 0.0
        ):
            return graph_events.new_tensor(0.0), 0.0

        # Teacher: PES pair embedding [P, 2*fusion_dim], detached (no grad to PES).
        pes_tokens = self.pair_fusion.project_pes_tokens(PES_pair_repr)
        pes_pair = pes_tokens.reshape(pes_tokens.size(0), -1).detach()

        # Student: graph pair embedding for the SAME pairs [P, 2*fusion_dim].
        projected_graph = self.pair_fusion.project_graph_events(graph_events, graph_is_fused)
        left_index = pair_index[:, 0].long()
        right_index = pair_index[:, 1].long()
        graph_pair = torch.cat(
            (projected_graph[left_index], projected_graph[right_index]), dim=-1
        )

        num_pairs = graph_pair.size(0)
        if num_pairs == 0:
            return graph_events.new_tensor(0.0), 0.0

        g = F.normalize(torch.nan_to_num(graph_pair, nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
        p = F.normalize(torch.nan_to_num(pes_pair, nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
        if num_pairs < 2:
            # No negatives available: fall back to direct cosine pull.
            loss = (1.0 - (g * p).sum(dim=-1)).mean()
            return loss, 1.0

        tau = max(float(getattr(self.args, "pes_graph_align_tau", 0.1)), 1e-4)
        logits = torch.matmul(g, p.t()) / tau  # [P, P]
        targets = torch.arange(num_pairs, device=logits.device)
        loss = F.cross_entropy(logits, targets)
        return loss, 1.0

    def forward(
        self,
        event_arg,
        event_mask,
        event_e,
        mask_indices,
        event_id,
        node_arg,
        node_mask,
        node_e,
        document_size,
        label,
        event_co_id,
        pes_cache=None,
        support_metadata=None,
    ):
        """Run a full single-document forward pass.

        Args:
            event_arg (torch.Tensor): Pair input ids [P, L].
            event_mask (torch.Tensor): Pair attention masks [P, L].
            event_e (torch.Tensor): Pair event spans [P, 4].
            mask_indices (torch.Tensor): Pair mask indices [P].
            event_id (torch.Tensor): Original event index pairs [P, 2].
            node_arg (torch.Tensor): Node input ids [E, L].
            node_mask (torch.Tensor): Node attention masks [E, L].
            node_e (torch.Tensor): Node event spans [E, 2].
            document_size (int): Unused legacy argument, kept for compatibility.
            label (torch.Tensor or None): Binary pair labels [P].
            event_co_id (torch.Tensor): Event/coreference mapping [2, E].
            pes_cache (dict or None): Optional cached PES outputs.
            support_metadata (dict or None): Event-level support metadata for ESL.

        Returns:
            dict: Forward outputs, losses, structures, and logging statistics.
        """
        del document_size
        self.last_main_causal_rgat_relation_attention_mean = 0.0
        self.last_main_causal_rgat_relation_gate_mean = 0.0
        self.last_main_causal_rgat_outer_gate_mean = 0.0
        self.last_main_causal_rgat_active_edges = 0.0

        if pes_cache is None and bool(getattr(self.args, "stage2_require_pes_cache", False)):
            raise RuntimeError(
                "Missing required stage-2 frozen PES cache. Refusing to run PES live because "
                "--stage2_require_pes_cache=True."
            )
        if pes_cache is None and self.freeze_pes:
            pes_outputs = self.run_frozen_pes_live(event_arg, event_mask, mask_indices, event_e)
        elif pes_cache is None or (not self.freeze_pes):
            if self.joint_from_pretrained or self.stage2_share_pes_encoder:
                pes_outputs = self.run_joint_pes(
                    event_arg, event_mask, mask_indices, event_e
                )
            else:
                pes_outputs = self.pes_model(
                    event_arg,
                    event_mask,
                    mask_indices,
                    batch_size=event_arg.size(0),
                    batch_event=event_e,
                    return_features=True,
                )
        else:
            pes_outputs = {
                "pair_logits": pes_cache["pair_logits"].to(event_arg.device),
                "pair_probs": pes_cache["pair_probs"].to(event_arg.device),
                "pair_repr": pes_cache["pair_repr"].to(event_arg.device),
            }

        # Scheme 乙: trainable PES adapter on the (frozen) cached pair_repr. This
        # is a residual MLP trained end-to-end by the stage-2 objective; the PES
        # backbone stays frozen and the precompute cache is fully preserved (the
        # adapter runs *after* the cache, so caching the raw backbone outputs is
        # still valid). Gives stage-2 the capacity to correct PES's distribution
        # without unfreezing/recomputing RoBERTa.
        if getattr(self, "pes_repr_adapter", None) is not None:
            pes_outputs = dict(pes_outputs)
            pair_repr = pes_outputs["pair_repr"]
            pes_outputs["pair_repr"] = pair_repr + self.pes_repr_adapter(pair_repr)

        X_init, node_id_map, event_embeds = self.encode_document_nodes(node_arg, node_mask, node_e, event_co_id)
        pair_prob_matrix, gold_pair_matrix, mapped_pairs = self.build_pair_matrices(
            pes_outputs["pair_probs"],
            label,
            event_id,
            node_id_map,
            X_init.size(0),
        )
        schedule = self.get_structure_schedule()
        hyperedge_active = schedule["hyperedge_active"]
        incident_active = schedule["incident_active"]
        delta_active = schedule["delta_active"]
        if self.use_support_branch:
            support_repr, support_stats = self.support_branch(
                event_embeds,
                node_id_map,
                support_metadata,
                structure_schedule=schedule,
            )
        else:
            support_repr = None
            support_stats = {
                "support_sentence_hyperedges": 0.0,
                "support_coref_hyperedges": 0.0,
                "support_participant_hyperedges": 0.0,
                "support_dependency_hyperedges": 0.0,
                "support_semantic_hyperedges": 0.0,
                "support_conceptnet_semantic_hyperedges": 0.0,
                "support_semantic_edges": 0.0,
                "support_conceptnet_semantic_edges": 0.0,
                "support_active_nodes": 0.0,
                "support_mean_edge_keep": 0.0,
                "support_mean_inc_keep": 0.0,
                "support_delta_ratio": 0.0,
                "support_incident_active": 0.0,
                "support_delta_active": 0.0,
                "support_dynamic_type_weight_mean": 0.0,
                "support_rgat_relation_attention_mean": 0.0,
                "support_rgat_relation_gate_mean": 0.0,
                "stage2_support_dropedge_rate": 0.0,
            }

        if self.query_expert_enabled:
            # Strict early return: the pure causal SEAL expert reads X_init and
            # its own query-family-masked intra-causal graph.  It never touches
            # legacy H0/H_hat, which may contain gold or heterogeneous edges.
            return self._forward_query_expert_mode(
                X_init,
                support_repr,
                support_stats,
                pes_outputs,
                event_id,
                node_id_map,
                mapped_pairs,
                support_metadata,
                label,
            )

        pred_pair_active = torch.argmax(pes_outputs["pair_logits"], dim=1) > 0
        self.set_poe_pes_logits(pes_outputs.get("pair_logits"))
        # Scheme 丁(graph self-iteration): when the cache carries round-1
        # stage-2 ensemble probabilities, build H0 from them instead of the
        # raw PES argmax -- a stronger starting graph for round 2. Pairs not
        # covered (prob<0) fall back to the PES prediction.
        h0_override = pes_cache.get("h0_override") if isinstance(pes_cache, dict) else None
        if h0_override is not None and h0_override.numel() == pred_pair_active.numel():
            ov = h0_override.view(-1)
            pred_pair_active = torch.where(ov >= 0, ov >= 0.5, pred_pair_active)
        # Baseline/org-compatible mode uses gold training hypergraphs, matching
        # original NCHM teacher forcing. HSL modes must start from the PES graph
        # and use H_star only as supervision; otherwise the structure learner is
        # trained on the answer graph instead of learning to refine PES noise.
        if self.training and label is not None and not self.use_hsl:
            h0_pair_active = label.long() > 0
        else:
            h0_pair_active = pred_pair_active
        # --h0_linguistic: break the CIRCULARITY. By default H0 is the frozen
        # PES's own argmax, so the graph can only propagate along edges PES
        # already believes and cannot introduce information PES lacks. Here we
        # instead derive the skeleton from MODEL-INDEPENDENT linguistic structure
        # (same/adjacent sentence, coreference cluster, shared participant),
        # which is what RichGCN / CHEER / DocECI-style graphs use. Measured on
        # our own data these structural edges match gold causality better
        # (Jaccard 0.281) than the PES-derived ones (0.201).
        if bool(getattr(self.args, 'h0_linguistic', False)) and isinstance(support_metadata, dict):
            _sent = support_metadata.get('sentence_ids') or []
            _rel = set()
            for _key in ('coref_clusters', 'participant_groups', 'dependency_groups'):
                for _grp in (support_metadata.get(_key) or []):
                    _g = [int(x) for x in _grp]
                    for _a in range(len(_g)):
                        for _b in range(_a + 1, len(_g)):
                            _rel.add((min(_g[_a], _g[_b]), max(_g[_a], _g[_b])))
            _win = int(getattr(self.args, 'h0_ling_sent_window', 1))
            _ling = torch.zeros_like(h0_pair_active)
            _eid = event_id.long().tolist()
            for _k, _pr in enumerate(_eid):
                _i, _j = int(_pr[0]), int(_pr[1])
                _hit = (min(_i, _j), max(_i, _j)) in _rel
                if (not _hit) and _sent and 0 <= _i < len(_sent) and 0 <= _j < len(_sent):
                    _hit = abs(int(_sent[_i]) - int(_sent[_j])) <= _win
                if _hit:
                    _ling[_k] = True
            self.last_h0_ling_ratio = float(_ling.float().mean().item())
            if not hasattr(self, '_ling_once'):
                self._ling_once = True
                print('[H0LING] active ratio: linguistic=%.3f  vs PES=%.3f  (n_pairs=%d)' % (
                    self.last_h0_ling_ratio, float(pred_pair_active.float().mean().item()),
                    int(_ling.numel())), flush=True)
            h0_pair_active = _ling
        H0 = self.build_legacy_incidence(
            event_id,
            node_id_map,
            h0_pair_active,
            X_init.size(0),
            X_init.dtype,
            X_init.device,
        )
        source_type_ids = torch.full(
            H0.shape,
            -1,
            dtype=torch.long,
            device=H0.device,
        )
        source_type_ids[H0 > MIN_INCIDENCE] = self.source_name_to_id["base_pes"]
        # Direct causal-graph construction: predict a symmetric adjacency
        # straight from the document node reps and use it as H0, instead of
        # seeding H0 from frozen-PES pairwise argmax. The scorer is supervised
        # directly against the gold incidence (loss_adj below); the downstream
        # HSL/HGNN then refine/propagate over this learned graph.
        direct_A_logits = None
        # Compute the discovery-head logits when EITHER --direct_causal_graph
        # (replaces H0) OR --hg_direct_logit_feat (switch B: only a classifier
        # feature) is on. Switch B never modifies H0.
        if (
            (self.use_direct_causal_graph or self.hg_direct_logit_feat)
            and self.causal_scorer is not None
            and X_init.size(0) > 0
        ):
            direct_A_logits = self.causal_scorer(X_init)
        if self.use_direct_causal_graph and direct_A_logits is not None:
            thr = float(getattr(self.args, "direct_graph_threshold", 0.5))
            H0 = (torch.sigmoid(direct_A_logits) >= thr).to(dtype=X_init.dtype)
            H0 = H0.clone()
            H0.fill_diagonal_(1.0)
            source_type_ids = torch.full(H0.shape, -1, dtype=torch.long, device=H0.device)
            source_type_ids[H0 > MIN_INCIDENCE] = self.source_name_to_id["base_pes"]
        before_h0 = H0
        H0, conceptnet_causal_prior_edges = self.build_conceptnet_causal_incidence(
            H0,
            support_metadata,
            node_id_map,
        )
        conceptnet_added = (H0 > MIN_INCIDENCE) & (before_h0 <= MIN_INCIDENCE)
        source_type_ids[conceptnet_added] = self.source_name_to_id["conceptnet_causal"]
        before_h0 = H0
        H0, conceptnet_semantic_main_edges = self.build_conceptnet_semantic_to_main_incidence(
            H0,
            support_metadata,
            node_id_map,
        )
        sem_main_added = (H0 > MIN_INCIDENCE) & (before_h0 <= MIN_INCIDENCE)
        source_type_ids[sem_main_added] = self.source_name_to_id["conceptnet_causal"]
        before_h0 = H0
        H0, merged_support_prior_edges = self.build_merged_support_incidence(
            H0,
            support_metadata,
            node_id_map,
        )
        merged_added = (H0 > MIN_INCIDENCE) & (before_h0 <= MIN_INCIDENCE)
        source_type_ids[merged_added] = self.source_name_to_id["merged_support"]
        # Scheme 1 (--hg_soft_incidence): soft membership / EDVW. The threshold
        # decisions above already fixed WHICH entries are non-zero; here we only
        # change their VALUE from binary 1.0 to the PES probability so the
        # weighted D/B in HypergraphConv become edge-dependent-vertex-weights.
        # The non-zero PATTERN is preserved (self-loops stay 1.0; injected
        # non-PES edges with no probability fall back to 0.5), so HSL deletion
        # (which reads the non-zero mask) is unaffected. Default off => binary.
        if bool(getattr(self.args, "hg_soft_incidence", False)) and H0.numel() > 0:
            soft_w = pair_prob_matrix.to(device=H0.device, dtype=H0.dtype).clamp(0.0, 1.0)
            active = H0 > MIN_INCIDENCE
            offdiag = torch.ones_like(H0, dtype=torch.bool)
            offdiag.fill_diagonal_(False)
            offdiag_active = active & offdiag
            # PES prob where available; 0.5 fallback for injected edges without one.
            fallback = torch.full_like(H0, 0.5)
            weight = torch.where(soft_w > MIN_INCIDENCE, soft_w, fallback)
            H0 = torch.where(offdiag_active, weight, H0)
        # Scheme 5 (--hg_discourse_edges): inject same-/adjacent-sentence bridging
        # edges. Placed AFTER soft-incidence softening (which only rewrites the
        # VALUE of already-active PES off-diagonal edges) so the two are
        # independent: softening cannot touch discourse edges (they do not exist
        # yet when it runs) and discourse edges carry their own hg_discourse_weight
        # instead of a PES probability. Placed BEFORE dropedge so the injected
        # edges are eligible for the same regularization, and source_type_ids is
        # updated here (before the post-dropedge cleanup at H0<=MIN below) exactly
        # like the ConceptNet/merged-support injections above.
        before_h0 = H0
        H0, discourse_prior_edges = self.build_discourse_incidence(
            H0,
            support_metadata,
            node_id_map,
        )
        discourse_added = (H0 > MIN_INCIDENCE) & (before_h0 <= MIN_INCIDENCE)
        source_type_ids[discourse_added] = self.source_name_to_id["discourse"]
        # --hg_llm_causal_edges: inject DeepSeek-proposed causal pairs/chains into
        # the MAIN causal H0. Placed AFTER the discourse injection so the two are
        # order-independent (both write only originally-zero positions, so they
        # never conflict; discourse first, LLM second). Placed BEFORE dropedge so
        # the injected edges are regularized like the others, and source_type_ids
        # is stamped here (before the post-dropedge H0<=MIN cleanup) exactly like
        # the discourse/ConceptNet/merged-support injections above.
        before_llm_h0 = H0
        H0, llm_causal_prior_edges = self.build_llm_causal_incidence(
            H0,
            support_metadata,
            node_id_map,
        )
        llm_causal_added = (H0 > MIN_INCIDENCE) & (before_llm_h0 <= MIN_INCIDENCE)
        source_type_ids[llm_causal_added] = self.source_name_to_id["llm_causal"]
        # Switch A/B: build the raw per-pair structure feature tensor from the
        # fully-injected but pre-dropedge, pre-HSL H0. In HSL modes this H0 is
        # PES-argmax + discourse/ConceptNet metadata only -- it never contains
        # the gold H_star, so there is no label leakage. (In the legacy non-HSL
        # teacher-forcing branch H0 IS gold-derived; to keep the switch leak-free
        # there too we rebuild the struct-source incidence from the PES argmax.)
        self.pair_fusion._pair_struct_raw = None
        if (self.hg_pair_struct_feats or self.hg_direct_logit_feat) and mapped_pairs.numel() > 0:
            if self.training and (not self.use_hsl) and label is not None:
                struct_src_H0 = self.build_legacy_incidence(
                    event_id, node_id_map, pred_pair_active,
                    X_init.size(0), X_init.dtype, X_init.device,
                )
            else:
                struct_src_H0 = H0
            node_sentence_sets = None
            group_node_sets = None
            if self.hg_pair_struct_feats and isinstance(support_metadata, dict):
                node_sentence_sets, group_node_sets = self._build_pair_struct_metadata(
                    support_metadata, node_id_map, X_init.size(0)
                )
            direct_probs = (
                torch.sigmoid(direct_A_logits)
                if (self.hg_direct_logit_feat and direct_A_logits is not None)
                else None
            )
            self.pair_fusion._pair_struct_raw = pair_structure_features(
                struct_src_H0,
                mapped_pairs,
                node_sentence_sets=node_sentence_sets,
                group_node_sets=group_node_sets,
                direct_probs=direct_probs,
                include_struct=self.hg_pair_struct_feats,
                include_direct=self.hg_direct_logit_feat,
                # Normally the triangles are read off the PES probability matrix
                # (no label leakage). --pair_neg_use_gold swaps in the GOLD pair
                # matrix instead: that is an ORACLE diagnostic and must never be
                # reported as a result -- it exists only to separate "structural
                # information cannot be converted into gain" from "the signal was
                # destroyed by PES noise", since the PES-derived feature is a
                # deterministic function of PES and carries nothing new.
                pair_prob_matrix=(gold_pair_matrix
                                  if (bool(getattr(self.args, "pair_neg_use_gold", False))
                                      and gold_pair_matrix is not None)
                                  else pair_prob_matrix),
                neg_threshold=float(getattr(self.args, "pair_neg_threshold", 0.5)),
            )
            if not getattr(self, "_negfeat_printed", False):
                self._negfeat_printed = True
                _r = self.pair_fusion._pair_struct_raw
                _src = "GOLD-ORACLE" if (bool(getattr(self.args, "pair_neg_use_gold", False))
                                         and gold_pair_matrix is not None) else "PES"
                if _r is not None and _r.size(0) > 0 and _r.size(1) >= 19:
                    print("[NEGFEAT] src=%s raw_dim=%d  neg_cn=%.3f  neg_frac=%.3f  pos_frac=%.3f  "
                          "(pos common-neigh feat=%.3f)  thr=%.2f"
                          % (_src, _r.size(1), float(_r[:, 16].mean()), float(_r[:, 17].mean()),
                             float(_r[:, 18].mean()), float(_r[:, 2].mean()),
                             float(getattr(self.args, "pair_neg_threshold", 0.5))), flush=True)
                else:
                    print("[NEGFEAT] WARN src=%s struct feats absent or too narrow: %s"
                          % (_src, None if _r is None else tuple(_r.shape),), flush=True)
        H0, stage2_main_dropedge_actual = self.apply_train_dense_dropedge(
            H0,
            getattr(self.args, "stage2_main_dropedge_rate", 0.0),
            self.training,
        )
        source_type_ids[H0 <= MIN_INCIDENCE] = -1
        H_star = None
        y_edge = None
        if label is not None:
            gold_pair_active = label.long() > 0
            H_star = self.build_legacy_incidence(
                event_id,
                node_id_map,
                gold_pair_active,
                X_init.size(0),
                X_init.dtype,
                X_init.device,
            )
            y_edge = structure_edge_labels_from_gold(H_star)

        incidence_mask = torch.ones_like(H0, dtype=torch.bool)
        ones_incidence = torch.ones_like(H0)
        zeros_incidence = torch.zeros_like(H0)
        strict_hsl_structure_only = (
            bool(getattr(self.args, "strict_hsl_structure_only", False))
            or self.use_source_density_module
            or self.use_post_hsl_source_attention
        )
        structure_support_repr = support_repr if (
            self.use_support_branch
            and self.use_hierarchical_support_fusion
            and not strict_hsl_structure_only
        ) else None
        if self.merge_support_to_main_graph:
            structure_support_repr = None
        csc_event_features = None
        csc_node_features = None
        if isinstance(support_metadata, dict):
            csc_event_features = support_metadata.get("csc_features")
        if csc_event_features:
            csc_node_features = self.merge_discrete_features(csc_event_features, node_id_map, X_init.size(0))

        if self.use_support_branch_only:
            # branch_mode=support_only: HSL outputs are unused; zero them out.
            graph_dim = self.HGNN2.out_channels
            edge_logits = H0.new_zeros(H0.size(1))
            z_e = H0.new_ones(H0.size(1))
            m = H0.new_ones(H0.size(1))
            M_e = ones_incidence
            H_tilde = H0
            x_tilde = X_init.new_zeros((X_init.size(0), graph_dim))
            h = X_init.new_zeros((H0.size(1), graph_dim))
            similarity = zeros_incidence
            delta_H = zeros_incidence
            inc_logits = zeros_incidence
            M_v = ones_incidence
            H_hat = H0
        elif self.use_hsl:
            if hyperedge_active:
                edge_logits, z_e, m, M_e, H_tilde = self.structure_learner.hyperedge_sampling(
                    H0, X_init, self.args.tau_edge, self.training
                )
            else:
                edge_logits = H0.new_zeros(H0.size(1))
                z_e = H0.new_ones(H0.size(1))
                m = H0.new_ones(H0.size(1))
                M_e = ones_incidence
                H_tilde = H0
            x_tilde, h = self.encode_for_structure_learning(X_init, H_tilde, support_repr=structure_support_repr)
            # Incident sampling FIRST: the PES-gated delta reuses the
            # L_inc-supervised gate logits, and this fixes the old ordering
            # where the cosine delta proposed candidates that the supervised
            # gate could only prune (never add beyond the cosine proposal).
            if incident_active:
                inc_logits, M_v = self.structure_learner.incident_node_sampling(
                    x_tilde, h, self.args.tau_inc, self.training
                )
            else:
                inc_logits = zeros_incidence
                M_v = ones_incidence
            if delta_active:
                delta_mode = str(getattr(self.args, "delta_mode", "topk_cosine"))
                if delta_mode == "pes_gated":
                    # ECI-specific residual: add PES near-miss pairs (gray-zone
                    # prob, no H0 edge) that the supervised incident gate accepts.
                    similarity = zeros_incidence
                    delta_H = self.structure_learner.build_delta_h_pes_gated(
                        H0, inc_logits, pair_prob_matrix,
                        float(getattr(self.args, "delta_tau_low", 0.30)),
                        float(getattr(self.args, "delta_tau_high", 0.50)),
                        float(getattr(self.args, "delta_tau_add", 0.50)),
                        float(getattr(self.args, "delta_max_add_ratio", 1.0)),
                        self.training,
                    )
                else:
                    similarity = self.structure_learner.compute_node_hyperedge_similarity(
                        x_tilde,
                        h,
                        self.args.sim_heads,
                        node_discrete_features=csc_node_features,
                        incidence=H_tilde,
                    )
                    # PES uncertainty: 1 - |2p - 1|, peaks at p=0.5 (PES least sure).
                    pes_unc_weight = float(getattr(self.args, "delta_h_uncertainty_weight", 0.0))
                    pes_unc = None
                    if pes_unc_weight > 0.0 and pair_prob_matrix is not None:
                        pes_unc = 1.0 - (2.0 * pair_prob_matrix - 1.0).abs()
                    delta_H = self.structure_learner.build_delta_h(
                        H0, similarity, self.args.p_add,
                        pes_uncertainty=pes_unc,
                        uncertainty_weight=pes_unc_weight,
                    )
            else:
                similarity = zeros_incidence
                delta_H = zeros_incidence
            H_hat = compose_refined_incidence(
                H0,
                delta_H,
                M_e,
                M_v,
                keep_diag=True,
                training=self.training,
            )
        else:
            edge_logits = H0.new_zeros(H0.size(1))
            z_e = H0.new_ones(H0.size(1))
            m = H0.new_ones(H0.size(1))
            M_e = ones_incidence
            H_tilde = H0
            graph_dim = self.HGNN2.out_channels
            x_tilde = X_init.new_zeros((X_init.size(0), graph_dim))
            h = X_init.new_zeros((H0.size(1), graph_dim))
            similarity = zeros_incidence
            delta_H = zeros_incidence
            inc_logits = zeros_incidence
            M_v = ones_incidence
            H_hat = H0

        hhat_source_type_ids = source_type_ids.clone()
        hsl_delta_added = delta_H > MIN_INCIDENCE
        hhat_source_type_ids[hsl_delta_added] = self.source_name_to_id["hsl_delta"]
        causal_relation_adj, main_causal_rgat_active_edges = self.build_causal_conceptnet_relation_adj(
            H_hat,
            hhat_source_type_ids,
            support_metadata,
            node_id_map,
        )
        self.last_main_causal_rgat_active_edges = main_causal_rgat_active_edges

        if self.use_support_branch_only:
            graph_dim = self.HGNN2.out_channels
            x_orig = X_init.new_zeros((X_init.size(0), graph_dim))
            x_ref = x_orig
            E_doc = x_orig
            fused_events = support_repr
            pair_logits, pair_fusion_stats = self.fused_pair_classifier_forward(
                fused_events,
                pes_outputs["pair_repr"],
                mapped_pairs,
            )
            graph_for_alignment = fused_events
            graph_is_fused = True
        else:
            final_support_repr = support_repr if (self.use_support_branch and not self.merge_support_to_main_graph) else None
            # Soft PES handoff: build prob-weighted propagation graphs from the
            # FROZEN PES pair probabilities. This injects edge uncertainty /
            # gray-zone near-misses into the HGNN's weighted propagation without
            # touching the structure-learning targets (H_hat) or the per-epoch
            # learned gates -- so it is stable across epochs (the learned delta
            # gate was not, which broke single-model dev-selection).
            H0_prop, Hhat_prop = H0, H_hat
            _soft_mode = str(getattr(self.args, "graph_soft_mode", "off"))
            # eval-only: keep TRAINING graph == HI (identical optimization
            # trajectory and dev curve, so single-model dev-selection stays as
            # stable as HI's), and only enrich the graph at inference. This is
            # the only way to claim the soft-graph gain without the training-time
            # perturbation that moved the test peak to late epochs and broke
            # dev-selection in every always-on variant.
            _soft_eval_only = bool(getattr(self.args, "graph_soft_eval_only", False))
            _soft_apply = (_soft_mode != "off") and ((not _soft_eval_only) or (not self.training))
            if _soft_apply and pair_prob_matrix is not None and H0.numel() > 0:
                ppm = pair_prob_matrix.to(device=H0.device, dtype=H0.dtype)
                _floor = float(getattr(self.args, "soft_pes_floor", 0.10))
                _eye = torch.eye(H0.size(0), dtype=torch.bool, device=H0.device) if H0.size(0) == H0.size(1) else None
                def _soften(H):
                    gray = (ppm >= _floor) & (ppm < 0.5) & (H <= MIN_INCIDENCE)
                    if _eye is not None:
                        gray = gray & (~_eye)
                    if _soft_mode == "soft_h0":
                        # weight existing edges by PES prob + add gray-zone
                        s = torch.where(H > MIN_INCIDENCE, H * ppm, H)
                        s = s + torch.where(gray, ppm, torch.zeros_like(ppm))
                        if _eye is not None:  # keep self-loops at 1.0
                            s = torch.where(_eye & (H > MIN_INCIDENCE), torch.ones_like(s), s)
                    else:  # inject: keep binary skeleton, add gray-zone soft edges
                        s = H + torch.where(gray, ppm, torch.zeros_like(ppm))
                    return s.clamp(min=0.0, max=1.0)
                H0_prop, Hhat_prop = _soften(H0), _soften(H_hat)
            # --eig_pair_nodes: swap ONLY the propagation graph. Everything above
            # (H0/H_hat, the injections, their stats) is left untouched and still
            # reported; here the encoder runs over the lifted node set
            # (events ++ pairs) with an annotation-built incidence that contains no
            # PES-derived edges at all. The event rows come back out as E_doc so the
            # rest of the forward is unchanged; the pair rows are handed to the
            # classifier as the per-pair carrier that the events-only graph lacked.
            self.pair_fusion._eig_pair_state = None
            eig_active = False
            if self.use_eig_pair_nodes and (not self.use_hsl) and (not self.use_dtps):
                X_eig, H_eig = self.build_eig_graph(X_init, mapped_pairs)
                if H_eig is not None:
                    eig_active = True
                    eig_out = self.run_hypergraph_encoder(
                        X_eig, H_eig, support_repr=None, pair_prob_matrix=None
                    )
                    num_events = int(X_init.size(0))
                    x_orig = eig_out[:num_events]
                    x_ref = x_orig
                    E_doc = x_orig
                    if bool(getattr(self.args, "eig_pair_readout", True)):
                        self.pair_fusion._eig_pair_state = eig_out[num_events:]
            if eig_active:
                pass
            elif (not self.use_hsl) and (not self.use_dtps):
                x_orig = self.run_hypergraph_encoder(X_init, H0_prop, support_repr=final_support_repr,
                                                     pair_prob_matrix=pair_prob_matrix)
                x_ref = x_orig
                E_doc = x_orig
            else:
                x_orig = self.run_hypergraph_encoder(X_init, H0_prop, support_repr=final_support_repr,
                                                     pair_prob_matrix=pair_prob_matrix)
                x_ref = self.run_hypergraph_encoder(
                    X_init,
                    Hhat_prop,
                    support_repr=final_support_repr,
                    source_types=hhat_source_type_ids,
                    apply_source_attention=self.use_post_hsl_source_attention,
                    causal_relation_adj=causal_relation_adj,
                    apply_causal_relation_gat=self.use_causal_conceptnet_rgat,
                    pair_prob_matrix=pair_prob_matrix,
                )
                E_doc = self.fuse_dual_topology_embeddings(X_init, x_orig, x_ref)
            if self.use_support_branch and not self.merge_support_to_main_graph:
                if getattr(self.args, "event_fusion_mode", "off") == "off":
                    fused_events = None
                    causal_logits, pair_fusion_stats = self.pair_classifier_forward(
                        E_doc,
                        pes_outputs["pair_repr"],
                        mapped_pairs,
                    )
                    if self.use_dual_head and self.dual_head_gate is not None:
                        # Dual-head MoE: causal_head and support_head each emit
                        # their own pair logits; a per-pair gate (from PES pair
                        # repr) decides how to mix them. Motivated by data
                        # showing support_only > main_with_support; the support
                        # signal was previously only available indirectly via
                        # hier_support_proj into the HGNN encoder.
                        support_logits, _ = self.fused_pair_classifier_forward(
                            support_repr,
                            pes_outputs["pair_repr"],
                            mapped_pairs,
                        )
                        gate_logit = self.dual_head_gate(pes_outputs["pair_repr"])
                        alpha = torch.sigmoid(gate_logit)  # [P, 1]
                        pair_logits = alpha * causal_logits + (1.0 - alpha) * support_logits
                        self.last_dual_head_alpha_mean = float(alpha.detach().mean().item())
                    else:
                        pair_logits = causal_logits
                        self.last_dual_head_alpha_mean = 1.0
                    graph_for_alignment = E_doc
                    graph_is_fused = False
                else:
                    fused_events = self.fuse_event_representations(X_init, E_doc, support_repr)
                    pair_logits, pair_fusion_stats = self.fused_pair_classifier_forward(
                        fused_events,
                        pes_outputs["pair_repr"],
                        mapped_pairs,
                    )
                    graph_for_alignment = fused_events
                    graph_is_fused = True
            else:
                fused_events = None
                pair_logits, pair_fusion_stats = self.pair_classifier_forward(
                    E_doc,
                    pes_outputs["pair_repr"],
                    mapped_pairs,
                )
                graph_for_alignment = E_doc
                graph_is_fused = False

        pair_logits, loss_residual_boost, residual_boost_stats = apply_stage2_residual_boost(
            pair_logits,
            pes_outputs["pair_logits"],
            label,
            self.args,
        )
        # SCD (C1): single application point -- every branch's final pair_logits
        # flows through here (train AND eval), so the deconfounder is consistent.
        if self.scd_gate is not None:
            pair_logits = self._apply_scd_bias(pair_logits, pair_prob_matrix, mapped_pairs, node_id_map)
        zero = pair_logits.new_tensor(0.0)
        loss_pair = zero
        loss_edge = zero
        loss_inc = zero
        loss_cl = zero
        loss_coord = zero
        loss_pes_graph_align = zero
        loss_source_density = zero
        loss_adj = zero
        loss_total = zero
        loss_rdrop = zero
        coord_cosine = 0.0
        pes_graph_align_coverage = 0.0
        source_density_stats = {
            "source_density_loss": 0.0,
            "source_density_pred_mean": 0.0,
            "source_density_obs_mean": 0.0,
        }
        pair_data_stats = {
            "stage2_pair_weight_mean": 1.0,
            "stage2_pair_weight_max": 1.0,
            "stage2_pair_keep_ratio": 1.0,
            "stage2_hard_neg_kept": 0.0,
            "stage2_hard_neg_total": 0.0,
            "stage2_pes_residual_mean": 0.0,
            "stage2_pes_uncertainty_mean": 0.0,
            "stage2_pes_focus_scale": 1.0,
        }
        if label is not None:
            pair_sample_weight = None
            use_stage2_pair_data = (
                float(getattr(self.args, "stage2_pes_residual_focus_weight", 0.0)) > 0.0
                or float(getattr(self.args, "stage2_pes_uncertainty_focus_weight", 0.0)) > 0.0
                or float(getattr(self.args, "stage2_neg_pos_ratio", -1.0)) > 0.0
                or float(getattr(self.args, "stage2_hard_neg_threshold", -1.0)) >= 0.0
            )
            if self.training and use_stage2_pair_data:
                pair_sample_weight, pair_data_stats = build_stage2_pair_sample_weight(
                    pes_outputs["pair_probs"],
                    label,
                    self.args,
                    current_epoch=self.current_epoch,
                )
            # SCD (C2): discriminative hard-negative reweighting. Upweight gold=NONE
            # pairs sitting in high-firing topical neighborhoods (large b) so the
            # classifier learns to push down the confounded FPs -- via the loss,
            # WITHOUT lowering positive logits (unlike C1's blunt subtraction, so
            # it should be gentler on TPs / less threshold-fragile).
            scd_beta = float(getattr(self.args, "scd_hard_neg_beta", 0.0))
            if self.training and scd_beta > 0.0:
                b2, _ = self._topical_baseline(pair_prob_matrix, mapped_pairs, node_id_map)
                if b2 is not None:
                    lab = label.to(pair_logits.device).view(-1).float()
                    w_c2 = 1.0 + scd_beta * b2.to(pair_logits.dtype) * (1.0 - lab)
                    self.last_scd_c2_weight_mean = float(w_c2.detach().mean().item())
                    pair_sample_weight = w_c2 if pair_sample_weight is None else (pair_sample_weight * w_c2)
            loss_pair = pair_classification_loss(
                pair_logits,
                label,
                label_smoothing=float(getattr(self.args, "label_smoothing", 0.0)),
                focal_gamma=float(getattr(self.args, "focal_gamma", 0.0)),
                focal_alpha=float(getattr(self.args, "focal_alpha", -1.0)),
                logit_adjust=getattr(self, "_logit_adjust_vec", None),
                sample_weight=pair_sample_weight,
            )
            loss_pair = loss_pair + loss_residual_boost
            rdrop_alpha = max(float(getattr(self.args, "stage2_rdrop_alpha", 0.0)), 0.0)
            if self.training and rdrop_alpha > 0.0:
                pair_logits_rdrop_raw, _ = self.recompute_pair_logits_for_rdrop(
                    E_doc,
                    support_repr,
                    fused_events,
                    pes_outputs["pair_repr"],
                    mapped_pairs,
                )
                pair_logits_rdrop, _, _ = apply_stage2_residual_boost(
                    pair_logits_rdrop_raw,
                    pes_outputs["pair_logits"],
                    label,
                    self.args,
                )
                loss_rdrop = symmetric_kl_for_logits(pair_logits, pair_logits_rdrop)
                loss_pair = loss_pair + rdrop_alpha * loss_rdrop
            # #5 Born-Again self-distillation: add a KL term pulling the student
            # toward round-1 ENS soft labels (passed via pes_cache['ba_teacher']).
            # Graph construction is untouched -- the teacher only shapes the loss.
            ba_w = float(getattr(self.args, "born_again_weight", 0.0))
            ba_teacher = pes_cache.get("ba_teacher") if isinstance(pes_cache, dict) else None
            if ba_w > 0.0 and ba_teacher is not None and ba_teacher.numel() == label.numel():
                ba_T = max(float(getattr(self.args, "born_again_temp", 2.0)), 1e-3)
                t_pos = ba_teacher.to(pair_logits.device).view(-1).clamp(1e-6, 1.0 - 1e-6)
                valid = t_pos >= 0.0
                if valid.any():
                    teacher_dist = torch.stack((1.0 - t_pos, t_pos), dim=-1)[valid]
                    log_s = F.log_softmax(pair_logits[valid] / ba_T, dim=-1)
                    ba_kl = F.kl_div(log_s, teacher_dist, reduction="batchmean") * (ba_T ** 2)
                    loss_pair = loss_pair + ba_w * ba_kl
            if self.use_gold_struct_supervision and H_star is not None:
                edge_supervision = edge_logits if hyperedge_active else None
                y_edge_supervision = y_edge if hyperedge_active else None
                inc_supervision = inc_logits if incident_active else None
                loss_edge, loss_inc = structure_losses(
                    edge_supervision,
                    y_edge_supervision,
                    inc_supervision,
                    H_star,
                    ignore_diag=self.ignore_diag_in_inc_loss,
                    use_inc_pos_weight=getattr(self.args, "use_inc_pos_weight", True),
                    inc_pos_weight_max=getattr(self.args, "inc_pos_weight_max", 20.0),
                )
            if self.use_contrastive:
                loss_cl = hypergraph_contrastive_loss(x_orig, x_ref, H0)
            if schedule["warmup_done"]:
                loss_coord, coord_cosine = self.compute_coordination_loss(E_doc, support_repr)
                loss_pes_graph_align, pes_graph_align_coverage = self.compute_pes_graph_alignment_loss(
                    pes_outputs["pair_repr"],
                    graph_for_alignment,
                    mapped_pairs,
                    graph_is_fused,
                )
            if self.source_density_module is not None:
                loss_source_density, source_density_stats = self.source_density_module(
                    H_hat,
                    hhat_source_type_ids,
                )
            # Supervise the discovery head with the gold-H* adjacency BCE when
            # --direct_causal_graph OR switch B (--hg_direct_logit_feat) is on, so
            # the scorer whose logits feed the classifier is actually trained.
            if (
                (self.use_direct_causal_graph or self.hg_direct_logit_feat)
                and direct_A_logits is not None
                and H_star is not None
            ):
                _adj_mask = ~torch.eye(H_star.size(0), dtype=torch.bool, device=H_star.device)
                _adj_pw = compute_incidence_pos_weight(
                    H_star.to(dtype=direct_A_logits.dtype),
                    _adj_mask,
                    max_pos_weight=getattr(self.args, "inc_pos_weight_max", 20.0),
                )
                loss_adj = F.binary_cross_entropy_with_logits(
                    direct_A_logits.masked_select(_adj_mask),
                    H_star.to(dtype=direct_A_logits.dtype).masked_select(_adj_mask),
                    pos_weight=_adj_pw,
                )
            loss_total = total_loss_fn(
                loss_pair,
                loss_edge,
                loss_inc,
                loss_cl,
                loss_coord,
                loss_pes_graph_align,
                loss_source_density,
                self.args.lambda_edge,
                self.args.lambda_inc,
                self.args.lambda_cl,
                getattr(self.args, "lambda_coord", 0.0),
                getattr(self.args, "lambda_pes_graph_align", 0.0),
                getattr(self.args, "lambda_source_density", 0.0),
            )
            loss_total = loss_total + float(getattr(self.args, "lambda_adj", 1.0)) * loss_adj
            # branch de-redundancy: force the support view to carry NEW information
            _bd = float(getattr(self.args, 'lambda_branch_decorr', 0.0))
            if self.training and _bd > 0.0 and getattr(self, '_decorr_views', None) is not None:
                _va, _vb = self._decorr_views
                loss_total = loss_total + _bd * branch_decorrelation_loss(_va, _vb)
                self._decorr_views = None
            # 招2 Joint Constrained Learning: soft transitivity penalty on the
            # trainable pair classifier (frozen PES untouched).
            jcl_w = float(getattr(self.args, "jcl_transitivity_weight", 0.0))
            if self.training and jcl_w > 0.0 and mapped_pairs is not None and mapped_pairs.numel() > 0:
                loss_jcl = jcl_transitivity_loss(
                    pair_logits,
                    mapped_pairs,
                    thresh=float(getattr(self.args, "jcl_transitivity_thresh", 0.5)),
                    max_triples=int(getattr(self.args, "jcl_max_triples", 20000)),
                )
                loss_total = loss_total + jcl_w * loss_jcl

        delta_ratio_den = max(int(((H0 > 0) & incidence_mask).sum().item()), 1)
        mean_inc_keep = M_v.masked_select(incidence_mask).mean().item() if incidence_mask.sum().item() > 0 else 1.0
        incidence_precision, incidence_recall, incidence_f1 = incidence_prf(
            H_hat,
            H_star,
            ignore_diag=self.ignore_diag_in_inc_loss,
        )
        inc_probs = torch.sigmoid(inc_logits).clamp(EPS, 1.0 - EPS) if incident_active else M_v.clamp(EPS, 1.0 - EPS)
        inc_supervision_target = H_star if H_star is not None else H0
        inc_prob_mean = inc_probs.masked_select(incidence_mask).mean().item() if incidence_mask.sum().item() > 0 else 1.0
        pos_mask = incidence_mask & (inc_supervision_target > 0)
        neg_mask = incidence_mask & (inc_supervision_target <= 0)
        inc_prob_pos_mean = inc_probs.masked_select(pos_mask).mean().item() if pos_mask.any().item() else 0.0
        inc_prob_neg_mean = inc_probs.masked_select(neg_mask).mean().item() if neg_mask.any().item() else 0.0
        inc_pos_weight = compute_incidence_pos_weight(
            inc_supervision_target.to(dtype=H0.dtype),
            incidence_mask
            if not self.ignore_diag_in_inc_loss
            else incidence_mask & ~torch.eye(H0.size(0), dtype=torch.bool, device=H0.device),
            max_pos_weight=getattr(self.args, "inc_pos_weight_max", 20.0),
        )
        hhat_h0_change_ratio = (
            ((H_hat > 0) != (H0 > 0)).masked_select(incidence_mask).float().mean().item()
            if incidence_mask.sum().item() > 0 else 0.0
        )

        return {
            "logits": pair_logits,
            "pair_probs": pes_outputs["pair_probs"],
            "pair_logits_pes": pes_outputs["pair_logits"],
            "pair_repr_pes": pes_outputs["pair_repr"],
            "mapped_pair_index": mapped_pairs,
            "X_init": X_init,
            "E_doc": E_doc,
            "support_repr": support_repr,
            "fused_events": fused_events,
            "H0": H0,
            "H_tilde": H_tilde,
            "H_hat": H_hat,
            "H_star": H_star,
            "delta_H": delta_H,
            "similarity": similarity,
            "edge_logits": edge_logits,
            "inc_logits": inc_logits,
            "edge_probs": z_e,
            "edge_gates": m,
            "inc_gates": M_v,
            "loss_pair": loss_pair,
            "loss_edge": loss_edge,
            "loss_inc": loss_inc,
            "loss_cl": loss_cl,
            "loss_coord": loss_coord,
            "loss_pes_graph_align": loss_pes_graph_align,
            "loss_source_density": loss_source_density,
            "loss_rdrop": loss_rdrop,
            "loss_residual_boost": loss_residual_boost,
            "loss_total": loss_total,
            "stats": {
                "pair_fusion_method_id": float(["concat", "gated", "attn", "attn_residual", "bilinear", "full"].index(
                    getattr(self.pair_fusion, "method", "full")
                )),
                "pair_fusion_gate_mean": pair_fusion_stats["pair_fusion_gate_mean"],
                "pair_fusion_attn_mean": pair_fusion_stats["pair_fusion_attn_mean"],
                "pair_fusion_bilinear_norm": pair_fusion_stats["pair_fusion_bilinear_norm"],
                "dtps_alpha_mean": self.last_dtps_alpha_mean,
                "dual_head_alpha_mean": self.last_dual_head_alpha_mean,
                "dtps_beta_mean": self.last_dtps_beta_mean,
                "conceptnet_causal_prior_edges": conceptnet_causal_prior_edges,
                "conceptnet_semantic_main_edges": conceptnet_semantic_main_edges if
                    bool(getattr(self.args, "conceptnet_semantic_to_main", False)) else 0.0,
                "merged_support_prior_edges": merged_support_prior_edges,
                "coord_cosine": coord_cosine,
                "pes_graph_align_coverage": pes_graph_align_coverage,
                "source_density_loss": source_density_stats["source_density_loss"],
                "source_density_pred_mean": source_density_stats["source_density_pred_mean"],
                "source_density_obs_mean": source_density_stats["source_density_obs_mean"],
                "stage2_pair_weight_mean": pair_data_stats["stage2_pair_weight_mean"],
                "stage2_pair_weight_max": pair_data_stats["stage2_pair_weight_max"],
                "stage2_pair_keep_ratio": pair_data_stats["stage2_pair_keep_ratio"],
                "stage2_hard_neg_kept": pair_data_stats["stage2_hard_neg_kept"],
                "stage2_hard_neg_total": pair_data_stats["stage2_hard_neg_total"],
                "stage2_pes_residual_mean": pair_data_stats["stage2_pes_residual_mean"],
                "stage2_pes_uncertainty_mean": pair_data_stats["stage2_pes_uncertainty_mean"],
                "stage2_pes_focus_scale": pair_data_stats["stage2_pes_focus_scale"],
                "stage2_residual_boost_alpha": residual_boost_stats["stage2_residual_boost_alpha"],
                "stage2_residual_correction_abs": residual_boost_stats["stage2_residual_correction_abs"],
                "stage2_residual_target_loss": residual_boost_stats["stage2_residual_target_loss"],
                "stage2_rdrop_loss": float(loss_rdrop.detach().item()) if torch.is_tensor(loss_rdrop) else 0.0,
                "stage2_main_dropedge_actual": stage2_main_dropedge_actual,
                "stage2_support_dropedge_rate": support_stats["stage2_support_dropedge_rate"],
                "post_hsl_source_attention_mean": self.last_post_hsl_source_attention_mean,
                "main_causal_rgat_relation_attention_mean": self.last_main_causal_rgat_relation_attention_mean,
                "main_causal_rgat_relation_gate_mean": self.last_main_causal_rgat_relation_gate_mean,
                "main_causal_rgat_outer_gate_mean": self.last_main_causal_rgat_outer_gate_mean,
                "main_causal_rgat_active_edges": self.last_main_causal_rgat_active_edges,
                "mean_edge_keep": m.mean().item(),
                "mean_inc_keep": mean_inc_keep,
                "delta_ratio": float(delta_H.sum().item()) / float(delta_ratio_den),
                "avg_h0_edge_size": H0.sum(dim=0).mean().item(),
                "avg_hhat_edge_size": H_hat.sum(dim=0).mean().item(),
                "avg_hstar_edge_size": H_star.sum(dim=0).mean().item() if H_star is not None else 0.0,
                "inc_precision": incidence_precision,
                "inc_recall": incidence_recall,
                "inc_f1": incidence_f1,
                "hhat_h0_change_ratio": hhat_h0_change_ratio,
                "inc_prob_mean": inc_prob_mean,
                "inc_prob_pos_mean": inc_prob_pos_mean,
                "inc_prob_neg_mean": inc_prob_neg_mean,
                "inc_pos_weight": inc_pos_weight.item() if inc_pos_weight is not None else 1.0,
                "incident_active": float(incident_active),
                "delta_active": float(delta_active),
                "support_sentence_hyperedges": support_stats["support_sentence_hyperedges"],
                "support_coref_hyperedges": support_stats["support_coref_hyperedges"],
                "support_participant_hyperedges": support_stats["support_participant_hyperedges"],
                "support_dependency_hyperedges": support_stats["support_dependency_hyperedges"],
                "support_semantic_hyperedges": support_stats["support_semantic_hyperedges"],
                "support_conceptnet_semantic_hyperedges": support_stats["support_conceptnet_semantic_hyperedges"],
                "support_semantic_edges": support_stats["support_semantic_edges"],
                "support_conceptnet_semantic_edges": support_stats["support_conceptnet_semantic_edges"],
                "support_active_nodes": support_stats["support_active_nodes"],
                "support_mean_edge_keep": support_stats["support_mean_edge_keep"],
                "support_mean_inc_keep": support_stats["support_mean_inc_keep"],
                "support_delta_ratio": support_stats["support_delta_ratio"],
                "support_incident_active": support_stats["support_incident_active"],
                "support_delta_active": support_stats["support_delta_active"],
                "support_dynamic_type_weight_mean": support_stats["support_dynamic_type_weight_mean"],
                "support_rgat_relation_attention_mean": support_stats["support_rgat_relation_attention_mean"],
                "support_rgat_relation_gate_mean": support_stats["support_rgat_relation_gate_mean"],
            },
        }
