import math

import torch
import torch.nn as nn
import torch.nn.functional as F


EPS = 1e-6
CONTRAST_EPS = 1e-2
CONTRAST_TEMP = 0.5


def build_pred_hypergraph(pair_scores, threshold, add_self=True):
    """Build an initial predicted incidence matrix from pair scores.

    Args:
        pair_scores (torch.Tensor): Dense pair score matrix of shape [N, N].
        threshold (float): Positive edge threshold.
        add_self (bool): Whether to force diagonal self-incidence.

    Returns:
        torch.Tensor: Binary incidence matrix H0 of shape [N, N].
    """
    h0 = (pair_scores >= threshold).to(dtype=pair_scores.dtype)
    if add_self:
        h0 = h0.clone()
        h0.fill_diagonal_(1.0)
    return h0


def build_gold_hypergraph(gold_pair_labels, add_self=True):
    """Build a gold incidence matrix from dense pair labels.

    Args:
        gold_pair_labels (torch.Tensor): Dense binary label matrix [N, N].
        add_self (bool): Whether to force diagonal self-incidence.

    Returns:
        torch.Tensor: Binary incidence matrix H_star of shape [N, N].
    """
    h_star = (gold_pair_labels > 0).to(dtype=gold_pair_labels.dtype)
    if add_self:
        h_star = h_star.clone()
        h_star.fill_diagonal_(1.0)
    return h_star


def structure_edge_labels_from_gold(H_star, ignore_diag=False):
    """Derive hyperedge existence labels from a gold incidence matrix.

    Args:
        H_star (torch.Tensor): Gold incidence matrix [N, N].

    Returns:
        torch.Tensor: Edge labels of shape [E].
    """
    if ignore_diag and H_star.size(0) == H_star.size(1):
        mask = ~torch.eye(H_star.size(0), dtype=torch.bool, device=H_star.device)
        source = H_star.masked_fill(~mask, 0.0)
    else:
        source = H_star
    labels = (source.max(dim=0).values > 0).to(H_star.dtype)
    return labels


def build_delta_h(H0, similarity, p_add, pes_uncertainty=None, uncertainty_weight=0.0):
    """Select binary residual incidences from node-hyperedge similarity.

    When ``pes_uncertainty`` is provided and ``uncertainty_weight > 0`` the
    selection score is ``similarity + uncertainty_weight * pes_uncertainty``.
    The idea is to make HSL specifically target PES false negatives: pairs
    that PES is uncertain about AND that have high semantic similarity are
    the most likely missing causal edges, while pairs PES is already very
    sure of (high or low) are left alone.

    Args:
        H0 (torch.Tensor): Initial incidence matrix [N, E].
        similarity (torch.Tensor): Similarity matrix S [N, E].
        p_add (float): Ratio of added incidences relative to existing
            non-zero incidences in H0.
        pes_uncertainty (torch.Tensor or None): Per-cell PES uncertainty
            score in [0, 1], typically ``2 * |prob - 0.5|``-flipped so that
            uncertain pairs score high. Shape [N, E] aligned with H0.
        uncertainty_weight (float): Weight for the uncertainty term.

    Returns:
        torch.Tensor: Binary residual incidence matrix delta_H [N, E].
    """
    delta_h = torch.zeros_like(H0)
    if p_add <= 0:
        return delta_h

    existing = (H0 > 0).sum().item()
    if existing <= 0:
        return delta_h

    num_add = int(math.ceil(existing * p_add))
    if num_add <= 0:
        return delta_h

    allowed = (H0 <= 0)
    if allowed.sum().item() == 0:
        return delta_h

    score = similarity
    if pes_uncertainty is not None and float(uncertainty_weight) > 0.0:
        unc = pes_uncertainty.to(device=similarity.device, dtype=similarity.dtype)
        # broadcast-safe combine: similarity drives semantic plausibility,
        # uncertainty up-weights edges PES is least sure about.
        score = similarity + float(uncertainty_weight) * unc

    flat_scores = score.masked_fill(~allowed, float("-inf")).view(-1)
    num_add = min(num_add, int(allowed.sum().item()))
    if num_add <= 0:
        return delta_h

    topk = torch.topk(flat_scores, k=num_add)
    valid = torch.isfinite(topk.values)
    if valid.sum().item() == 0:
        return delta_h
    delta_h.view(-1)[topk.indices[valid]] = 1.0
    return delta_h


def build_delta_h_pes_gated(H0, inc_logits, pes_prob, tau_low=0.30, tau_high=0.50,
                            tau_add=0.50, max_add_ratio=1.0, training=False):
    """PES-near-miss + supervised-gate residual incidence (ECI-specific).

    The cosine-top-k ``build_delta_h`` adds edges by node-hyperedge embedding
    homophily, which is wrong for causality (cause/effect need not be similar)
    and is non-learnable. This variant instead targets PES false negatives:

      * Candidates are positions with NO edge in ``H0`` whose PES pair
        probability sits in the gray zone ``[tau_low, tau_high)`` -- pairs PES
        scored just below the H0 decision threshold (the likely missing edges).
      * Among candidates an edge is added only where the L_inc-SUPERVISED gate
        ``sigmoid(inc_logits) >= tau_add`` (learned, not cosine).
      * Thresholded, not top-k: when nothing clears the bar, zero edges are
        added (no forced noise injection).
      * ``max_add_ratio`` caps additions relative to existing edges as a safety
        valve against densification blow-ups.

    Returns a gate-weighted soft residual during training and a hard {0,1}
    residual at eval, aligned with ``H0`` [N, E].
    """
    delta = torch.zeros_like(H0)
    if inc_logits is None or pes_prob is None:
        return delta
    pes_prob = pes_prob.to(device=H0.device, dtype=H0.dtype)
    inc_logits = inc_logits.to(device=H0.device, dtype=H0.dtype)
    if pes_prob.shape != H0.shape or inc_logits.shape != H0.shape:
        return delta

    gate = torch.sigmoid(inc_logits)
    candidate = (H0 <= 0) & (pes_prob >= float(tau_low)) & (pes_prob < float(tau_high))
    if candidate.size(0) == candidate.size(1):
        candidate = candidate.clone()
        candidate.fill_diagonal_(False)
    accepted = candidate & (gate >= float(tau_add))
    if accepted.sum().item() == 0:
        return delta

    if max_add_ratio and float(max_add_ratio) > 0:
        existing = int((H0 > 0).sum().item())
        max_add = int(math.ceil(max(existing, 1) * float(max_add_ratio)))
        if int(accepted.sum().item()) > max_add:
            masked_gate = gate.masked_fill(~accepted, float("-inf")).view(-1)
            topk = torch.topk(masked_gate, k=max_add)
            keep = torch.zeros_like(masked_gate, dtype=torch.bool)
            keep[topk.indices] = torch.isfinite(topk.values)
            accepted = keep.view_as(accepted)

    if training:
        delta = torch.where(accepted, gate, torch.zeros_like(gate))
    else:
        delta = accepted.to(dtype=H0.dtype)
    return delta


def compose_refined_incidence(H0, delta_H, M_e, M_v, keep_diag=True, training=False):
    """Compose the final refined incidence matrix.

    Args:
        H0 (torch.Tensor): Initial incidence matrix [N, E].
        delta_H (torch.Tensor): Residual incidence matrix [N, E].
        M_e (torch.Tensor): Broadcast hyperedge gate mask [N, E].
        M_v (torch.Tensor): Incidence gate mask [N, E].
        keep_diag (bool): Whether to fix diagonal self-incidence to 1.
        training (bool): Whether the caller is in training mode.

    Returns:
        torch.Tensor: Binary refined incidence matrix H_hat [N, E].
    """
    base = (H0 + delta_H).clamp(max=1.0)
    refined = M_e * M_v * base
    if not training:
        refined = (refined >= 0.5).to(dtype=base.dtype)
    if keep_diag and refined.size(0) == refined.size(1):
        refined = refined.clone()
        refined.fill_diagonal_(0.0)
        refined = refined + torch.eye(refined.size(0), dtype=refined.dtype, device=refined.device)
    return refined.clamp_(0.0, 1.0)


def compute_incidence_pos_weight(target, mask, max_pos_weight=None):
    """Compute a dynamic scalar pos_weight for masked incidence BCE.

    Args:
        target (torch.Tensor): Dense binary incidence targets [N, N].
        mask (torch.Tensor): Boolean mask over valid incidence positions [N, N].
        max_pos_weight (float or None): Optional upper bound for the scalar
            positive-class weight.

    Returns:
        torch.Tensor or None: Scalar pos_weight tensor on the same device as
        ``target``, or ``None`` when the masked labels are single-class.
    """
    if mask.sum().item() == 0:
        return None

    masked_target = target.masked_select(mask)
    num_positive = masked_target.sum()
    num_negative = masked_target.numel() - num_positive
    if num_positive.item() <= 0 or num_negative.item() <= 0:
        return None

    pos_weight = (num_negative / num_positive.clamp_min(EPS)).clamp_min(1.0)
    if max_pos_weight is not None and max_pos_weight > 0:
        pos_weight = pos_weight.clamp(max=float(max_pos_weight))
    return pos_weight


def structure_losses(edge_logits, y_edge, inc_logits, H_star, ignore_diag=True,
                     use_inc_pos_weight=True, inc_pos_weight_max=20.0):
    """Compute edge-level and incidence-level structure supervision losses.

    Args:
        edge_logits (torch.Tensor or None): Hyperedge gate logits [N].
        y_edge (torch.Tensor or None): Hyperedge existence labels [N].
        inc_logits (torch.Tensor or None): Incidence gate logits [N, N].
        H_star (torch.Tensor or None): Gold incidence matrix [N, N].
        ignore_diag (bool): Whether to exclude diagonal incidences from BCE.
        use_inc_pos_weight (bool): Whether to reweight positive incidences by
            the masked negative/positive ratio.
        inc_pos_weight_max (float): Maximum dynamic positive-class weight.

    Returns:
        tuple: (L_edge, L_inc)
    """
    device = None
    if edge_logits is not None:
        device = edge_logits.device
    elif inc_logits is not None:
        device = inc_logits.device
    elif H_star is not None:
        device = H_star.device
    else:
        device = torch.device("cpu")

    zero = torch.tensor(0.0, device=device)
    if edge_logits is None or y_edge is None:
        loss_edge = zero
    else:
        loss_edge = F.binary_cross_entropy_with_logits(edge_logits, y_edge)

    if inc_logits is None or H_star is None:
        loss_inc = zero
    else:
        target = H_star.to(dtype=inc_logits.dtype)
        if ignore_diag and target.size(0) == target.size(1):
            mask = ~torch.eye(target.size(0), dtype=torch.bool, device=target.device)
        else:
            mask = torch.ones_like(target, dtype=torch.bool)
        if mask.sum().item() == 0:
            loss_inc = zero
        else:
            selected_logits = inc_logits.masked_select(mask)
            selected_target = target.masked_select(mask)
            pos_weight = None
            if use_inc_pos_weight:
                pos_weight = compute_incidence_pos_weight(target, mask, max_pos_weight=inc_pos_weight_max)
            loss_inc = F.binary_cross_entropy_with_logits(
                selected_logits,
                selected_target,
                pos_weight=pos_weight,
            )
    return loss_edge, loss_inc


def hypergraph_contrastive_loss(x_orig, x_ref, H0):
    """Compute the intra-hyperedge contrastive loss on two structure views.

    Args:
        x_orig (torch.Tensor): Node embeddings from the original view [N, D].
        x_ref (torch.Tensor): Node embeddings from the refined view [N, D].
        H0 (torch.Tensor): Initial incidence matrix [N, N].

    Returns:
        torch.Tensor: Scalar contrastive loss.
    """
    if x_orig.size(0) <= 1:
        return x_orig.new_tensor(0.0)

    x_orig = torch.nan_to_num(x_orig, nan=0.0, posinf=1e4, neginf=-1e4)
    x_ref = torch.nan_to_num(x_ref, nan=0.0, posinf=1e4, neginf=-1e4)
    orig = F.normalize(x_orig, dim=-1, eps=CONTRAST_EPS)
    ref = F.normalize(x_ref, dim=-1, eps=CONTRAST_EPS)
    co_membership = (torch.matmul(H0, H0.transpose(0, 1)) > 0)
    temperature = max(float(CONTRAST_TEMP), CONTRAST_EPS)

    losses = []
    for idx in range(orig.size(0)):
        neighborhood = torch.nonzero(co_membership[idx], as_tuple=False).view(-1)
        if neighborhood.numel() <= 1:
            continue
        orig_neigh = neighborhood[neighborhood != idx]
        if orig_neigh.numel() == 0:
            continue
        sim_pos = torch.sum(orig[idx] * ref[idx], dim=-1) / temperature
        sim_neg = torch.cat(
            (
                torch.matmul(orig[orig_neigh], orig[idx]) / temperature,
                torch.matmul(ref[neighborhood], orig[idx]) / temperature,
            ),
            dim=0,
        )
        loss_term = -sim_pos + torch.logsumexp(sim_neg, dim=0)
        if torch.isfinite(loss_term):
            losses.append(loss_term)

    if not losses:
        return x_orig.new_tensor(0.0)
    return torch.stack(losses).mean()


def incidence_prf(pred_h, gold_h, ignore_diag=True):
    """Compute incidence precision/recall/F1 between two dense incidences.

    Args:
        pred_h (torch.Tensor): Predicted incidence matrix [N, N].
        gold_h (torch.Tensor): Gold incidence matrix [N, N].
        ignore_diag (bool): Whether to ignore diagonal positions.

    Returns:
        tuple: (precision, recall, f1)
    """
    if pred_h is None or gold_h is None:
        return 0.0, 0.0, 0.0
    mask = torch.ones_like(pred_h, dtype=torch.bool)
    if ignore_diag and pred_h.size(0) == pred_h.size(1):
        mask.fill_diagonal_(False)
    pred = pred_h.masked_select(mask) >= 0.5
    gold = gold_h.masked_select(mask) > 0
    tp = (pred & gold).sum().item()
    fp = (pred & ~gold).sum().item()
    fn = (~pred & gold).sum().item()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, EPS)
    return precision, recall, f1


class HypergraphStructureLearner(nn.Module):
    """HSL-style structure learner for document-level causal hypergraphs."""

    def __init__(self, edge_input_dim, encoded_dim, hidden_dim, num_heads, use_hyperedge_sampling=True,
                 use_incident_sampling=True, use_delta_h=True, similarity_mode="cosine", csc_gamma=0.5):
        super().__init__()
        self.use_hyperedge_sampling = use_hyperedge_sampling
        self.use_incident_sampling = use_incident_sampling
        self.use_delta_h = use_delta_h
        self.similarity_mode = str(similarity_mode)
        self.csc_gamma = float(csc_gamma)

        self.edge_gate = nn.Linear(edge_input_dim, 1)
        self.incident_mlp = nn.Sequential(
            nn.Linear(encoded_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.sim_weights = nn.Parameter(torch.ones(num_heads, encoded_dim))

    def _sample_gate(self, logits, tau, training):
        probs = torch.sigmoid(logits).clamp(EPS, 1.0 - EPS)
        if training:
            tau = max(float(tau), EPS)
            u0 = torch.rand_like(logits).clamp(EPS, 1.0 - EPS)
            u1 = torch.rand_like(logits).clamp(EPS, 1.0 - EPS)
            eps0 = -torch.log(-torch.log(u0))
            eps1 = -torch.log(-torch.log(u1))
            logit = torch.log(probs) - torch.log1p(-probs)
            sample = torch.sigmoid((logit + eps0 - eps1) / tau)
        else:
            sample = (probs >= 0.5).to(dtype=probs.dtype)
        return probs, sample

    def hyperedge_sampling(self, H0, X_init, tau_e, training):
        """Sample hyperedge-level gates.

        Args:
            H0 (torch.Tensor): Initial incidence matrix [N, N].
            X_init (torch.Tensor): Initial node embeddings [N, D].
            tau_e (float): Gumbel-Sigmoid temperature.
            training (bool): Whether the model is in training mode.

        Returns:
            tuple: edge_logits [N], z_e [N], m [N], M_e [N, N], H_tilde [N, N]
        """
        if not self.use_hyperedge_sampling:
            edge_logits = H0.new_zeros(H0.size(1))
            z_e = H0.new_ones(H0.size(1))
            m = H0.new_ones(H0.size(1))
        else:
            hyperedge_repr = self._compute_hyperedge_repr(X_init, H0)
            edge_logits = self.edge_gate(hyperedge_repr).squeeze(-1)
            z_e, m = self._sample_gate(edge_logits, tau_e, training)
        M_e = m.unsqueeze(0).expand(H0.size(0), -1)
        H_tilde = M_e * H0
        return edge_logits, z_e, m, M_e, H_tilde

    @staticmethod
    def _feature_prefix(feature):
        feature = str(feature)
        if "=" in feature:
            return feature.split("=", 1)[0]
        if ":" in feature:
            return feature.split(":", 1)[0]
        return feature

    @staticmethod
    def _edge_feature_sets(node_discrete_features, incidence):
        edge_features = []
        for edge_idx in range(int(incidence.size(1))):
            members = torch.nonzero(incidence[:, edge_idx] > EPS, as_tuple=False).view(-1)
            merged = set()
            for member in members:
                member_idx = int(member.item())
                if 0 <= member_idx < len(node_discrete_features):
                    merged.update(node_discrete_features[member_idx])
            edge_features.append(frozenset(merged))
        return edge_features

    def _compute_causal_similarity(self, x_tilde, node_discrete_features, incidence):
        if (
            not node_discrete_features
            or incidence is None
            or incidence.numel() == 0
            or incidence.size(1) == 0
        ):
            return None
        edge_features = self._edge_feature_sets(node_discrete_features, incidence)
        scores = x_tilde.new_zeros((x_tilde.size(0), len(edge_features)))
        conflict_prefixes = {"event_type", "sent_bucket", "pos_bucket", "mention_len"}
        for node_idx in range(int(x_tilde.size(0))):
            if node_idx >= len(node_discrete_features):
                continue
            node_features = node_discrete_features[node_idx]
            node_features = frozenset(str(feature) for feature in node_features)
            if not node_features:
                continue
            node_by_prefix = {}
            for feature in node_features:
                node_by_prefix.setdefault(self._feature_prefix(feature), set()).add(feature)
            for edge_idx, edge_feature_set in enumerate(edge_features):
                if not edge_feature_set:
                    continue
                overlap = len(node_features.intersection(edge_feature_set))
                conflict = 0
                for prefix in conflict_prefixes:
                    node_values = node_by_prefix.get(prefix)
                    if not node_values:
                        continue
                    edge_values = {
                        feature for feature in edge_feature_set
                        if self._feature_prefix(feature) == prefix
                    }
                    if edge_values and node_values.isdisjoint(edge_values):
                        conflict += 1
                denom = math.sqrt(max(len(node_features), 1) * max(len(edge_feature_set), 1))
                scores[node_idx, edge_idx] = (float(overlap) - self.csc_gamma * float(conflict)) / denom
        return scores

    def _compute_weighted_cosine_similarity(self, x_tilde, h, num_heads):
        """Compute multi-head weighted cosine similarity S."""
        weights = F.softplus(self.sim_weights[:num_heads])
        x_weighted = F.normalize(x_tilde.unsqueeze(0) * weights.unsqueeze(1), dim=-1, eps=EPS)
        h_weighted = F.normalize(h.unsqueeze(0) * weights.unsqueeze(1), dim=-1, eps=EPS)
        return torch.einsum("hnd,hmd->nm", x_weighted, h_weighted) / float(num_heads)

    def compute_node_hyperedge_similarity(self, x_tilde, h, num_heads, node_discrete_features=None, incidence=None):
        """Compute node-hyperedge similarity S.

        Args:
            x_tilde (torch.Tensor): Node embeddings [N, D].
            h (torch.Tensor): Hyperedge embeddings [N, D].
            num_heads (int): Number of similarity heads to use.
            node_discrete_features (list[set] or None): Optional CSC features.
            incidence (torch.Tensor or None): Incidence used to aggregate CSC
                features into hyperedge feature sets.

        Returns:
            torch.Tensor: Similarity matrix [N, E].
        """
        if self.similarity_mode == "csc":
            csc = self._compute_causal_similarity(x_tilde, node_discrete_features, incidence)
            if csc is not None:
                return csc
        return self._compute_weighted_cosine_similarity(x_tilde, h, num_heads)

    def incident_node_sampling(self, x_tilde, h, tau_v, training):
        """Sample incidence-level gates.

        Args:
            x_tilde (torch.Tensor): Node embeddings [N, D].
            h (torch.Tensor): Hyperedge embeddings [N, D].
            tau_v (float): Gumbel-Sigmoid temperature.
            training (bool): Whether the model is in training mode.

        Returns:
            tuple: inc_logits [N, N], M_v [N, N]
        """
        if not self.use_incident_sampling:
            inc_logits = x_tilde.new_zeros(x_tilde.size(0), h.size(0))
            M_v = x_tilde.new_ones(x_tilde.size(0), h.size(0))
            return inc_logits, M_v

        node_feat = x_tilde.unsqueeze(1).expand(-1, h.size(0), -1)
        edge_feat = h.unsqueeze(0).expand(x_tilde.size(0), -1, -1)
        pair_feat = torch.cat((node_feat, edge_feat), dim=-1)
        inc_logits = self.incident_mlp(pair_feat).squeeze(-1)
        _, M_v = self._sample_gate(inc_logits, tau_v, training)
        return inc_logits, M_v

    def build_delta_h(self, H0, similarity, p_add, pes_uncertainty=None, uncertainty_weight=0.0):
        """Wrapper for residual incidence construction.

        Supports the PES-uncertainty-weighted scoring so HSL can specifically
        target pairs that PES is least confident about.
        """
        if not self.use_delta_h:
            return torch.zeros_like(H0)
        return build_delta_h(
            H0,
            similarity,
            p_add,
            pes_uncertainty=pes_uncertainty,
            uncertainty_weight=uncertainty_weight,
        )

    def build_delta_h_pes_gated(self, H0, inc_logits, pes_prob, tau_low, tau_high,
                                tau_add, max_add_ratio, training):
        """Wrapper for PES-near-miss + supervised-gate residual incidence."""
        if not self.use_delta_h:
            return torch.zeros_like(H0)
        return build_delta_h_pes_gated(
            H0, inc_logits, pes_prob,
            tau_low=tau_low, tau_high=tau_high, tau_add=tau_add,
            max_add_ratio=max_add_ratio, training=training,
        )

    @staticmethod
    def _compute_hyperedge_repr(node_repr, incidence):
        edge_size = incidence.sum(dim=0, keepdim=False)
        safe_edge_size = edge_size.clamp_min(1.0).unsqueeze(-1)
        hyperedge_repr = incidence.transpose(0, 1).matmul(node_repr) / safe_edge_size
        empty = edge_size <= 0
        if empty.any():
            hyperedge_repr = hyperedge_repr.clone()
            empty_index = torch.nonzero(empty, as_tuple=False).view(-1)
            in_range = empty_index < node_repr.size(0)
            if in_range.any().item():
                safe_index = empty_index[in_range]
                hyperedge_repr[safe_index] = node_repr[safe_index]
        return hyperedge_repr
