# coding: UTF-8
"""Query-conditioned experts for undirected event causality identification.

The causal SEAL expert in this module deliberately has a narrow input
contract: it can only see predicted, same-sentence CAUSAL edges.  Coreference
transfer and heterogeneous/support-graph evidence are separate experts and are
never inserted into that causal adjacency.

All graph topology is derived from ``pair_probs`` and metadata.  Gold labels
are accepted only by :class:`QueryExpertFramework` for auxiliary
classification losses; the graph-building functions do not accept labels.
"""

from __future__ import absolute_import, division, print_function

import math
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F


EPS = 1e-6
EXPERT_NAMES = ("base", "transfer", "seal", "aux")
QUERY_EXPERT_VERSION = "query-final-qcond-base-mask-typed-residual-v1"


def _as_sentence_tensor(sentence_ids, device):
    if torch.is_tensor(sentence_ids):
        return sentence_ids.to(device=device, dtype=torch.long).view(-1)
    return torch.tensor(list(sentence_ids), dtype=torch.long, device=device)


def canonical_concept_pairs(event_id, mention_to_concept):
    """Map mention pairs to canonical undirected concept-pair keys."""
    pair_index = event_id.long()
    concept = mention_to_concept.long()
    left = concept[pair_index[:, 0]]
    right = concept[pair_index[:, 1]]
    return torch.stack((torch.minimum(left, right), torch.maximum(left, right)), dim=-1)


def build_intra_causal_edge_table(
    pair_probs,
    event_id,
    mention_to_concept,
    sentence_ids,
    threshold=0.5,
):
    """Build a homogeneous undirected CAUSAL graph from predicted intra edges.

    Only same-sentence predictions at or above ``threshold`` are retained.
    Coreferent mentions are quotiented through ``mention_to_concept``.  A
    concept self-edge is never materialized.  Multiple mention-level sources
    for one concept family are reduced with max probability.

    This function intentionally has no label argument.
    """
    device = pair_probs.device
    sentence_ids = _as_sentence_tensor(sentence_ids, device)
    event_id = event_id.to(device=device, dtype=torch.long)
    mention_to_concept = mention_to_concept.to(device=device, dtype=torch.long)
    if event_id.dim() != 2 or event_id.size(-1) != 2:
        raise ValueError("event_id must have shape [P,2]")
    if pair_probs.view(-1).size(0) != event_id.size(0):
        raise ValueError("pair_probs and event_id must have the same first dimension")
    if sentence_ids.numel() != mention_to_concept.numel():
        raise ValueError("sentence_ids and mention_to_concept must align by mention")

    probs = pair_probs.view(-1)
    canonical = canonical_concept_pairs(event_id, mention_to_concept)
    same_sentence = (
        sentence_ids[event_id[:, 0]] == sentence_ids[event_id[:, 1]]
    )
    nonself = canonical[:, 0] != canonical[:, 1]
    selected = same_sentence & nonself & (probs.detach() >= float(threshold))

    # Topology is discrete, so grouping is intentionally performed on detached
    # metadata.  The retained probabilities are returned for diagnostics only.
    selected_rows = torch.nonzero(selected, as_tuple=False).view(-1).detach().cpu().tolist()
    canonical_cpu = canonical.detach().cpu()
    probs_cpu = probs.detach().cpu()
    best_by_family = {}
    source_count = {}
    for row in selected_rows:
        key = (
            int(canonical_cpu[row, 0]),
            int(canonical_cpu[row, 1]),
        )
        value = float(probs_cpu[row])
        source_count[key] = source_count.get(key, 0) + 1
        if key not in best_by_family or value > best_by_family[key][0]:
            best_by_family[key] = (value, row)

    keys = sorted(best_by_family)
    if keys:
        edge_index = torch.tensor(keys, dtype=torch.long, device=device).transpose(0, 1)
        edge_score = torch.stack([probs[best_by_family[key][1]] for key in keys])
        edge_source_count = torch.tensor(
            [source_count[key] for key in keys], dtype=torch.long, device=device
        )
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        edge_score = probs.new_zeros((0,))
        edge_source_count = torch.empty((0,), dtype=torch.long, device=device)
    return {
        "edge_index": edge_index,
        "edge_score": edge_score,
        "edge_source_count": edge_source_count,
        "same_sentence_candidate_count": int(same_sentence.sum().detach().item()),
        "selected_mention_edge_count": int(selected.sum().detach().item()),
        "selected_concept_edge_count": int(edge_index.size(1)),
    }


def build_coref_transfer_scores(
    pair_probs,
    event_id,
    mention_to_concept,
    sentence_ids,
    allow_cross_sentence_donors=False,
    require_donor_beats_query=False,
):
    """Transfer another realization's prediction to cross-sentence queries.

    By default, donors are same-sentence mention pairs in the same undirected
    concept family, matching the v31 policy.  The experimental cross-donor
    policy also admits cross-sentence pairs, but always excludes the target row
    itself.  This leave-one-out rule prevents Transfer from simply copying the
    target's Base score.  The maximum donor probability remains differentiable
    with respect to the live proposer probability; metadata grouping is
    discrete.
    """
    device = pair_probs.device
    probs = pair_probs.view(-1)
    event_id = event_id.to(device=device, dtype=torch.long)
    mention_to_concept = mention_to_concept.to(device=device, dtype=torch.long)
    sentence_ids = _as_sentence_tensor(sentence_ids, device)
    canonical = canonical_concept_pairs(event_id, mention_to_concept)
    same_sentence = (
        sentence_ids[event_id[:, 0]] == sentence_ids[event_id[:, 1]]
    )

    canonical_cpu = canonical.detach().cpu()
    same_sentence_cpu = same_sentence.detach().cpu()
    donor_rows = {}
    if allow_cross_sentence_donors:
        candidate_rows = range(event_id.size(0))
    else:
        candidate_rows = (
            torch.nonzero(same_sentence, as_tuple=False)
            .view(-1)
            .detach()
            .cpu()
            .tolist()
        )
    for row in candidate_rows:
        key = (
            int(canonical_cpu[row, 0]),
            int(canonical_cpu[row, 1]),
        )
        if key[0] == key[1]:
            continue
        donor_rows.setdefault(key, []).append(row)
    scores = []
    valid_values = []
    donor_counts = []
    for row in range(event_id.size(0)):
        key = (
            int(canonical_cpu[row, 0]),
            int(canonical_cpu[row, 1]),
        )
        is_cross = not bool(same_sentence_cpu[row])
        rows = donor_rows.get(key, [])
        if allow_cross_sentence_donors:
            rows = [donor_row for donor_row in rows if donor_row != row]
        is_valid = is_cross and key[0] != key[1] and bool(rows)
        if is_valid:
            donor_index = torch.tensor(rows, dtype=torch.long, device=device)
            pooled_score = probs.index_select(0, donor_index).max()
            if require_donor_beats_query:
                is_valid = bool(
                    (pooled_score.detach() > probs[row].detach()).item()
                )
            if is_valid:
                scores.append(pooled_score)
                donor_counts.append(len(rows))
            else:
                scores.append(probs.new_tensor(0.5))
                donor_counts.append(0)
        else:
            scores.append(probs.new_tensor(0.5))
            donor_counts.append(0)
        valid_values.append(is_valid)

    if scores:
        score_tensor = torch.stack(scores)
    else:
        score_tensor = probs.new_zeros((0,))
    return {
        "score": score_tensor,
        "valid": torch.tensor(valid_values, dtype=torch.bool, device=device),
        "donor_count": torch.tensor(donor_counts, dtype=torch.long, device=device),
    }


def _adjacency_from_edge_index(edge_index, num_nodes):
    adjacency = [set() for _ in range(int(num_nodes))]
    if edge_index.numel() == 0:
        return adjacency
    for left, right in edge_index.transpose(0, 1).detach().cpu().tolist():
        left = int(left)
        right = int(right)
        if left == right:
            continue
        if left < 0 or right < 0 or left >= num_nodes or right >= num_nodes:
            raise ValueError("causal edge endpoint is outside concept node range")
        adjacency[left].add(right)
        adjacency[right].add(left)
    return adjacency


def _family_key(left, right):
    left = int(left)
    right = int(right)
    return (left, right) if left <= right else (right, left)


def _bfs_nodes(adjacency, roots, num_hops, masked_family):
    distance = {}
    queue = deque()
    for root in roots:
        distance[int(root)] = 0
        queue.append(int(root))
    while queue:
        node = queue.popleft()
        depth = distance[node]
        if depth >= num_hops:
            continue
        for neighbor in sorted(adjacency[node]):
            if _family_key(node, neighbor) == masked_family:
                continue
            if neighbor not in distance:
                distance[neighbor] = depth + 1
                queue.append(neighbor)
    return sorted(distance)


def _shortest_distances(local_adjacency, source, blocked):
    distances = {int(source): 0}
    queue = deque([int(source)])
    while queue:
        node = queue.popleft()
        for neighbor in local_adjacency[node]:
            if neighbor == blocked:
                continue
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    return distances


def _drnl_labels(num_nodes, local_edges, left_root, right_root, max_label):
    adjacency = [set() for _ in range(int(num_nodes))]
    for left, right in local_edges:
        adjacency[int(left)].add(int(right))
        adjacency[int(right)].add(int(left))
    dist_left = _shortest_distances(adjacency, left_root, right_root)
    dist_right = _shortest_distances(adjacency, right_root, left_root)
    labels = []
    for node in range(int(num_nodes)):
        if node == left_root or node == right_root:
            labels.append(1)
            continue
        dl = dist_left.get(node)
        dr = dist_right.get(node)
        if dl is None or dr is None:
            labels.append(0)
            continue
        distance = dl + dr
        half = distance // 2
        label = 1 + min(dl, dr) + half * (half + (distance % 2) - 1)
        labels.append(min(int(label), int(max_label)))
    return labels


def pack_family_masked_subgraphs(
    edge_index,
    query_pairs,
    num_nodes,
    num_hops=2,
    max_drnl_label=63,
    require_structural_support=True,
):
    """Extract one query-family-masked enclosing subgraph per unique family.

    Query edges are skipped during BFS *and* induced-edge construction, so all
    distances, degrees, DRNL labels and pooled features are computed only after
    the whole concept-pair family has been removed.
    """
    device = query_pairs.device
    query_pairs = query_pairs.to(dtype=torch.long)
    adjacency = _adjacency_from_edge_index(edge_index, int(num_nodes))
    existing_families = {
        _family_key(left, right)
        for left, right in edge_index.transpose(0, 1).detach().cpu().tolist()
    }

    unique_index = {}
    unique_families = []
    pair_to_unique = []
    valid_values = []
    for left, right in query_pairs.detach().cpu().tolist():
        key = _family_key(left, right)
        if key[0] == key[1]:
            pair_to_unique.append(-1)
            valid_values.append(False)
            continue
        if key not in unique_index:
            unique_index[key] = len(unique_families)
            unique_families.append(key)
        pair_to_unique.append(unique_index[key])
        valid_values.append(True)

    subgraphs = []
    masked_present = 0
    for family in unique_families:
        if family in existing_families:
            masked_present += 1
        nodes = _bfs_nodes(adjacency, family, int(num_hops), family)
        node_to_local = {node: idx for idx, node in enumerate(nodes)}
        local_edges = []
        for left in nodes:
            for right in sorted(adjacency[left]):
                if left >= right or right not in node_to_local:
                    continue
                if _family_key(left, right) == family:
                    continue
                local_edges.append((node_to_local[left], node_to_local[right]))

        left_root = node_to_local[family[0]]
        right_root = node_to_local[family[1]]
        labels = _drnl_labels(
            len(nodes), local_edges, left_root, right_root, int(max_drnl_label)
        )
        if local_edges:
            local_edge_index = torch.tensor(
                local_edges, dtype=torch.long, device=device
            ).transpose(0, 1)
        else:
            local_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        subgraphs.append({
            "family": family,
            "global_node_ids": torch.tensor(nodes, dtype=torch.long, device=device),
            "edge_index": local_edge_index,
            "z": torch.tensor(labels, dtype=torch.long, device=device),
            "root_index": torch.tensor(
                [left_root, right_root], dtype=torch.long, device=device
            ),
        })

    # A family whose enclosing subgraph kept no edge offers no path evidence: the
    # readout would be a text classifier on two isolated endpoints. Report it as
    # invalid so the mixture masks it instead of counting it as coverage.
    family_has_edge = [bool(sg["edge_index"].size(1) > 0) for sg in subgraphs]
    family_edge_count = [int(sg["edge_index"].size(1)) for sg in subgraphs]
    family_node_count = [int(sg["global_node_ids"].numel()) for sg in subgraphs]
    if require_structural_support and family_has_edge:
        for _i, _u in enumerate(pair_to_unique):
            if _u >= 0 and not family_has_edge[_u]:
                valid_values[_i] = False

    if unique_families:
        unique_family_tensor = torch.tensor(
            unique_families, dtype=torch.long, device=device
        )
    else:
        unique_family_tensor = torch.empty((0, 2), dtype=torch.long, device=device)
    pair_edge_count = [
        family_edge_count[index] if index >= 0 else 0
        for index in pair_to_unique
    ]
    pair_node_count = [
        family_node_count[index] if index >= 0 else 0
        for index in pair_to_unique
    ]
    return {
        "subgraphs": subgraphs,
        "pair_to_unique": torch.tensor(
            pair_to_unique, dtype=torch.long, device=device
        ),
        "valid": torch.tensor(valid_values, dtype=torch.bool, device=device),
        "unique_family": unique_family_tensor,
        "masked_query_edge_count": int(masked_present),
        "family_with_edges": int(sum(family_has_edge)),
        "family_total": int(len(family_has_edge)),
        "pair_edge_count": torch.tensor(
            pair_edge_count, dtype=torch.long, device=device
        ),
        "pair_node_count": torch.tensor(
            pair_node_count, dtype=torch.long, device=device
        ),
    }


class CorefTransferExpert(nn.Module):
    """Calibrated direct-transfer expert; it never mutates a graph."""

    def __init__(
        self,
        allow_cross_sentence_donors=False,
        require_donor_beats_query=False,
    ):
        super().__init__()
        self.allow_cross_sentence_donors = bool(allow_cross_sentence_donors)
        self.require_donor_beats_query = bool(require_donor_beats_query)
        # softplus(inv_softplus(1)) == 1 at initialization.
        self.raw_scale = nn.Parameter(torch.tensor(math.log(math.e - 1.0)))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, pair_probs, event_id, mention_to_concept, sentence_ids):
        transfer = build_coref_transfer_scores(
            pair_probs,
            event_id,
            mention_to_concept,
            sentence_ids,
            allow_cross_sentence_donors=self.allow_cross_sentence_donors,
            require_donor_beats_query=self.require_donor_beats_query,
        )
        probability = transfer["score"].clamp(EPS, 1.0 - EPS)
        donor_margin = torch.log(probability) - torch.log1p(-probability)
        margin = F.softplus(self.raw_scale) * donor_margin + self.bias
        return {
            "margin": margin,
            "valid": transfer["valid"],
            "donor_count": transfer["donor_count"],
            "score": transfer["score"],
        }


class DenseMeanGraphConv(nn.Module):
    """Sparse self-contained GCN layer for a packed disjoint graph batch."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, edge_index):
        size = int(x.size(0))
        if edge_index.numel() > 0:
            source = torch.cat((edge_index[0], edge_index[1]), dim=0)
            target = torch.cat((edge_index[1], edge_index[0]), dim=0)
        else:
            source = torch.empty((0,), dtype=torch.long, device=x.device)
            target = torch.empty((0,), dtype=torch.long, device=x.device)
        self_loop = torch.arange(size, dtype=torch.long, device=x.device)
        source = torch.cat((source, self_loop), dim=0)
        target = torch.cat((target, self_loop), dim=0)
        degree = x.new_zeros((size,))
        degree.index_add_(0, target, torch.ones_like(target, dtype=x.dtype))
        degree = degree.clamp_min(1.0)
        inv_sqrt = degree.pow(-0.5)
        weight = inv_sqrt[source] * inv_sqrt[target]
        aggregated = x.new_zeros(x.shape)
        aggregated.index_add_(0, target, x.index_select(0, source) * weight.unsqueeze(-1))
        return self.linear(aggregated)


class CausalSEALExpert(nn.Module):
    """Strict SEAL-style expert over predicted same-sentence CAUSAL edges."""

    def __init__(
        self,
        node_dim,
        hidden_dim=128,
        num_layers=3,
        num_hops=2,
        threshold=0.5,
        drnl_dim=32,
        max_drnl_label=63,
        dropout=0.1,
        require_structural_support=True,
    ):
        super().__init__()
        self.num_hops = int(num_hops)
        self.threshold = float(threshold)
        self.max_drnl_label = int(max_drnl_label)
        self.require_structural_support = bool(require_structural_support)
        self.dropout = float(dropout)
        self.readout_dim = 4 * int(hidden_dim)
        self.drnl_embedding = nn.Embedding(self.max_drnl_label + 1, int(drnl_dim))
        self.input_proj = nn.Linear(int(node_dim) + int(drnl_dim), int(hidden_dim))
        self.layers = nn.ModuleList(
            [DenseMeanGraphConv(int(hidden_dim)) for _ in range(int(num_layers))]
        )
        # endpoint sum/absdiff/product + global mean/max.
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.readout_dim),
            nn.Linear(self.readout_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(int(hidden_dim), 1),
        )

    def _encode_subgraphs(self, node_features, subgraphs):
        global_node_ids = []
        z_parts = []
        edge_parts = []
        batch_parts = []
        root_parts = []
        offset = 0
        for graph_id, subgraph in enumerate(subgraphs):
            node_count = int(subgraph["global_node_ids"].numel())
            global_node_ids.append(subgraph["global_node_ids"])
            z_parts.append(subgraph["z"])
            batch_parts.append(torch.full(
                (node_count,), graph_id, dtype=torch.long, device=node_features.device
            ))
            root_parts.append(subgraph["root_index"] + offset)
            if subgraph["edge_index"].numel() > 0:
                edge_parts.append(subgraph["edge_index"] + offset)
            offset += node_count

        global_node_ids = torch.cat(global_node_ids, dim=0)
        z_index = torch.cat(z_parts, dim=0)
        batch_index = torch.cat(batch_parts, dim=0)
        root_index = torch.stack(root_parts, dim=0)
        if edge_parts:
            edge_index = torch.cat(edge_parts, dim=1)
        else:
            edge_index = torch.empty(
                (2, 0), dtype=torch.long, device=node_features.device
            )

        node_x = node_features.index_select(0, global_node_ids)
        z = self.drnl_embedding(z_index)
        hidden = F.gelu(self.input_proj(torch.cat((node_x, z), dim=-1)))
        for layer in self.layers:
            residual = hidden
            hidden = F.gelu(layer(hidden, edge_index))
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
            hidden = hidden + residual

        graph_count = len(subgraphs)
        pooled_mean = hidden.new_zeros((graph_count, hidden.size(-1)))
        pooled_mean.index_add_(0, batch_index, hidden)
        counts = torch.bincount(batch_index, minlength=graph_count).to(hidden.dtype)
        pooled_mean = pooled_mean / counts.clamp_min(1.0).unsqueeze(-1)
        roots = hidden.index_select(0, root_index.view(-1)).view(
            graph_count, 2, hidden.size(-1)
        )
        root_left = roots[:, 0]
        root_right = roots[:, 1]
        return torch.cat((
            root_left + root_right,
            (root_left - root_right).abs(),
            root_left * root_right,
            pooled_mean,
        ), dim=-1)

    def forward(
        self,
        node_features,
        pair_probs,
        event_id,
        mention_to_concept,
        sentence_ids,
        mapped_pairs,
    ):
        edge_table = build_intra_causal_edge_table(
            pair_probs,
            event_id,
            mention_to_concept,
            sentence_ids,
            threshold=self.threshold,
        )
        packed = pack_family_masked_subgraphs(
            edge_table["edge_index"],
            mapped_pairs,
            num_nodes=node_features.size(0),
            num_hops=self.num_hops,
            max_drnl_label=self.max_drnl_label,
            require_structural_support=self.require_structural_support,
        )
        if packed["subgraphs"]:
            unique_repr = self._encode_subgraphs(
                node_features, packed["subgraphs"]
            )
            unique_margin = self.classifier(unique_repr).squeeze(-1)
        else:
            unique_repr = node_features.new_zeros((0, self.readout_dim))
            unique_margin = node_features.new_zeros((0,))

        pair_margin = node_features.new_zeros((mapped_pairs.size(0),))
        valid = packed["valid"]
        if valid.any():
            pair_margin[valid] = unique_margin.index_select(
                0, packed["pair_to_unique"][valid]
            )
        return {
            "margin": pair_margin,
            "valid": valid,
            "unique_margin": unique_margin,
            "unique_repr": unique_repr,
            "pair_to_unique": packed["pair_to_unique"],
            "unique_family": packed["unique_family"],
            "edge_index": edge_table["edge_index"],
            "edge_score": edge_table["edge_score"],
            "selected_mention_edge_count": edge_table["selected_mention_edge_count"],
            "selected_concept_edge_count": edge_table["selected_concept_edge_count"],
            "masked_query_edge_count": packed["masked_query_edge_count"],
            "pair_edge_count": packed["pair_edge_count"],
            "pair_node_count": packed["pair_node_count"],
        }


def build_auxiliary_causal_adjacencies(
    support_metadata,
    mention_to_concept,
    num_concepts,
    device,
    dtype,
    use_llm_causal=True,
    use_conceptnet_causal=True,
    conceptnet_threshold=0.25,
    llm_threshold=0.5,
    llm_weight=0.7,
):
    """Build relation-specific external adjacencies in concept-node space.

    These adjacencies are deliberately separate from the homogeneous SEAL
    graph. LLM causal proposals and ConceptNet scores may inform the
    auxiliary expert, but can never become target-type SEAL edges.
    """
    num_concepts = int(num_concepts)
    empty = torch.zeros((num_concepts, num_concepts), dtype=torch.float32)
    result = {
        "llm_causal": empty.clone(),
        "conceptnet_causal": empty.clone(),
    }
    counts = {"llm_causal": 0, "conceptnet_causal": 0}
    if (
        not isinstance(support_metadata, dict)
        or num_concepts <= 0
        or mention_to_concept is None
    ):
        return result, counts

    concept_cpu = (
        mention_to_concept.detach().to(device="cpu", dtype=torch.long).view(-1)
    )
    mention_count = int(concept_cpu.numel())

    def add_undirected(adjacency, raw_left, raw_right, raw_weight):
        try:
            left = int(raw_left)
            right = int(raw_right)
            weight = float(raw_weight)
        except (TypeError, ValueError):
            return False
        if (
            left < 0
            or right < 0
            or left >= mention_count
            or right >= mention_count
            or left == right
            or not math.isfinite(weight)
            or weight <= 0.0
        ):
            return False
        concept_left = int(concept_cpu[left])
        concept_right = int(concept_cpu[right])
        if (
            concept_left < 0
            or concept_right < 0
            or concept_left >= num_concepts
            or concept_right >= num_concepts
            or concept_left == concept_right
        ):
            return False
        value = max(0.0, min(weight, 1.0))
        old = float(adjacency[concept_left, concept_right])
        if value > old:
            adjacency[concept_left, concept_right] = value
            adjacency[concept_right, concept_left] = value
        return True

    if bool(use_llm_causal):
        llm = support_metadata.get("llm_causal")
        if isinstance(llm, dict):
            # If the offline record carries its original mention->sentence
            # map, reject it on any mismatch instead of silently applying a
            # stale document cache to new mention rows.
            cached_sentence_ids = llm.get("mention_sent_ids")
            current_sentence_ids = support_metadata.get("sentence_ids")
            stale = False
            if (
                isinstance(cached_sentence_ids, dict)
                and current_sentence_ids is not None
                and len(current_sentence_ids) == mention_count
            ):
                for mention_id in range(mention_count):
                    cached = cached_sentence_ids.get(
                        str(mention_id),
                        cached_sentence_ids.get(mention_id),
                    )
                    if cached is None or int(cached) != int(
                        current_sentence_ids[mention_id]
                    ):
                        stale = True
                        break
            if stale:
                llm = None
        if isinstance(llm, dict):
            threshold = float(llm_threshold)
            relation_weight = max(float(llm_weight), 0.0)
            for pair in llm.get("pairs") or []:
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    weight = pair[2] if len(pair) >= 3 else 1.0
                    try:
                        confidence = float(weight)
                    except (TypeError, ValueError):
                        continue
                    if confidence >= threshold:
                        add_undirected(
                            result["llm_causal"],
                            pair[0],
                            pair[1],
                            confidence * relation_weight,
                        )
            # Historical "chains" are unordered scenario groups upstream.
            # They are intentionally excluded here and deserve a separate
            # hyperedge ablation rather than being misread as ordered links.

    if bool(use_conceptnet_causal):
        raw_matrix = support_metadata.get("conceptnet_causal_similarity")
        if raw_matrix is not None:
            try:
                matrix = torch.as_tensor(raw_matrix, dtype=torch.float32)
            except (TypeError, ValueError):
                matrix = None
            if (
                matrix is not None
                and matrix.dim() == 2
                and matrix.size(0) == mention_count
                and matrix.size(1) == mention_count
            ):
                threshold = float(conceptnet_threshold)
                matrix = torch.nan_to_num(
                    matrix, nan=0.0, posinf=1.0, neginf=0.0
                )
                for left in range(mention_count):
                    for right in range(left + 1, mention_count):
                        weight = max(
                            float(matrix[left, right]),
                            float(matrix[right, left]),
                        )
                        if weight >= threshold:
                            add_undirected(
                                result["conceptnet_causal"],
                                left,
                                right,
                                weight,
                            )

    for name, adjacency in result.items():
        adjacency.fill_diagonal_(0.0)
        counts[name] = int(
            torch.count_nonzero(torch.triu(adjacency, diagonal=1)).item()
        )
        result[name] = adjacency.to(device=device, dtype=dtype)
    return result, counts


class AuxiliaryPairExpert(nn.Module):
    """Read out a separate heterogeneous support/evidence graph.

    LLM and ConceptNet causal relations have independent projections and
    gates. Neither relation adjacency is exposed to CausalSEALExpert.
    """

    def __init__(
        self,
        node_dim,
        hidden_dim=128,
        dropout=0.1,
        use_llm_causal=True,
        use_conceptnet_causal=True,
        conceptnet_threshold=0.25,
        llm_threshold=0.5,
        llm_weight=0.7,
    ):
        super().__init__()
        self.node_dim = int(node_dim)
        self.use_llm_causal = bool(use_llm_causal)
        self.use_conceptnet_causal = bool(use_conceptnet_causal)
        self.conceptnet_threshold = float(conceptnet_threshold)
        self.llm_threshold = float(llm_threshold)
        self.llm_weight = float(llm_weight)
        self.llm_projection = nn.Linear(self.node_dim, self.node_dim)
        self.conceptnet_projection = nn.Linear(
            self.node_dim, self.node_dim
        )
        self.llm_gate_logit = nn.Parameter(torch.tensor(-2.0))
        self.conceptnet_gate_logit = nn.Parameter(torch.tensor(-2.0))
        self.classifier = nn.Sequential(
            nn.LayerNorm(3 * self.node_dim + 2),
            nn.Linear(3 * self.node_dim + 2, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), 1),
        )

    @staticmethod
    def _query_masked_endpoint_message(
        adjacency, features, pair_left, pair_right
    ):
        """One-hop weighted messages after deleting each query's own edge."""
        weighted_sum = adjacency.matmul(features)
        neighbor_count = (
            adjacency.gt(0.0).to(features.dtype).sum(dim=-1, keepdim=True)
        )
        query_weight = adjacency[pair_left, pair_right].unsqueeze(-1)
        query_present = query_weight.gt(0.0).to(features.dtype)

        left_sum = weighted_sum.index_select(0, pair_left)
        left_sum = left_sum - query_weight * features.index_select(
            0, pair_right
        )
        right_sum = weighted_sum.index_select(0, pair_right)
        right_sum = right_sum - query_weight * features.index_select(
            0, pair_left
        )
        left_count = neighbor_count.index_select(0, pair_left) - query_present
        right_count = neighbor_count.index_select(0, pair_right) - query_present
        left_message = left_sum / left_count.clamp_min(1.0)
        right_message = right_sum / right_count.clamp_min(1.0)
        return (
            left_message,
            right_message,
            left_count > 0.0,
            right_count > 0.0,
            query_weight.squeeze(-1),
        )

    def forward(
        self,
        support_features,
        mapped_pairs,
        support_metadata=None,
        mention_to_concept=None,
        query_valid_mask=None,
    ):
        pair_count = int(mapped_pairs.size(0))
        if support_features is None or support_features.size(0) == 0 or pair_count == 0:
            device = (
                mapped_pairs.device if support_features is None
                else support_features.device
            )
            return {
                "margin": torch.zeros(pair_count, device=device),
                "valid": torch.zeros(
                    pair_count, dtype=torch.bool, device=device
                ),
                "llm_edge_count": 0,
                "conceptnet_edge_count": 0,
                "masked_query_edge_count": 0,
            }
        adjacency, counts = build_auxiliary_causal_adjacencies(
            support_metadata=support_metadata,
            mention_to_concept=mention_to_concept,
            num_concepts=support_features.size(0),
            device=support_features.device,
            dtype=support_features.dtype,
            use_llm_causal=self.use_llm_causal,
            use_conceptnet_causal=self.use_conceptnet_causal,
            conceptnet_threshold=self.conceptnet_threshold,
            llm_threshold=self.llm_threshold,
            llm_weight=self.llm_weight,
        )
        pair_left = mapped_pairs[:, 0].long()
        pair_right = mapped_pairs[:, 1].long()
        (
            llm_left_message,
            llm_right_message,
            llm_left_active,
            llm_right_active,
            llm_query_weight,
        ) = self._query_masked_endpoint_message(
            adjacency["llm_causal"],
            support_features,
            pair_left,
            pair_right,
        )
        (
            kg_left_message,
            kg_right_message,
            kg_left_active,
            kg_right_active,
            kg_query_weight,
        ) = self._query_masked_endpoint_message(
            adjacency["conceptnet_causal"],
            support_features,
            pair_left,
            pair_right,
        )
        llm_gate = torch.sigmoid(self.llm_gate_logit)
        kg_gate = torch.sigmoid(self.conceptnet_gate_logit)
        left = support_features.index_select(0, pair_left) + (
            llm_gate * llm_left_active.to(support_features.dtype)
            * self.llm_projection(llm_left_message)
            + kg_gate * kg_left_active.to(support_features.dtype)
            * self.conceptnet_projection(kg_left_message)
        )
        right = support_features.index_select(0, pair_right) + (
            llm_gate * llm_right_active.to(support_features.dtype)
            * self.llm_projection(llm_right_message)
            + kg_gate * kg_right_active.to(support_features.dtype)
            * self.conceptnet_projection(kg_right_message)
        )
        llm_two_hop = (
            adjacency["llm_causal"].index_select(0, pair_left)
            * adjacency["llm_causal"].index_select(0, pair_right)
        ).max(dim=-1).values
        kg_two_hop = (
            adjacency["conceptnet_causal"].index_select(0, pair_left)
            * adjacency["conceptnet_causal"].index_select(0, pair_right)
        ).max(dim=-1).values
        pair_feature = torch.cat((
            left + right,
            (left - right).abs(),
            left * right,
            llm_two_hop.unsqueeze(-1),
            kg_two_hop.unsqueeze(-1),
        ), dim=-1)
        margin = self.classifier(pair_feature).squeeze(-1)
        valid = pair_left != pair_right
        if query_valid_mask is not None:
            valid = valid & query_valid_mask.to(
                device=valid.device, dtype=torch.bool
            ).view(-1)
        masked_query_edge_count = int(
            ((llm_query_weight > 0.0) | (kg_query_weight > 0.0))
            .sum()
            .detach()
            .item()
        )
        return {
            "margin": margin,
            "valid": valid,
            "llm_edge_count": counts["llm_causal"],
            "conceptnet_edge_count": counts["conceptnet_causal"],
            "masked_query_edge_count": masked_query_edge_count,
            "llm_adjacency": adjacency["llm_causal"],
            "conceptnet_adjacency": adjacency["conceptnet_causal"],
        }


MEA_STRUCT_FEATURE_NAMES = (
    "is_main_left", "is_main_right",
    "coref_len_left", "coref_len_right",
    "same_sentence", "sentence_distance",
    "degree_left", "degree_right",
    "common_neighbors", "direct_edge",
    "donor_count",
)


def build_mea_structural_features(
    mapped_pairs,
    sentence_ids,
    coref_cluster_map,
    num_nodes,
    donor_count=None,
    device=None,
    dtype=None,
):
    """Per-pair statistics of the MEA event graph (Liang et al., Eq. 5).

    Nodes are events; the main event is joined to every other event and events in
    the same sentence are joined to each other. The main event is the one with the
    longest coreference chain, ties broken by earliest position -- argmax already
    returns the first maximum, which is exactly that rule.
    """
    device = device if device is not None else mapped_pairs.device
    dtype = dtype if dtype is not None else torch.float32
    n = int(num_nodes)
    p_count = int(mapped_pairs.size(0))
    width = len(MEA_STRUCT_FEATURE_NAMES)
    if n <= 0 or p_count == 0:
        return torch.zeros((p_count, width), device=device, dtype=dtype)

    left = mapped_pairs[:, 0].long().clamp(0, n - 1)
    right = mapped_pairs[:, 1].long().clamp(0, n - 1)

    sent = torch.as_tensor(sentence_ids, device=device, dtype=torch.long).view(-1)
    if sent.numel() < n:
        sent = torch.cat([sent, sent.new_zeros(n - sent.numel())])
    sent = sent[:n]

    if coref_cluster_map is None:
        clusters = torch.arange(n, device=device, dtype=torch.long)
    else:
        clusters = torch.as_tensor(
            coref_cluster_map, device=device, dtype=torch.long).view(-1)
        if clusters.numel() < n:
            pad = torch.arange(n - clusters.numel(), device=device, dtype=torch.long)
            base = int(clusters.max().item()) + 1 if clusters.numel() else 0
            clusters = torch.cat([clusters, pad + base])
        clusters = clusters[:n]

    sizes = torch.bincount(clusters, minlength=int(clusters.max().item()) + 1)
    chain_len = sizes[clusters].to(dtype)
    main = int(torch.argmax(chain_len).item())

    adj = (sent.view(-1, 1) == sent.view(1, -1)).clone()
    adj[main, :] = True
    adj[:, main] = True
    adj.fill_diagonal_(False)

    degree = adj.sum(dim=-1).to(dtype)
    common = (adj.index_select(0, left) & adj.index_select(0, right)).sum(dim=-1).to(dtype)
    direct = adj[left, right].to(dtype)

    if donor_count is None:
        donors = torch.zeros(p_count, device=device, dtype=dtype)
    else:
        donors = torch.as_tensor(donor_count, device=device).view(-1).to(dtype)
        if donors.numel() < p_count:
            donors = torch.cat([donors, donors.new_zeros(p_count - donors.numel())])
        donors = donors[:p_count]

    l1p = torch.log1p
    return torch.stack((
        (left == main).to(dtype),
        (right == main).to(dtype),
        l1p(chain_len[left]),
        l1p(chain_len[right]),
        (sent[left] == sent[right]).to(dtype),
        l1p((sent[left] - sent[right]).abs().to(dtype)),
        l1p(degree[left]),
        l1p(degree[right]),
        l1p(common),
        direct,
        l1p(donors),
    ), dim=-1).to(device=device, dtype=dtype)


class QueryExpertMixer(nn.Module):
    """Query-wise masked mixture over base, transfer, SEAL and auxiliary experts."""

    def __init__(self, pair_repr_dim, hidden_dim=128, dropout=0.1, gate_mode="moe",
                 base_bias=0.0, detach_margins=True, struct_dim=0):
        super().__init__()
        if int(pair_repr_dim) % 2 != 0:
            raise ValueError("pair_repr_dim must be even")
        self.pair_repr_dim = int(pair_repr_dim)
        self.event_dim = self.pair_repr_dim // 2
        self.gate_mode = str(gate_mode).lower()
        if self.gate_mode not in {"moe", "uniform"}:
            raise ValueError("query gate mode must be 'moe' or 'uniform'")
        self.query_norm = nn.LayerNorm(self.pair_repr_dim)
        # The final router is intentionally conditioned only on the PES query
        # representation, the base score and the expert-availability mask.
        self.struct_dim = 0
        self.gate = nn.Sequential(
            nn.Linear(
                self.pair_repr_dim + 1 + len(EXPERT_NAMES),
                int(hidden_dim),
            ),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.gate_out = nn.Linear(int(hidden_dim), len(EXPERT_NAMES))
        # A nonzero base_bias preloads the mixture towards the text baseline. The
        # default is 0.0 so the gate has to LEARN any preference; the old hardcoded
        # 3.0 started base at 0.870 and the trained gate never moved far from it,
        # which made the routing look learned when it was only initialised.
        self.detach_margins = bool(detach_margins)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)
        with torch.no_grad():
            self.gate_out.bias[0] = float(base_bias)

    def _query_features(self, pair_repr):
        return self.query_norm(pair_repr)

    def forward(self, pair_repr, margins, valid_masks, struct_features=None):
        margin_stack = torch.stack([margins[name] for name in EXPERT_NAMES], dim=-1)
        valid_stack = torch.stack([valid_masks[name] for name in EXPERT_NAMES], dim=-1)
        if not bool(valid_stack[:, 0].all().detach().item()):
            raise ValueError("base expert must be valid for every query")
        if self.gate_mode == "uniform":
            weights = valid_stack.to(dtype=margin_stack.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
            gate_logits = torch.log(weights.clamp_min(EPS))
        else:
            query_features = self._query_features(pair_repr)
            base_score = margin_stack[:, :1]
            if self.detach_margins:
                base_score = base_score.detach()
            gate_input = torch.cat((
                query_features,
                base_score,
                valid_stack.to(dtype=margin_stack.dtype),
            ), dim=-1)
            hidden = self.gate(gate_input)
            gate_logits = self.gate_out(hidden)
            gate_logits = gate_logits.masked_fill(~valid_stack, -1e4)
            weights = F.softmax(gate_logits, dim=-1)
        mixed_margin = (weights * margin_stack).sum(dim=-1)
        logits = torch.stack((torch.zeros_like(mixed_margin), mixed_margin), dim=-1)
        return {
            "logits": logits,
            "margin": mixed_margin,
            "gate_logits": gate_logits,
            "gate_weights": weights,
            "expert_margins": margin_stack,
            "expert_valid": valid_stack,
        }


class QueryExpertFramework(nn.Module):
    """High-level four-expert framework used by the NCHM training path."""

    def __init__(
        self,
        node_dim,
        pair_repr_dim,
        hidden_dim=128,
        seal_hops=2,
        seal_layers=3,
        seal_threshold=0.5,
        dropout=0.1,
        gate_mode="moe",
        gate_base_bias=0.0,
        gate_detach_margins=True,
        require_structural_support=True,
        gate_structural_features=True,
        use_transfer=True,
        transfer_allow_cross_sentence_donors=False,
        transfer_require_donor_beats_query=False,
        use_seal=True,
        use_aux=True,
        aux_variant="simplified",
        aux_use_llm_causal=True,
        aux_use_conceptnet_causal=True,
        aux_conceptnet_threshold=0.25,
        aux_llm_threshold=0.5,
        aux_llm_weight=0.7,
        aux_use_sentence=True,
        aux_use_coref=True,
        aux_use_participant=True,
        aux_use_dependency=True,
        aux_use_semantic=True,
        aux_use_llm_semantic=False,
        aux_use_conceptnet_semantic=False,
        aux_semantic_threshold=0.55,
        aux_semantic_topk=3,
        aux_llm_semantic_threshold=0.30,
        aux_conceptnet_semantic_threshold=0.35,
    ):
        super().__init__()
        self.use_transfer = bool(use_transfer)
        self.use_seal = bool(use_seal)
        self.use_aux = bool(use_aux)
        self.transfer = CorefTransferExpert(
            allow_cross_sentence_donors=transfer_allow_cross_sentence_donors,
            require_donor_beats_query=transfer_require_donor_beats_query,
        )
        self.seal = CausalSEALExpert(
            node_dim=node_dim,
            hidden_dim=hidden_dim,
            num_layers=seal_layers,
            num_hops=seal_hops,
            threshold=seal_threshold,
            dropout=dropout,
            require_structural_support=require_structural_support,
        )
        aux_variant = str(aux_variant).lower()
        if aux_variant == "legacy":
            try:
                from .typed_aux_legacy import LegacyTypedAuxiliaryPairExpert as AuxExpert
            except (ImportError, ValueError):
                from typed_aux_legacy import LegacyTypedAuxiliaryPairExpert as AuxExpert
        elif aux_variant == "simplified":
            try:
                from .typed_aux import TypedAuxiliaryPairExpert as AuxExpert
            except (ImportError, ValueError):
                from typed_aux import TypedAuxiliaryPairExpert as AuxExpert
        else:
            raise ValueError("unknown AUX variant: {}".format(aux_variant))
        self.aux_variant = aux_variant
        self.aux = AuxExpert(
            node_dim=node_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_sentence=aux_use_sentence,
            use_coref=aux_use_coref,
            use_participant=aux_use_participant,
            use_dependency=aux_use_dependency,
            use_semantic=aux_use_semantic,
            use_llm_semantic=aux_use_llm_semantic,
            use_conceptnet_semantic=aux_use_conceptnet_semantic,
            use_llm_causal=aux_use_llm_causal,
            use_conceptnet_causal=aux_use_conceptnet_causal,
            semantic_threshold=aux_semantic_threshold,
            semantic_topk=aux_semantic_topk,
            llm_semantic_threshold=aux_llm_semantic_threshold,
            conceptnet_semantic_threshold=aux_conceptnet_semantic_threshold,
            conceptnet_causal_threshold=aux_conceptnet_threshold,
            llm_causal_threshold=aux_llm_threshold,
            llm_causal_weight=aux_llm_weight,
        )
        self.mixer = QueryExpertMixer(
            pair_repr_dim=pair_repr_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            gate_mode=gate_mode,
            base_bias=gate_base_bias,
            detach_margins=gate_detach_margins,
        )

    def set_training_phase(self, phase, owner=None):
        """Switch between expert-fitting and gate-fitting.

        'experts': the gate is frozen AND forced uniform, so no expert is starved
                   by an early routing decision.
        'gate'   : every expert is frozen; only the routing is fitted, which is
                   the setting the original method actually evaluates.
        'joint'  : everything trainable (the previous behaviour).

        ``owner`` is the complete NCHM model. The base/PES expert and feature
        encoders live outside this module, so gate-only training must freeze the
        owner as well as the expert submodules here.
        """
        phase = str(phase).lower()
        if phase not in {"experts", "gate", "joint"}:
            raise ValueError("phase must be one of experts/gate/joint")
        if not hasattr(self, "_gate_mode_saved"):
            self._gate_mode_saved = self.mixer.gate_mode
        owner = self if owner is None else owner
        if not hasattr(owner, "_query_original_trainability"):
            owner._query_original_trainability = {
                id(param): bool(param.requires_grad)
                for param in owner.parameters()
            }
        original = owner._query_original_trainability
        mixer_ids = {id(p) for p in self.mixer.parameters()}
        for param in owner.parameters():
            param.requires_grad_(original.get(id(param), False))
        if phase == "experts":
            self.mixer.gate_mode = "uniform"
            for param in self.mixer.parameters():
                param.requires_grad_(False)
        elif phase == "gate":
            self.mixer.gate_mode = self._gate_mode_saved
            for param in owner.parameters():
                param.requires_grad_(
                    id(param) in mixer_ids and original.get(id(param), False)
                )
        else:
            self.mixer.gate_mode = self._gate_mode_saved
        self._training_phase = phase
        if owner is not self:
            owner._query_training_phase = phase
        return phase

    @staticmethod
    def _margin_from_logits(logits):
        return logits[:, 1] - logits[:, 0]

    def forward(
        self,
        node_features,
        support_features,
        base_logits,
        pair_probs,
        pair_repr,
        event_id,
        mention_to_concept,
        sentence_ids,
        mapped_pairs,
        support_metadata=None,
        labels=None,
        coref_cluster_map=None,
    ):
        pair_count = int(event_id.size(0))
        sentence_tensor = _as_sentence_tensor(
            sentence_ids, event_id.device
        )
        query_is_cross = sentence_tensor[event_id[:, 0]] != sentence_tensor[event_id[:, 1]]
        base_margin = self._margin_from_logits(base_logits)
        base_valid = torch.ones(
            pair_count, dtype=torch.bool, device=base_logits.device
        )
        # The transfer expert needs coreferent mentions MERGED -- it moves a
        # confident intra-sentence prediction onto other pairs of the same concept
        # family, so an identity map leaves it with no donors. typed-aux needs them
        # SEPARATE, or its coref relation is nothing but self-loops. Same map, two
        # opposite requirements; each consumer now gets the view it needs.
        _transfer_map = (
            coref_cluster_map if coref_cluster_map is not None else mention_to_concept
        )
        transfer = self.transfer(
            pair_probs, event_id, _transfer_map, sentence_ids
        ) if self.use_transfer else {
            "margin": base_margin.new_zeros((pair_count,)),
            "valid": torch.zeros(pair_count, dtype=torch.bool, device=base_logits.device),
            "donor_count": torch.zeros(pair_count, dtype=torch.long, device=base_logits.device),
            "score": base_margin.new_full((pair_count,), 0.5),
        }
        if self.use_seal:
            seal = self.seal(
                node_features,
                pair_probs,
                event_id,
                mention_to_concept,
                sentence_ids,
                mapped_pairs,
            )
        else:
            seal = {
                "margin": base_margin.new_zeros((pair_count,)),
                "valid": torch.zeros(
                    pair_count, dtype=torch.bool, device=base_logits.device
                ),
                "unique_margin": base_margin.new_zeros((0,)),
                "unique_repr": node_features.new_zeros((0, 0)),
                "pair_to_unique": torch.full(
                    (pair_count,), -1, dtype=torch.long, device=base_logits.device
                ),
                "unique_family": torch.empty(
                    (0, 2), dtype=torch.long, device=base_logits.device
                ),
                "edge_index": torch.empty(
                    (2, 0), dtype=torch.long, device=base_logits.device
                ),
                "edge_score": base_margin.new_zeros((0,)),
                "selected_mention_edge_count": 0,
                "selected_concept_edge_count": 0,
                "masked_query_edge_count": 0,
                "pair_edge_count": torch.zeros(
                    pair_count, dtype=torch.long, device=base_logits.device
                ),
                "pair_node_count": torch.zeros(
                    pair_count, dtype=torch.long, device=base_logits.device
                ),
            }
        if self.use_aux:
            aux = self.aux(
                support_features,
                mapped_pairs,
                support_metadata=support_metadata,
                mention_to_concept=mention_to_concept,
                query_valid_mask=query_is_cross,
                topology_features=node_features,
            )
        else:
            aux = {
                "margin": base_margin.new_zeros((pair_count,)),
                "valid": torch.zeros(
                    pair_count, dtype=torch.bool, device=base_logits.device
                ),
                "llm_edge_count": 0,
                "conceptnet_edge_count": 0,
                "masked_query_edge_count": 0,
                "relation_edge_counts": {},
                "relation_weights": base_margin.new_zeros((
                    pair_count,
                    len(getattr(self.aux, "relation_names", ())),
                )),
            }
        margins = {
            "base": base_margin,
            "transfer": transfer["margin"],
            "seal": seal["margin"],
            "aux": aux["margin"],
        }
        if bool(getattr(self, "shrink_only", False)):
            # Control arm. The experts keep their validity masks, so every
            # pair keeps the same 1/k mixing weights, but they contribute no
            # signal -- the mixture collapses to base_margin / k. This is the
            # per-pair temperature on its own, with the experts inert.
            for _name in ("transfer", "seal", "aux"):
                margins[_name] = torch.zeros_like(margins[_name])
        valid_masks = {
            "base": base_valid,
            "transfer": transfer["valid"],
            "seal": seal["valid"],
            "aux": aux["valid"],
        }
        mixed = self.mixer(pair_repr, margins, valid_masks)

        valid_stack = mixed["expert_valid"].to(dtype=mixed["gate_weights"].dtype)
        uniform_weights = valid_stack / valid_stack.sum(
            dim=-1, keepdim=True
        ).clamp_min(1.0)
        gate_kl_loss = (
            mixed["gate_weights"]
            * (
                torch.log(mixed["gate_weights"].clamp_min(EPS))
                - torch.log(uniform_weights.clamp_min(EPS))
            )
        ).sum(dim=-1).mean()

        expert_aux_loss = base_logits.new_tensor(0.0)
        expert_loss_count = 0
        if labels is not None:
            labels = labels.to(device=base_logits.device, dtype=torch.long).view(-1)
            for name in EXPERT_NAMES:
                valid = valid_masks[name]
                if valid.any():
                    margin = margins[name][valid]
                    logits = torch.stack((torch.zeros_like(margin), margin), dim=-1)
                    expert_aux_loss = expert_aux_loss + F.cross_entropy(
                        logits, labels[valid]
                    )
                    expert_loss_count += 1
            if expert_loss_count:
                expert_aux_loss = expert_aux_loss / float(expert_loss_count)

        with torch.no_grad():
            stats = {
                "query_gate_base_mean": float(
                    mixed["gate_weights"][:, 0].mean().item()
                ) if pair_count else 0.0,
                "query_gate_transfer_mean": float(
                    mixed["gate_weights"][:, 1].mean().item()
                ) if pair_count else 0.0,
                "query_gate_seal_mean": float(
                    mixed["gate_weights"][:, 2].mean().item()
                ) if pair_count else 0.0,
                "query_gate_aux_mean": float(
                    mixed["gate_weights"][:, 3].mean().item()
                ) if pair_count else 0.0,
                "query_transfer_valid_fraction": float(
                    transfer["valid"].float().mean().item()
                ) if pair_count else 0.0,
                "query_seal_valid_fraction": float(
                    seal["valid"].float().mean().item()
                ) if pair_count else 0.0,
                "query_aux_valid_fraction": float(
                    aux["valid"].float().mean().item()
                ) if pair_count else 0.0,
                "query_aux_llm_causal_edges": float(aux["llm_edge_count"]),
                "query_aux_conceptnet_causal_edges": float(
                    aux["conceptnet_edge_count"]
                ),
                "query_aux_masked_query_edges": float(
                    aux["masked_query_edge_count"]
                ),
                "query_transfer_donor_mean": float(
                    transfer["donor_count"].float().mean().item()
                ) if pair_count else 0.0,
                "query_seal_causal_edges": float(
                    seal["selected_concept_edge_count"]
                ),
                "query_seal_masked_query_edges": float(
                    seal["masked_query_edge_count"]
                ),
                "query_unique_families": float(seal["unique_family"].size(0)),
            }
            relation_counts = aux.get("relation_edge_counts", {})
            relation_masked_counts = aux.get(
                "relation_masked_query_edge_counts", {}
            )
            relation_weights = aux.get("relation_weights")
            for relation_id, relation_name in enumerate(
                getattr(self.aux, "relation_names", ())
            ):
                stats["query_aux_{}_edges".format(relation_name)] = float(
                    relation_counts.get(relation_name, 0)
                )
                stats["query_aux_{}_masked_query_edges".format(
                    relation_name
                )] = float(relation_masked_counts.get(relation_name, 0))
                weight_mean = 0.0
                if (
                    torch.is_tensor(relation_weights)
                    and relation_weights.dim() == 2
                    and relation_weights.size(0) == pair_count
                    and relation_weights.size(1) > relation_id
                    and aux["valid"].any()
                ):
                    weight_mean = float(
                        relation_weights[aux["valid"], relation_id]
                        .mean()
                        .item()
                    )
                stats["query_aux_{}_weight_mean".format(
                    relation_name
                )] = weight_mean
        mixed.update({
            "expert_aux_loss": expert_aux_loss,
            "gate_kl_loss": gate_kl_loss,
            "transfer": transfer,
            "seal": seal,
            "aux": aux,
            "stats": stats,
            "expert_diagnostics": {
                "transfer_donor_count": transfer["donor_count"],
                "seal_edge_count": seal.get(
                    "pair_edge_count",
                    torch.zeros(
                        pair_count, dtype=torch.long,
                        device=base_logits.device,
                    ),
                ),
                "seal_node_count": seal.get(
                    "pair_node_count",
                    torch.zeros(
                        pair_count, dtype=torch.long,
                        device=base_logits.device,
                    ),
                ),
                "aux_relation_active": aux.get("relation_active"),
                "aux_relation_weights": aux.get("relation_weights"),
                "aux_relation_neighbor_counts": aux.get(
                    "relation_neighbor_counts"
                ),
                "aux_relation_names": tuple(
                    getattr(self.aux, "relation_names", ())
                ),
            },
        })
        return mixed
