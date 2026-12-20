# coding: UTF-8
"""Typed auxiliary relation bank for query-conditioned ECI.

Each relation type is aggregated independently after masking the queried
pair.  Active relation messages are then averaged and added residually to the
two endpoint representations.
"""

from __future__ import absolute_import, division, print_function

import math

import torch
import torch.nn as nn

try:
    from .query_experts import (
        AuxiliaryPairExpert,
        build_auxiliary_causal_adjacencies,
    )
except (ImportError, ValueError):
    from query_experts import (
        AuxiliaryPairExpert,
        build_auxiliary_causal_adjacencies,
    )


AUX_RELATION_NAMES = (
    "sentence",
    "coref",
    "participant",
    "dependency",
    "llm_causal",
    "conceptnet_causal",
)


def build_typed_auxiliary_adjacencies(
    support_metadata,
    mention_to_concept,
    num_concepts,
    device,
    dtype,
    topology_features=None,
    use_sentence=True,
    use_coref=True,
    use_participant=True,
    use_dependency=True,
    use_semantic=True,
    use_llm_semantic=False,
    use_conceptnet_semantic=False,
    use_llm_causal=True,
    use_conceptnet_causal=True,
    semantic_threshold=0.55,
    semantic_topk=3,
    llm_semantic_threshold=0.30,
    conceptnet_semantic_threshold=0.35,
    conceptnet_causal_threshold=0.25,
    llm_causal_threshold=0.5,
    llm_causal_weight=0.7,
):
    """Build fixed typed, undirected adjacencies in canonical concept space."""
    num_concepts = int(num_concepts)
    empty = torch.zeros((num_concepts, num_concepts), dtype=torch.float32)
    result = {name: empty.clone() for name in AUX_RELATION_NAMES}
    counts = {name: 0 for name in AUX_RELATION_NAMES}
    if (
        not isinstance(support_metadata, dict)
        or mention_to_concept is None
        or num_concepts <= 0
    ):
        return {
            name: adjacency.to(device=device, dtype=dtype)
            for name, adjacency in result.items()
        }, counts

    concept_cpu = (
        mention_to_concept.detach().to(device="cpu", dtype=torch.long).view(-1)
    )
    mention_count = int(concept_cpu.numel())

    def add_concept_edge(relation_name, raw_left, raw_right, raw_weight=1.0):
        try:
            left = int(raw_left)
            right = int(raw_right)
            weight = float(raw_weight)
        except (TypeError, ValueError):
            return
        if (
            left < 0
            or right < 0
            or left >= num_concepts
            or right >= num_concepts
            or left == right
            or not math.isfinite(weight)
            or weight <= 0.0
        ):
            return
        value = max(0.0, min(weight, 1.0))
        adjacency = result[relation_name]
        if value > float(adjacency[left, right]):
            adjacency[left, right] = value
            adjacency[right, left] = value

    def add_mention_edge(relation_name, raw_left, raw_right, raw_weight=1.0):
        try:
            left = int(raw_left)
            right = int(raw_right)
        except (TypeError, ValueError):
            return
        if (
            left < 0
            or right < 0
            or left >= mention_count
            or right >= mention_count
            or left == right
        ):
            return
        add_concept_edge(
            relation_name,
            int(concept_cpu[left]),
            int(concept_cpu[right]),
            raw_weight,
        )

    def add_groups(relation_name, groups):
        if not isinstance(groups, (list, tuple)):
            return
        for raw_group in groups:
            if not isinstance(raw_group, (list, tuple)):
                continue
            normalized = []
            for raw_id in raw_group:
                try:
                    mention_id = int(raw_id)
                except (TypeError, ValueError):
                    continue
                if 0 <= mention_id < mention_count and mention_id not in normalized:
                    normalized.append(mention_id)
            for left_pos in range(len(normalized)):
                for right_pos in range(left_pos + 1, len(normalized)):
                    add_mention_edge(
                        relation_name,
                        normalized[left_pos],
                        normalized[right_pos],
                        1.0,
                    )

    if bool(use_sentence):
        sentence_groups = support_metadata.get("sentence_groups")
        if not sentence_groups:
            sentence_buckets = {}
            for mention_id, sentence_id in enumerate(
                support_metadata.get("sentence_ids") or []
            ):
                sentence_buckets.setdefault(int(sentence_id), []).append(
                    mention_id
                )
            sentence_groups = list(sentence_buckets.values())
        add_groups("sentence", sentence_groups)
    if bool(use_coref):
        add_groups("coref", support_metadata.get("coref_clusters") or [])
    if bool(use_participant):
        add_groups(
            "participant",
            support_metadata.get("participant_groups") or [],
        )
    if bool(use_dependency):
        add_groups(
            "dependency",
            support_metadata.get("dependency_groups") or [],
        )

    causal, _ = build_auxiliary_causal_adjacencies(
        support_metadata=support_metadata,
        mention_to_concept=mention_to_concept,
        num_concepts=num_concepts,
        device=torch.device("cpu"),
        dtype=torch.float32,
        use_llm_causal=use_llm_causal,
        use_conceptnet_causal=use_conceptnet_causal,
        conceptnet_threshold=conceptnet_causal_threshold,
        llm_threshold=llm_causal_threshold,
        llm_weight=llm_causal_weight,
    )
    result["llm_causal"] = causal["llm_causal"].to(
        device="cpu", dtype=torch.float32
    )
    result["conceptnet_causal"] = causal["conceptnet_causal"].to(
        device="cpu", dtype=torch.float32
    )

    for name, adjacency in result.items():
        adjacency.fill_diagonal_(0.0)
        counts[name] = int(
            torch.count_nonzero(torch.triu(adjacency, diagonal=1)).item()
        )
        result[name] = adjacency.to(device=device, dtype=dtype)
    return result, counts


class TypedAuxiliaryPairExpert(nn.Module):
    """Auxiliary expert with typed aggregation and residual endpoint updates."""

    relation_names = AUX_RELATION_NAMES

    def __init__(
        self,
        node_dim,
        hidden_dim=128,
        dropout=0.1,
        use_sentence=True,
        use_coref=True,
        use_participant=True,
        use_dependency=True,
        use_semantic=True,
        use_llm_semantic=False,
        use_conceptnet_semantic=False,
        use_llm_causal=True,
        use_conceptnet_causal=True,
        semantic_threshold=0.55,
        semantic_topk=3,
        llm_semantic_threshold=0.30,
        conceptnet_semantic_threshold=0.35,
        conceptnet_causal_threshold=0.25,
        llm_causal_threshold=0.5,
        llm_causal_weight=0.7,
    ):
        super().__init__()
        self.node_dim = int(node_dim)
        self.enabled = {
            "sentence": bool(use_sentence),
            "coref": bool(use_coref),
            "participant": bool(use_participant),
            "dependency": bool(use_dependency),
            "llm_causal": bool(use_llm_causal),
            "conceptnet_causal": bool(use_conceptnet_causal),
        }
        self.semantic_threshold = float(semantic_threshold)
        self.semantic_topk = max(int(semantic_topk), 1)
        self.llm_semantic_threshold = float(llm_semantic_threshold)
        self.conceptnet_semantic_threshold = float(
            conceptnet_semantic_threshold
        )
        self.conceptnet_causal_threshold = float(
            conceptnet_causal_threshold
        )
        self.llm_causal_threshold = float(llm_causal_threshold)
        self.llm_causal_weight = float(llm_causal_weight)
        self.relation_projections = nn.ModuleDict({
            name: nn.Linear(self.node_dim, self.node_dim)
            for name in self.relation_names
        })
        query_dim = 3 * self.node_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(query_dim),
            nn.Linear(query_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), 1),
        )

    def _empty_result(self, pair_count, device):
        return {
            "margin": torch.zeros(pair_count, device=device),
            "valid": torch.zeros(
                pair_count, dtype=torch.bool, device=device
            ),
            "llm_edge_count": 0,
            "conceptnet_edge_count": 0,
            "masked_query_edge_count": 0,
            "relation_edge_counts": {
                name: 0 for name in self.relation_names
            },
            "relation_masked_query_edge_counts": {
                name: 0 for name in self.relation_names
            },
            "relation_weights": torch.zeros(
                (pair_count, len(self.relation_names)), device=device
            ),
            "relation_active": torch.zeros(
                (pair_count, len(self.relation_names)),
                dtype=torch.bool,
                device=device,
            ),
            "relation_neighbor_counts": torch.zeros(
                (pair_count, len(self.relation_names)),
                dtype=torch.long,
                device=device,
            ),
        }

    def forward(
        self,
        support_features,
        mapped_pairs,
        support_metadata=None,
        mention_to_concept=None,
        query_valid_mask=None,
        topology_features=None,
    ):
        pair_count = int(mapped_pairs.size(0))
        message_features = (
            support_features
            if support_features is not None
            else topology_features
        )
        if (
            message_features is None
            or message_features.size(0) == 0
            or pair_count == 0
        ):
            device = (
                mapped_pairs.device
                if message_features is None
                else message_features.device
            )
            return self._empty_result(pair_count, device)

        adjacency, counts = build_typed_auxiliary_adjacencies(
            support_metadata=support_metadata,
            mention_to_concept=mention_to_concept,
            num_concepts=message_features.size(0),
            device=message_features.device,
            dtype=message_features.dtype,
            topology_features=topology_features,
            use_sentence=self.enabled["sentence"],
            use_coref=self.enabled["coref"],
            use_participant=self.enabled["participant"],
            use_dependency=self.enabled["dependency"],
            use_semantic=False,
            use_llm_semantic=False,
            use_conceptnet_semantic=False,
            use_llm_causal=self.enabled["llm_causal"],
            use_conceptnet_causal=self.enabled[
                "conceptnet_causal"
            ],
            semantic_threshold=self.semantic_threshold,
            semantic_topk=self.semantic_topk,
            llm_semantic_threshold=self.llm_semantic_threshold,
            conceptnet_semantic_threshold=(
                self.conceptnet_semantic_threshold
            ),
            conceptnet_causal_threshold=(
                self.conceptnet_causal_threshold
            ),
            llm_causal_threshold=self.llm_causal_threshold,
            llm_causal_weight=self.llm_causal_weight,
        )
        pair_left = mapped_pairs[:, 0].long()
        pair_right = mapped_pairs[:, 1].long()
        base_left = message_features.index_select(0, pair_left)
        base_right = message_features.index_select(0, pair_right)
        query_feature = torch.cat((
            base_left + base_right,
            (base_left - base_right).abs(),
            base_left * base_right,
        ), dim=-1)

        left_messages = []
        right_messages = []
        relation_active = []
        query_edge_present = []
        relation_neighbor_counts = []
        for name in self.relation_names:
            (
                left_message,
                right_message,
                left_active,
                right_active,
                query_weight,
            ) = AuxiliaryPairExpert._query_masked_endpoint_message(
                adjacency[name],
                message_features,
                pair_left,
                pair_right,
            )
            active = (
                left_active.view(-1)
                | right_active.view(-1)
            )
            left_messages.append(
                self.relation_projections[name](left_message)
            )
            right_messages.append(
                self.relation_projections[name](right_message)
            )
            relation_active.append(active)
            query_edge_present.append(query_weight.gt(0.0))
            degree = adjacency[name].gt(0.0).sum(dim=-1)
            own_edge = query_weight.gt(0.0).to(dtype=degree.dtype)
            relation_neighbor_counts.append(
                degree.index_select(0, pair_left)
                + degree.index_select(0, pair_right)
                - 2 * own_edge
            )

        active_stack = torch.stack(relation_active, dim=-1)
        relation_weights = active_stack.to(dtype=message_features.dtype)
        relation_weights = relation_weights / relation_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1.0)

        left_delta = torch.zeros_like(base_left)
        right_delta = torch.zeros_like(base_right)
        for relation_id in range(len(self.relation_names)):
            weight = relation_weights[:, relation_id].unsqueeze(-1)
            left_delta = left_delta + weight * left_messages[relation_id]
            right_delta = right_delta + weight * right_messages[relation_id]
        left = base_left + left_delta
        right = base_right + right_delta
        pair_feature = torch.cat((
            left + right,
            (left - right).abs(),
            left * right,
        ), dim=-1)
        margin = self.classifier(pair_feature).squeeze(-1)
        valid = (pair_left != pair_right) & active_stack.any(dim=-1)
        if query_valid_mask is not None:
            valid = valid & query_valid_mask.to(
                device=valid.device, dtype=torch.bool
            ).view(-1)
        margin = margin * valid.to(dtype=margin.dtype)
        masked_query_edge_count = int(
            torch.stack(query_edge_present, dim=-1)
            .any(dim=-1)
            .sum()
            .detach()
            .item()
        )
        relation_masked_query_edge_counts = {
            name: int(
                query_edge_present[relation_id].sum().detach().item()
            )
            for relation_id, name in enumerate(self.relation_names)
        }
        return {
            "margin": margin,
            "valid": valid,
            "llm_edge_count": counts["llm_causal"],
            "conceptnet_edge_count": counts["conceptnet_causal"],
            "masked_query_edge_count": masked_query_edge_count,
            "llm_adjacency": adjacency["llm_causal"],
            "conceptnet_adjacency": adjacency["conceptnet_causal"],
            "relation_adjacencies": adjacency,
            "relation_edge_counts": counts,
            "relation_masked_query_edge_counts": (
                relation_masked_query_edge_counts
            ),
            "relation_weights": relation_weights,
            "relation_active": active_stack,
            "relation_neighbor_counts": torch.stack(
                relation_neighbor_counts, dim=-1
            ),
        }
