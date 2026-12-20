# coding: UTF-8

from __future__ import absolute_import, division, print_function

import importlib.util
import inspect
import os
import sys
import unittest

import torch
import torch.nn.functional as F


MODULE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "model", "query_experts.py"
)
MODEL_DIR = os.path.dirname(MODULE_PATH)
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
SPEC = importlib.util.spec_from_file_location("query_experts_under_test", MODULE_PATH)
QUERY_EXPERTS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QUERY_EXPERTS)
import typed_aux as TYPED_AUX


class QueryExpertGraphTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_coref_transfer_uses_intra_donor_only(self):
        # mentions A(0) == C(1); C and D(2) share a sentence, A and D do not.
        event_id = torch.tensor([[1, 2], [0, 2], [0, 3]], dtype=torch.long)
        mention_to_concept = torch.tensor([0, 0, 1, 2], dtype=torch.long)
        sentence_ids = [0, 1, 1, 0]
        probs = torch.tensor([0.91, 0.08, 0.77], requires_grad=True)

        result = QUERY_EXPERTS.build_coref_transfer_scores(
            probs, event_id, mention_to_concept, sentence_ids
        )
        self.assertFalse(bool(result["valid"][0]))
        self.assertTrue(bool(result["valid"][1]))
        self.assertAlmostEqual(float(result["score"][1]), 0.91, places=6)
        self.assertEqual(int(result["donor_count"][1]), 1)
        self.assertFalse(bool(result["valid"][2]))

        result["score"][1].backward()
        self.assertAlmostEqual(float(probs.grad[0]), 1.0, places=6)
        self.assertAlmostEqual(float(probs.grad[1]), 0.0, places=6)

    def test_coref_transfer_can_use_cross_donor_leave_one_out(self):
        # All three rows realize the same concept family. Rows 0 and 1 are
        # cross-sentence; row 2 is same-sentence. The experimental policy lets
        # row 0 use row 1 as a donor, but it must never donate to itself.
        event_id = torch.tensor([[0, 2], [1, 3], [0, 4]], dtype=torch.long)
        mention_to_concept = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
        sentence_ids = [0, 1, 2, 3, 0]
        probs = torch.tensor([0.99, 0.83, 0.41], requires_grad=True)

        baseline = QUERY_EXPERTS.build_coref_transfer_scores(
            probs, event_id, mention_to_concept, sentence_ids
        )
        experimental = QUERY_EXPERTS.build_coref_transfer_scores(
            probs,
            event_id,
            mention_to_concept,
            sentence_ids,
            allow_cross_sentence_donors=True,
        )

        self.assertAlmostEqual(float(baseline["score"][0]), 0.41, places=6)
        self.assertEqual(int(baseline["donor_count"][0]), 1)
        self.assertTrue(bool(experimental["valid"][0]))
        self.assertAlmostEqual(float(experimental["score"][0]), 0.83, places=6)
        self.assertEqual(int(experimental["donor_count"][0]), 2)
        self.assertFalse(bool(experimental["valid"][2]))

        experimental["score"][0].backward()
        self.assertAlmostEqual(float(probs.grad[0]), 0.0, places=6)
        self.assertAlmostEqual(float(probs.grad[1]), 1.0, places=6)

    def test_coref_transfer_competition_requires_donor_to_beat_query(self):
        event_id = torch.tensor([[0, 2], [1, 3]], dtype=torch.long)
        mention_to_concept = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        sentence_ids = [0, 1, 2, 3]
        probs = torch.tensor([0.70, 0.60], dtype=torch.float32)

        result = QUERY_EXPERTS.build_coref_transfer_scores(
            probs,
            event_id,
            mention_to_concept,
            sentence_ids,
            allow_cross_sentence_donors=True,
            require_donor_beats_query=True,
        )

        self.assertFalse(bool(result["valid"][0]))
        self.assertTrue(bool(result["valid"][1]))
        self.assertEqual(int(result["donor_count"][0]), 0)
        self.assertEqual(int(result["donor_count"][1]), 1)
        self.assertAlmostEqual(float(result["score"][1]), 0.70, places=6)

    def test_causal_edge_table_is_intra_predicted_and_quotiented(self):
        event_id = torch.tensor(
            [[1, 2], [0, 2], [0, 3], [0, 1]], dtype=torch.long
        )
        mention_to_concept = torch.tensor([0, 0, 1, 2], dtype=torch.long)
        sentence_ids = [0, 1, 1, 0]
        probs = torch.tensor([0.91, 0.99, 0.77, 0.99])

        table = QUERY_EXPERTS.build_intra_causal_edge_table(
            probs,
            event_id,
            mention_to_concept,
            sentence_ids,
            threshold=0.5,
        )
        edges = {
            tuple(edge)
            for edge in table["edge_index"].transpose(0, 1).cpu().tolist()
        }
        # [1,2] maps to concept 0-1 and [0,3] maps to 0-2.
        self.assertEqual(edges, {(0, 1), (0, 2)})
        # Cross-sentence 0-2 and concept self-edge 0-0 are excluded.
        self.assertEqual(table["selected_concept_edge_count"], 2)

    def test_query_family_is_removed_before_subgraph_labeling(self):
        edge_index = torch.tensor(
            [[0, 1, 0], [1, 2, 3]], dtype=torch.long
        )
        query_pairs = torch.tensor([[0, 1]], dtype=torch.long)
        packed = QUERY_EXPERTS.pack_family_masked_subgraphs(
            edge_index, query_pairs, num_nodes=4, num_hops=2
        )
        self.assertEqual(packed["masked_query_edge_count"], 1)
        graph = packed["subgraphs"][0]
        global_ids = graph["global_node_ids"].cpu().tolist()
        local_edges = graph["edge_index"].transpose(0, 1).cpu().tolist()
        restored = {
            tuple(sorted((global_ids[left], global_ids[right])))
            for left, right in local_edges
        }
        self.assertNotIn((0, 1), restored)
        roots = graph["root_index"]
        self.assertEqual(int(graph["z"][roots[0]]), 1)
        self.assertEqual(int(graph["z"][roots[1]]), 1)

    def test_family_dedup_swap_invariance_and_self_invalid(self):
        edge_index = torch.tensor([[0, 1], [2, 2]], dtype=torch.long)
        queries = torch.tensor([[0, 2], [2, 0], [1, 1]], dtype=torch.long)
        packed = QUERY_EXPERTS.pack_family_masked_subgraphs(
            edge_index, queries, num_nodes=3, num_hops=2
        )
        self.assertEqual(int(packed["unique_family"].size(0)), 1)
        self.assertEqual(int(packed["pair_to_unique"][0]), 0)
        self.assertEqual(int(packed["pair_to_unique"][1]), 0)
        self.assertEqual(int(packed["pair_to_unique"][2]), -1)
        self.assertTrue(bool(packed["valid"][0]))
        self.assertTrue(bool(packed["valid"][1]))
        self.assertFalse(bool(packed["valid"][2]))

    def test_seal_empty_graph_is_finite_symmetric_and_self_masked(self):
        expert = QUERY_EXPERTS.CausalSEALExpert(
            node_dim=4,
            hidden_dim=8,
            num_layers=2,
            num_hops=2,
            threshold=0.95,
            drnl_dim=4,
            dropout=0.0,
        ).eval()
        node_features = torch.randn(3, 4)
        event_id = torch.tensor([[0, 1], [1, 0], [0, 0]], dtype=torch.long)
        mention_to_concept = torch.tensor([0, 1, 2], dtype=torch.long)
        sentence_ids = [0, 1, 0]
        pair_probs = torch.tensor([0.2, 0.2, 0.9])
        mapped_pairs = torch.tensor([[0, 1], [1, 0], [0, 0]], dtype=torch.long)
        result = expert(
            node_features,
            pair_probs,
            event_id,
            mention_to_concept,
            sentence_ids,
            mapped_pairs,
        )
        self.assertTrue(torch.isfinite(result["margin"]).all())
        self.assertAlmostEqual(
            float(result["margin"][0]), float(result["margin"][1]), places=6
        )
        self.assertFalse(bool(result["valid"][0]))
        self.assertFalse(bool(result["valid"][2]))
        self.assertEqual(result["selected_concept_edge_count"], 0)

    def test_graph_builder_interface_cannot_receive_gold(self):
        parameters = inspect.signature(
            QUERY_EXPERTS.build_intra_causal_edge_table
        ).parameters
        self.assertNotIn("label", parameters)
        self.assertNotIn("labels", parameters)

    def test_nonempty_seal_is_query_swap_invariant(self):
        expert = QUERY_EXPERTS.CausalSEALExpert(
            node_dim=4,
            hidden_dim=8,
            num_layers=2,
            num_hops=2,
            threshold=0.5,
            drnl_dim=4,
            dropout=0.0,
        ).eval()
        node_features = torch.randn(4, 4)
        event_id = torch.tensor(
            [[0, 2], [2, 3], [0, 3], [1, 3]], dtype=torch.long
        )
        mention_to_concept = torch.tensor([0, 1, 2, 3])
        sentence_ids = [0, 0, 0, 0]
        pair_probs = torch.tensor([0.9, 0.9, 0.1, 0.1])
        mapped_pairs = torch.tensor(
            [[0, 3], [3, 0], [1, 3], [3, 1]], dtype=torch.long
        )
        result = expert(
            node_features,
            pair_probs,
            event_id,
            mention_to_concept,
            sentence_ids,
            mapped_pairs,
        )
        self.assertGreater(result["selected_concept_edge_count"], 0)
        self.assertAlmostEqual(
            float(result["margin"][0]), float(result["margin"][1]), places=6
        )
        self.assertAlmostEqual(
            float(result["margin"][2]), float(result["margin"][3]), places=6
        )

    def test_gold_flip_cannot_change_prediction_or_topology(self):
        framework = QUERY_EXPERTS.QueryExpertFramework(
            node_dim=4,
            pair_repr_dim=8,
            hidden_dim=8,
            seal_hops=2,
            seal_layers=2,
            seal_threshold=0.5,
            dropout=0.0,
        ).eval()
        kwargs = {
            "node_features": torch.randn(3, 4),
            "support_features": torch.randn(3, 4),
            "base_logits": torch.randn(3, 2),
            "pair_probs": torch.tensor([0.9, 0.2, 0.8]),
            "pair_repr": torch.randn(3, 8),
            "event_id": torch.tensor([[0, 1], [0, 2], [1, 2]]),
            "mention_to_concept": torch.tensor([0, 1, 2]),
            "sentence_ids": [0, 0, 1],
            "mapped_pairs": torch.tensor([[0, 1], [0, 2], [1, 2]]),
            "support_metadata": {
                "sentence_ids": [0, 0, 1],
                "llm_causal": {"pairs": [[0, 2, 0.8]], "chains": []},
            },
        }
        zeros = framework(labels=torch.zeros(3, dtype=torch.long), **kwargs)
        ones = framework(labels=torch.ones(3, dtype=torch.long), **kwargs)
        self.assertTrue(torch.equal(zeros["logits"], ones["logits"]))
        self.assertTrue(torch.equal(
            zeros["seal"]["edge_index"], ones["seal"]["edge_index"]
        ))
        self.assertTrue(torch.equal(
            zeros["aux"]["llm_adjacency"], ones["aux"]["llm_adjacency"]
        ))
        # Labels may affect only the explicitly supervised auxiliary loss.
        self.assertFalse(torch.equal(
            zeros["expert_aux_loss"], ones["expert_aux_loss"]
        ))


class QueryExpertFrameworkTests(unittest.TestCase):
    def test_gate_phase_freezes_complete_owner_not_only_inner_experts(self):
        framework = QUERY_EXPERTS.QueryExpertFramework(
            node_dim=4,
            pair_repr_dim=8,
            hidden_dim=8,
            dropout=0.0,
        )

        class Owner(torch.nn.Module):
            def __init__(self, query_experts):
                super().__init__()
                self.external_base = torch.nn.Linear(4, 2)
                self.pre_frozen = torch.nn.Parameter(
                    torch.ones(1), requires_grad=False
                )
                self.query_experts = query_experts

        owner = Owner(framework)
        mixer_ids = {id(param) for param in framework.mixer.parameters()}
        framework.set_training_phase("experts", owner=owner)
        self.assertTrue(owner.external_base.weight.requires_grad)
        self.assertFalse(owner.pre_frozen.requires_grad)
        self.assertTrue(all(
            not param.requires_grad
            for param in framework.mixer.parameters()
        ))

        framework.set_training_phase("gate", owner=owner)
        self.assertFalse(owner.external_base.weight.requires_grad)
        self.assertFalse(owner.pre_frozen.requires_grad)
        self.assertTrue(all(
            param.requires_grad == (id(param) in mixer_ids)
            for param in owner.parameters()
        ))

        framework.set_training_phase("joint", owner=owner)
        self.assertTrue(owner.external_base.weight.requires_grad)
        self.assertFalse(owner.pre_frozen.requires_grad)

    def setUp(self):
        torch.manual_seed(11)

    def test_full_framework_shapes_masks_and_gradients(self):
        framework = QUERY_EXPERTS.QueryExpertFramework(
            node_dim=4,
            pair_repr_dim=8,
            hidden_dim=8,
            seal_hops=2,
            seal_layers=2,
            seal_threshold=0.5,
            dropout=0.0,
            gate_mode="moe",
            use_transfer=True,
            use_seal=True,
            use_aux=True,
        )
        node_features = torch.randn(3, 4, requires_grad=True)
        support_features = torch.randn(3, 4, requires_grad=True)
        base_logits = torch.randn(3, 2, requires_grad=True)
        pair_repr = torch.randn(3, 8, requires_grad=True)
        pair_probs = torch.tensor([0.9, 0.1, 0.8], requires_grad=True)
        event_id = torch.tensor([[1, 2], [0, 2], [0, 3]], dtype=torch.long)
        mention_to_concept = torch.tensor([0, 0, 1, 2], dtype=torch.long)
        sentence_ids = [0, 1, 1, 0]
        mapped_pairs = torch.tensor([[0, 1], [0, 1], [0, 2]], dtype=torch.long)
        labels = torch.tensor([1, 1, 0], dtype=torch.long)

        result = framework(
            node_features,
            support_features,
            base_logits,
            pair_probs,
            pair_repr,
            event_id,
            mention_to_concept,
            sentence_ids,
            mapped_pairs,
            labels=labels,
        )
        self.assertEqual(tuple(result["logits"].shape), (3, 2))
        self.assertEqual(tuple(result["gate_weights"].shape), (3, 4))
        self.assertEqual(tuple(result["expert_valid"].shape), (3, 4))
        self.assertTrue(torch.isfinite(result["logits"]).all())
        self.assertTrue(bool(result["expert_valid"][1, 1]))
        self.assertAlmostEqual(
            float(result["gate_weights"].sum(dim=-1).min()), 1.0, places=6
        )

        loss = F.cross_entropy(result["logits"], labels)
        loss = loss + 0.2 * result["expert_aux_loss"]
        loss.backward()
        self.assertIsNotNone(base_logits.grad)
        self.assertIsNotNone(pair_repr.grad)
        self.assertIsNotNone(framework.transfer.raw_scale.grad)
        self.assertTrue(
            any(parameter.grad is not None for parameter in framework.seal.parameters())
        )
        self.assertTrue(
            any(parameter.grad is not None for parameter in framework.aux.parameters())
        )
        self.assertIsNotNone(framework.mixer.gate_out.bias.grad)

    def test_invalid_expert_cannot_change_gate_or_receive_gradient(self):
        mixer = QUERY_EXPERTS.QueryExpertMixer(
            pair_repr_dim=8, hidden_dim=8, dropout=0.0, gate_mode="moe"
        ).eval()
        pair_repr = torch.randn(1, 8)
        base = torch.tensor([0.4], requires_grad=True)
        invalid = torch.tensor([100.0], requires_grad=True)
        zeros = torch.zeros(1)
        margins = {
            "base": base,
            "transfer": invalid,
            "seal": zeros,
            "aux": zeros,
        }
        valid = {
            "base": torch.tensor([True]),
            "transfer": torch.tensor([False]),
            "seal": torch.tensor([False]),
            "aux": torch.tensor([False]),
        }
        first = mixer(pair_repr, margins, valid)
        first["margin"].sum().backward()
        self.assertAlmostEqual(float(first["margin"][0]), 0.4, places=6)
        self.assertAlmostEqual(float(first["gate_weights"][0, 1]), 0.0, places=7)
        self.assertAlmostEqual(float(invalid.grad[0]), 0.0, places=7)

        with torch.no_grad():
            second_invalid = torch.tensor([-100.0])
            second = mixer(
                pair_repr,
                dict(margins, transfer=second_invalid),
                valid,
            )
        self.assertTrue(torch.equal(first["gate_weights"], second["gate_weights"]))

    def test_gate_depends_only_on_pes_query_base_score_and_valid_mask(self):
        mixer = QUERY_EXPERTS.QueryExpertMixer(
            pair_repr_dim=8,
            hidden_dim=8,
            dropout=0.0,
            gate_mode="moe",
            struct_dim=17,
        ).eval()
        self.assertEqual(mixer.gate[0].in_features, 8 + 1 + 4)

        pair_repr = torch.randn(2, 8)
        base = torch.tensor([0.4, -0.2])
        valid = {
            name: torch.tensor([True, True])
            for name in QUERY_EXPERTS.EXPERT_NAMES
        }
        first = mixer(
            pair_repr,
            {
                "base": base,
                "transfer": torch.tensor([0.1, 0.2]),
                "seal": torch.tensor([0.3, 0.4]),
                "aux": torch.tensor([0.5, 0.6]),
            },
            valid,
            struct_features=torch.randn(2, 17),
        )
        second = mixer(
            pair_repr,
            {
                "base": base,
                "transfer": torch.tensor([20.0, -20.0]),
                "seal": torch.tensor([-30.0, 30.0]),
                "aux": torch.tensor([40.0, -40.0]),
            },
            valid,
            struct_features=torch.randn(2, 17),
        )
        self.assertTrue(torch.equal(
            first["gate_weights"], second["gate_weights"]
        ))

    def test_disabled_experts_are_not_executed(self):
        framework = QUERY_EXPERTS.QueryExpertFramework(
            node_dim=4,
            pair_repr_dim=8,
            hidden_dim=8,
            dropout=0.0,
            use_transfer=False,
            use_seal=False,
            use_aux=False,
        ).eval()

        def forbidden(*args, **kwargs):
            raise AssertionError("disabled expert executed")

        framework.transfer.forward = forbidden
        framework.seal.forward = forbidden
        framework.aux.forward = forbidden
        result = framework(
            node_features=torch.randn(2, 4),
            support_features=None,
            base_logits=torch.randn(1, 2),
            pair_probs=torch.tensor([0.2]),
            pair_repr=torch.randn(1, 8),
            event_id=torch.tensor([[0, 1]]),
            mention_to_concept=torch.tensor([0, 1]),
            sentence_ids=[0, 1],
            mapped_pairs=torch.tensor([[0, 1]]),
            labels=torch.tensor([0]),
        )
        self.assertEqual(tuple(result["logits"].shape), (1, 2))
        self.assertTrue(torch.equal(
            result["expert_valid"], torch.tensor([[True, False, False, False]])
        ))

    def test_missing_support_masks_auxiliary_expert(self):
        framework = QUERY_EXPERTS.QueryExpertFramework(
            node_dim=4,
            pair_repr_dim=8,
            hidden_dim=8,
            dropout=0.0,
        ).eval()
        result = framework(
            node_features=torch.randn(2, 4),
            support_features=None,
            base_logits=torch.randn(1, 2),
            pair_probs=torch.tensor([0.2]),
            pair_repr=torch.randn(1, 8),
            event_id=torch.tensor([[0, 1]]),
            mention_to_concept=torch.tensor([0, 1]),
            sentence_ids=[0, 1],
            mapped_pairs=torch.tensor([[0, 1]]),
            labels=None,
        )
        self.assertFalse(bool(result["expert_valid"][0, 3]))
        self.assertAlmostEqual(float(result["gate_weights"][0, 3]), 0.0, places=7)

    def test_auxiliary_external_relations_are_quotiented_and_typed(self):
        mention_to_concept = torch.tensor([0, 0, 1, 2])
        conceptnet = [
            [0.0, 0.0, 0.0, 0.8],
            [0.0, 0.0, 0.7, 0.0],
            [0.0, 0.7, 0.0, 0.0],
            [0.8, 0.0, 0.0, 0.0],
        ]
        metadata = {
            "llm_causal": {
                "pairs": [[0, 2, 0.8], [1, 2, 0.9]],
                "chains": [[0, 3, 2]],
            },
            "conceptnet_causal_similarity": conceptnet,
        }
        adjacency, counts = (
            QUERY_EXPERTS.build_auxiliary_causal_adjacencies(
                support_metadata=metadata,
                mention_to_concept=mention_to_concept,
                num_concepts=3,
                device=torch.device("cpu"),
                dtype=torch.float32,
                conceptnet_threshold=0.5,
            )
        )
        self.assertEqual(counts["llm_causal"], 1)
        self.assertEqual(counts["conceptnet_causal"], 2)
        # Duplicate mention evidence is max-reduced, confidence weighted, and
        # unordered historical chain groups are not misread as paths.
        self.assertAlmostEqual(
            float(adjacency["llm_causal"][0, 1]), 0.9 * 0.7, places=6
        )
        self.assertTrue(torch.equal(
            adjacency["llm_causal"],
            adjacency["llm_causal"].transpose(0, 1),
        ))
        self.assertTrue(torch.equal(
            adjacency["conceptnet_causal"],
            adjacency["conceptnet_causal"].transpose(0, 1),
        ))
        self.assertEqual(
            int(torch.count_nonzero(torch.diag(adjacency["llm_causal"]))),
            0,
        )

    def test_external_edges_change_auxiliary_only_not_pure_seal(self):
        framework = QUERY_EXPERTS.QueryExpertFramework(
            node_dim=4,
            pair_repr_dim=8,
            hidden_dim=8,
            seal_hops=2,
            seal_layers=2,
            seal_threshold=0.5,
            dropout=0.0,
            use_transfer=False,
            use_seal=True,
            use_aux=True,
            aux_use_llm_causal=True,
            aux_use_conceptnet_causal=False,
        ).eval()
        kwargs = {
            "node_features": torch.randn(3, 4),
            "support_features": torch.randn(3, 4),
            "base_logits": torch.randn(3, 2),
            "pair_probs": torch.tensor([0.9, 0.1, 0.1]),
            "pair_repr": torch.randn(3, 8),
            "event_id": torch.tensor([[0, 1], [0, 2], [1, 2]]),
            "mention_to_concept": torch.tensor([0, 1, 2]),
            "sentence_ids": [0, 0, 1],
            "mapped_pairs": torch.tensor([[0, 1], [0, 2], [1, 2]]),
            "labels": None,
        }
        without_external = framework(
            support_metadata={"sentence_ids": [0, 0, 1]},
            **kwargs
        )
        direct_only = framework(
            support_metadata={
                "sentence_ids": [0, 0, 1],
                "llm_causal": {
                    "pairs": [[0, 2, 0.95]],
                    "chains": [],
                },
            },
            **kwargs
        )
        with_external = framework(
            support_metadata={
                "sentence_ids": [0, 0, 1],
                "llm_causal": {
                    "pairs": [[0, 1, 0.95], [1, 2, 0.90]],
                    "chains": [],
                },
            },
            **kwargs
        )
        self.assertTrue(torch.equal(
            without_external["seal"]["edge_index"],
            with_external["seal"]["edge_index"],
        ))
        self.assertEqual(
            without_external["seal"]["selected_concept_edge_count"],
            with_external["seal"]["selected_concept_edge_count"],
        )
        self.assertFalse(torch.allclose(
            without_external["aux"]["margin"],
            with_external["aux"]["margin"],
        ))
        # A direct external prediction for the target family is deleted before
        # message passing and cannot act as a stacked classifier feature.
        self.assertAlmostEqual(
            float(without_external["aux"]["margin"][1]),
            float(direct_only["aux"]["margin"][1]),
            places=6,
        )
        self.assertEqual(
            int(direct_only["stats"][
                "query_aux_llm_causal_masked_query_edges"
            ]),
            1,
        )
        self.assertGreaterEqual(
            int(direct_only["stats"]["query_aux_masked_query_edges"]), 1
        )
        # Auxiliary causal evidence is reserved for cross-sentence queries.
        self.assertFalse(bool(with_external["aux"]["valid"][0]))
        self.assertTrue(bool(with_external["aux"]["valid"][1]))
        self.assertEqual(
            int(with_external["stats"]["query_aux_llm_causal_edges"]), 2
        )
        self.assertEqual(
            int(with_external["stats"]["query_aux_conceptnet_causal_edges"]),
            0,
        )

    def test_llm_threshold_weight_stale_guard_and_empty_aux(self):
        mapping = torch.tensor([0, 1, 2])
        metadata = {
            "sentence_ids": [0, 0, 1],
            "llm_causal": {
                "pairs": [[0, 1, 0.49], [1, 2, 0.60]],
                "chains": [[0, 1, 2]],
                "mention_sent_ids": {"0": 0, "1": 0, "2": 1},
            },
        }
        adjacency, counts = QUERY_EXPERTS.build_auxiliary_causal_adjacencies(
            metadata,
            mapping,
            num_concepts=3,
            device=torch.device("cpu"),
            dtype=torch.float32,
            use_conceptnet_causal=False,
            llm_threshold=0.5,
            llm_weight=0.7,
        )
        self.assertEqual(counts["llm_causal"], 1)
        self.assertAlmostEqual(
            float(adjacency["llm_causal"][1, 2]), 0.42, places=6
        )
        self.assertEqual(float(adjacency["llm_causal"][0, 1]), 0.0)

        stale = dict(metadata)
        stale["llm_causal"] = dict(metadata["llm_causal"])
        stale["llm_causal"]["mention_sent_ids"] = {
            "0": 9, "1": 0, "2": 1
        }
        stale_adjacency, stale_counts = (
            QUERY_EXPERTS.build_auxiliary_causal_adjacencies(
                stale,
                mapping,
                num_concepts=3,
                device=torch.device("cpu"),
                dtype=torch.float32,
                use_conceptnet_causal=False,
            )
        )
        self.assertEqual(stale_counts["llm_causal"], 0)
        self.assertEqual(
            int(torch.count_nonzero(stale_adjacency["llm_causal"])), 0
        )

        expert = QUERY_EXPERTS.AuxiliaryPairExpert(
            node_dim=4, hidden_dim=8, dropout=0.0
        )
        empty = expert(
            support_features=torch.empty((0, 4)),
            mapped_pairs=torch.empty((0, 2), dtype=torch.long),
            support_metadata={},
            mention_to_concept=torch.empty((0,), dtype=torch.long),
            query_valid_mask=torch.empty((0,), dtype=torch.bool),
        )
        self.assertEqual(tuple(empty["margin"].shape), (0,))
        self.assertEqual(tuple(empty["valid"].shape), (0,))

    def test_low_confidence_does_not_become_full_neighbor_message(self):
        features = torch.tensor(
            [[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]]
        )
        adjacency = torch.zeros((3, 3))
        adjacency[0, 1] = adjacency[1, 0] = 1e-4
        left, right, left_active, _, _ = (
            QUERY_EXPERTS.AuxiliaryPairExpert._query_masked_endpoint_message(
                adjacency,
                features,
                torch.tensor([0]),
                torch.tensor([2]),
            )
        )
        self.assertTrue(bool(left_active[0]))
        self.assertAlmostEqual(float(left[0, 1]), 2e-4, places=8)
        self.assertEqual(float(right.abs().sum()), 0.0)

    def test_typed_aux_builder_keeps_relation_types_separate(self):
        mapping = torch.tensor([0, 0, 1, 2, 3])
        metadata = {
            "sentence_ids": [0, 1, 1, 2, 2],
            "sentence_groups": [[1, 2], [3, 4]],
            "participant_groups": [[0, 3]],
            "dependency_groups": [[2, 4]],
            "wordnet_similarity": [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.8, 0.0, 0.0],
                [0.0, 0.8, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            "llm_semantic": {"pairs": [[2, 3, 0.9]], "groups": []},
            "conceptnet_semantic_similarity": [
                [0.0, 0.0, 0.0, 0.0, 0.7],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.7, 0.0, 0.0, 0.0, 0.0],
            ],
        }
        adjacency, counts = (
            TYPED_AUX.build_typed_auxiliary_adjacencies(
                metadata,
                mapping,
                num_concepts=4,
                device=torch.device("cpu"),
                dtype=torch.float32,
                topology_features=None,
                use_llm_semantic=True,
                use_conceptnet_semantic=True,
                use_llm_causal=False,
                use_conceptnet_causal=False,
            )
        )
        self.assertEqual(counts["sentence"], 2)
        self.assertEqual(counts["participant"], 1)
        self.assertEqual(counts["dependency"], 1)
        self.assertNotIn("semantic", counts)
        self.assertNotIn("llm_semantic", counts)
        self.assertNotIn("conceptnet_semantic", counts)
        self.assertNotIn("semantic", adjacency)
        self.assertNotIn("llm_semantic", adjacency)
        self.assertNotIn("conceptnet_semantic", adjacency)
        self.assertGreater(float(adjacency["sentence"][0, 1]), 0.0)
        self.assertEqual(float(adjacency["participant"][0, 1]), 0.0)
        self.assertGreater(float(adjacency["participant"][0, 2]), 0.0)

    def test_typed_aux_masks_query_edge_and_normalizes_active_gate(self):
        expert = TYPED_AUX.TypedAuxiliaryPairExpert(
            node_dim=3,
            hidden_dim=8,
            dropout=0.0,
            use_sentence=False,
            use_coref=False,
            use_participant=True,
            use_dependency=False,
            use_semantic=False,
            use_llm_semantic=False,
            use_conceptnet_semantic=False,
            use_llm_causal=False,
            use_conceptnet_causal=False,
        ).eval()
        features = torch.eye(3)
        direct_only = expert(
            support_features=features,
            topology_features=features,
            mapped_pairs=torch.tensor([[0, 2]]),
            support_metadata={"participant_groups": [[0, 2]]},
            mention_to_concept=torch.tensor([0, 1, 2]),
            query_valid_mask=torch.tensor([True]),
        )
        self.assertFalse(bool(direct_only["valid"][0]))
        self.assertEqual(
            float(direct_only["relation_weights"].sum()), 0.0
        )
        supported = expert(
            support_features=features,
            topology_features=features,
            mapped_pairs=torch.tensor([[0, 2]]),
            support_metadata={
                "participant_groups": [[0, 1], [1, 2]]
            },
            mention_to_concept=torch.tensor([0, 1, 2]),
            query_valid_mask=torch.tensor([True]),
        )
        self.assertTrue(bool(supported["valid"][0]))
        self.assertAlmostEqual(
            float(supported["relation_weights"].sum()), 1.0, places=6
        )
        participant_id = TYPED_AUX.AUX_RELATION_NAMES.index("participant")
        self.assertAlmostEqual(
            float(supported["relation_weights"][0, participant_id]),
            1.0,
            places=6,
        )

        gradient_expert = TYPED_AUX.TypedAuxiliaryPairExpert(
            node_dim=3,
            hidden_dim=8,
            dropout=0.0,
            use_sentence=False,
            use_coref=False,
            use_participant=True,
            use_dependency=True,
            use_semantic=False,
            use_llm_semantic=False,
            use_conceptnet_semantic=False,
            use_llm_causal=False,
            use_conceptnet_causal=False,
        )
        gradient_result = gradient_expert(
            support_features=features,
            topology_features=features,
            mapped_pairs=torch.tensor([[0, 2]]),
            support_metadata={
                "participant_groups": [[0, 1], [1, 2]],
                "dependency_groups": [[0, 1], [1, 2]],
            },
            mention_to_concept=torch.tensor([0, 1, 2]),
            query_valid_mask=torch.tensor([True]),
        )
        participant_id = TYPED_AUX.AUX_RELATION_NAMES.index("participant")
        dependency_id = TYPED_AUX.AUX_RELATION_NAMES.index("dependency")
        self.assertAlmostEqual(
            float(gradient_result["relation_weights"][0, participant_id]),
            0.5,
            places=6,
        )
        self.assertAlmostEqual(
            float(gradient_result["relation_weights"][0, dependency_id]),
            0.5,
            places=6,
        )
        gradient_result["margin"].sum().backward()
        participant_grad = gradient_expert.relation_projections[
            "participant"
        ].weight.grad
        dependency_grad = gradient_expert.relation_projections[
            "dependency"
        ].weight.grad
        self.assertIsNotNone(participant_grad)
        self.assertGreater(float(participant_grad.abs().max()), 0.0)
        self.assertIsNotNone(dependency_grad)
        self.assertGreater(float(dependency_grad.abs().max()), 0.0)

    def test_framework_reports_typed_relation_edges_and_gate(self):
        framework = QUERY_EXPERTS.QueryExpertFramework(
            node_dim=3,
            pair_repr_dim=6,
            hidden_dim=8,
            dropout=0.0,
            use_transfer=False,
            use_seal=False,
            use_aux=True,
            aux_use_semantic=False,
        ).eval()
        result = framework(
            node_features=torch.eye(3),
            support_features=torch.eye(3),
            base_logits=torch.zeros((1, 2)),
            pair_probs=torch.tensor([0.1]),
            pair_repr=torch.ones((1, 6)),
            event_id=torch.tensor([[0, 2]]),
            mention_to_concept=torch.tensor([0, 1, 2]),
            sentence_ids=[0, 0, 1],
            mapped_pairs=torch.tensor([[0, 2]]),
            support_metadata={
                "sentence_ids": [0, 0, 1],
                "participant_groups": [[0, 1], [1, 2]],
            },
            labels=None,
        )
        self.assertEqual(
            int(result["stats"]["query_aux_participant_edges"]), 2
        )
        self.assertGreater(
            result["stats"]["query_aux_participant_weight_mean"], 0.0
        )


if __name__ == "__main__":
    unittest.main()
