#coding:utf-8

import argparse
import os


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


# ----------------------------------------------------------------------
# Mode vocabularies (kept here so callers/scripts can import them).
# Three orthogonal mode axes:
#   1) HSL operation mode  --hsl_mode
#   2) Branch mode         --branch_mode
#   3) Deprecated feature-fusion flags
#      Kept for old scripts/checkpoints, but apply_mode_settings() forces
#      pair_fusion_method=concat and event_fusion_mode=off for new runs.
# ----------------------------------------------------------------------
HSL_MODES = (
    'off',                            # disable HSL entirely (original DCS-only graph)
    'hyperedge_only',                 # only hyperedge sampling
    'incident_only',                  # only incident sampling
    'delta_only',                     # only residual incidence discovery
    'hyperedge_incident',             # hyperedge + incident (no delta)
    'hyperedge_incident_no_struct',   # hyperedge + incident, no gold structure supervision
    'full',                           # all three sub-modules + CL + gold supervision
    'full_no_cl',                     # full HSL but no contrastive loss
    'full_no_struct',                 # full HSL but no gold structure supervision
)

BRANCH_MODES = (
    'main_only',            # only the causal HSL-NCHM main branch
    'main_with_support',    # main branch + Rich-support branch, fused
    'support_only',         # support branch replaces main at pair fusion
)

PAIR_FUSION_METHODS = ('concat', 'gated', 'attn', 'attn_residual', 'bilinear', 'full')

EVENT_FUSION_MODES = (
    'off',              # no event-level support fusion (use plain PLM features)
    'additive',         # X + lambda_causal * causal + lambda_support * support
    'gated_additive',   # X + g_c(X,c) * c + g_s(X,s) * s with per-dim sigmoid gates
    'cross_modal',      # cross-attention between causal and support views + FFN
)


def parse_args():
    parser = argparse.ArgumentParser(description='ECI')

    # ==================================================================
    # Dataset
    # ==================================================================
    parser.add_argument('--dataset', default='e', type=str, choices=['ecl', 'meci', 'e', 'm'], help='Dataset to train on')
    parser.add_argument('--fold', default=1, type=int, help='Fold number')
    parser.add_argument('--num', default=2, type=int, help='Number of event')
    parser.add_argument(
        '--ecl_database_dir',
        default='./data/database',
        type=str,
        help='Directory containing ESL/ECL train_data.npy and train_event_data.npy',
    )
    parser.add_argument(
        '--ecl_split_mode',
        default='fold',
        type=str,
        choices=['fold', 'maven_ere', 'ctb_10fold'],
        help='fold uses the original ESL 5-fold split; maven_ere uses the converted MAVEN-ERE paper split only; '
             'ctb_10fold uses a fixed document-level 10-fold CV for Causal-TimeBank (test=fold k, dev=fold k+1, train=rest)',
    )
    parser.add_argument(
        '--ctb_num_folds',
        default=10,
        type=int,
        help='Number of cross-validation folds for --ecl_split_mode=ctb_10fold (Causal-TimeBank uses 10)',
    )
    parser.add_argument(
        '--ctb_split_seed',
        default=1234,
        type=int,
        help='FIXED seed for the Causal-TimeBank 10-fold partition. Kept independent of --seed so the '
             'fold split stays identical across the 3 independent (per-seed) experiments; only model init varies.',
    )
    parser.add_argument(
        '--ctb_split_unit',
        default='instance',
        type=str,
        choices=['instance', 'document'],
        help='Causal-TimeBank 10-fold granularity. instance=shuffle all intra candidate PAIRS then fold '
             '(standard benchmark protocol, EventCausalityIdentification/preprocess_causaltb.py; same doc may '
             'appear in train+test). document=fold by document (stricter, no leakage, lower numbers).',
    )
    parser.add_argument(
        '--ctb_dicp_protocol',
        default=False,
        type=str2bool,
        help='Reproduce the DICP (Derivative Prompt Joint Learning) Causal-TimeBank protocol exactly: '
             'document-level KFold(10) over shuffled doc names taking CONTIGUOUS slices (their '
             'preprocess/split_topic.py, seed 6688), train:test = 9:1 with NO dev fold -- dev is pointed at '
             'the TEST fold because their framework.py:110 selects the checkpoint on test. '
             'NOTE: that makes checkpoint selection ORACLE (test-peeking), not dev-selected; report it as such. '
             'Requires --ctb_split_unit document.',
    )
    parser.add_argument(
        '--ctb_only_causal_docs',
        default=False,
        type=str2bool,
        help='Keep only Causal-TimeBank documents that contain at least one CLINK, dropping the other '
             '74 documents entirely BEFORE folding. This is what the MM/PPAT/DPJL line does (MM only '
             'iterates documents present in the CLINK label file), giving 109 docs / ~7.9k intra pairs / '
             '298 positives instead of 183 docs / 9721 pairs. Verified against PPAT\'s released CTB folds '
             '(109 docs, 8001 pairs, 300 positives). Requires --ctb_split_unit document.',
    )
    parser.add_argument(
        '--ctb_group_by_source_doc',
        default=False,
        type=str2bool,
        help='TRUE document-level folding on the per-sentence Causal-TimeBank DB: fold over the SOURCE '
             'document (the part before "__s") so every sentence of a document stays on the same side of '
             'the split. Without it, folding over the per-sentence keys is effectively a SENTENCE-level '
             'split and a document\'s sentences straddle train/test -- which breaks the stage-2 '
             'document-level hypergraph (it would be built across the train/test boundary). '
             'Fold sizes become uneven because CTB documents range from 2 to 559 intra pairs.',
    )
    parser.add_argument(
        '--ctb_neg_drop_ratio',
        default=0.0,
        type=float,
        help='DICP negative_sampling: probability of DROPPING each NULL training pair (their default 0.3, '
             'i.e. 70%% of negatives survive). TRAIN only; dev/test keep full negatives.',
    )
    parser.add_argument(
        '--ctb_pos_oversample',
        default=1,
        type=int,
        help='DICP positive_sampling: repeat every causal TRAIN pair this many times (their default 5). '
             'TRAIN only.',
    )
    parser.add_argument(
        '--ecl_pair_sampling',
        default='none',
        type=str,
        choices=['none', 'cpatt_author_like'],
        help='ECL pair sampling after the document split. cpatt_author_like keeps all causal pairs and samples NONE pairs per document for train/dev/test.',
    )
    parser.add_argument(
        '--ecl_neg_per_doc',
        default=20,
        type=int,
        help='Maximum NONE pairs per document when --ecl_pair_sampling=cpatt_author_like.',
    )
    parser.add_argument(
        '--ecl_sample_train_only',
        default=False,
        type=str2bool,
        help='With --ecl_pair_sampling=cpatt_author_like, down-sample negatives in TRAIN only and '
             'keep dev/test at FULL negatives (full-evaluation protocol, e.g. iLIF on MAVEN-ERE). '
             'Used to keep PES training tractable on large datasets without altering the test metric.',
    )
    parser.add_argument(
        '--meci_root',
        default='./data/meci-dataset-main/meci-v0.1-public',
        type=str,
        help='Root directory of the MECI release',
    )
    parser.add_argument(
        '--meci_aug_overlay', default='', type=str,
        help='Optional validated MECI training augmentation JSON; official dev/test stay original',
    )
    parser.add_argument(
        '--meci_languages',
        default='en',
        type=str,
        help='Comma-separated MECI language subsets (e.g. causal-en,causal-es) or "all"',
    )
    parser.add_argument(
        '--meci_positive_direction',
        default='causeeffect',
        type=str,
        choices=['causeeffect', 'both'],
        help='Use only CauseEffect rows or both positive directions from MECI',
    )
    parser.add_argument(
        '--meci_relation_scope',
        default='all',
        type=str,
        choices=['all', 'intra'],
        help='Compatibility option; MECI training/evaluation is fixed to all relations',
    )
    parser.add_argument(
        '--meci_coref_strategy',
        default='neuralcoref',
        type=str,
        choices=['neuralcoref', 'llm', 'adjudicated'],
        help='MECI coreference source: spaCy+Neuralcoref or strict precomputed LLM/adjudicated event clusters',
    )
    parser.add_argument(
        '--meci_coref_python',
        default=os.environ.get('MECI_COREF_PYTHON', ''),
        type=str,
        help='Python executable inside the dedicated spaCy+Neuralcoref environment',
    )
    parser.add_argument(
        '--meci_coref_conda_env',
        default=os.environ.get('MECI_COREF_CONDA_ENV', ''),
        type=str,
        help='Conda environment name used to run the external spaCy+Neuralcoref worker',
    )
    parser.add_argument(
        '--meci_coref_cache_root',
        default='./cache/meci_coref',
        type=str,
        help='Cache root for the selected MECI coreference strategy; use separate roots for each strategy',
    )
    parser.add_argument(
        '--meci_coref_build_cache',
        default=False,
        type=str2bool,
        help='Allow neuralcoref to build missing caches; llm/adjudicated always require existing caches',
    )
    parser.add_argument(
        '--refresh_meci_coref_cache',
        default=False,
        type=str2bool,
        help='Rebuild MECI coreference cache files even if they already exist',
    )

    # ==================================================================
    # Model architecture (encoder + HGNN sizing)
    # ==================================================================
    parser.add_argument('--model_name', default='./data/models/roberta-base', type=str, help='Transformer model name')
    parser.add_argument('--backbone_hidden_size', default=0, type=int, help='Fallback backbone hidden size if config cannot be read (0=auto from config; 768 base, 1024 large)')
    parser.add_argument('--pes_backend', default='roberta_mlm', type=str, choices=['roberta_mlm', 'bart_cpatt', 'deberta_cls'],
                        help='PES backend: RoBERTa MLM (fill-mask), BART CAPPT template scoring, or DeBERTa-v3 discriminative span head')
    parser.add_argument('--pes_model_name', default='./data/models/bart-base', type=str,
                        help='Transformer checkpoint/path used only when --pes_backend=bart_cpatt')
    parser.add_argument('--pes_head_lr', default=1e-4, type=float,
                        help='Learning rate for the deberta_cls scoring head (randomly initialized, needs a larger lr than the backbone)')
    parser.add_argument('--pes_swa_start', default=-1, type=int,
                        help='PES-SWA: equal-weight average PES weights from this epoch onward as the FAIR final checkpoint (no test/dev peeking). -1=off (legacy oracle best-test selection)')
    parser.add_argument('--pes_tok_cache_path', default='', type=str,
                        help='Path to a precomputed row-level tokenize cache (.pt). Skips re-tokenizing the same rows every epoch (huge speedup). Empty=off. Missing rows are filled on the fly, so partial caches are safe.')
    parser.add_argument('--vocab_size', default=50271, type=int, help='Size of RoBERTa vocab')
    parser.add_argument('--pes_label_word_lr', default=0.0, type=float,
                        help='DPJL-style separate lr for the learnable label-word embeddings '
                             '(<A_1>/<A_2>). 0 = disabled (single lr, legacy). DPJL uses 1e-4 '
                             'while the PLM stays at 1e-5.')
    parser.add_argument('--len_arg', default=334, type=int, help='Sentence length')
    parser.add_argument('--len_arg_node', default=122, type=int, help='Node sentence length')
    parser.add_argument('--mlp_size', default=200, type=int, help='MLP hidden size')
    parser.add_argument('--n_hid', default=200, type=int, help='HGNN hidden size')
    parser.add_argument('--n_last', default=200, type=int, help='HGNN output size')
    parser.add_argument('--n_head', default=1, type=int, help='Number of HGNN heads')
    parser.add_argument('--head_number', default=1, type=int, help='Concatenated HGNN head multiplier')
    parser.add_argument('--concat', default=True, type=str2bool, help='Concatenate multi-head outputs')
    parser.add_argument('--attention', default=False, type=str2bool, help='Kept for compatibility; HSL uses no attention')
    parser.add_argument('--drop_out', default=0.4, type=float, help='Dropout rate')
    parser.add_argument('--local_files_only', default=True, type=str2bool, help='Load HuggingFace assets from local cache only')
    # ==================================================================
    # MODE 1 -- HSL operation mode
    #   --hsl_mode is the single source of truth. The sub-switches below
    #   are derived by apply_mode_settings() and are exposed only for
    #   logging / advanced overrides.
    # ==================================================================
    parser.add_argument('--hsl_mode', default='full', type=str, choices=HSL_MODES,
                        help='HSL operation preset; selects which of the three HSL sub-modules and which losses are active')
    parser.add_argument('--use_hsl', default=True, type=str2bool,
                        help='Derived from --hsl_mode (True unless hsl_mode=off)')
    parser.add_argument('--use_hyperedge_sampling', default=True, type=str2bool,
                        help='Derived from --hsl_mode')
    parser.add_argument('--use_incident_sampling', default=True, type=str2bool,
                        help='Derived from --hsl_mode')
    parser.add_argument('--use_delta_h', default=True, type=str2bool,
                        help='Derived from --hsl_mode')
    parser.add_argument('--use_gold_struct_supervision', default=True, type=str2bool,
                        help='Use H* to supervise structure learning; derived from --hsl_mode')
    # HSL numerical hyperparameters
    parser.add_argument('--tau_edge', default=1.0, type=float, help='Hyperedge Gumbel-Sigmoid temperature (lower=sharper)')
    parser.add_argument('--tau_inc', default=1.0, type=float, help='Incidence Gumbel-Sigmoid temperature (lower=sharper)')
    parser.add_argument('--p_add', default=0.05, type=float, help='Residual incidence add ratio')
    parser.add_argument('--delta_h_uncertainty_weight', default=0.0, type=float,
                        help='Weight w for PES-uncertainty-driven ΔH scoring: '
                             'score = similarity + w * (1 - |2p_PES - 1|). '
                             '0 = pure similarity (original HSL); ~0.5-1.0 prioritizes pairs PES is unsure about. '
                             'Makes HSL target PES false negatives instead of re-confirming high-confidence edges.')
    parser.add_argument('--delta_mode', default='topk_cosine', type=str,
                        choices=['topk_cosine', 'pes_gated'],
                        help='Residual incidence (delta_H) construction. "topk_cosine"=original '
                             '(top-k node-hyperedge cosine, homophily prior, non-learnable). '
                             '"pes_gated"=ECI-specific: add PES gray-zone near-miss pairs '
                             '([delta_tau_low,delta_tau_high), no H0 edge) accepted by the '
                             'L_inc-supervised incident gate (>=delta_tau_add), thresholded not top-k.')
    parser.add_argument('--delta_tau_low', default=0.30, type=float,
                        help='pes_gated: lower PES-prob bound of the near-miss gray zone')
    parser.add_argument('--delta_tau_high', default=0.50, type=float,
                        help='pes_gated: upper PES-prob bound (=H0 decision threshold) of the gray zone')
    parser.add_argument('--delta_tau_add', default=0.50, type=float,
                        help='pes_gated: supervised gate sigmoid(inc_logits) threshold to accept an addition')
    parser.add_argument('--delta_max_add_ratio', default=1.0, type=float,
                        help='pes_gated: cap added edges to this ratio of existing edges (0=uncapped)')
    parser.add_argument('--delta_warmup_epochs', default=0, type=int,
                        help='Hold delta_H off until this epoch (own warmup, later than coarse_warmup). '
                             'Early epochs then == no-delta (HI level) so delta cannot destabilize the '
                             'early-epoch dev peak single-model selection lands on. 0 = original behavior.')
    # ---- 2b: direction-role modeling (H_cause / H_effect channels) ----
    parser.add_argument('--use_direction_roles', default=False, type=str2bool,
                        help='Directed hypergraph conv: run the encoder on the incidence (cause/outgoing '
                             'role) and its transpose (effect/incoming role) as two channels, then fuse '
                             'by concat->projection. Makes the undirected hyperedge direction-aware. '
                             'Default off preserves the original symmetric propagation exactly.')
    # ---- Hypergraph structure-enhancement switches (all default off; off ==
    # original numerics exactly). Scheme 1 lives in model.py H0 construction;
    # schemes 2/3/4 live inside hgnn/hypergraph_conv.py and are wired only to the
    # MAIN causal HGNN1/HGNN2 (support branch keeps default-off behavior).
    parser.add_argument('--hg_soft_incidence', default=False, type=str2bool,
                        help='Scheme 1 (soft incidence / EDVW): keep the binary threshold that decides '
                             'WHICH H0 entries are non-zero, but set each non-zero off-diagonal entry to '
                             'its PES/ensemble probability (self-loops stay 1.0). The weighted D/B in '
                             'HypergraphConv then makes propagation edge-dependent-vertex-weight style. '
                             'Default off keeps binary 1.0 incidence.')
    parser.add_argument('--hg_edge_interaction', default=False, type=str2bool,
                        help='Scheme 2 (hyperedge-hyperedge interaction): between node->edge aggregation '
                             'and edge->node scatter, run one message-passing step over the edge line '
                             'graph (edge_adj = H^T H, row-normalized), residually mixed by a learnable '
                             'scalar gate initialized 0 (init == disabled). Main HGNN1/HGNN2 only.')
    parser.add_argument('--hg_sheaf', default=False, type=str2bool,
                        help='Scheme 3 (sheaf-style directional restriction maps): per-node diagonal '
                             'restriction vectors predicted by a small MLP, applied on the up (node->edge) '
                             'and down (edge->node) legs with separate vectors (direction-aware). MLP last '
                             'layer zero-init -> sigmoid(0)*2=1 so init == disabled. Main HGNN1/HGNN2 only.')
    parser.add_argument('--hg_sheaf_hidden', default=64, type=int,
                        help='Scheme 3: hidden width of the sheaf restriction-map MLP.')
    parser.add_argument('--hg_heterophily', default=False, type=str2bool,
                        help='Scheme 4 (heterophily-aware high-pass channel): add a high-pass branch '
                             'X_high = (Theta x) - X_smoothed to the low-pass output, output = X_low + '
                             'beta*X_high with learnable beta initialized 0 (init == disabled). Main '
                             'HGNN1/HGNN2 only.')
    parser.add_argument('--hg_discourse_edges', default=False, type=str2bool,
                        help='Scheme 5 (discourse bridging edges): inject symmetric same-/adjacent-'
                             'sentence edges into the MAIN causal H0 (mirrors the ConceptNet injection '
                             'pattern; writes only originally-zero positions, never overwrites PES '
                             'edges). Reconnects gold pairs the PES H0 left in disjoint components so '
                             'they become >=2-hop reachable. HSL sees these new edges and may learn to '
                             'delete them (by design). Default off keeps the pure PES incidence.')
    parser.add_argument('--hg_discourse_window', default=1, type=int,
                        help='Scheme 5: max sentence-id distance for a discourse edge. 0 = same '
                             'sentence only; 1 (default) = same + immediately adjacent sentences.')
    parser.add_argument('--hg_discourse_weight', default=0.5, type=float,
                        help='Scheme 5: incidence value written for each injected discourse edge. The '
                             'weighted D/B in HypergraphConv down-weights these vs. PES self-loops (1.0). '
                             'Only used when --hg_discourse_edges is on.')
    parser.add_argument('--hg_llm_causal_edges', default=False, type=str2bool,
                        help='LLM causal injection: inject DeepSeek-proposed causal pairs + chains '
                             '(read per-doc from --hg_llm_edge_dir/<doc_id>.causal.json, mapped '
                             'mention->merged-node via event_co_id) into the MAIN causal H0. Mirrors the '
                             'discourse/ConceptNet injection pattern: symmetric member edges written only '
                             'into originally-zero positions (never overwrites PES edges), self-loops '
                             'anchored, out-of-range ids skipped. HSL sees these and may learn to delete '
                             'them. Default off keeps the pure PES incidence. Requires the offline cache '
                             'produced by scripts/llm_struct_edges.py.')
    parser.add_argument('--hg_llm_causal_weight', default=0.7, type=float,
                        help='LLM causal injection: incidence value written for each injected LLM causal '
                             'member edge (self-loops stay 1.0; weighted D/B down-weights these vs PES '
                             'self-loops). Only used when --hg_llm_causal_edges is on.')
    parser.add_argument('--hg_llm_causal_hyperedge', default=False, type=str2bool,
                        help='LLM causal injection (higher-order): inject each LLM causal CHAIN as ONE '
                             'genuine multi-member hyperedge (single anchor column = lowest node id, '
                             'carrying all chain members) instead of the default pairwise clique expansion '
                             '(which yields k redundant size-k hyperedges). Pairs stay pairwise. This tests '
                             'the hypergraph higher-order advantage. Only used when --hg_llm_causal_edges is on.')
    parser.add_argument('--hg_llm_edge_dir', default='cache/llm_struct_edges', type=str,
                        help='Directory holding the offline LLM structure-edge cache '
                             '(<doc_id>.causal.json / <doc_id>.semantic.json). Read in-memory only; the '
                             'stage-2 entry cache is never rewritten. Used by --hg_llm_causal_edges and '
                             '--hg_llm_semantic_support.')
    parser.add_argument('--hg_llm_semantic_support', default=False, type=str2bool,
                        help='LLM semantic support: inject DeepSeek-proposed meaning-similar pairs + '
                             'groups (from --hg_llm_edge_dir/<doc_id>.semantic.json) into the SUPPORT '
                             'graph, routed through the existing "semantic" relation channel (groups as '
                             'semantic hyperedges, pairs as binary semantic edges). No new hyperedge type '
                             'is added so the support-branch state_dict is unchanged. Requires the support '
                             'branch to be enabled. Default off keeps the original support graph exactly.')
    parser.add_argument('--support_use_llm_semantic', default=False, type=str2bool,
                        help='LLM semantic edge source (per-pair scored): inject the offline '
                             'llm_semantic_edges (DeepSeek 5-level ordinal similarity over KG-proposed '
                             'candidate pairs, causal pairs banned) as an N*N similarity matrix into the '
                             'SUPPORT graph, registered as its own "llm_semantic" relation source alongside '
                             'the wordnet and conceptnet_semantic sources (three-source ensemble). Reads '
                             '--llm_semantic_dir/<doc_id>.json in-memory only (edge list [i,j,weight,...] -> '
                             'symmetric matrix); never rewrites the stage-2 cache. Requires the support '
                             'branch. Default off keeps the original support graph exactly.')
    parser.add_argument('--llm_semantic_dir', default='cache/llm_semantic_edges', type=str,
                        help='Directory with per-doc LLM semantic-edge json (<doc_id>.json, produced by '
                             'scripts/llm_semantic_edges.py). Used only by --support_use_llm_semantic.')
    parser.add_argument('--llm_semantic_threshold', default=0.30, type=float,
                        help='register_similarity_support threshold for the llm_semantic source '
                             '(edge weights are in {0.25,0.5,0.75,1.0}; default 0.30 keeps >=有可能).')
    parser.add_argument('--hg_hyperedge_quality', default=False, type=str2bool,
                        help='Scheme 6 (hyperedge quality weight): weight each hyperedge (anchor column) '
                             'by the mean PES pair-probability of its non-diagonal members and pass it as '
                             'hyperedge_weight into the main HGNN1/HGNN2 propagation (enters W -> D). '
                             'Empty/self-only columns and the off state use weight 1.0 (== original). '
                             'Clamped to [0.1, 1.0] so a weak hyperedge is down-weighted, never zeroed.')
    parser.add_argument('--node_encoder_from_pes', default=False, type=str2bool,
                        help="Warm-start the graph branch's event-node encoder (roberta_model1) from the "
                             'fine-tuned PES checkpoint instead of stock RoBERTa. Both the original NCHM and '
                             'this codebase load the PES checkpoint only into the PES module, so the encoder '
                             'feeding the graph has never seen the ECI task -- this is the first change that '
                             "alters the graph branch's information SOURCE rather than how it is organised.")
    parser.add_argument('--pair_neg_use_gold', default=False, type=str2bool,
                        help='ORACLE DIAGNOSTIC ONLY -- never report as a result. Builds the negative/positive '
                             'triangle features of --hg_pair_struct_feats from the GOLD pair matrix instead of '
                             'PES probabilities. The PES-derived version is a deterministic function of PES and '
                             'therefore adds no new information; this switch separates "structure cannot be '
                             'converted into gain" from "the signal was destroyed by PES noise".')
    parser.add_argument('--pair_neg_threshold', default=0.5, type=float,
                        help='PES probability below which a candidate pair counts as NEGATIVE evidence when '
                             'building the double-negative triangle features of --hg_pair_struct_feats. Gold '
                             'measurements: double-negative triangles cover 85.4%% of triples and carry 3.9x '
                             'the structural information of double-positive ones (AUC 0.852 vs 0.614, and '
                             '0.745 after conditioning on degree).')
    parser.add_argument('--hg_pair_struct_feats', default=False, type=str2bool,
                        help='Switch A (labeling-trick pair structure features): compute a per-pair '
                             'structural feature vector (direct-edge flags, common neighbors, Adamic-Adar, '
                             'shared hyperedges, shortest-path bucket, degrees, same-/adjacent-sentence '
                             'discourse flags, coref/participant/dependency co-occurrence) from the '
                             'injected, pre-dropedge, pre-HSL H0 (PES/metadata only, never gold H*), pass '
                             'it through a small MLP and CONCATENATE it into the pair classifier input '
                             '(both the legacy concat and multi-method paths). Sends structural evidence '
                             'directly to the decision point instead of only through propagation. Default '
                             'off => no module built, classifier input dim unchanged, bit-identical.')
    parser.add_argument('--hg_pair_struct_dim', default=32, type=int,
                        help='Switch A: output width of the pair-structure-feature MLP that is '
                             'concatenated into the pair classifier input.')
    parser.add_argument('--hg_direct_logit_feat', default=False, type=str2bool,
                        help='Switch B (gold-supervised discovery-head logit as a pair feature): create the '
                             'CausalSymScorer (as with --direct_causal_graph) and compute its symmetric '
                             'adjacency logits, but do NOT replace H0. sigmoid(logit[u,v]) and '
                             'sigmoid(logit[v,u]) (2 dims) are concatenated into the pair classifier input '
                             '(sharing switch A\'s MLP if it is on, else its own tiny projection), and the '
                             'scorer is trained by the gold-H* adjacency BCE (loss_adj). Gives the '
                             'classifier a PES-independent second opinion. Default off => nothing built, '
                             'bit-identical.')
    parser.add_argument('--graph_soft_mode', default='off', type=str,
                        choices=['off', 'inject', 'soft_h0'],
                        help='Soft PES handoff: enrich the HGNN propagation graph with frozen PES '
                             'probabilities (stable across epochs, unlike the learned delta gate). '
                             '"inject"=keep binary H0, add gray-zone [floor,0.5) near-miss pairs as '
                             'soft prob-weighted edges (direction 2). "soft_h0"=weight ALL edges by PES '
                             'prob AND add gray-zone (direction 1, soft causal graph). "off"=binary H0.')
    parser.add_argument('--soft_pes_floor', default=0.10, type=float,
                        help='graph_soft_mode: lower PES-prob bound for soft edges added to the '
                             'propagation graph (gray-zone = [floor, 0.5)).')
    parser.add_argument('--graph_soft_eval_only', default=False, type=str2bool,
                        help='Apply graph_soft_mode ONLY at inference (eval), keeping the TRAINING '
                             'graph == HI so the optimization trajectory and dev-selection stay as '
                             'stable as HI. Decouples the soft-graph gain from training-time '
                             'perturbation that broke dev-selection in always-on variants.')
    parser.add_argument('--sim_heads', default=4, type=int, help='Number of weighted cosine heads')
    parser.add_argument('--lambda_edge', default=0.2, type=float, help='Edge supervision coefficient')
    parser.add_argument('--lambda_inc', default=0.2, type=float, help='Incidence supervision coefficient')
    parser.add_argument('--lambda_cl', default=0.02, type=float, help='Contrastive loss coefficient')
    parser.add_argument('--ignore_diag_in_inc_loss', default=False, type=str2bool, help='Ignore diagonal in incidence BCE')
    parser.add_argument('--use_inc_pos_weight', default=True, type=str2bool, help='Use dynamic positive reweighting for incidence BCE')
    parser.add_argument('--inc_pos_weight_max', default=20.0, type=float, help='Maximum dynamic pos_weight for incidence BCE')
    parser.add_argument('--direct_causal_graph', default=False, type=str2bool,
                        help='Build H0 by directly predicting a SYMMETRIC causal adjacency from document node reps (CausalSymScorer), instead of seeding H0 from frozen-PES pairwise argmax')
    parser.add_argument('--direct_graph_threshold', default=0.5, type=float,
                        help='Threshold on sigmoid(adjacency) to binarize the directly-predicted H0')
    parser.add_argument('--lambda_adj', default=1.0, type=float,
                        help='Weight of the direct-adjacency BCE supervision (predicted adjacency vs gold incidence H_star)')
    parser.add_argument('--coarse_warmup_epochs', default=2, type=int, help='Warm up with coarse hyperedge-only refinement before enabling incident/delta modules')
    parser.add_argument('--pair_threshold', default=0.5, type=float, help='Compatibility option; legacy stage-2 graph uses PES argmax')
    parser.add_argument('--freeze_pes', default=True, type=str2bool, help='Freeze PES during stage-2 training')
    # Query-conditioned causal/support experts.  This is independent of the
    # deprecated pair_fusion_method axis and early-returns before legacy H0.
    parser.add_argument('--query_expert_framework', default=False, type=str2bool,
                        help='Use text/PES + coref-transfer + pure causal SEAL + a typed auxiliary relation bank with query-wise expert and relation gates')
    parser.add_argument('--query_freeze_warm_pes', default=False, type=str2bool,
                        help='After loading --joint_pes_init_checkpoint, keep the shared PES/RoBERTa encoder frozen and precompute pair outputs; train query experts then gate only')
    parser.add_argument('--query_use_transfer', default=True, type=str2bool,
                        help='Enable cross-sentence transfer from same-concept-family intra-sentence donor pairs')
    parser.add_argument('--query_transfer_allow_cross_donors', default=False, type=str2bool,
                        help='Experimental leave-one-out Transfer policy: allow both intra- and cross-sentence donor pairs in the same concept family')
    parser.add_argument('--query_transfer_require_donor_beats_query', default=False, type=str2bool,
                        help='Competition policy: Transfer is valid only when the pooled donor score exceeds the recipient Base score')
    parser.add_argument('--query_use_seal', default=True, type=str2bool,
                        help='Enable strict query-family-masked SEAL over predicted same-sentence CAUSAL edges only')
    parser.add_argument('--query_use_aux', default=True, type=str2bool,
                        help='Enable the independent typed support-relation pair expert (automatically activates branch_mode=main_with_support)')
    parser.add_argument('--query_aux_variant', default='simplified', choices=['simplified', 'legacy'],
                        help='AUX implementation: final typed residual design or frozen pre-simplification control')
    parser.add_argument('--query_aux_use_llm_causal', default=True, type=str2bool,
                        help='Allow LLM causal support in the auxiliary query expert; active only when --query_use_aux and --hg_llm_causal_edges are also true')
    parser.add_argument('--query_aux_llm_threshold', default=0.5, type=float,
                        help='Minimum explicit LLM pair confidence admitted to the auxiliary graph; historical chain groups are excluded')
    parser.add_argument('--query_aux_use_conceptnet_causal', default=True, type=str2bool,
                        help='Allow ConceptNet causal support in the auxiliary query expert; active only when --query_use_aux and --support_use_conceptnet are also true')
    parser.add_argument('--query_aux_conceptnet_threshold', default=0.25, type=float,
                        help='ConceptNet causal confidence threshold used by the auxiliary query expert')
    parser.add_argument('--query_gate_mode', default='moe', choices=['moe', 'uniform'],
                        help='moe learns a per-query masked softmax gate; uniform averages all valid enabled experts')
    parser.add_argument('--query_expert_hidden_dim', default=128, type=int,
                        help='Hidden width for SEAL, auxiliary readout and query gate')
    parser.add_argument('--query_expert_dropout', default=0.1, type=float,
                        help='Dropout used only inside the new query experts')
    parser.add_argument('--query_seal_hops', default=2, type=int,
                        help='Enclosing-subgraph hop radius after deleting the full query concept-pair family')
    parser.add_argument('--query_seal_layers', default=3, type=int,
                        help='Number of GCN layers in the pure causal SEAL expert')
    parser.add_argument('--query_seal_threshold', default=0.5, type=float,
                        help='Threshold for predicted same-sentence pairs to enter the pure causal adjacency')
    parser.add_argument('--query_shrink_only', default=False, type=str2bool,
                        help='Control arm: keep every expert validity mask (so the per-pair 1/k uniform mixing weights are unchanged) but zero the transfer/seal/aux margins, making the mixture exactly base_margin/k. Isolates the per-pair temperature from any information the experts carry.')
    parser.add_argument('--query_two_stage_switch_epoch', default=-1, type=int,
                        help='Epoch at which to stop fitting experts and start fitting the gate on frozen experts. Before it the mixture is uniform so no expert is starved. -1 keeps the joint end-to-end schedule, which the original method reports as the weaker one.')
    parser.add_argument('--query_phasewise_optimizer', default=False, type=str2bool,
                        help='Rebuild optimizer and LR scheduler when two-stage query training switches from experts to gate. This prevents the gate from inheriting an already-decayed expert schedule and removes frozen parameters from the active optimizer.')
    parser.add_argument('--query_gate_structural_features', default=True, type=str2bool,
                        help='Feed MEA event-graph statistics (main-event incidence, coreference chain length, degrees, common neighbours, sentence distance, donor count) to the gate on their own branch. False reverts to the semantics-only gate, where 3072 dimensions drown 8 scalars.')
    parser.add_argument('--query_require_structural_support', default=True, type=str2bool,
                        help='SEAL/auxiliary experts count a query as valid only when at least one '
                             'edge survives query masking. False restores the legacy behaviour, '
                             'where a query with an empty subgraph was still scored -- which made '
                             'SEAL coverage read ~0.97 while the graph supplied ~6 edges/document.')
    parser.add_argument('--query_gate_base_bias', default=0.0, type=float,
                        help='Initial gate logit added to the BASE expert. 0.0 = no preset preference '
                             '(the gate must learn routing). The legacy value was 3.0, which starts '
                             'base at 0.870 and effectively preloads the collapse.')
    parser.add_argument('--query_gate_detach_margins', default=True, type=str2bool,
                        help='Detach expert margins where they enter the gate input, so the gate '
                             'conditions on expert scores without training the experts through '
                             'itself. Matches the frozen-expert setup of the original method.')
    parser.add_argument('--lambda_query_expert_aux', default=0.2, type=float,
                        help='Weight of per-expert valid-query CE losses used to prevent MoE expert collapse')
    parser.add_argument('--lambda_query_gate_kl', default=0.0, type=float,
                        help='Weight of KL(g_q || uniform over valid experts) for the query-conditioned router')
    parser.add_argument('--joint_from_pretrained', default=False, type=str2bool,
                        help='Skip PES pretraining/checkpoint loading and jointly train the live pair proposer and query experts from pretrained RoBERTa')
    parser.add_argument('--joint_pes_init_checkpoint', default='', type=str,
                        help='Optional PES checkpoint used only to warm-start joint query training; all PES/shared-encoder parameters remain trainable')
    parser.add_argument('--joint_share_encoder', default=True, type=str2bool,
                        help='With joint_from_pretrained, share one RoBERTa encoder between PES pair prompts and event-node encoding')
    parser.add_argument('--stage2_share_pes_encoder', default=False, type=str2bool,
                        help='Stage-2-only control: share the loaded PES RoBERTa with event-node encoding without enabling the query/joint protocol')
    parser.add_argument('--joint_live_pair_budget', default=32, type=int,
                        help='Maximum document pairs retaining live PES autograd per train step; all pairs still receive current detached proposal predictions')
    parser.add_argument('--joint_pes_chunk_size', default=16, type=int,
                        help='Microbatch size for detached full-document proposal passes and live proposer subsets')
    parser.add_argument('--use_hypergraph_ledf', default=False, type=str2bool,
                        help='Use Layer Embedding Deep Fusion over dense hypergraph propagation hops')
    parser.add_argument('--graph_prop_mode', default='hypergraph', type=str,
                        choices=['hypergraph', 'plain', 'dhgnn', 'allset', 'deepsets', 'hyperattn', 'tensor'],
                        help='Graph propagation operator for the main causal encoder and the '
                             'support encoder. "hypergraph"=original HGNN propagation; '
                             '"plain"=ordinary clique-expanded GCN (non-hypergraph ablation; '
                             'requires HSL off and forces LEDF off).')
    parser.add_argument('--lambda_branch_decorr', default=0.0, type=float, help='Barlow-Twins-style penalty forcing the support branch to encode information the causal branch does not')
    parser.add_argument('--doc_level_nodes', default=False, type=str2bool, help='Encode the whole document ONCE and read every event span from it (events see each other via self-attention), instead of encoding each event from its own sentence separately')
    parser.add_argument('--node_context_window', default=0, type=int, help='Encode each event node with +/-N neighbouring sentences instead of its own sentence only (0 = original single-sentence behaviour)')
    # ---- Event Interaction Graph: event-pair nodes + annotation-built structure ----
    # Diagnosis (2026-07-22): with events as the ONLY node type the graph output for
    # pair (i,j) is forced to be f(r_i, r_j) -- there is nowhere to store per-pair
    # state, so transitivity has no carrier and the score collapses onto node degree
    # (measured corr 0.575, graph-only ceiling 0.3488 regardless of encoding).
    # These switches add the missing node type and cut the graph's dependence on PES.
    parser.add_argument('--eig_pair_nodes', default=False, type=str2bool, help='Add one graph node per candidate event pair (node set = events ++ pairs), so per-pair evidence has a carrier and pairs sharing an event exchange messages')
    parser.add_argument('--eig_coref_edges', default=True, type=str2bool, help='With --no_coref_merge, re-add coreference as hyperedges over mention nodes (only meaningful when merging is off)')
    parser.add_argument('--eig_pair_readout', default=True, type=str2bool, help='Classify from the graph-refined PAIR node instead of the symmetric/antisymmetric (e_i+e_j, e_i-e_j) of two event vectors (only used with --eig_pair_nodes)')
    parser.add_argument('--no_coref_merge', default=False, type=str2bool, help='Keep one graph node per event MENTION instead of averaging coreferent mentions into a single node')
    parser.add_argument('--node_center', default=False, type=str2bool, help='Remove the document-shared component from event node features before graph propagation (fixes the 0.95 shared/norm anisotropy)')
    parser.add_argument('--pair_center', default=False, type=str2bool, help='Also center the graph output before building pair features')
    parser.add_argument('--node_whiten', default=False, type=str2bool, help='Additionally scale by per-dim std when centering')
    parser.add_argument('--diag_smooth', default=False, type=str2bool, help='Diagnostic: report node-representation similarity before/after graph propagation (over-smoothing check)')
    parser.add_argument('--h0_linguistic', default=False, type=str2bool, help='Build H0 from model-independent linguistic structure (sentence window + coref + shared participants) instead of the frozen PES argmax, breaking the circular dependency')
    parser.add_argument('--h0_ling_sent_window', default=1, type=int, help='Sentence distance treated as linguistically adjacent for --h0_linguistic')
    parser.add_argument('--pair_poe', default=False, type=str2bool, help='Product-of-Experts: graph-only classifier + detached PES log-probs, so the graph is trained only on the residual PES gets wrong')
    parser.add_argument('--pair_pes_scale', default=1.0, type=float, help='Scale the direct PES half of the pair classifier input (<1 dilutes the shortcut)')
    parser.add_argument('--pair_film', default=False, type=str2bool, help='FiLM: let the graph modulate the PES features instead of being concatenated beside them')
    parser.add_argument('--pair_drop_pes', default=False, type=str2bool, help='Diagnostic: zero the direct PES half of the pair classifier input so the graph alone decides')
    parser.add_argument('--allset_heads', default=4, type=int, help='AllSetTransformer PMA heads')
    parser.add_argument('--dhgnn_ks', default=8, type=int, help='DHGNN structured-neighbor members')
    parser.add_argument('--dhgnn_kn', default=8, type=int, help='DHGNN kNN members')
    parser.add_argument('--dhgnn_kc', default=8, type=int, help='DHGNN kmeans members per cluster')
    parser.add_argument('--dhgnn_n_cluster', default=8, type=int, help='DHGNN kmeans cluster count (clamped to N)')
    parser.add_argument('--dhgnn_n_center', default=1, type=int, help='DHGNN nearest clusters per node')
    parser.add_argument('--ledf_hops', default=2, type=int, help='Number of hypergraph propagation hops fused by LEDF')
    parser.add_argument('--ledf_layers', default=2, type=int, help='Number of nonlinear mode-3 fusion layers in LEDF')
    parser.add_argument('--ledf_hidden', default=0, type=int,
                        help='Hidden width along the LEDF layer axis; 0 uses the LEDF '
                             'Eq.(6) geometric schedule (Q+1)(K-k)/K, >0 forces a '
                             'constant intermediate width for ablation')
    parser.add_argument('--use_dtps', default=False, type=str2bool,
                        help='Fuse original H0 and refined H_hat hypergraph channels with node-wise learned weights')
    parser.add_argument('--dtps_residual_eps', default=0.1, type=float,
                        help='Initial node residual coefficient in DTPS fusion')
    parser.add_argument('--structure_similarity', default='cosine', type=str, choices=['csc', 'cosine'],
                        help='Similarity used by delta_H: causal discrete CSC or weighted cosine')
    parser.add_argument('--csc_gamma', default=0.5, type=float,
                        help='Conflict penalty in Causal Similarity Coefficient')

    # ==================================================================
    # MODE 2 -- Branch mode
    #   main_only          : only the causal HSL-NCHM main branch
    #   main_with_support  : main branch + Rich-support branch, fused at
    #                        event level (and optionally at HGNN1->HGNN2)
    #   support_only       : support branch replaces the causal output at
    #                        the pair classifier (ablation study mode)
    # ==================================================================
    parser.add_argument('--branch_mode', default='main_only', type=str, choices=BRANCH_MODES,
                        help='Which event-graph branches are active')
    parser.add_argument('--support_graph_mode', default='dual', type=str, choices=['dual', 'merged'],
                        help='dual keeps a separate support branch; merged injects support/ConceptNet relations into the main H0 and uses one graph')
    parser.add_argument('--use_support_branch', default=False, type=str2bool,
                        help='Derived from --branch_mode (True unless branch_mode=main_only)')

    # Support branch architectural switches (only used when support branch is active)
    parser.add_argument('--use_hierarchical_support_fusion', default=True, type=str2bool,
                        help='Inject support features between HGNN1 and HGNN2')
    parser.add_argument('--use_dual_head', default=True, type=str2bool,
                        help='Dual-head MoE pair classifier: causal_head + support_head fused by per-pair PES-learned alpha. '
                             'Only active when branch_mode=main_with_support and event_fusion_mode=off. '
                             'Restores direct support_repr -> classifier path (support_only=0.6441 was higher than main_with_support=0.6380 without it).')
    parser.add_argument('--use_dynamic_hyperedge_type_weight', default=True, type=str2bool,
                        help='Use attention-based dynamic support hyperedge type weights')
    parser.add_argument('--strict_hsl_structure_only', default=False, type=str2bool,
                        help='Keep support/KG attention out of HSL structure selection; automatically enabled by source-density/post-HSL attention modules')
    parser.add_argument('--use_source_density_module', default=False, type=str2bool,
                        help='Learn source-level sparse/dense tendencies from detached HSL outputs; its loss does not update HSL')
    parser.add_argument('--lambda_source_density', default=0.05, type=float,
                        help='Auxiliary weight for detached source-density self-fit loss')
    parser.add_argument('--use_post_hsl_source_attention', default=False, type=str2bool,
                        help='Apply source-aware message attention after HSL has produced H_hat; does not change structure selection')
    parser.add_argument('--use_relation_gat', default=False, type=str2bool,
                        help='Use relation-aware GAT over typed support/KG pair edges and post-HSL ConceptNet causal main-graph edges')
    parser.add_argument('--use_main_causal_relation_gat', default=True, type=str2bool,
                        help='When relation GAT and ConceptNet-main are on, also apply RGAT messages on post-HSL main causal ConceptNet edges')
    parser.add_argument('--relation_gat_heads', default=2, type=int,
                        help='Number of attention heads for relation-aware support/causal KG GAT; falls back to 1 if hidden size is not divisible')
    parser.add_argument('--use_relation_edge_gate', default=True, type=str2bool,
                        help='Apply a learnable per-edge sigmoid gate inside relation-aware GAT')
    parser.add_argument('--relation_gat_negative_slope', default=0.2, type=float,
                        help='LeakyReLU negative slope for relation-aware GAT attention logits')
    parser.add_argument('--lambda_coord', default=0.05, type=float, help='Support/causal coordination loss coefficient')
    # Support hyperedge construction
    parser.add_argument('--support_semantic_threshold', default=0.55, type=float, help='Semantic support threshold on event similarity')
    parser.add_argument('--support_semantic_topk', default=3, type=int, help='Maximum number of semantic support neighbors per anchor event')
    parser.add_argument('--support_semantic_min_group', default=2, type=int, help='Minimum neighbor count needed to form a semantic hyperedge')
    parser.add_argument('--support_context_weight', default=1.0, type=float, help='Weight of contextual event similarity in the support semantic score')
    parser.add_argument('--support_struct_weight', default=1.0, type=float, help='Weight of WordNet structural similarity in the support semantic score')
    parser.add_argument('--support_use_sentence_hyperedges', default=True, type=str2bool, help='Use same-sentence relations in the support branch and typed query aux')
    parser.add_argument('--support_use_coref_hyperedges', default=True, type=str2bool, help='Use event-coreference relations in the support branch and typed query aux')
    parser.add_argument('--support_use_participant_hyperedges', default=True, type=str2bool, help='Use shared-participant relations in the support branch and typed query aux')
    parser.add_argument('--support_use_dependency_hyperedges', default=True, type=str2bool, help='Use dependency-frame relations in the support branch and typed query aux')
    parser.add_argument('--support_use_semantic_support', default=True, type=str2bool, help='Use semantic relations in the support branch and typed query aux')
    parser.add_argument('--support_use_wordnet_similarity', default=True, type=str2bool, help='Use WordNet structural similarity in semantic support scoring')
    parser.add_argument('--support_use_conceptnet', default=False, type=str2bool,
                        help='Use local ConceptNet assertions in support and typed query-aux relations; never inserts them into pure causal SEAL')
    parser.add_argument(
        '--conceptnet_path',
        default=os.environ.get('CONCEPTNET_PATH', './data/conceptnet/conceptnet-assertions-5.7.0.csv.gz'),
        type=str,
                        help='Local ConceptNet assertions TSV/TSV.GZ path; no download is attempted')
    parser.add_argument('--conceptnet_language', default='en', type=str, help='ConceptNet language code to keep')
    parser.add_argument('--conceptnet_max_edges', default=1000000, type=int,
                        help='Maximum ConceptNet rows to load after filtering; <=0 means unlimited')
    parser.add_argument('--conceptnet_topk', default=3, type=int, help='Top-k ConceptNet neighbors per event anchor')
    parser.add_argument('--conceptnet_min_group', default=2, type=int, help='Minimum ConceptNet neighbors needed to form a hyperedge')
    parser.add_argument('--conceptnet_semantic_threshold', default=0.35, type=float,
                        help='Threshold for ConceptNet semantic support links')
    parser.add_argument('--conceptnet_causal_threshold', default=0.25, type=float,
                        help='Threshold for ConceptNet causal support links')
    parser.add_argument('--conceptnet_causal_to_main', default=False, type=str2bool,
                        help='Inject ConceptNet causal relations into the main causal hypergraph H0')
    parser.add_argument('--conceptnet_semantic_to_main', default=False, type=str2bool,
                        help='Asymmetric-routing ablation (paper claim 3): inject ConceptNet SEMANTIC '
                             'relations into the MAIN causal hypergraph H0 (same threshold as the support '
                             'pathway). Same knowledge, causal structural position.')
    parser.add_argument('--conceptnet_causal_topk', default=3, type=int,
                        help='Top-k ConceptNet causal prior neighbors per anchor in the main causal hypergraph')
    parser.add_argument('--support_dependency_radius', default=2, type=int, help='Dependency-tree radius for dependency-frame support hyperedges')
    parser.add_argument('--support_spacy_model', default='en_core_web_sm', type=str, help='spaCy model used for ESL support parsing')
    parser.add_argument('--support_wordnet_auto_download', default=False, type=str2bool, help='Download missing NLTK WordNet resources automatically when support parsing starts')

    # ==================================================================
    # MODE 3 -- Feature fusion
    #
    #   Deprecated. These flags remain for old scripts/checkpoints, but new
    #   runs are forced to pair_fusion_method=concat and event_fusion_mode=off.
    #   Do not re-enable attention/gated/bilinear/cross-modal feature fusion;
    #   add new signal through graph construction + hypergraph propagation.
    # ==================================================================
    # 3a -- pair-level
    parser.add_argument('--pair_fusion_method', default='concat', type=str, choices=PAIR_FUSION_METHODS,
                        help='Pair-level PES/graph fusion method. concat preserves the legacy classifier inputs')
    parser.add_argument('--fusion_dim', default=768, type=int, help='Shared PES/graph fusion dimension')
    parser.add_argument('--fusion_attention_heads', default=4, type=int, help='Attention heads for cross-modal fusion')
    parser.add_argument('--bilinear_rank', default=128, type=int, help='Low-rank bilinear interaction rank')
    parser.add_argument('--align_graph_dim', default=True, type=str2bool,
                        help='Project causal graph_dim event embeddings up to embedding_size before concat in '
                             'the legacy_mlp classifier so PES (1536) does not dominate graph (2*200) at the input.')
    parser.add_argument('--lambda_pes_graph_align', default=0.0, type=float, help='PES-to-graph alignment loss coefficient')
    parser.add_argument('--use_pes_graph_align', default=False, type=str2bool,
                        help='Enable the (reworked) PES->graph pair-level InfoNCE distillation regularizer. '
                             'Runs as a standalone auxiliary loss on top of the concat classifier; when off, '
                             'apply_mode_settings force-zeros lambda_pes_graph_align as before.')
    parser.add_argument('--pes_graph_align_tau', default=0.1, type=float,
                        help='Temperature for the PES->graph InfoNCE alignment loss (lower=sharper).')
    parser.add_argument('--use_pes_adapter', default=False, type=str2bool,
                        help='Scheme 乙: insert a trainable residual MLP adapter over the frozen PES pair_repr, '
                             'trained end-to-end by the stage-2 loss. Preserves the precompute cache (adapter runs '
                             'after the cache). Zero-init last layer => starts as identity.')
    parser.add_argument('--pes_adapter_hidden', default=768, type=int,
                        help='Hidden width of the scheme-乙 PES residual adapter MLP.')
    parser.add_argument('--pes_adapter_dropout', default=-1.0, type=float,
                        help='Dropout inside the scheme-乙 PES adapter; <0 inherits --drop_out.')
    parser.add_argument('--pes_ensemble_paths', default='', type=str,
                        help='Scheme 丙: comma-separated list of PES checkpoint paths to ensemble for building the '
                             'PES cache (mean positive prob + mean pair_repr). Requires --freeze_pes True and '
                             '--precompute_frozen_pes True. Empty => single-checkpoint (args.model) behaviour.')

    # ==================================================================
    # Regularization & training-time aids for the innovation version
    # (label smoothing, focal loss, sliding-window early stop, SWA)
    # ==================================================================
    parser.add_argument('--label_smoothing', default=0.0, type=float,
                        help='CE label smoothing on the pair classifier (0=off, 0.05-0.1 typical)')
    parser.add_argument('--focal_gamma', default=0.0, type=float,
                        help='Focal loss focusing parameter on the pair classifier (0=plain CE)')
    parser.add_argument('--focal_alpha', default=-1.0, type=float,
                        help='Focal loss positive-class weight in [0,1]; <0 disables alpha weighting')
    parser.add_argument('--stage2_pes_residual_focus_weight', default=0.0, type=float,
                        help='Stage-2 only: add weight * |gold - frozen_PES_prob| to pair-loss sample weights')
    parser.add_argument('--stage2_pes_uncertainty_focus_weight', default=0.0, type=float,
                        help='Stage-2 only: add weight * (1 - |2*frozen_PES_prob - 1|) to pair-loss sample weights')
    parser.add_argument('--stage2_pes_focus_min_weight', default=0.25, type=float,
                        help='Stage-2 PES-focus minimum active pair-loss sample weight; <=0 disables min clamp')
    parser.add_argument('--stage2_pes_focus_max_weight', default=4.0, type=float,
                        help='Stage-2 PES-focus maximum active pair-loss sample weight; <=0 disables max clamp')
    parser.add_argument('--stage2_pes_focus_normalize', default=True, type=str2bool,
                        help='Normalize active stage-2 PES-focus weights to mean 1 so structure-loss balance is stable')
    parser.add_argument('--stage2_pes_focus_warmup_epochs', default=0, type=int,
                        help='Stage-2 only: linearly ramp PES residual/uncertainty focus from 0 to full strength over this many epochs')
    parser.add_argument('--stage2_neg_pos_ratio', default=-1.0, type=float,
                        help='Stage-2 only hard-negative mining: keep at most ratio * positives negatives by frozen PES prob; <=0 keeps all negatives')
    parser.add_argument('--stage2_hard_neg_threshold', default=-1.0, type=float,
                        help='Stage-2 only hard-negative mining: keep negative pairs with frozen PES prob >= threshold; <0 disables')
    parser.add_argument('--stage2_residual_boost_alpha', default=0.0, type=float,
                        help='Stage-2 only: final logits = frozen PES logits + alpha * centered stage-2 correction logits; 0 disables')
    parser.add_argument('--stage2_residual_boost_target_weight', default=0.0, type=float,
                        help='Stage-2 only: auxiliary SmoothL1 loss that fits correction margin to logit(gold)-frozen_PES_margin')
    parser.add_argument('--stage2_residual_boost_target_clip', default=5.0, type=float,
                        help='Clip absolute residual target margin for --stage2_residual_boost_target_weight')
    parser.add_argument('--stage2_main_dropedge_rate', default=0.0, type=float,
                        help='Stage-2 train-only DropEdge rate on the main dense incidence H0/H_hat input graph; 0 disables')
    parser.add_argument('--stage2_support_dropedge_rate', default=0.0, type=float,
                        help='Stage-2 train-only DropEdge rate on support-branch hyperedges and relation edges; 0 disables')
    parser.add_argument('--stage2_rdrop_alpha', default=0.0, type=float,
                        help='Stage-2 train-only R-Drop symmetric KL coefficient over two stochastic pair-classifier passes; 0 disables')
    parser.add_argument('--dev_smooth_window', default=1, type=int,
                        help='K-epoch sliding window for dev-F1 early stopping (1=current behaviour)')
    parser.add_argument('--use_swa', default=False, type=str2bool,
                        help='Maintain a Stochastic-Weight-Averaged copy of the model and evaluate it on dev/test')
    parser.add_argument('--swa_start_epoch', default=3, type=int,
                        help='Epoch index from which SWA accumulates weights')
    parser.add_argument('--stage2_patience', default=5, type=int,
                        help='Stage-2 early-stop patience: stop after this many epochs without dev improvement (5=current behaviour; set >=num_epoch to disable early stop)')
    parser.add_argument('--stage2_tune_threshold', default=False, type=str2bool,
                        help='Per-epoch decision-threshold sweep: report test F1 at the dev-tuned threshold and the test-oracle ceiling')
    parser.add_argument('--stage2_epoch_ensemble_start', default=-1, type=int,
                        help='From this epoch on, maintain a running mean of dev/test pair probabilities and report the ensemble F1 (-1=off)')
    parser.add_argument('--stage2_init_seed', default=-1, type=int,
                        help='Re-seed RNG after data split so model init/batch order diverge while the split stays on --seed (-1=off); for multi-init ensembles')
    parser.add_argument('--stage2_lr_cosine', default=False, type=str2bool,
                        help='Cosine-anneal all stage-2 learning rates over num_epoch epochs')
    parser.add_argument('--stage2_lr_linear_warmup', default=False, type=str2bool,
                        help='Use optimizer-step linear warmup followed by linear decay. With --query_phasewise_optimizer, experts and gate receive independent schedules.')
    parser.add_argument('--stage2_warmup_ratio', default=0.10, type=float,
                        help='Fraction of optimizer steps used for stage-2 linear warmup (requires --stage2_lr_linear_warmup).')
    parser.add_argument('--stage2_evals_per_epoch', default=1, type=int,
                        help='Number of evenly spaced DEV+TEST probability checkpoints per epoch. 4 evaluates after each quarter epoch.')
    parser.add_argument('--export_split_probs', default='', type=str,
                        help='Path to save the cross-epoch ensemble dev/test probabilities for offline multi-run ensembling')
    parser.add_argument('--export_devbest_probs', default='', type=str,
                        help='Path to save the SINGLE dev-best (by dev intra+cross F1) checkpoint dev/test probabilities; for fair single-model (non-averaged) threshold studies')
    parser.add_argument('--export_perepoch_probs', default='', type=str,
                        help='Optional override path for atomic per-epoch single-model dev/test probabilities; when empty, every run writes a unique file beside its log')
    parser.add_argument('--export_pair_probs_checkpoint', default='', type=str,
                        help='PES stable-ID export only: checkpoint to evaluate; empty falls back to --model')
    parser.add_argument('--export_pair_probs_out', default='', type=str,
                        help='PES stable-ID export only: destination JSONL path')
    parser.add_argument('--export_pair_reprs', default='', type=str,
                        help='Path to save TEST PES event-pair representations [h_e1;h_e2], stable pair ids, '
                             'labels and probabilities. Works for both PES-only and stage-2 training.')
    parser.add_argument('--export_pair_repr_selection_threshold', default=0.0, type=float,
                        help='Stage-2 only: when >0, export the checkpoint with the best DEV F1 at this fixed '
                             'threshold, including intra-epoch evaluations; 0 keeps legacy final-weight export.')
    parser.add_argument('--export_pair_repr_probability_mode', default='model',
                        choices=['model', 'mean_probability'],
                        help='Stage-2 probability used for DEV selection and TN/FP/FN/TP export. '
                             'mean_probability averages Base and valid Transfer probabilities.')
    parser.add_argument('--h0_override_probs', default='', type=str,
                        help='Scheme-丁 graph self-iteration: path to round-1 stage-2 soft labels; H0 is built from these probabilities (>=0.5 = edge) instead of the PES argmax. PES pair_repr is unaffected.')
    # --- Advanced data/decoding switches (all default-off) ---
    parser.add_argument('--logit_adjust_tau', default=0.0, type=float,
                        help='#7 Logit adjustment (Menon 2020): subtract tau*log(class_prior) from pair logits during training (0=off)')
    parser.add_argument('--born_again_weight', default=0.0, type=float,
                        help='#5 Born-Again self-distillation: weight of KL(student||round1-ENS-teacher); needs --born_again_softlabels (0=off)')
    parser.add_argument('--born_again_temp', default=2.0, type=float,
                        help='#5 Born-Again distillation temperature')
    parser.add_argument('--born_again_softlabels', default='', type=str,
                        help='#5 Path to round-1 ENS soft labels (soft_labels.pt format) used as the Born-Again teacher')
    parser.add_argument('--fgm_epsilon', default=0.0, type=float,
                        help='#6 FGM adversarial training: L2-norm of the embedding perturbation on the node encoder (0=off)')
    parser.add_argument('--jcl_transitivity_weight', default=0.0, type=float,
                        help='招2 Joint Constrained Learning: weight of soft transitivity penalty relu(p_ab+p_bc-1-p_ac) over candidate causal triples within a document (0=off)')
    parser.add_argument('--jcl_transitivity_thresh', default=0.5, type=float,
                        help='招2 Only accumulate a triple penalty when both antecedents p_ab,p_bc exceed this gate (reduces spurious penalties)')
    parser.add_argument('--jcl_max_triples', default=20000, type=int,
                        help='招2 Cap on triples enumerated per document (guards O(deg^2) blow-up on dense docs)')
    parser.add_argument('--coref_consistency_decode', default=False, type=str2bool,
                        help='#1 Coreference-consistency decoding: average probabilities over coref-equivalent pairs before thresholding')
    parser.add_argument('--prior_match_threshold', default=False, type=str2bool,
                        help='#3 Prior-matching threshold: pick the test threshold so the predicted positive-rate matches the dev-optimal rate (more robust than F1-argmax)')
    parser.add_argument('--snapshot_ensemble_cycle', default=0, type=int,
                        help='#8 Snapshot ensembling: cyclic cosine LR restart period in epochs (0=off, requires --stage2_lr_cosine)')

    # 3b -- event-level
    parser.add_argument('--event_fusion_mode', default='off', type=str, choices=EVENT_FUSION_MODES,
                        help='Event-level causal/support fusion. off, additive (scalar sum), gated_additive (per-dim sigmoid gate), or cross_modal (attention+FFN)')
    parser.add_argument('--use_event_cross_modal_fusion', default=False, type=str2bool,
                        help='Derived from --event_fusion_mode (True iff cross_modal)')
    parser.add_argument('--use_event_gated_additive', default=False, type=str2bool,
                        help='Derived from --event_fusion_mode (True iff gated_additive)')
    # Semantic-heavier defaults: support carries useful info on our data,
    # while causal contribution is more redundant with the PLM signal.
    parser.add_argument('--lambda_causal_fusion', default=0.4, type=float, help='Additive event-fusion weight for the causal branch')
    parser.add_argument('--lambda_support_fusion', default=0.6, type=float, help='Additive event-fusion weight for the support branch')

    # ==================================================================
    # Stage-2 plumbing (cache + checkpoint)
    # ==================================================================
    parser.add_argument('--use_stage2_cache', default=True, type=str2bool, help='Cache stage-2 document preprocessing and PES exports')
    parser.add_argument('--precompute_frozen_pes', default=False, type=str2bool, help='Precompute frozen PES outputs before stage-2; enable for a deterministic cached approximation')
    parser.add_argument('--stage2_require_pes_cache', default=False, type=str2bool,
                        help='Stage-2 safety guard: require an existing frozen PES cache and fail instead of running live/precompute PES')
    parser.add_argument('--refresh_stage2_cache', default=False, type=str2bool, help='Force rebuilding stage-2 caches')
    parser.add_argument('--stage2_cache_root', default='./cache/stage2', type=str, help='Root directory for stage-2 caches')
    parser.add_argument('--stage2_cache_tag', default='default', type=str, help='Optional tag to separate stage-2 cache namespaces')
    parser.add_argument('--save_stage2_checkpoint', default=False, type=str2bool, help='Optionally save heavyweight latest/best full stage-2 checkpoints including optimizer and all query weights')
    parser.add_argument('--resume_stage2', default=False, type=str2bool, help='Resume stage-2 training from the latest checkpoint')
    parser.add_argument('--export_updated_roberta', default=False, type=str2bool,
                        help='Optionally export the final shared RoBERTa backbone as a heavyweight HuggingFace directory')
    parser.add_argument('--export_updated_roberta_dir', default='', type=str,
                        help='Optional override directory for the updated RoBERTa export; empty creates a unique directory beside the run log')
    parser.add_argument('--export_updated_pes_pth', default=True, type=str2bool,
                        help='Export a reusable PES-only warm-start PTH after every NCHM run; excludes optimizer, query experts and support graph weights')
    parser.add_argument('--export_updated_pes_pth_path', default='', type=str,
                        help='Optional output path for the updated PES warm-start PTH; empty creates a unique file beside the run log')
    parser.add_argument('--export_updated_pes_pth_dtype', default='fp16', choices=['fp16', 'fp32'],
                        help='Storage dtype for floating tensors in the updated PES PTH; fp16 is load-compatible and about half the fp32 size')
    parser.add_argument('--export_updated_pes_pth_selection_threshold', default=0.30, type=float,
                        help='Fixed DEV Full classification threshold used to select which epoch supplies the reusable updated PES PTH')
    parser.add_argument('--export_stage2_softlabels', default='', type=str,
                        help='Scheme 丁: after training, dump per-pair stage-2 causal probabilities on the train '
                             'split to this path (keyed by topic|document_id|e1_id|e2_id). Prefers the best '
                             'checkpoint when --save_stage2_checkpoint True. Feed it to PES via --pes_distill_softlabels.')
    parser.add_argument('--stage2_checkpoint_root', default='./checkpoints/stage2', type=str, help='Root directory for stage-2 checkpoints')

    # ==================================================================
    # Training
    # ==================================================================
    parser.add_argument('--seed', default=209, type=int, help='Seed for reproducibility')
    parser.add_argument('--split_seed', default=209, type=int, help='Compatibility option; overwritten to match --seed')
    parser.add_argument('--pes_init_seed', default=-1, type=int,
                        help='Optional PES model/training RNG override applied after data loading; keeps --seed split unchanged')
    parser.add_argument('--wd', default=1e-2, type=float, help='Weight decay')
    parser.add_argument('--num_epoch', default=20, type=int, help='Number of total epochs to run')
    parser.add_argument('--pes_patience', default=3, type=int, help='Early-stop patience for PES before starting stage-2')
    parser.add_argument('--pes_resume_from', default='', type=str,
                        help='Continue PES training from this checkpoint instead of the pretrained backbone. '
                             'Pair with --pes_start_epoch so the LR schedule resumes at the right point.')
    parser.add_argument('--pes_start_epoch', default=0, type=int,
                        help='NEXT epoch index to run when resuming -- (epoch saved in the checkpoint) + 1, '
                             'NOT the saved epoch itself, or that epoch is retrained on already-updated '
                             'weights. Fast-forwards the schedule by this many epochs. Ignored when 0.')
    parser.add_argument('--pes_save_last', default='', type=str,
                        help='Also write a rolling snapshot of the LATEST epoch here (overwritten each epoch). '
                             '--model only holds the SELECTED epoch, so without this an interrupted run '
                             'cannot be continued from where it stopped.')
    parser.add_argument('--pes_resume_dev_best', default=-1.0, type=float,
                        help='Preset the running best dev F1 when resuming so early stopping does not ignore '
                             'the pre-resume history and overshoot. <0 disables (fresh run).')
    parser.add_argument('--pes_resume_breakout', default=0, type=int,
                        help='Preset the early-stop patience counter when resuming (no-improvement epochs '
                             'already accumulated before the interruption).')
    parser.add_argument('--lr', default=1e-3, type=float, help='Initial HGNN/HSL learning rate')
    parser.add_argument('--t_lr', default=5e-6, type=float, help='Initial transformer learning rate')
    parser.add_argument('--mlp_lr', default=2e-5, type=float, help='Initial MLP learning rate')
    parser.add_argument('--stage2_batch_size', default=1, type=int,
                        help='Stage-2 document mini-batch size: number of documents per optimizer step')
    parser.add_argument('--stage2_probe_steps', default=0, type=int,
                        help='Stage-2 debug only: stop after this many optimizer steps before dev/test evaluation')
    parser.add_argument('--stage2_probe_worst_first', default=False, type=str2bool,
                        help='Stage-2 debug only: sort largest documents first when probing memory')
    parser.add_argument('--batch_size', default=16, type=int, help='Batch size for PES training')
    parser.add_argument('--pes_gradient_checkpointing', default=False, type=str2bool,
                        help='Enable gradient checkpointing on the PES backbone (saves VRAM, auto-enabled for deberta_cls)')
    parser.add_argument('--pes_chunk_size', default=32, type=int, help='Chunk size for frozen PES cache export')
    parser.add_argument('--pes_replay_confidence', default=0.75, type=float,
                        help='Minimum wrong-class confidence for PES hard-example replay')
    parser.add_argument('--pes_replay_weight', default=4.0, type=float,
                        help='Next-epoch sampling weight for high-confidence PES training mistakes')
    parser.add_argument('--pes_pos_weight', default=1.0, type=float,
                        help='Positive-class weight in PES cross-entropy; 1.0 disables (recall booster)')
    parser.add_argument('--pes_rdrop_alpha', default=0.0, type=float,
                        help='R-Drop symmetric-KL coefficient for PES training; 0 disables (try 1.0)')
    parser.add_argument('--pes_ema_decay', default=0.0, type=float,
                        help='EMA decay over PES weights used for eval/checkpoint; 0 disables (try 0.999)')
    parser.add_argument('--pes_warmup_ratio', default=0.0, type=float,
                        help='Linear warmup ratio with linear decay for PES lr; 0 keeps constant lr (try 0.1)')
    parser.add_argument('--pes_dropout', default=-1.0, type=float,
                        help='Override roberta backbone hidden/attention dropout for PES; <0 keeps model default (0.1). Try 0.2')
    parser.add_argument('--pes_checkpoint_select', default='test', type=str, choices=['dev', 'last', 'test'],
                        help="Which epoch's PES weights to save: dev=best dev-F1 (FAIR early stop), last=final epoch, test=best test-F1 (legacy ORACLE, unfair). Use dev for publishable runs.")
    parser.add_argument('--pes_grad_clip', default=0.0, type=float,
                        help='Max grad norm for PES training; 0 disables (try 1.0)')
    parser.add_argument('--pes_dev_threshold', default=False, type=str2bool,
                        help='Tune the decision threshold on dev each epoch instead of fixed argmax@0.5')
    parser.add_argument('--pes_fixed_threshold', default=0.0, type=float,
                        help='Fixed decision threshold (e.g. 0.30) for PES dev/test F1 and dev-best '
                             'epoch selection, instead of argmax@0.5; 0 disables. Makes stage-1 '
                             'selection consistent with a fixed stage-2 deployment threshold.')
    parser.add_argument('--pes_dual_threshold', default=False, type=str2bool,
                        help='P2: tune separate dev thresholds for intra/cross-sentence pairs; 0 keeps a single threshold')
    parser.add_argument('--pes_neg_per_pos', default=0, type=int,
                        help='P3: per-epoch negative:positive sampling ratio (keep all positives); 0 disables (try 4)')
    parser.add_argument('--pes_dir_augment', default=False, type=str2bool,
                        help='P4: augment positives with c1<->c2 marker-swapped copies (e1/e2 role swap); off disables')
    parser.add_argument('--pes_coref_dropout', default=0.0, type=float,
                        help='P5: train-only probability of dropping a non-anchor coref context sentence; 0 disables (try 0.3)')
    parser.add_argument('--pes_calibrate_export', default=False, type=str2bool,
                        help='Scheme 甲: at best-epoch save, fit affine logit calibration (T,b) on dev and store it '
                             'as checkpoint["pes_calibration"]; PES.forward then applies it so stage-2 argmax@0.5 '
                             'lands on the dev-F1-optimal working point (and probs are temperature-calibrated).')
    parser.add_argument('--pes_distill_softlabels', default='', type=str,
                        help='Scheme 丁: path to stage-2 soft-label file (from --export_stage2_softlabels). When set '
                             'with --pes_distill_weight>0, PES training adds a KL term toward the stage-2 teacher '
                             'probability for matched pairs.')
    parser.add_argument('--pes_distill_weight', default=0.0, type=float,
                        help='Scheme 丁: weight of the PES distillation KL term; 0 disables.')
    parser.add_argument('--pes_trigger_only', default=False, type=str2bool,
                        help='B (counterfactual TDE): build the frozen-PES input from the trigger+mask prompt '
                             'ONLY (drop document context). The resulting pair_probs = pure lexical/script prior, '
                             'used to debias the full-context PES probs. pair_repr is invalid under this flag.')
    parser.add_argument('--scd_bias_subtract', default=False, type=str2bool,
                        help='SCD C1 semantic deconfounding: subtract a learned share of each pair\'s topical '
                             'baseline (semantic-neighborhood mean of frozen-PES probs) from the stage-2 causal '
                             'margin. scale zero-init => starts exactly at baseline. Needs support branch + '
                             'semantic support edges on.')
    parser.add_argument('--scd_hard_neg_beta', default=0.0, type=float,
                        help='SCD C2 discriminative deconfounding: upweight gold=NONE pairs in high-firing '
                             'topical neighborhoods (weight 1+beta*b) in the stage-2 pair loss. Teaches "topical '
                             '!= causal" via the loss without lowering positive logits. 0 disables; try 1-3.')
    parser.add_argument('--pes_child_tuning_p', default=0.0, type=float,
                        help='Child-Tuning_F (Xu 2021): per-step Bernoulli(p) gradient mask on PES params '
                             '(scaled 1/p, unbiased) -> update only a random subnetwork each step, constraining '
                             'fine-tuning toward pretrained weights. 0 disables; try 0.2-0.3 for low-resource ECI.')
    parser.add_argument('--pes_ordinal_verbalizer', default=False, type=str2bool,
                        help='Confidence-aware ordinal verbalizer (roberta_mlm only): the <mask> is filled from 6 '
                             'natural certainty words (never/barely/possibly/likely/probably/certainly) anchored to '
                             '{0,0.1,0.3,0.6,0.9,1.0}. LLM-graded soft labels (via --pes_distill_softlabels, used here '
                             'as the target grade, no KL) supervise which word to fill; causal prob = expected anchor. '
                             'Combats PES over-confidence by turning hard 0/1 targets into graded fill-in-the-word.')
    parser.add_argument('--cappt_score_normalize', default=False, type=str2bool,
                        help='Normalize BART-CAPPT template log-probability by target length')
    parser.add_argument('--cappt_attention_loss_weight', default=1.0, type=float,
                        help='BART-CAPPT cross-attention regularization weight for PES training')
    parser.add_argument('--cappt_prefix', default=' causal </s></s> unrelated </s></s> ', type=str,
                        help='Prefix prepended to BART-CAPPT PES pair inputs')
    parser.add_argument('--cappt_causal_template', default='{e1} is the cause of {e2}', type=str,
                        help='Positive relation template for BART-CAPPT PES scoring')
    parser.add_argument('--cappt_none_template', default='{e1} has no relation to {e2}', type=str,
                        help='Negative relation template for BART-CAPPT PES scoring')

    parser.add_argument('--log', default='./out/', type=str, help='Log result directory')
    parser.add_argument('--ablation_suite_tag', default='', type=str,
                        help='Optional one-off folder name that puts many ablation logs under the same directory')
    parser.add_argument('--model', default='./load_model/', type=str, help='PES model path prefix')

    # ==================================================================
    # Ensemble temperature scan
    #   Each branch (main vs structure) is rebuilt with its own three
    #   orthogonal mode flags, mirroring the main parser.
    # ==================================================================
    parser.add_argument('--ensemble_main_checkpoint', default='', type=str, help='Main-branch stage-2 checkpoint for temperature ensemble')
    parser.add_argument('--ensemble_struct_checkpoint', default='', type=str, help='Structure/support-branch stage-2 checkpoint for temperature ensemble')
    parser.add_argument('--ensemble_main_hsl_mode', default='off', type=str, choices=HSL_MODES,
                        help='HSL mode used to rebuild the main checkpoint architecture (default: original_nchm = off)')
    parser.add_argument('--ensemble_main_branch_mode', default='main_only', type=str, choices=BRANCH_MODES,
                        help='Branch mode used to rebuild the main checkpoint architecture')
    parser.add_argument('--ensemble_main_pair_fusion_method', default='concat', type=str, choices=PAIR_FUSION_METHODS,
                        help='Pair fusion method for the main checkpoint architecture')
    parser.add_argument('--ensemble_main_event_fusion_mode', default='off', type=str, choices=EVENT_FUSION_MODES,
                        help='Event fusion mode for the main checkpoint architecture')
    parser.add_argument('--ensemble_struct_hsl_mode', default='full_no_cl', type=str, choices=HSL_MODES,
                        help='HSL mode used to rebuild the structure/support checkpoint architecture')
    parser.add_argument('--ensemble_struct_branch_mode', default='support_only', type=str, choices=BRANCH_MODES,
                        help='Branch mode used to rebuild the structure/support checkpoint architecture')
    parser.add_argument('--ensemble_struct_pair_fusion_method', default='concat', type=str, choices=PAIR_FUSION_METHODS,
                        help='Pair fusion method for the structure checkpoint architecture')
    parser.add_argument('--ensemble_struct_event_fusion_mode', default='off', type=str, choices=EVENT_FUSION_MODES,
                        help='Event fusion mode for the structure checkpoint architecture')
    parser.add_argument('--ensemble_temperatures', default='0.5,0.75,1.0,1.5,2.0', type=str, help='Comma-separated temperature grid')
    parser.add_argument('--ensemble_alphas', default='0.3,0.4,0.5,0.6,0.7', type=str, help='Comma-separated main-branch mixture weights')
    parser.add_argument('--ensemble_select_split', default='dev', type=str, choices=['dev', 'test'], help='Split used to select the ensemble temperature/alpha; test is oracle/debug only')

    args = parser.parse_args()
    dataset_alias = {'e': 'ecl', 'm': 'meci'}
    args.dataset = dataset_alias.get(args.dataset.lower(), args.dataset.lower())
    # MECI is a document-level task in this codebase. Keep the old CLI switch
    # accepted so stale scripts do not crash, but never let it filter to intra.
    args.meci_relation_scope = 'all'
    # Split seed now intentionally follows the experiment seed. Older code can
    # still pass --split_seed, but it is ignored to avoid silent split drift
    # when running different seeds.
    args.split_seed = args.seed

    if bool(getattr(args, 'ctb_dicp_protocol', False)):
        if str(getattr(args, 'ecl_split_mode', 'fold')) != 'ctb_10fold':
            raise ValueError('--ctb_dicp_protocol requires --ecl_split_mode ctb_10fold')
        if str(getattr(args, 'ctb_split_unit', 'instance')) != 'document':
            raise ValueError(
                '--ctb_dicp_protocol requires --ctb_split_unit document (DICP splits by document, '
                'see their preprocess/split_topic.py)'
            )
    return args


def build_mode_tag(args):
    """Build a stable, filesystem-safe tag describing the three mode axes.

    Used for log/cache/checkpoint paths so the same seed can hold one
    folder per (HSL mode, branch mode, pair fusion, event fusion) combo.
    """
    parts = [
        'hsl-{}'.format(getattr(args, 'hsl_mode', 'full')),
        'branch-{}'.format(getattr(args, 'branch_mode', 'main_only')),
        'sg-{}'.format(getattr(args, 'support_graph_mode', 'dual')),
        'rgat-{}'.format('on' if getattr(args, 'use_relation_gat', False) else 'off'),
        'srcdens-{}'.format('on' if getattr(args, 'use_source_density_module', False) else 'off'),
        'postsrcattn-{}'.format('on' if getattr(args, 'use_post_hsl_source_attention', False) else 'off'),
        'pf-{}'.format(getattr(args, 'pair_fusion_method', 'concat')),
        'ef-{}'.format(getattr(args, 'event_fusion_mode', 'off')),
        'qexp-{}'.format('on' if getattr(args, 'query_expert_framework', False) else 'off'),
        'qgate-{}'.format(getattr(args, 'query_gate_mode', 'moe')),
        'joint-{}'.format('on' if getattr(args, 'joint_from_pretrained', False) else 'off'),
    ]
    return '__'.join(parts)


def apply_mode_settings(args):
    """Translate the three orthogonal mode flags into low-level switches.

    Run this exactly once after parse_args() and before any code reads
    the derived switches (use_hsl, use_hyperedge_sampling, ...,
    use_support_branch, use_event_cross_modal_fusion).
    """
    if hasattr(args, 'seed'):
        args.split_seed = args.seed

    # Deprecated feature-fusion experiments:
    # gated/attention/attn_residual/bilinear/full pair fusion and additive/
    # gated_additive/cross_modal event fusion were tried and are intentionally
    # disabled. Do not re-enable them for the ConceptNet/LEDF/DTPS line; new
    # signal should enter through graph construction and hypergraph propagation.
    args.pair_fusion_method = 'concat'
    args.event_fusion_mode = 'off'
    args.use_event_cross_modal_fusion = False
    args.use_event_gated_additive = False
    # The reworked PES->graph alignment loss runs as a standalone auxiliary
    # regularizer on top of the concat classifier (see PairFusion projection
    # heads), so it is no longer coupled to the deprecated 'full' fusion path.
    # Keep it force-disabled unless explicitly opted in via --use_pes_graph_align.
    if not getattr(args, 'use_pes_graph_align', False):
        args.lambda_pes_graph_align = 0.0

    query_mode = bool(getattr(args, 'query_expert_framework', False))
    joint_mode = bool(getattr(args, 'joint_from_pretrained', False))
    query_freeze_warm_pes = bool(
        getattr(args, 'query_freeze_warm_pes', False)
    )
    joint_pes_init_checkpoint = str(
        getattr(args, 'joint_pes_init_checkpoint', '') or ''
    ).strip()
    args.joint_pes_init_checkpoint = joint_pes_init_checkpoint
    if query_freeze_warm_pes and not query_mode:
        raise ValueError(
            '--query_freeze_warm_pes requires --query_expert_framework True'
        )
    if query_freeze_warm_pes and not joint_pes_init_checkpoint:
        raise ValueError(
            '--query_freeze_warm_pes requires a non-empty '
            '--joint_pes_init_checkpoint'
        )
    if query_mode != joint_mode:
        raise ValueError(
            '--query_expert_framework and --joint_from_pretrained must be enabled together; '
            'the query protocol does not allow a separately pretrained PES stage.'
        )
    if joint_pes_init_checkpoint and not joint_mode:
        raise ValueError(
            '--joint_pes_init_checkpoint requires --joint_from_pretrained True; '
            'it is a warm start for the one-stage joint protocol.'
        )
    if query_mode and bool(getattr(args, 'query_use_aux', True)):
        # The auxiliary expert requires the independent support branch.  This is
        # routing, not legacy feature fusion; support_repr is read by its own head.
        args.branch_mode = 'main_with_support'
        # Typed coreference edges disappear after quotient-merging each cluster.
        # Transfer receives the saved cluster map separately, so keeping mention
        # nodes activates coref edges without disabling donor transfer.
        if bool(getattr(args, 'support_use_coref_hyperedges', True)):
            args.no_coref_merge = True
    if joint_mode:
        # Default query training remains end-to-end. The explicit frozen-warm
        # mode first loads the task-trained PTH, shares that exact encoder with
        # event nodes, then caches PES pair outputs and never updates it.
        args.freeze_pes = query_freeze_warm_pes
        args.precompute_frozen_pes = query_freeze_warm_pes
        args.stage2_require_pes_cache = False
        args.node_encoder_from_pes = False

    # ---- MODE 1: HSL operation ----
    hsl = getattr(args, 'hsl_mode', 'full')
    if hsl == 'off':
        args.use_hsl = False
        args.use_hyperedge_sampling = False
        args.use_incident_sampling = False
        args.use_delta_h = False
        args.lambda_cl = 0.0
        args.use_gold_struct_supervision = False
    elif hsl == 'hyperedge_only':
        args.use_hsl = True
        args.use_hyperedge_sampling = True
        args.use_incident_sampling = False
        args.use_delta_h = False
    elif hsl == 'incident_only':
        args.use_hsl = True
        args.use_hyperedge_sampling = False
        args.use_incident_sampling = True
        args.use_delta_h = False
    elif hsl == 'delta_only':
        args.use_hsl = True
        args.use_hyperedge_sampling = False
        args.use_incident_sampling = False
        args.use_delta_h = True
    elif hsl == 'hyperedge_incident':
        args.use_hsl = True
        args.use_hyperedge_sampling = True
        args.use_incident_sampling = True
        args.use_delta_h = False
    elif hsl == 'hyperedge_incident_no_struct':
        # Same modules as hyperedge_incident, but disable gold incidence/edge
        # supervision so H_hat is not pulled toward H* on the train set.
        args.use_hsl = True
        args.use_hyperedge_sampling = True
        args.use_incident_sampling = True
        args.use_delta_h = False
        args.use_gold_struct_supervision = False
    elif hsl == 'full':
        args.use_hsl = True
        args.use_hyperedge_sampling = True
        args.use_incident_sampling = True
        args.use_delta_h = True
    elif hsl == 'full_no_cl':
        args.use_hsl = True
        args.use_hyperedge_sampling = True
        args.use_incident_sampling = True
        args.use_delta_h = True
        args.lambda_cl = 0.0
    elif hsl == 'full_no_struct':
        args.use_hsl = True
        args.use_hyperedge_sampling = True
        args.use_incident_sampling = True
        args.use_delta_h = True
        args.use_gold_struct_supervision = False
    else:
        raise ValueError('Unknown hsl_mode: {}'.format(hsl))

    if not args.use_hsl:
        args.use_hyperedge_sampling = False
        args.use_incident_sampling = False
        args.use_delta_h = False

    # ---- MODE 2: Branch ----
    branch = getattr(args, 'branch_mode', 'main_only')
    if branch == 'main_only':
        args.use_support_branch = False
    elif branch == 'main_with_support':
        args.use_support_branch = True
    elif branch == 'support_only':
        # Support branch replaces the causal output at pair fusion;
        # structure-learning losses on the causal branch are meaningless.
        args.use_support_branch = True
        args.lambda_cl = 0.0
        args.use_gold_struct_supervision = False
        args.lambda_coord = 0.0
    else:
        raise ValueError('Unknown branch_mode: {}'.format(branch))

    # ---- MODE 3: deprecated feature fusion is always off ----
    args.event_fusion_mode = 'off'
    args.use_event_cross_modal_fusion = False
    args.use_event_gated_additive = False
    args.lambda_coord = 0.0

    if query_mode:
        if getattr(args, 'support_graph_mode', 'dual') != 'dual':
            raise ValueError('Query experts require --support_graph_mode dual; auxiliary edges never enter the causal graph.')
        conflicts = []
        if float(getattr(args, 'lambda_query_gate_kl', 0.0)) < 0.0:
            conflicts.append('lambda_query_gate_kl (must be non-negative)')
        if not bool(getattr(args, 'joint_share_encoder', True)):
            conflicts.append('joint_share_encoder=False')
        if bool(getattr(args, 'resume_stage2', False)):
            conflicts.append('resume_stage2')
        if bool(getattr(args, 'use_swa', False)):
            conflicts.append('use_swa')
        if bool(getattr(args, 'stage2_tune_threshold', False)):
            conflicts.append('stage2_tune_threshold')
        if int(getattr(args, 'stage2_epoch_ensemble_start', -1)) >= 0:
            conflicts.append('stage2_epoch_ensemble_start')
        if bool(getattr(args, 'prior_match_threshold', False)):
            conflicts.append('prior_match_threshold')
        if int(getattr(args, 'snapshot_ensemble_cycle', 0)) > 0:
            conflicts.append('snapshot_ensemble_cycle')
        if str(getattr(args, 'pes_ensemble_paths', '') or '').strip():
            conflicts.append('pes_ensemble_paths')
        if bool(getattr(args, 'coref_consistency_decode', False)):
            conflicts.append('coref_consistency_decode')
        if bool(getattr(args, 'use_pes_graph_align', False)):
            conflicts.append('use_pes_graph_align')
        if float(getattr(args, 'stage2_rdrop_alpha', 0.0)) > 0.0:
            conflicts.append('stage2_rdrop_alpha')
        if float(getattr(args, 'stage2_residual_boost_alpha', 0.0)) > 0.0:
            conflicts.append('stage2_residual_boost_alpha')
        if float(getattr(args, 'stage2_residual_boost_target_weight', 0.0)) > 0.0:
            conflicts.append('stage2_residual_boost_target_weight')
        if bool(getattr(args, 'scd_bias_subtract', False)):
            conflicts.append('scd_bias_subtract')
        if bool(getattr(args, 'pair_poe', False)):
            conflicts.append('pair_poe')
        if bool(getattr(args, 'query_use_aux', True)):
            query_aux_cn_threshold = float(getattr(args, 'query_aux_conceptnet_threshold', 0.25))
            if not 0.0 <= query_aux_cn_threshold <= 1.0:
                conflicts.append('query_aux_conceptnet_threshold (must be in [0, 1])')
            query_aux_llm_threshold = float(getattr(args, 'query_aux_llm_threshold', 0.5))
            if not 0.0 <= query_aux_llm_threshold <= 1.0:
                conflicts.append('query_aux_llm_threshold (must be in [0, 1])')
        if conflicts:
            raise ValueError(
                'Query-expert mode centralizes fusion and is incompatible with: {}'.format(
                    ', '.join(conflicts)
                )
            )
        # Legacy HSL/main-graph losses are bypassed by the strict early return.
        # Force them off so optimizer/log state cannot imply they were trained.
        args.hsl_mode = 'off'
        args.use_hsl = False
        args.use_hyperedge_sampling = False
        args.use_incident_sampling = False
        args.use_delta_h = False
        args.use_gold_struct_supervision = False
        args.lambda_edge = 0.0
        args.lambda_inc = 0.0
        args.lambda_cl = 0.0
        args.use_hypergraph_ledf = False
        args.use_dtps = False
        args.use_hierarchical_support_fusion = False
        args.use_dual_head = False
        args.coref_consistency_decode = False
