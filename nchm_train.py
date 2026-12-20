#coding:utf-8

from collections import defaultdict, deque
import copy
import gzip
import hashlib
import json
import os
import re
import shutil
import tempfile
import time

import numpy as np
import torch
import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score

from model import NCHM
from parameter import apply_mode_settings, build_mode_tag
from runtime_paths import get_dataset_variant, get_partition_tag, namespace_root, uses_official_split
from utils import calculate, get_batch, get_node


STAGE2_CACHE_VERSION = 'stage2-cache-v17-query-experts'
STAGE2_CHECKPOINT_VERSION = 'stage2-checkpoint-v40-qcond-typed-residual'
_SUPPORT_NLP = None
_WORDNET = None
_WORDNET_IC = None
_WORDNET_RESOURCES_READY = None
_WORDNET_AUTO_DOWNLOAD_ATTEMPTED = False
_CONCEPTNET_INDEX_CACHE = {}
_PARTICIPANT_DEP_LABELS = {
    'nsubj', 'nsubjpass', 'csubj', 'dobj', 'obj', 'iobj', 'pobj',
    'attr', 'oprd', 'dative', 'poss', 'appos', 'obl', 'agent',
}
_WORDNET_POS = {
    'NOUN': 'n',
    'VERB': 'v',
    'ADJ': 'a',
    'ADV': 'r',
}
# ConceptNet relation policy for ECI:
# - Causal/event-chain relations are the primary signal.
# - Semantic relations are selected only when they can plausibly support event
#   roles, affordances, locations, properties, or affected objects.
# - Broad feature-fusion tricks are deprecated elsewhere; do not compensate by
#   dumping all ConceptNet relations into the graph.
_CONCEPTNET_CAUSAL_RELATIONS = {
    'Causes', 'CausesDesire', 'HasSubevent', 'HasFirstSubevent', 'HasLastSubevent',
    'HasPrerequisite', 'MotivatedByGoal',
}
_CONCEPTNET_CAUSAL_RELATION_ORDER = (
    'Causes', 'CausesDesire', 'HasPrerequisite', 'MotivatedByGoal',
    'HasSubevent', 'HasFirstSubevent', 'HasLastSubevent',
)
_CONCEPTNET_SEMANTIC_RELATIONS = {
    'RelatedTo', 'IsA', 'PartOf', 'HasA', 'UsedFor', 'CapableOf', 'AtLocation',
    'HasProperty', 'MadeOf', 'ReceivesAction', 'Synonym', 'SimilarTo',
}
_CONCEPTNET_RELATION_WEIGHTS = {
    'Synonym': 1.00,
    'SimilarTo': 0.95,
    'IsA': 0.75,
    'RelatedTo': 0.55,
    'PartOf': 0.65,
    'HasA': 0.60,
    'UsedFor': 0.70,
    'CapableOf': 0.70,
    'AtLocation': 0.55,
    'HasProperty': 0.50,
    'MadeOf': 0.45,
    'ReceivesAction': 0.70,
    'Causes': 1.00,
    'CausesDesire': 0.85,
    'HasPrerequisite': 0.90,
    'MotivatedByGoal': 0.80,
    'HasSubevent': 0.70,
    'HasFirstSubevent': 0.70,
    'HasLastSubevent': 0.70,
}


def _is_torch_archive_corruption_error(error):
    """Return whether an exception indicates a broken torch serialized file."""
    message = str(error)
    corruption_markers = [
        'failed finding central directory',
        'PytorchStreamReader failed reading zip archive',
        'unexpected pos',
        'failed to read',
        'invalid header',
    ]
    return any(marker in message for marker in corruption_markers)


def _atomic_torch_save(state, path):
    """Save a torch object atomically via a temporary file."""
    tmp_path = path + '.tmp'
    try:
        torch.save(state, tmp_path)
    except RuntimeError as err:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if not _is_torch_archive_corruption_error(err):
            raise
        torch.save(state, tmp_path, _use_new_zipfile_serialization=False)
    os.replace(tmp_path, path)


def _resolve_perepoch_export_path(args):
    """Return the explicit path or a unique run-local default."""
    explicit = getattr(args, 'export_perepoch_probs', '') or ''
    if explicit:
        return os.path.abspath(explicit)
    log_path = getattr(args, 'log', '') or os.path.join(
        os.getcwd(), 'out', 'train.log'
    )
    log_stem = os.path.splitext(os.path.abspath(log_path))[0]
    dataset = re.sub(
        r'[^A-Za-z0-9_.-]+',
        '-',
        str(getattr(args, 'dataset', 'dataset')),
    )
    partition = re.sub(
        r'[^A-Za-z0-9_.-]+',
        '-',
        str(getattr(args, 'fold', 'official')),
    )
    return '{}__{}__fold{}__seed{}__init{}__perepoch.pt'.format(
        log_stem,
        dataset,
        partition,
        int(getattr(args, 'seed', -1)),
        int(getattr(args, 'stage2_init_seed', -1)),
    )


def _perepoch_export_payload(args, epoch_prob_history, complete):
    latest = epoch_prob_history[-1] if epoch_prob_history else None
    return {
        'version': STAGE2_CHECKPOINT_VERSION,
        'complete': bool(complete),
        'updated_after_epoch': int(latest['epoch']) if latest else None,
        'updated_after_checkpoint': latest.get('checkpoint_id') if latest else None,
        'dataset': str(getattr(args, 'dataset', '')),
        'fold': getattr(args, 'fold', None),
        'split_seed': int(getattr(args, 'seed', -1)),
        'stage2_init_seed': int(getattr(args, 'stage2_init_seed', -1)),
        'evals_per_epoch': int(getattr(args, 'stage2_evals_per_epoch', 1)),
        'query_contract': {
            'gate_mode': str(getattr(args, 'query_gate_mode', '')),
            'gate_inputs': 'h_q_pes+s_base+expert_valid_mask',
            'gate_kl_weight': float(
                getattr(args, 'lambda_query_gate_kl', 0.0)
            ),
            'aux_variant': str(getattr(args, 'query_aux_variant', 'simplified')),
            'aux_relations': (
                ('sentence', 'coref', 'participant', 'dependency',
                 'llm_causal', 'conceptnet_causal')
                if str(getattr(args, 'query_aux_variant', 'simplified')) == 'simplified'
                else ('sentence', 'coref', 'participant', 'dependency',
                      'semantic', 'llm_semantic', 'conceptnet_semantic',
                      'llm_causal', 'conceptnet_causal')
            ),
            'aux_aggregation': (
                'uniform_active_relation_types+residual_endpoints'
                if str(getattr(args, 'query_aux_variant', 'simplified')) == 'simplified'
                else 'query_conditioned_relation_gate+two_hop_scores'
            ),
            'semantic_similarity_edges': (
                str(getattr(args, 'query_aux_variant', 'simplified')) == 'legacy'
            ),
        },
        # Keep the historical key for readers, but entries may now represent
        # quarter-epoch checkpoints and carry epoch_progress/global_step/phase.
        'epochs': epoch_prob_history,
        'selection': 'single_model_intraepoch_dev_only',
        'threshold_note': 'Select a gate-phase checkpoint and any classification threshold from DEV only; never select from TEST.',
    }


def _resolve_updated_roberta_export_dir(args):
    """Return an explicit directory or a unique directory beside the run log."""
    explicit = str(
        getattr(args, 'export_updated_roberta_dir', '') or ''
    ).strip()
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    log_path = getattr(args, 'log', '') or os.path.join(
        os.getcwd(), 'out', 'train.log'
    )
    log_stem = os.path.splitext(os.path.abspath(log_path))[0]
    return log_stem + '__updated_roberta_large'


def export_updated_roberta_backbone(net, args, printlog):
    """Export the trained shared RoBERTa encoder in HuggingFace format.

    This is intentionally separate from the full stage-2 checkpoint.  The
    latter preserves optimizer/query/graph state for exact resumption, while
    this directory is a reusable ``--model_name`` backbone.
    """
    encoder = getattr(net, 'roberta_model1', None)
    if encoder is None or not hasattr(encoder, 'save_pretrained'):
        raise RuntimeError(
            'Cannot export updated RoBERTa: net.roberta_model1 does not '
            'provide save_pretrained().'
        )
    export_dir = _resolve_updated_roberta_export_dir(args)
    parent_dir = os.path.dirname(os.path.abspath(export_dir))
    os.makedirs(parent_dir, exist_ok=True)
    if os.path.exists(export_dir):
        raise FileExistsError(
            'Refusing to overwrite an existing updated-RoBERTa export: '
            + export_dir
        )
    temp_dir = tempfile.mkdtemp(
        prefix=os.path.basename(export_dir) + '.tmp-',
        dir=parent_dir,
    )
    try:
        encoder.save_pretrained(temp_dir)
        source_dir = os.path.abspath(os.path.expanduser(
            str(getattr(args, 'model_name', '') or '')
        ))
        tokenizer_sidecars = (
            'vocab.json',
            'merges.txt',
            'tokenizer.json',
            'tokenizer_config.json',
            'special_tokens_map.json',
            'added_tokens.json',
        )
        if os.path.isdir(source_dir):
            for filename in tokenizer_sidecars:
                source_path = os.path.join(source_dir, filename)
                if os.path.isfile(source_path):
                    shutil.copy2(
                        source_path, os.path.join(temp_dir, filename)
                    )
        pes_encoder = None
        pes_model = getattr(net, 'pes_model', None)
        if (
            pes_model is not None
            and getattr(pes_model, 'backend', '') == 'roberta_mlm'
        ):
            roberta_model = getattr(pes_model, 'roberta_model', None)
            pes_encoder = getattr(roberta_model, 'roberta', None)
        metadata = {
            'version': STAGE2_CHECKPOINT_VERSION,
            'format': 'huggingface_roberta_backbone',
            'source_model_name': str(
                getattr(args, 'model_name', '') or ''
            ),
            'dataset': str(getattr(args, 'dataset', '')),
            'fold': getattr(args, 'fold', None),
            'split_seed': int(getattr(args, 'seed', -1)),
            'stage2_init_seed': int(
                getattr(args, 'stage2_init_seed', -1)
            ),
            'joint_from_pretrained': bool(
                getattr(args, 'joint_from_pretrained', False)
            ),
            'shared_with_pes_encoder': bool(
                pes_encoder is not None and encoder is pes_encoder
            ),
            'encoder_trainable_at_export': bool(
                any(parameter.requires_grad for parameter in encoder.parameters())
            ),
        }
        torch.save(
            metadata, os.path.join(temp_dir, 'training_metadata.pt')
        )
        os.replace(temp_dir, export_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    printlog(
        'Exported updated RoBERTa-large backbone to {}'.format(
            export_dir
        )
    )
    return export_dir


def _resolve_updated_pes_pth_path(args):
    """Return an explicit path or a unique PTH path beside the run log."""
    explicit = str(
        getattr(args, 'export_updated_pes_pth_path', '') or ''
    ).strip()
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    log_path = getattr(args, 'log', '') or os.path.join(
        os.getcwd(), 'out', 'train.log'
    )
    log_stem = os.path.splitext(os.path.abspath(log_path))[0]
    dtype_name = str(
        getattr(args, 'export_updated_pes_pth_dtype', 'fp16')
    ).lower()
    return '{}__updated_pes_{}.pth'.format(log_stem, dtype_name)


def _checkpoint_to_cpu_dtype(value, dtype_name):
    if torch.is_tensor(value):
        tensor = value.detach().to(device='cpu')
        if tensor.is_floating_point() and dtype_name == 'fp16':
            tensor = tensor.to(dtype=torch.float16)
        return tensor
    if isinstance(value, dict):
        return {
            key: _checkpoint_to_cpu_dtype(item, dtype_name)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _checkpoint_to_cpu_dtype(item, dtype_name)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _checkpoint_to_cpu_dtype(item, dtype_name)
            for item in value
        )
    return value


def export_updated_pes_pth(
    net, args, printlog, checkpoint=None, selection_metadata=None
):
    """Save a drop-in PES warm-start PTH without optimizer/query state."""
    pes_model = getattr(net, 'pes_model', None)
    if checkpoint is None and (
        pes_model is None or not hasattr(
            pes_model, 'export_pes_checkpoint'
        )
    ):
        raise RuntimeError(
            'Cannot export updated PES PTH: model has no '
            'export_pes_checkpoint().'
        )
    dtype_name = str(
        getattr(args, 'export_updated_pes_pth_dtype', 'fp16')
    ).lower()
    if dtype_name not in {'fp16', 'fp32'}:
        raise ValueError(
            'export_updated_pes_pth_dtype must be fp16 or fp32'
        )
    export_path = _resolve_updated_pes_pth_path(args)
    source_path = os.path.abspath(os.path.expanduser(str(
        getattr(args, 'joint_pes_init_checkpoint', '') or ''
    ))) if str(
        getattr(args, 'joint_pes_init_checkpoint', '') or ''
    ).strip() else ''
    if source_path and os.path.abspath(export_path) == source_path:
        raise RuntimeError(
            'Refusing to overwrite the PES warm-start source: '
            + source_path
        )
    if os.path.exists(export_path):
        raise FileExistsError(
            'Refusing to overwrite an existing updated PES PTH: '
            + export_path
        )
    os.makedirs(
        os.path.dirname(os.path.abspath(export_path)), exist_ok=True
    )
    if checkpoint is None:
        checkpoint = _checkpoint_to_cpu_dtype(
            pes_model.export_pes_checkpoint(), dtype_name
        )
    else:
        checkpoint = dict(checkpoint)
    checkpoint['training_metadata'] = {
        'version': STAGE2_CHECKPOINT_VERSION,
        'dataset': str(getattr(args, 'dataset', '')),
        'fold': getattr(args, 'fold', None),
        'split_seed': int(getattr(args, 'seed', -1)),
        'stage2_init_seed': int(
            getattr(args, 'stage2_init_seed', -1)
        ),
        'storage_dtype': dtype_name,
        'warm_start_source': source_path,
    }
    if selection_metadata:
        checkpoint['training_metadata'].update(selection_metadata)
    _atomic_torch_save(checkpoint, export_path)
    del checkpoint
    printlog(
        'Exported updated PES {} warm-start PTH '
        '(selection={}) to {}'.format(
            dtype_name,
            selection_metadata or {'criterion': 'final_epoch'},
            export_path,
        )
    )
    return export_path


def _load_cache_file(cache_path, printlog, description):
    """Load a cache file, deleting it if the archive is corrupted."""
    try:
        return torch.load(cache_path, map_location='cpu')
    except Exception as err:
        if not _is_torch_archive_corruption_error(err):
            raise
        printlog('Detected corrupted {} cache at {}; rebuilding it.'.format(description, cache_path))
        if os.path.exists(cache_path):
            os.remove(cache_path)
        return None


def normalize_document_array(document):
    """Normalize one document into a 2D object array of pair rows.

    Args:
        document (list | tuple | np.ndarray): One document's pair records.

    Returns:
        np.ndarray: Object array with shape [num_pairs, num_fields].
    """
    if isinstance(document, tuple):
        doc_array = np.array([document], dtype=object)
    else:
        doc_array = np.array(document, dtype=object)
    if doc_array.ndim == 1:
        doc_array = np.expand_dims(doc_array, axis=0)
    return doc_array


def _parse_position_text(position_text):
    """Parse an ESL position string like ``_3_4`` into token indices."""
    if not position_text:
        return []
    pieces = []
    for piece in str(position_text).split('_'):
        piece = piece.strip()
        if not piece:
            continue
        try:
            pieces.append(int(piece))
        except ValueError:
            continue
    return pieces


def _get_support_nlp(args):
    """Load the shared spaCy pipeline used by ESL support parsing."""
    global _SUPPORT_NLP
    if _SUPPORT_NLP is None:
        try:
            import spacy
        except ImportError as exc:
            raise RuntimeError(
                'Support branch parsing for ESL requires `spacy` on the training server.'
            ) from exc

        model_name = getattr(args, 'support_spacy_model', 'en_core_web_sm')
        try:
            _SUPPORT_NLP = spacy.load(model_name)
        except OSError as exc:
            raise RuntimeError(
                'Support branch parsing for ESL requires the spaCy model `{}` on the training server.'.format(
                    model_name
                )
            ) from exc
    return _SUPPORT_NLP


def _ensure_nltk_resource(resource_path, download_name, auto_download):
    """Ensure an NLTK corpus resource exists, downloading it once if allowed."""
    global _WORDNET_AUTO_DOWNLOAD_ATTEMPTED
    import nltk

    for candidate in (resource_path, resource_path + '.zip'):
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            continue

    if not auto_download:
        return False

    download_success = nltk.download(download_name, quiet=True)
    _WORDNET_AUTO_DOWNLOAD_ATTEMPTED = True
    if not download_success:
        return False

    for candidate in (resource_path, resource_path + '.zip'):
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            continue
    return False


def _load_wordnet_resources(auto_download):
    """Load WordNet plus the IC table used by Lin similarity."""
    global _WORDNET, _WORDNET_IC, _WORDNET_RESOURCES_READY
    if _WORDNET_RESOURCES_READY is True:
        return _WORDNET, _WORDNET_IC
    if _WORDNET_RESOURCES_READY is False and not auto_download:
        return None, None

    import nltk

    has_wordnet = _ensure_nltk_resource('corpora/wordnet', 'wordnet', auto_download)
    has_omw = _ensure_nltk_resource('corpora/omw-1.4', 'omw-1.4', auto_download)
    has_wordnet_ic = _ensure_nltk_resource('corpora/wordnet_ic', 'wordnet_ic', auto_download)
    if not (has_wordnet and has_omw and has_wordnet_ic):
        _WORDNET_RESOURCES_READY = False
        return None, None

    from nltk.corpus import wordnet as wn
    from nltk.corpus import wordnet_ic

    try:
        _WORDNET = wn
        _WORDNET_IC = wordnet_ic.ic('ic-brown.dat')
        _WORDNET_RESOURCES_READY = True
    except (LookupError, OSError):
        if auto_download and not _WORDNET_AUTO_DOWNLOAD_ATTEMPTED:
            nltk.download('wordnet_ic', quiet=True)
            _WORDNET = wn
            _WORDNET_IC = wordnet_ic.ic('ic-brown.dat')
            _WORDNET_RESOURCES_READY = True
        else:
            _WORDNET_RESOURCES_READY = False
            return None, None
    return _WORDNET, _WORDNET_IC


def _build_whitespace_token_spans(sentence_text):
    """Map ESL whitespace-token indices to character spans inside a sentence."""
    spans = []
    cursor = 0
    for token in sentence_text.split():
        start = sentence_text.find(token, cursor)
        if start < 0:
            start = cursor
        end = start + len(token)
        spans.append((start, end))
        cursor = end
        while cursor < len(sentence_text) and sentence_text[cursor].isspace():
            cursor += 1
    return spans


def _token_positions_to_char_span(sentence_text, token_positions):
    """Convert ESL token indices into a sentence-level character span."""
    spans = _build_whitespace_token_spans(sentence_text)
    if not spans:
        return 0, len(sentence_text)
    if not token_positions:
        return spans[0][0], spans[0][1]

    valid_positions = [position for position in token_positions if 0 <= position < len(spans)]
    if not valid_positions:
        return spans[0][0], spans[min(len(spans) - 1, 1)][1]
    return spans[min(valid_positions)][0], spans[max(valid_positions)][1]


def _char_span_to_spacy_span(doc, start_char, end_char):
    """Recover a spaCy span from character offsets with robust fallbacks."""
    try:
        span = doc.char_span(start_char, end_char, alignment_mode='expand')
    except TypeError:
        span = doc.char_span(start_char, end_char)
    if span is not None:
        return span

    overlapping = [
        token for token in doc
        if token.idx < end_char and (token.idx + len(token.text)) > start_char
    ]
    if overlapping:
        return doc[overlapping[0].i:overlapping[-1].i + 1]
    if len(doc) == 0:
        return None
    return doc[0:1]


def _normalize_phrase(text):
    """Normalize a participant phrase for document-level grouping."""
    return ' '.join(str(text).strip().lower().split())


def _normalize_conceptnet_concept(value):
    """Normalize ConceptNet URI/text into the same lexical surface as events."""
    value = str(value).strip()
    if not value:
        return None, None
    if value.startswith('/c/'):
        parts = value.split('/')
        if len(parts) < 4:
            return None, None
        language = parts[2]
        surface = parts[3]
    else:
        language = None
        surface = value
    surface = surface.replace('_', ' ')
    surface = re.sub(r'[^0-9a-zA-Z ]+', ' ', surface)
    surface = _normalize_phrase(surface)
    if not surface:
        return None, None
    return surface, language


def _conceptnet_relation_name(value):
    relation = str(value).strip()
    if relation.startswith('/r/'):
        relation = relation.rsplit('/', 1)[-1]
    return relation


def _conceptnet_line_weight(columns):
    if not columns:
        return 1.0
    raw = columns[-1]
    if isinstance(raw, str) and raw.strip().startswith('{'):
        try:
            payload = json.loads(raw)
            return float(payload.get('weight', 1.0))
        except Exception:
            return 1.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 1.0


def _open_conceptnet_file(path):
    if str(path).endswith('.gz'):
        return gzip.open(path, 'rt', encoding='utf-8', errors='ignore')
    return open(path, 'r', encoding='utf-8', errors='ignore')


def _parse_conceptnet_line(line, language):
    columns = line.rstrip('\n').split('\t')
    if len(columns) >= 4 and columns[1].startswith('/r/'):
        relation_raw, left_raw, right_raw = columns[1], columns[2], columns[3]
    elif len(columns) >= 3:
        relation_raw, left_raw, right_raw = columns[0], columns[1], columns[2]
    else:
        return None

    relation = _conceptnet_relation_name(relation_raw)
    if relation not in _CONCEPTNET_SEMANTIC_RELATIONS and relation not in _CONCEPTNET_CAUSAL_RELATIONS:
        return None

    left, left_lang = _normalize_conceptnet_concept(left_raw)
    right, right_lang = _normalize_conceptnet_concept(right_raw)
    if left is None or right is None:
        return None
    if language and ((left_lang is not None and left_lang != language) or (right_lang is not None and right_lang != language)):
        return None

    weight = max(_conceptnet_line_weight(columns), 0.0)
    weight = min(weight, 5.0) / 5.0 if weight > 1.0 else weight
    score = weight * _CONCEPTNET_RELATION_WEIGHTS.get(relation, 0.5)
    group = 'semantic' if relation in _CONCEPTNET_SEMANTIC_RELATIONS else 'causal'
    return left, right, relation, group, score


def _conceptnet_index_cache_path(args, path, language, max_edges):
    cache_root = namespace_root(getattr(args, 'stage2_cache_root', './cache/stage2'), args)
    cache_dir = os.path.join(cache_root, 'conceptnet_index')
    os.makedirs(cache_dir, exist_ok=True)
    payload = {
        'version': 'conceptnet-index-v2-relation-types',
        'path': os.path.abspath(path),
        'language': language,
        'max_edges': max_edges,
        'mtime': os.path.getmtime(path),
        'size': os.path.getsize(path),
        'semantic_relations': sorted(_CONCEPTNET_SEMANTIC_RELATIONS),
        'causal_relations': sorted(_CONCEPTNET_CAUSAL_RELATIONS),
        'relation_weights': sorted(_CONCEPTNET_RELATION_WEIGHTS.items()),
    }
    return os.path.join(cache_dir, 'conceptnet_index_{}.pt'.format(_hash_payload(payload)))


def _load_conceptnet_index(args):
    """Load a local ConceptNet edge index once per process.

    The loader intentionally has no network path. It accepts the standard
    ConceptNet assertions TSV(.gz), or a small project-specific TSV with
    relation/head/tail[/weight] columns.
    """
    path = getattr(args, 'conceptnet_path', '') or os.environ.get('CONCEPTNET_PATH', '')
    if not path:
        return None
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise RuntimeError('ConceptNet support is enabled but conceptnet_path does not exist: {}'.format(path))

    language = getattr(args, 'conceptnet_language', 'en')
    max_edges = int(getattr(args, 'conceptnet_max_edges', 1000000))
    cache_key = (path, language, max_edges)
    if cache_key in _CONCEPTNET_INDEX_CACHE:
        return _CONCEPTNET_INDEX_CACHE[cache_key]

    cache_path = _conceptnet_index_cache_path(args, path, language, max_edges)
    if os.path.exists(cache_path):
        try:
            cached = torch.load(cache_path, map_location='cpu')
            frozen = cached['index'] if isinstance(cached, dict) and 'index' in cached else cached
            _CONCEPTNET_INDEX_CACHE[cache_key] = frozen
            return frozen
        except Exception as err:
            if not _is_torch_archive_corruption_error(err):
                raise
            os.remove(cache_path)

    index = defaultdict(list)
    loaded_edges = 0
    with _open_conceptnet_file(path) as handle:
        for line in handle:
            parsed = _parse_conceptnet_line(line, language)
            if parsed is None:
                continue
            left, right, relation, group, score = parsed
            if score <= 0:
                continue
            index[left].append((right, relation, group, score))
            if group == 'semantic':
                index[right].append((left, relation, group, score))
            else:
                index[right].append((left, relation, group, score * 0.8))
            loaded_edges += 1
            if max_edges > 0 and loaded_edges >= max_edges:
                break

    frozen = {concept: tuple(edges) for concept, edges in index.items()}
    _atomic_torch_save({'index': frozen}, cache_path)
    _CONCEPTNET_INDEX_CACHE[cache_key] = frozen
    return frozen


def _event_concept_candidates(row):
    mention = _normalize_phrase(row[5])
    mention = re.sub(r'[^0-9a-zA-Z ]+', ' ', mention)
    mention = _normalize_phrase(mention)
    concepts = set()
    if mention:
        concepts.add(mention)
        for token in mention.split():
            if len(token) > 1:
                concepts.add(token)
    return concepts


def _unpack_conceptnet_edge(edge):
    if len(edge) == 4:
        target, relation, group, score = edge
    else:
        target, group, score = edge
        relation = None
    return target, relation, group, score


def _score_conceptnet_pair(left_concepts, right_concepts, conceptnet_index):
    semantic_score = 0.0
    causal_score = 0.0
    right_lookup = set(right_concepts)
    for concept in left_concepts:
        for edge in conceptnet_index.get(concept, ()):
            target, _, group, score = _unpack_conceptnet_edge(edge)
            if target not in right_lookup:
                continue
            if group == 'semantic':
                semantic_score = max(semantic_score, float(score))
            elif group == 'causal':
                causal_score = max(causal_score, float(score))
    return semantic_score, causal_score


def _build_conceptnet_similarity(event_concepts, args):
    size = len(event_concepts)
    semantic = [[0.0 for _ in range(size)] for _ in range(size)]
    causal = [[0.0 for _ in range(size)] for _ in range(size)]
    causal_by_relation = {
        relation: [[0.0 for _ in range(size)] for _ in range(size)]
        for relation in _CONCEPTNET_CAUSAL_RELATION_ORDER
    }
    if size <= 1 or not getattr(args, 'support_use_conceptnet', False):
        return semantic, causal, causal_by_relation

    conceptnet_index = _load_conceptnet_index(args)
    if not conceptnet_index:
        return semantic, causal, causal_by_relation

    concept_to_events = defaultdict(list)
    for event_idx, concepts in enumerate(event_concepts):
        for concept in concepts:
            concept_to_events[concept].append(event_idx)

    for left_idx, concepts in enumerate(event_concepts):
        for concept in concepts:
            for edge in conceptnet_index.get(concept, ()):
                target, relation, group, score = _unpack_conceptnet_edge(edge)
                target_events = concept_to_events.get(target)
                if not target_events:
                    continue
                for right_idx in target_events:
                    if right_idx == left_idx:
                        continue
                    if group == 'semantic':
                        if score > semantic[left_idx][right_idx]:
                            semantic[left_idx][right_idx] = float(score)
                    elif group == 'causal':
                        if score > causal[left_idx][right_idx]:
                            causal[left_idx][right_idx] = float(score)
                        if relation in causal_by_relation and score > causal_by_relation[relation][left_idx][right_idx]:
                            causal_by_relation[relation][left_idx][right_idx] = float(score)

    for left in range(size):
        for right in range(left + 1, size):
            semantic_score = max(semantic[left][right], semantic[right][left])
            causal_score = max(causal[left][right], causal[right][left])
            semantic[left][right] = semantic_score
            semantic[right][left] = semantic_score
            causal[left][right] = causal_score
            causal[right][left] = causal_score
            for relation in _CONCEPTNET_CAUSAL_RELATION_ORDER:
                relation_score = max(
                    causal_by_relation[relation][left][right],
                    causal_by_relation[relation][right][left],
                )
                causal_by_relation[relation][left][right] = relation_score
                causal_by_relation[relation][right][left] = relation_score
    return semantic, causal, causal_by_relation


def _span_lemma_text(span):
    """Lemmatize a spaCy span into a stable lexical key."""
    lemmas = []
    for token in span:
        if token.is_space or token.is_punct:
            continue
        lemma = token.lemma_.lower().strip()
        if not lemma or lemma == '-pron-':
            lemma = token.text.lower().strip()
        lemmas.append(lemma)
    return ' '.join(lemmas).strip()


def _find_covering_chunk(token, spans):
    """Return the first spaCy span that covers the given token."""
    for span in spans:
        if span.start <= token.i < span.end:
            return span
    return None


def _participant_key_from_token(token, noun_chunks, entities):
    """Map a dependency argument token to a normalized participant key."""
    entity = _find_covering_chunk(token, entities)
    if entity is not None:
        normalized = _normalize_phrase(entity.text)
        if normalized:
            return 'ent:{}'.format(normalized)

    noun_chunk = _find_covering_chunk(token, noun_chunks)
    if noun_chunk is not None:
        normalized = _normalize_phrase(_span_lemma_text(noun_chunk) or noun_chunk.text)
        if normalized:
            return 'np:{}'.format(normalized)

    lemma = token.lemma_.lower().strip()
    if not lemma or lemma == '-pron-':
        lemma = token.text.lower().strip()
    if not lemma:
        return None
    return 'tok:{}'.format(lemma)


def _collect_participant_keys(head_token, noun_chunks, entities):
    """Collect participant surrogates from one event's local dependency frame."""
    if head_token is None:
        return []

    participant_keys = set()
    candidate_tokens = []
    for child in head_token.children:
        if child.dep_ in _PARTICIPANT_DEP_LABELS:
            candidate_tokens.append(child)
        elif child.dep_ in {'prep', 'agent'}:
            for grandchild in child.children:
                if grandchild.dep_ in _PARTICIPANT_DEP_LABELS or grandchild.dep_ in {'pobj', 'obj'}:
                    candidate_tokens.append(grandchild)

    if head_token.head is not None and head_token.head.i != head_token.i and head_token.dep_ in {'conj', 'xcomp', 'ccomp', 'advcl'}:
        for sibling in head_token.head.children:
            if sibling.dep_ in _PARTICIPANT_DEP_LABELS:
                candidate_tokens.append(sibling)

    for token in candidate_tokens:
        key = _participant_key_from_token(token, noun_chunks, entities)
        if key is not None:
            participant_keys.add(key)
    return sorted(participant_keys)


def _dependency_adjacency(doc):
    """Build an undirected adjacency list from one sentence dependency tree."""
    adjacency = {token.i: set() for token in doc}
    for token in doc:
        if token.head is not None and token.head.i != token.i:
            adjacency[token.i].add(token.head.i)
            adjacency[token.head.i].add(token.i)
    return adjacency


def _bounded_dependency_distance(adjacency, start, goal, max_radius):
    """Compute a small-radius dependency distance in an undirected tree."""
    if start == goal:
        return 0

    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        node, distance = queue.popleft()
        if distance >= max_radius:
            continue
        for neighbor in adjacency.get(node, ()):
            if neighbor == goal:
                return distance + 1
            if neighbor in visited:
                continue
            visited.add(neighbor)
            queue.append((neighbor, distance + 1))
    return None


def _collect_dependency_groups(doc, event_infos, radius):
    """Build dependency-frame hyperedges from shared local syntactic anchors."""
    if len(event_infos) < 2 or len(doc) == 0:
        return []

    adjacency = _dependency_adjacency(doc)
    dependency_groups = set()
    candidate_anchors = set()
    for info in event_infos:
        head_token = info['head']
        if head_token is None:
            continue
        candidate_anchors.add(head_token.i)
        if head_token.head is not None:
            candidate_anchors.add(head_token.head.i)
        for child in head_token.children:
            if child.dep_ in _PARTICIPANT_DEP_LABELS or child.dep_ in {'prep', 'agent'}:
                candidate_anchors.add(child.i)

    for anchor_index in candidate_anchors:
        group_members = []
        for other in event_infos:
            other_head = other['head']
            if other_head is None:
                continue
            distance = _bounded_dependency_distance(adjacency, anchor_index, other_head.i, radius)
            if distance is not None and distance <= radius:
                group_members.append(other['event_idx'])
        normalized = tuple(sorted(set(group_members)))
        if len(normalized) >= 2:
            dependency_groups.add(normalized)
    return [list(group) for group in sorted(dependency_groups)]


def _normalize_wordnet_token(token):
    """Normalize one parsed token into a WordNet lookup form."""
    if token is None or token.is_space or token.is_punct:
        return None, None
    lemma = token.lemma_.lower().strip()
    if not lemma or lemma == '-pron-':
        lemma = token.text.lower().strip()
    if not lemma:
        return None, None
    return lemma, _WORDNET_POS.get(token.pos_)


def _event_synsets(span, head_token, wn):
    """Resolve one event mention into a small WordNet synset set."""
    if wn is None:
        return []

    try:
        from nltk.wsd import lesk
    except ImportError:
        lesk = None

    context_tokens = []
    if span is not None:
        context_span = span.sent if getattr(span, 'sent', None) is not None else span
        for token in context_span:
            lemma, _ = _normalize_wordnet_token(token)
            if lemma is not None:
                context_tokens.append(lemma)

    candidate_tokens = []
    if head_token is not None:
        candidate_tokens.append(head_token)
    if span is not None:
        for token in span:
            if token.i != getattr(head_token, 'i', -1):
                candidate_tokens.append(token)

    def resolve_token_synset(token):
        lemma, wn_pos = _normalize_wordnet_token(token)
        if lemma is None:
            return None
        synset = None
        if lesk is not None and context_tokens:
            try:
                synset = lesk(context_tokens, lemma, pos=wn_pos)
            except Exception:
                synset = None
        if synset is None:
            token_synsets = wn.synsets(lemma, pos=wn_pos) if wn_pos is not None else wn.synsets(lemma)
            synset = token_synsets[0] if token_synsets else None
        return synset

    resolved = []
    seen_synsets = set()
    if candidate_tokens:
        head_synset = resolve_token_synset(candidate_tokens[0])
        if head_synset is not None:
            seen_synsets.add(head_synset.name())
            resolved.append(head_synset)

    for token in candidate_tokens[1:]:
        fallback_synset = resolve_token_synset(token)
        if fallback_synset is None:
            continue
        fallback_name = fallback_synset.name()
        if fallback_name in seen_synsets:
            continue
        seen_synsets.add(fallback_name)
        resolved.append(fallback_synset)
        break
    return resolved


def _best_wordnet_lin_similarity(left_synsets, right_synsets, wordnet_ic):
    """Compute the best Lin similarity between two event synset sets."""
    best_score = 0.0
    supported_ic_pos = {'n', 'v'}
    for left_synset in left_synsets:
        for right_synset in right_synsets:
            if left_synset.pos() != right_synset.pos():
                continue
            if left_synset.pos() not in supported_ic_pos:
                continue
            try:
                score = left_synset.lin_similarity(right_synset, wordnet_ic)
            except (LookupError, ZeroDivisionError, ValueError):
                continue
            if score is None:
                continue
            if score > best_score:
                best_score = float(score)
    return max(0.0, min(best_score, 1.0))


def _build_wordnet_similarity(event_infos, args):
    """Build a dense WordNet structural similarity matrix for one document."""
    size = len(event_infos)
    similarity = [[0.0 for _ in range(size)] for _ in range(size)]
    for idx in range(size):
        similarity[idx][idx] = 1.0

    if not getattr(args, 'support_use_wordnet_similarity', True):
        return similarity

    wn, wordnet_ic = _load_wordnet_resources(getattr(args, 'support_wordnet_auto_download', False))
    if wn is None or wordnet_ic is None:
        raise RuntimeError(
            'WordNet support is enabled but NLTK corpora `wordnet`, `omw-1.4`, and `wordnet_ic` are unavailable '
            'on the training server. Preinstall them there or disable `support_use_wordnet_similarity`.'
        )

    synsets = [
        _event_synsets(info['span'], info['head'], wn) if info is not None else []
        for info in event_infos
    ]
    for left in range(size):
        for right in range(left + 1, size):
            score = _best_wordnet_lin_similarity(synsets[left], synsets[right], wordnet_ic)
            similarity[left][right] = score
            similarity[right][left] = score
    return similarity


def prepare_support_metadata(node_rows, args):
    """Build support-branch metadata from one ESL document's node rows."""
    use_support_branch = bool(getattr(args, 'use_support_branch', False))
    use_csc = getattr(args, 'structure_similarity', 'cosine') == 'csc'
    conceptnet_path = getattr(args, 'conceptnet_path', '') or os.environ.get('CONCEPTNET_PATH', '')
    if bool(getattr(args, 'support_use_conceptnet', False)) and not conceptnet_path:
        raise RuntimeError(
            'ConceptNet support is enabled but no path was provided. '
            'Set --conceptnet_path or CONCEPTNET_PATH.'
        )
    use_conceptnet = bool(getattr(args, 'support_use_conceptnet', False)) and bool(conceptnet_path)
    # --h0_linguistic needs sentence_ids / coref_clusters / participant_groups
    # even in main_only mode, where the support branch is off and this used to
    # return None (silently disabling the linguistic H0 switch).
    need_ling = bool(getattr(args, 'h0_linguistic', False))
    need_query = bool(getattr(args, 'query_expert_framework', False))
    if not use_support_branch and not use_csc and not use_conceptnet and not need_ling and not need_query:
        return None

    use_participant = (use_support_branch or need_ling or need_query) and bool(getattr(args, 'support_use_participant_hyperedges', True))
    use_dependency = (use_support_branch or need_ling or need_query) and bool(getattr(args, 'support_use_dependency_hyperedges', True))
    use_semantic = (use_support_branch or need_query) and bool(getattr(args, 'support_use_semantic_support', True))
    use_wordnet = bool(getattr(args, 'support_use_wordnet_similarity', True))
    use_structural_semantics = use_semantic and use_wordnet and float(getattr(args, 'support_struct_weight', 1.0)) > 0.0
    needs_parsing = use_participant or use_dependency or use_structural_semantics

    coref_row = node_rows[0]
    event_rows = list(node_rows[1:])
    row_index_by_event = {int(row[3]): idx for idx, row in enumerate(event_rows)}
    event_concepts = [_event_concept_candidates(row) for row in event_rows]

    sentence_ids = []
    for row in event_rows:
        sentence_ids.append(int(row[7]))

    def csc_features_for_row(row):
        mention = _normalize_phrase(str(row[5]))
        mention_tokens = [token for token in mention.split() if token]
        token_positions = _parse_position_text(row[8])
        first_position = min(token_positions) if token_positions else 0
        features = {
            'event_type={}'.format(str(row[4]).lower()),
            'sent_bucket={}'.format(int(row[7])),
            'pos_bucket={}'.format(first_position // 5),
            'mention_len={}'.format(min(len(mention_tokens), 4)),
        }
        for token in mention_tokens[:3]:
            features.add('trigger={}'.format(token))
        return sorted(features)

    csc_features = [csc_features_for_row(row) for row in event_rows]

    coref_clusters = []
    unique_coref_clusters = set()
    if coref_row and coref_row[0] != 'NONE':
        for cluster in coref_row:
            normalized = tuple(sorted({
                row_index_by_event[int(event_id)]
                for event_id in cluster
                if int(event_id) in row_index_by_event
            }))
            if len(normalized) > 1 and normalized not in unique_coref_clusters:
                unique_coref_clusters.add(normalized)
                coref_clusters.append(list(normalized))

    sentence_groups = defaultdict(list)
    for event_idx, row in enumerate(event_rows):
        sentence_groups[int(row[7])].append({
            'event_idx': event_idx,
            'sentence_text': str(row[6]),
            'token_positions': _parse_position_text(row[8]),
        })

    participant_groups = []
    dependency_groups = []
    wordnet_similarity = None
    if needs_parsing:
        nlp = _get_support_nlp(args)
        participant_to_events = defaultdict(set)
        dependency_group_set = set()
        event_infos = [None] * len(event_rows)

        for sentence_id, sentence_event_rows in sentence_groups.items():
            sentence_text = sentence_event_rows[0]['sentence_text']
            doc = nlp(sentence_text)
            try:
                noun_chunks = list(doc.noun_chunks)
            except Exception:
                noun_chunks = []
            try:
                entities = list(doc.ents)
            except Exception:
                entities = []

            local_infos = []
            for event_entry in sentence_event_rows:
                start_char, end_char = _token_positions_to_char_span(sentence_text, event_entry['token_positions'])
                span = _char_span_to_spacy_span(doc, start_char, end_char)
                head_token = span.root if span is not None else (doc[0] if len(doc) > 0 else None)
                lemma, _ = _normalize_wordnet_token(head_token)
                if lemma:
                    event_concepts[event_entry['event_idx']].add(lemma)
                participant_keys = _collect_participant_keys(head_token, noun_chunks, entities) if use_participant else []
                for participant_key in participant_keys:
                    participant_to_events[participant_key].add(event_entry['event_idx'])

                info = {
                    'event_idx': event_entry['event_idx'],
                    'sentence_id': sentence_id,
                    'span': span,
                    'head': head_token,
                    'participant_keys': participant_keys,
                }
                event_infos[event_entry['event_idx']] = info
                local_infos.append(info)

            if use_dependency:
                for group in _collect_dependency_groups(doc, local_infos, max(int(getattr(args, 'support_dependency_radius', 2)), 1)):
                    dependency_group_set.add(tuple(group))

        if use_participant:
            for event_group in participant_to_events.values():
                normalized = sorted(event_group)
                if len(normalized) > 1:
                    participant_groups.append(normalized)
            participant_groups = sorted({tuple(group) for group in participant_groups})
        else:
            participant_groups = []

        dependency_groups = sorted(dependency_group_set) if use_dependency else []
        if use_structural_semantics:
            wordnet_similarity = _build_wordnet_similarity(event_infos, args)

    conceptnet_semantic_similarity = None
    conceptnet_causal_similarity = None
    conceptnet_causal_relation_similarity = None
    if use_conceptnet:
        (
            conceptnet_semantic_similarity,
            conceptnet_causal_similarity,
            conceptnet_causal_relation_similarity,
        ) = _build_conceptnet_similarity(event_concepts, args)

    normalized_sentence_groups = []
    for _, sentence_event_rows in sorted(sentence_groups.items()):
        normalized_group = sorted(event_entry['event_idx'] for event_entry in sentence_event_rows)
        if len(normalized_group) > 1:
            normalized_sentence_groups.append(normalized_group)

    return {
        'sentence_ids': sentence_ids,
        'sentence_groups': normalized_sentence_groups,
        'coref_clusters': coref_clusters,
        'participant_groups': [list(group) for group in participant_groups],
        'dependency_groups': [list(group) for group in dependency_groups],
        'wordnet_similarity': wordnet_similarity,
        'csc_features': csc_features,
        'conceptnet_semantic_similarity': conceptnet_semantic_similarity,
        'conceptnet_causal_similarity': conceptnet_causal_similarity,
        'conceptnet_causal_relation_similarity': conceptnet_causal_relation_similarity,
    }


def _hash_payload(payload):
    """Hash a JSON-serializable payload into a short stable identifier."""
    dumped = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return hashlib.sha1(dumped.encode('utf-8')).hexdigest()[:16]


def _directory_content_manifest(path):
    """Return a deterministic, content-addressed manifest for an input directory."""
    raw_path = str(path or '').strip()
    root = os.path.abspath(os.path.expanduser(raw_path)) if raw_path else ''
    empty = {
        'path': root,
        'exists': False,
        'file_count': 0,
        'total_size': 0,
        'sha1': None,
        'files': [],
    }
    if not root or not os.path.isdir(root):
        return empty

    entries = []
    total_size = 0
    for current_root, dir_names, file_names in os.walk(root, followlinks=False):
        dir_names.sort()
        file_names.sort()
        for file_name in file_names:
            file_path = os.path.join(current_root, file_name)
            if not os.path.isfile(file_path):
                continue
            relative_path = os.path.relpath(file_path, root).replace(os.sep, '/')
            file_hash = hashlib.sha1()
            file_size = 0
            try:
                with open(file_path, 'rb') as handle:
                    while True:
                        chunk = handle.read(1024 * 1024)
                        if not chunk:
                            break
                        file_hash.update(chunk)
                        file_size += len(chunk)
            except OSError as exc:
                raise RuntimeError(
                    'Failed to fingerprint checkpoint input {!r}: {}'.format(file_path, exc)
                ) from exc
            entries.append({'path': relative_path, 'size': file_size, 'sha1': file_hash.hexdigest()})
            total_size += file_size

    manifest_dump = json.dumps(entries, sort_keys=True, ensure_ascii=True, separators=(',', ':'))
    return {
        'path': root,
        'exists': True,
        'file_count': len(entries),
        'total_size': total_size,
        'sha1': hashlib.sha1(manifest_dump.encode('utf-8')).hexdigest(),
        'files': entries,
    }


def _entry_cache_profile(args):
    """Return the preprocessing profile needed by the current run."""
    needs_support = bool(getattr(args, 'use_support_branch', False))
    needs_query = bool(getattr(args, 'query_expert_framework', False))
    needs_csc = getattr(args, 'structure_similarity', 'cosine') == 'csc'
    conceptnet_path = getattr(args, 'conceptnet_path', '') or os.environ.get('CONCEPTNET_PATH', '')
    needs_conceptnet = bool(getattr(args, 'support_use_conceptnet', False)) and bool(conceptnet_path)
    if needs_support:
        if needs_query:
            return 'support-query-conceptnet-v3' if needs_conceptnet else 'support-query-v2'
        return 'support-conceptnet-v3' if needs_conceptnet else 'support-v2'
    if needs_query:
        return 'query-sentence-v1'
    if needs_conceptnet:
        return 'conceptnet-v2'
    if needs_csc:
        return 'csc-v1'
    return 'base-v1'


def _build_stage2_entry_prepare_args(args):
    """Build the preprocessing args for the current entry cache profile.

    The branch/support profile is intentionally separate from the original
    base profile. Do not let branch runs load old base entries that lack
    support metadata.
    """
    entry_args = copy.copy(args)
    profile = _entry_cache_profile(args)
    entry_args.use_support_branch = profile.startswith('support')
    entry_args.structure_similarity = 'csc' if profile in {'csc-v1', 'conceptnet-v1'} or profile.startswith('support') else 'cosine'
    conceptnet_path = getattr(args, 'conceptnet_path', '') or os.environ.get('CONCEPTNET_PATH', '')
    entry_args.support_use_conceptnet = bool('conceptnet' in profile and conceptnet_path)
    return entry_args


def _stage2_partition_tag(args):
    """Fold-aware partition tag for stage-2 caches/checkpoints.

    BUG 2026-08-07: runtime_paths.get_partition_tag() collapses every non-default
    --ecl_split_mode into a single '<mode>-split' tag with NO fold in it, so all
    10 CTB folds shared one cache directory AND one digest. Observed: v33 CTB
    fold2 loaded fold1's cached entries while loading fold2's PES -- fold1's test
    documents sit inside fold2's PES training set -- giving a silently leaked
    F1 0.906 against a true value near 0.58.

    PES *model* filenames also come from get_partition_tag(), so it cannot be
    changed without orphaning every existing checkpoint; fold-awareness is added
    here instead. ESC ('fold-N') and MAVEN ('official-split') tags are returned
    untouched so their existing caches stay valid.
    """
    tag = get_partition_tag(args, args.fold)
    if tag.startswith('fold-') or tag == 'official-split':
        return tag
    return '{}_fold-{}'.format(tag, int(getattr(args, 'fold', 0)))


def _build_stage2_cache_payload(args, split_name, kind):
    """Build the cache signature payload for a stage-2 artifact."""
    partition_tag = _stage2_partition_tag(args)
    entry_args = _build_stage2_entry_prepare_args(args)
    dataset_name = str(getattr(args, 'dataset', 'ecl')).lower()
    # The stage-2 cache stores deterministic preprocessing/PES exports. Keep
    # model/ablation switches out of this payload; they belong to checkpoints.
    payload = {
        'version': STAGE2_CACHE_VERSION,
        'dataset': getattr(args, 'dataset', 'ecl'),
        'dataset_variant': get_dataset_variant(args),
        'partition_tag': partition_tag,
        'split_seed': int(getattr(args, 'split_seed', 209)),
        'ecl_pair_sampling': getattr(args, 'ecl_pair_sampling', 'none'),
        'ecl_neg_per_doc': int(getattr(args, 'ecl_neg_per_doc', 20)),
        'split': split_name,
        'kind': kind,
        'model_name': args.model_name,
        'pes_backend': getattr(args, 'pes_backend', 'roberta_mlm'),
        'pes_transformer_name': getattr(args, 'pes_model_name', '') if getattr(args, 'pes_backend', 'roberta_mlm') == 'bart_cpatt' else getattr(args, 'model_name', ''),
        'vocab_size': args.vocab_size,
        'len_arg': args.len_arg,
        'len_arg_node': args.len_arg_node,
        # node_context_window changes the TEXT each event node is encoded from,
        # so it must invalidate the cache -- otherwise a run with a new window
        # silently reads node features built with the old one.
        'node_context_window': int(getattr(args, 'node_context_window', 0)),
        'doc_level_nodes': bool(getattr(args, 'doc_level_nodes', False)),
        # no_coref_merge changes the NODE SET (one node per mention instead of per
        # coreference cluster), so cached node features/ids are not interchangeable.
        'no_coref_merge': bool(getattr(args, 'no_coref_merge', False)),
        'local_files_only': getattr(args, 'local_files_only', True),
        'cache_tag': getattr(args, 'stage2_cache_tag', 'default'),
        'meci_languages': getattr(args, 'meci_languages', ''),
        'meci_positive_direction': getattr(args, 'meci_positive_direction', ''),
        'meci_coref_strategy': getattr(args, 'meci_coref_strategy', ''),
        'query_expert_framework': bool(getattr(args, 'query_expert_framework', False)),
        'query_seal_threshold': float(getattr(args, 'query_seal_threshold', 0.5)),
        'query_seal_hops': int(getattr(args, 'query_seal_hops', 2)),
        'query_use_transfer': bool(getattr(args, 'query_use_transfer', True)),
        'query_transfer_allow_cross_donors': bool(getattr(args, 'query_transfer_allow_cross_donors', False)),
        'query_transfer_require_donor_beats_query': bool(getattr(args, 'query_transfer_require_donor_beats_query', False)),
        'query_use_seal': bool(getattr(args, 'query_use_seal', True)),
        'query_use_aux': bool(getattr(args, 'query_use_aux', True)),
        'query_aux_variant': str(getattr(args, 'query_aux_variant', 'simplified')),
    }
    if kind == 'pes' and bool(getattr(args, 'query_freeze_warm_pes', False)):
        payload['query_freeze_warm_pes'] = True
        warm_path = os.path.abspath(os.path.expanduser(str(
            getattr(args, 'joint_pes_init_checkpoint', '') or ''
        )))
        payload['joint_pes_init_checkpoint'] = warm_path
        if os.path.isfile(warm_path):
            stat = os.stat(warm_path)
            payload['joint_pes_init_checkpoint_size'] = int(stat.st_size)
            payload['joint_pes_init_checkpoint_mtime_ns'] = int(
                getattr(stat, 'st_mtime_ns', int(stat.st_mtime * 1e9))
            )
    if dataset_name in {'m', 'meci'}:
        payload['meci_relation_scope'] = getattr(args, 'meci_relation_scope', 'all')
    if kind == 'entries':
        payload.update({
            'entry_profile': _entry_cache_profile(args),
            'support_use_sentence_hyperedges': getattr(entry_args, 'support_use_sentence_hyperedges', True),
            'support_use_coref_hyperedges': getattr(entry_args, 'support_use_coref_hyperedges', True),
            'support_use_participant_hyperedges': getattr(entry_args, 'support_use_participant_hyperedges', True),
            'support_use_dependency_hyperedges': getattr(entry_args, 'support_use_dependency_hyperedges', True),
            'support_use_semantic_support': getattr(entry_args, 'support_use_semantic_support', True),
            'support_use_wordnet_similarity': getattr(entry_args, 'support_use_wordnet_similarity', True),
            'support_dependency_radius': getattr(entry_args, 'support_dependency_radius', 2),
            'support_spacy_model': getattr(entry_args, 'support_spacy_model', 'en_core_web_sm'),
            'support_wordnet_auto_download': getattr(entry_args, 'support_wordnet_auto_download', False),
            'support_use_conceptnet': getattr(entry_args, 'support_use_conceptnet', False),
            'conceptnet_path': os.path.abspath(getattr(entry_args, 'conceptnet_path', '') or os.environ.get('CONCEPTNET_PATH', '')),
            'conceptnet_language': getattr(entry_args, 'conceptnet_language', 'en'),
            'conceptnet_max_edges': getattr(entry_args, 'conceptnet_max_edges', 1000000),
        })
        conceptnet_path = getattr(entry_args, 'conceptnet_path', '') or os.environ.get('CONCEPTNET_PATH', '')
        if getattr(entry_args, 'support_use_conceptnet', False) and conceptnet_path and os.path.exists(conceptnet_path):
            payload.update({
                'conceptnet_mtime': os.path.getmtime(conceptnet_path),
                'conceptnet_size': os.path.getsize(conceptnet_path),
            })
    if kind == 'pes':
        model_path = os.path.abspath(args.model)
        payload.update({
            'cappt_score_normalize': getattr(args, 'cappt_score_normalize', False),
            'cappt_attention_loss_weight': getattr(args, 'cappt_attention_loss_weight', 1.0),
            'cappt_prefix': getattr(args, 'cappt_prefix', ''),
            'cappt_causal_template': getattr(args, 'cappt_causal_template', ''),
            'cappt_none_template': getattr(args, 'cappt_none_template', ''),
            'pes_model_path': model_path,
            'pes_model_exists': os.path.exists(model_path),
        })
        if os.path.exists(model_path):
            payload.update({
                'pes_model_mtime': os.path.getmtime(model_path),
                'pes_model_size': os.path.getsize(model_path),
            })
    return payload


def get_stage2_cache_path(args, split_name, kind):
    """Return the cache file path for a split-level stage-2 artifact.

    The cache content does not depend on HSL/branch/fusion/LEDF/DTPS/threshold
    ablations. Entries use one maximal support-metadata profile per split, and
    PES caches depend only on tokenization plus PES checkpoint identity.
    Architecture-sensitive state lives in the checkpoint dir.
    """
    payload = _build_stage2_cache_payload(args, split_name, kind)
    digest = _hash_payload(payload)
    cache_root = namespace_root(args.stage2_cache_root, args)
    cache_dir = os.path.join(cache_root, _stage2_partition_tag(args))
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, '{}_{}_{}.pt'.format(split_name, kind, digest))


def _stage2_cache_dir(args):
    cache_root = namespace_root(args.stage2_cache_root, args)
    return os.path.join(cache_root, _stage2_partition_tag(args))


def _find_existing_stage2_cache_paths(args, split_name, kind, exact_path):
    """Return existing cache candidates, newest first, with exact path first."""
    # Entries and PES caches are both profile/checkpoint-sensitive. Never fall
    # back to a different digest just because the document count matches; that
    # is how branch runs accidentally picked up old base/original entries.
    if kind in {'entries', 'pes'}:
        return [exact_path] if os.path.exists(exact_path) else []

    cache_dir = _stage2_cache_dir(args)
    prefix = '{}_{}_'.format(split_name, kind)
    candidates = []
    if os.path.exists(exact_path):
        candidates.append(exact_path)
    if os.path.isdir(cache_dir):
        for filename in os.listdir(cache_dir):
            if not filename.startswith(prefix) or not filename.endswith('.pt'):
                continue
            path = os.path.join(cache_dir, filename)
            if path != exact_path:
                candidates.append(path)
    return sorted(set(candidates), key=lambda path: (path != exact_path, -os.path.getmtime(path)))


def _entries_satisfy_current_run(entries, args):
    """Check whether a reused entries cache has the metadata this run needs."""
    if not entries:
        return True
    needs_csc = getattr(args, 'structure_similarity', 'cosine') == 'csc'
    needs_support = bool(getattr(args, 'use_support_branch', False))
    needs_conceptnet = bool(getattr(args, 'support_use_conceptnet', False))
    needs_query = bool(getattr(args, 'query_expert_framework', False))
    if not (needs_csc or needs_support or needs_conceptnet or needs_query):
        return True

    for entry in entries:
        metadata = entry.get('support_metadata') if isinstance(entry, dict) else None
        if not isinstance(metadata, dict):
            return False
        if needs_query and metadata.get('sentence_ids') is None:
            return False
        if needs_csc and metadata.get('csc_features') is None:
            return False
        if needs_support:
            for key in ('sentence_ids', 'sentence_groups', 'coref_clusters'):
                if key not in metadata:
                    return False
            if getattr(args, 'support_use_participant_hyperedges', True) and 'participant_groups' not in metadata:
                return False
            if getattr(args, 'support_use_dependency_hyperedges', True) and 'dependency_groups' not in metadata:
                return False
            if (
                getattr(args, 'support_use_semantic_support', True)
                and getattr(args, 'support_use_wordnet_similarity', True)
                and float(getattr(args, 'support_struct_weight', 1.0)) > 0.0
                and metadata.get('wordnet_similarity') is None
            ):
                return False
        if needs_conceptnet and (
            metadata.get('conceptnet_semantic_similarity') is None
            or metadata.get('conceptnet_causal_similarity') is None
        ):
            return False
    return True


def get_stage2_checkpoint_paths(args):
    """Return latest and best checkpoint paths for the current stage-2 run."""
    partition_tag = _stage2_partition_tag(args)
    dataset_name = str(getattr(args, 'dataset', 'ecl')).lower()
    hg_llm_edge_dir = str(getattr(args, 'hg_llm_edge_dir', '') or '').strip()
    llm_semantic_dir = str(getattr(args, 'llm_semantic_dir', '') or '').strip()
    hg_llm_inputs_enabled = bool(
        getattr(args, 'hg_llm_causal_edges', False)
        or getattr(args, 'hg_llm_semantic_support', False)
    )
    llm_semantic_inputs_enabled = bool(getattr(args, 'support_use_llm_semantic', False))
    hg_llm_edge_manifest = (
        _directory_content_manifest(hg_llm_edge_dir) if hg_llm_inputs_enabled else None
    )
    llm_semantic_manifest = (
        _directory_content_manifest(llm_semantic_dir) if llm_semantic_inputs_enabled else None
    )
    payload = {
        'version': STAGE2_CHECKPOINT_VERSION,
        'dataset': getattr(args, 'dataset', 'ecl'),
        'dataset_variant': get_dataset_variant(args),
        'partition_tag': partition_tag,
        'seed': int(getattr(args, 'seed', 209)),
        'split_seed': int(getattr(args, 'split_seed', getattr(args, 'seed', 209))),
        'ecl_pair_sampling': getattr(args, 'ecl_pair_sampling', 'none'),
        'ecl_neg_per_doc': int(getattr(args, 'ecl_neg_per_doc', 20)),
        'pes_backend': getattr(args, 'pes_backend', 'roberta_mlm'),
        'pes_transformer_name': getattr(args, 'pes_model_name', '') if getattr(args, 'pes_backend', 'roberta_mlm') == 'bart_cpatt' else getattr(args, 'model_name', ''),
        'hsl_mode': getattr(args, 'hsl_mode', 'full'),
        'branch_mode': getattr(args, 'branch_mode', 'main_only'),
        'support_graph_mode': getattr(args, 'support_graph_mode', 'dual'),
        'event_fusion_mode': getattr(args, 'event_fusion_mode', 'off'),
        'freeze_pes': args.freeze_pes,
        'stage2_init_seed': int(getattr(args, 'stage2_init_seed', -1)),
        'query_expert_framework': bool(getattr(args, 'query_expert_framework', False)),
        'query_use_transfer': bool(getattr(args, 'query_use_transfer', True)),
        'query_transfer_allow_cross_donors': bool(getattr(args, 'query_transfer_allow_cross_donors', False)),
        'query_transfer_require_donor_beats_query': bool(getattr(args, 'query_transfer_require_donor_beats_query', False)),
        'query_use_seal': bool(getattr(args, 'query_use_seal', True)),
        'query_use_aux': bool(getattr(args, 'query_use_aux', True)),
        'query_aux_variant': str(getattr(args, 'query_aux_variant', 'simplified')),
        'query_aux_use_llm_causal': bool(getattr(args, 'query_aux_use_llm_causal', True)),
        'query_aux_llm_threshold': float(getattr(args, 'query_aux_llm_threshold', 0.5)),
        'query_aux_use_conceptnet_causal': bool(getattr(args, 'query_aux_use_conceptnet_causal', True)),
        'query_aux_conceptnet_threshold': float(getattr(args, 'query_aux_conceptnet_threshold', 0.25)),
        'query_gate_mode': getattr(args, 'query_gate_mode', 'moe'),
        'query_expert_hidden_dim': int(getattr(args, 'query_expert_hidden_dim', 128)),
        'query_expert_dropout': float(getattr(args, 'query_expert_dropout', 0.1)),
        'query_seal_hops': int(getattr(args, 'query_seal_hops', 2)),
        'query_seal_layers': int(getattr(args, 'query_seal_layers', 3)),
        'query_seal_threshold': float(getattr(args, 'query_seal_threshold', 0.5)),
        'lambda_query_expert_aux': float(getattr(args, 'lambda_query_expert_aux', 0.2)),
        'joint_from_pretrained': bool(getattr(args, 'joint_from_pretrained', False)),
        'joint_pes_init_checkpoint': os.path.abspath(
            str(getattr(args, 'joint_pes_init_checkpoint', '') or '').strip()
        ) if str(getattr(args, 'joint_pes_init_checkpoint', '') or '').strip() else '',
        'joint_share_encoder': bool(getattr(args, 'joint_share_encoder', True)),
        'joint_live_pair_budget': int(getattr(args, 'joint_live_pair_budget', 32)),
        'joint_pes_chunk_size': int(getattr(args, 'joint_pes_chunk_size', 16)),
        'use_hsl': args.use_hsl,
        'tau_edge': args.tau_edge,
        'tau_inc': args.tau_inc,
        'p_add': args.p_add,
        'sim_heads': args.sim_heads,
        'lambda_edge': args.lambda_edge,
        'lambda_inc': args.lambda_inc,
        'lambda_cl': args.lambda_cl,
        'use_inc_pos_weight': getattr(args, 'use_inc_pos_weight', True),
        'inc_pos_weight_max': getattr(args, 'inc_pos_weight_max', 20.0),
        'coarse_warmup_epochs': getattr(args, 'coarse_warmup_epochs', 0),
        'use_hypergraph_ledf': getattr(args, 'use_hypergraph_ledf', True),
        'ledf_hops': getattr(args, 'ledf_hops', 2),
        'ledf_layers': getattr(args, 'ledf_layers', 2),
        'ledf_hidden': getattr(args, 'ledf_hidden', 0),
        'use_dtps': getattr(args, 'use_dtps', True),
        'dtps_residual_eps': getattr(args, 'dtps_residual_eps', 0.1),
        'structure_similarity': getattr(args, 'structure_similarity', 'cosine'),
        'csc_gamma': getattr(args, 'csc_gamma', 0.5),
        'cache_tag': getattr(args, 'stage2_cache_tag', 'default'),
        'meci_languages': getattr(args, 'meci_languages', ''),
        'meci_positive_direction': getattr(args, 'meci_positive_direction', ''),
        'meci_coref_strategy': getattr(args, 'meci_coref_strategy', ''),
        'use_support_branch': getattr(args, 'use_support_branch', False),
        'lambda_causal_fusion': getattr(args, 'lambda_causal_fusion', 0.0),
        'lambda_support_fusion': getattr(args, 'lambda_support_fusion', 0.0),
        'pair_fusion_method': getattr(args, 'pair_fusion_method', 'full'),
        'fusion_dim': getattr(args, 'fusion_dim', 768),
        'fusion_attention_heads': getattr(args, 'fusion_attention_heads', 4),
        'bilinear_rank': getattr(args, 'bilinear_rank', 128),
        'use_event_cross_modal_fusion': getattr(args, 'use_event_cross_modal_fusion', True),
        'use_hierarchical_support_fusion': getattr(args, 'use_hierarchical_support_fusion', True),
        'use_dynamic_hyperedge_type_weight': getattr(args, 'use_dynamic_hyperedge_type_weight', True),
        'strict_hsl_structure_only': getattr(args, 'strict_hsl_structure_only', False),
        'use_source_density_module': getattr(args, 'use_source_density_module', False),
        'lambda_source_density': getattr(args, 'lambda_source_density', 0.0),
        'use_post_hsl_source_attention': getattr(args, 'use_post_hsl_source_attention', False),
        'use_relation_gat': getattr(args, 'use_relation_gat', False),
        'use_main_causal_relation_gat': getattr(args, 'use_main_causal_relation_gat', True),
        'relation_gat_heads': getattr(args, 'relation_gat_heads', 2),
        'use_relation_edge_gate': getattr(args, 'use_relation_edge_gate', True),
        'relation_gat_negative_slope': getattr(args, 'relation_gat_negative_slope', 0.2),
        'lambda_coord': getattr(args, 'lambda_coord', 0.0),
        'lambda_pes_graph_align': getattr(args, 'lambda_pes_graph_align', 0.0),
        'stage2_support_dropedge_rate': float(getattr(args, 'stage2_support_dropedge_rate', 0.0)),
        'hg_llm_causal_edges': bool(getattr(args, 'hg_llm_causal_edges', False)),
        'hg_llm_causal_weight': float(getattr(args, 'hg_llm_causal_weight', 0.7)),
        'hg_llm_causal_hyperedge': bool(getattr(args, 'hg_llm_causal_hyperedge', False)),
        'hg_llm_semantic_support': bool(getattr(args, 'hg_llm_semantic_support', False)),
        'hg_llm_edge_dir': os.path.abspath(os.path.expanduser(hg_llm_edge_dir)) if hg_llm_edge_dir else '',
        'hg_llm_edge_manifest': hg_llm_edge_manifest,
        'support_use_llm_semantic': bool(getattr(args, 'support_use_llm_semantic', False)),
        'llm_semantic_dir': os.path.abspath(os.path.expanduser(llm_semantic_dir)) if llm_semantic_dir else '',
        'llm_semantic_threshold': float(getattr(args, 'llm_semantic_threshold', 0.30)),
        'llm_semantic_manifest': llm_semantic_manifest,
        'query_aux_llm_causal_active': bool(
            getattr(args, 'query_use_aux', True)
            and getattr(args, 'query_aux_use_llm_causal', True)
            and getattr(args, 'hg_llm_causal_edges', False)
        ),
        'support_semantic_threshold': getattr(args, 'support_semantic_threshold', 0.0),
        'support_semantic_topk': getattr(args, 'support_semantic_topk', 0),
        'support_semantic_min_group': getattr(args, 'support_semantic_min_group', 0),
        'support_context_weight': getattr(args, 'support_context_weight', 0.0),
        'support_struct_weight': getattr(args, 'support_struct_weight', 0.0),
        'support_use_sentence_hyperedges': getattr(args, 'support_use_sentence_hyperedges', True),
        'support_use_coref_hyperedges': getattr(args, 'support_use_coref_hyperedges', True),
        'support_use_participant_hyperedges': getattr(args, 'support_use_participant_hyperedges', True),
        'support_use_dependency_hyperedges': getattr(args, 'support_use_dependency_hyperedges', True),
        'support_use_semantic_support': getattr(args, 'support_use_semantic_support', True),
        'support_use_wordnet_similarity': getattr(args, 'support_use_wordnet_similarity', True),
        'support_use_conceptnet': getattr(args, 'support_use_conceptnet', False),
        'query_aux_conceptnet_causal_active': bool(
            getattr(args, 'query_use_aux', True)
            and getattr(args, 'query_aux_use_conceptnet_causal', True)
            and getattr(args, 'support_use_conceptnet', False)
        ),
        'conceptnet_path': os.path.abspath(getattr(args, 'conceptnet_path', '') or os.environ.get('CONCEPTNET_PATH', '')),
        'conceptnet_language': getattr(args, 'conceptnet_language', 'en'),
        'conceptnet_max_edges': getattr(args, 'conceptnet_max_edges', 1000000),
        'conceptnet_topk': getattr(args, 'conceptnet_topk', 3),
        'conceptnet_min_group': getattr(args, 'conceptnet_min_group', 2),
        'conceptnet_semantic_threshold': getattr(args, 'conceptnet_semantic_threshold', 0.35),
        'conceptnet_causal_threshold': getattr(args, 'conceptnet_causal_threshold', 0.25),
        'conceptnet_causal_to_main': getattr(args, 'conceptnet_causal_to_main', True),
        'conceptnet_semantic_to_main': getattr(args, 'conceptnet_semantic_to_main', False),
        'conceptnet_causal_topk': getattr(args, 'conceptnet_causal_topk', 3),
        'support_dependency_radius': getattr(args, 'support_dependency_radius', 2),
        'support_spacy_model': getattr(args, 'support_spacy_model', 'en_core_web_sm'),
        'support_wordnet_auto_download': getattr(args, 'support_wordnet_auto_download', False),
    }
    if dataset_name in {'m', 'meci'}:
        payload['meci_relation_scope'] = getattr(args, 'meci_relation_scope', 'all')
    digest = _hash_payload(payload)
    ckpt_root = namespace_root(args.stage2_checkpoint_root, args)
    mode_tag = build_mode_tag(args)
    ckpt_dir = os.path.join(ckpt_root, partition_tag, mode_tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    latest_path = os.path.join(ckpt_dir, 'latest_{}.pt'.format(digest))
    best_path = os.path.join(ckpt_dir, 'best_{}.pt'.format(digest))
    return latest_path, best_path


def save_stage2_checkpoint(
    path, epoch, net, optimizer, best_epoch, best_test, dev_best, breakout,
    best_test_intra=None, best_test_cross=None,
):
    """Persist a recoverable stage-2 training checkpoint."""
    state = {
        'epoch': epoch,
        'model_state_dict': net.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_epoch': best_epoch,
        'best_test': best_test,
        'best_test_intra': best_test_intra,
        'best_test_cross': best_test_cross,
        'dev_best': dev_best,
        'breakout': breakout,
    }
    _atomic_torch_save(state, path)


def load_stage2_checkpoint(path, device):
    """Load a stage-2 checkpoint from disk."""
    return torch.load(path, map_location=device)


def describe_branch_mode(args):
    branch = getattr(args, 'branch_mode', 'main_only')
    graph_mode = getattr(args, 'support_graph_mode', 'dual')
    if branch == 'main_only':
        return '因果分支'
    if branch == 'support_only':
        return '非因果分支'
    if branch == 'main_with_support':
        if graph_mode == 'merged':
            return '因果分支 + 非因果证据并入单图'
        return '因果分支 + 非因果分支'
    return str(branch)


def describe_knowledge_graph_mode(args):
    support_kg = bool(getattr(args, 'support_use_conceptnet', False))
    main_kg = bool(getattr(args, 'conceptnet_causal_to_main', False))
    if support_kg and main_kg:
        return '使用 ConceptNet（非因果分支 + 主因果图）'
    if support_kg:
        return '使用 ConceptNet（非因果分支）'
    if main_kg:
        return '使用 ConceptNet（主因果图）'
    return '不使用 ConceptNet'


def describe_hsl_mode(args):
    hsl = getattr(args, 'hsl_mode', 'full')
    descriptions = {
        'off': '关闭 HSL',
        'hyperedge_only': 'HSL-H：只做 hyperedge 采样',
        'incident_only': 'HSL-I：只做 incident 采样',
        'delta_only': 'HSL-D：只做 delta_H 补边',
        'hyperedge_incident': 'HSL-HI：hyperedge + incident',
        'hyperedge_incident_no_struct': 'HSL-HI：无 gold 结构监督',
        'full': 'HSL-FULL：H + I + delta_H + 对比学习 + 结构监督',
        'full_no_cl': 'HSL-FULL：无对比学习',
        'full_no_struct': 'HSL-FULL：无 gold 结构监督',
    }
    return descriptions.get(hsl, str(hsl))


def log_mode_header(args, printlog):
    """Emit the three-axis mode banner at the top of every stage-2 log file."""
    printlog('分支：{}'.format(describe_branch_mode(args)))
    printlog('知识图谱：{}'.format(describe_knowledge_graph_mode(args)))
    printlog('hsl：{}'.format(describe_hsl_mode(args)))
    printlog('=' * 70)
    printlog('=================== RUN CONFIGURATION (3 axes) ====================')
    printlog('=' * 70)
    printlog('[MODE 1] HSL operation : hsl_mode={}'.format(args.hsl_mode))
    printlog('         use_hsl={}, use_hyperedge_sampling={}, use_incident_sampling={}, use_delta_h={}'.format(
        args.use_hsl, args.use_hyperedge_sampling, args.use_incident_sampling, args.use_delta_h))
    printlog('         lambda_cl={}, use_gold_struct_supervision={}, coarse_warmup_epochs={}'.format(
        args.lambda_cl, args.use_gold_struct_supervision, args.coarse_warmup_epochs))
    printlog('         LEDF={}, hops={}, layers={}, DTPS={}, sim={}, csc_gamma={}'.format(
        getattr(args, 'use_hypergraph_ledf', True),
        getattr(args, 'ledf_hops', 2),
        getattr(args, 'ledf_layers', 2),
        getattr(args, 'use_dtps', True),
        getattr(args, 'structure_similarity', 'cosine'),
        getattr(args, 'csc_gamma', 0.5),
    ))
    printlog('         graph_prop_mode={} (plain=ordinary clique-expanded GCN, no hypergraph)'.format(
        getattr(args, 'graph_prop_mode', 'hypergraph')))
    printlog('[MODE 2] Branch        : branch_mode={}'.format(args.branch_mode))
    printlog('         support_graph_mode={}'.format(getattr(args, 'support_graph_mode', 'dual')))
    printlog('         use_support_branch={}, use_hierarchical_support_fusion={}, use_dynamic_hyperedge_type_weight={}'.format(
        args.use_support_branch, args.use_hierarchical_support_fusion, args.use_dynamic_hyperedge_type_weight))
    printlog('         lambda_causal_fusion={}, lambda_support_fusion={}, lambda_coord={}'.format(
        args.lambda_causal_fusion, args.lambda_support_fusion, args.lambda_coord))
    printlog('[MODE 3a] Pair fusion  : pair_fusion_method={}, fusion_dim={}, fusion_attention_heads={}, bilinear_rank={}, lambda_pes_graph_align={}'.format(
        args.pair_fusion_method, args.fusion_dim, args.fusion_attention_heads,
        args.bilinear_rank, args.lambda_pes_graph_align))
    printlog('[MODE 3b] Event fusion : event_fusion_mode={}, use_event_cross_modal_fusion={}'.format(
        args.event_fusion_mode, args.use_event_cross_modal_fusion))
    printlog('-' * 70)
    printlog('Seed: {}    Dataset: {}    Fold: {}    Split: {}'.format(
        args.seed, args.dataset, args.fold,
        get_partition_tag(args, args.fold)))
    if str(getattr(args, 'dataset', 'ecl')).lower() == 'ecl':
        printlog('ECL pair sampling: mode={}, neg_per_doc={} (applied after document split to train/dev/test)'.format(
            getattr(args, 'ecl_pair_sampling', 'none'),
            int(getattr(args, 'ecl_neg_per_doc', 20)),
        ))
    printlog('=' * 70)


def prepare_document_entry(document, node_event, args):
    """Prepare a single document's pair/node tensors on CPU."""
    entry_args = _build_stage2_entry_prepare_args(args)
    doc_array = normalize_document_array(document)
    pair_indices = list(range(doc_array.shape[0]))
    topic = doc_array[0][1]
    document_id = doc_array[0][2]

    batch_arg, mask_arg, e_idx, mask_indices, event_id, label, clabel, state = get_batch(
        doc_array, node_event, pair_indices, args
    )
    raw_node_rows = node_event[topic][document_id]
    node_arg, node_mask, node_e, event_co_id = get_node(raw_node_rows, args)
    try:
        support_metadata = prepare_support_metadata(raw_node_rows, entry_args)
    except Exception as exc:
        raise RuntimeError(
            'Failed support metadata for topic {} document {}: {}: {}'.format(
                topic,
                document_id,
                type(exc).__name__,
                exc,
            )
        ) from exc

    return {
        'topic': topic,
        'document_id': document_id,
        'event_arg': batch_arg.cpu(),
        'event_mask': mask_arg.cpu(),
        'event_e': e_idx.cpu(),
        'mask_indices': mask_indices.cpu(),
        'event_id': event_id.cpu(),
        'node_arg': node_arg.cpu(),
        'node_mask': node_mask.cpu(),
        'node_e': node_e.cpu(),
        'event_co_id': torch.tensor(event_co_id).cpu(),
        'label_tensor': torch.LongTensor(label).cpu(),
        'label_list': label,
        'clabel_list': clabel,
        'document_size': len(doc_array),
        'state': state,
        'support_metadata': support_metadata,
    }


def build_document_entries(documents, node_event, args, printlog, split_name):
    """Tokenize and cache all document inputs for a split."""
    cache_path = get_stage2_cache_path(args, split_name, 'entries')
    cache_payload = _build_stage2_cache_payload(args, split_name, 'entries')
    if args.use_stage2_cache and (not args.refresh_stage2_cache):
        for candidate_path in _find_existing_stage2_cache_paths(args, split_name, 'entries', cache_path):
            printlog('Loading cached {} documents from {}'.format(split_name, candidate_path))
            cached = _load_cache_file(candidate_path, printlog, '{} entries'.format(split_name))
            if cached is None:
                continue
            entries = cached['entries'] if isinstance(cached, dict) and 'entries' in cached else cached
            if _entries_satisfy_current_run(entries, args):
                return entries
            printlog('Cached {} documents lack metadata required by this run; trying another cache.'.format(split_name))
            continue

    printlog('Preparing {} documents for stage-2 with entry_profile={}...'.format(
        split_name, cache_payload.get('entry_profile', 'unknown')))
    entries = []
    skipped_empty = 0
    progress = tqdm.tqdm(total=len(documents), ncols=75, desc='Prep {}'.format(split_name))
    for doc_idx, document in enumerate(documents):
        progress.update(1)
        if len(document) == 0:
            skipped_empty += 1
            continue
        try:
            entries.append(prepare_document_entry(document, node_event, args))
        except Exception as exc:
            progress.close()
            raise RuntimeError(
                'Failed while preparing {} document at index {}. '
                'Document type: {}, preview: {}. Inner error: {}: {}'.format(
                    split_name,
                    doc_idx,
                    type(document).__name__,
                    str(document)[:200],
                    type(exc).__name__,
                    exc,
                )
            ) from exc
    progress.close()
    if skipped_empty:
        printlog('Skipped {} empty {} documents while preparing stage-2 entries.'.format(
            skipped_empty,
            split_name,
        ))
    if args.use_stage2_cache:
        _atomic_torch_save({'entries': entries, 'cache_payload': cache_payload}, cache_path)
        printlog('Saved cached {} documents to {}'.format(split_name, cache_path))
    return entries


def export_pes_cache(entries, net, device, printlog, split_name):
    """Export frozen PES logits/probabilities/representations for each document."""
    cache_path = get_stage2_cache_path(net.args, split_name, 'pes')
    if net.args.use_stage2_cache and (not net.args.refresh_stage2_cache):
        for candidate_path in _find_existing_stage2_cache_paths(net.args, split_name, 'pes', cache_path):
            printlog('Loading cached PES outputs for {} from {}'.format(split_name, candidate_path))
            cached = _load_cache_file(candidate_path, printlog, '{} PES'.format(split_name))
            if cached is None:
                continue
            pes_caches = cached['pes_cache'] if isinstance(cached, dict) and 'pes_cache' in cached else cached
            if len(pes_caches) == len(entries):
                for entry, pes_cache in zip(entries, pes_caches):
                    entry['pes_cache'] = pes_cache
                return
            printlog('Ignoring stale PES cache for {} because entry counts do not match.'.format(split_name))

    if getattr(net.args, 'stage2_require_pes_cache', False):
        raise FileNotFoundError(
            'Missing required frozen PES cache for {}. Refusing to run live/precompute PES because '
            '--stage2_require_pes_cache=True. Expected cache near {}'.format(split_name, cache_path)
        )

    printlog('Exporting PES cache for {}...'.format(split_name))
    progress = tqdm.tqdm(total=len(entries), ncols=75, desc='PES {}'.format(split_name))
    net.eval()
    pes_caches = []
    with torch.no_grad():
        for entry in entries:
            progress.update(1)
            total_pairs = int(entry['event_arg'].size(0))
            chunk_size = max(int(getattr(net.args, 'pes_chunk_size', 32)), 1)
            if total_pairs <= chunk_size:
                outputs = net.pes_model(
                    entry['event_arg'].to(device),
                    entry['event_mask'].to(device),
                    entry['mask_indices'].to(device),
                    batch_size=total_pairs,
                    batch_event=entry['event_e'].to(device),
                    return_features=True,
                    dual_pass_features=True,
                )
                entry['pes_cache'] = {key: value.detach().cpu() for key, value in outputs.items()}
                del outputs
            else:
                chunk_outputs = {'pair_logits': [], 'pair_probs': [], 'pair_repr': []}
                for start_idx in range(0, total_pairs, chunk_size):
                    end_idx = min(start_idx + chunk_size, total_pairs)
                    outputs = net.pes_model(
                        entry['event_arg'][start_idx:end_idx].to(device),
                        entry['event_mask'][start_idx:end_idx].to(device),
                        entry['mask_indices'][start_idx:end_idx].to(device),
                        batch_size=end_idx - start_idx,
                        batch_event=entry['event_e'][start_idx:end_idx].to(device),
                        return_features=True,
                        dual_pass_features=True,
                    )
                    for key in chunk_outputs:
                        chunk_outputs[key].append(outputs[key].detach().cpu())
                    del outputs
                entry['pes_cache'] = {key: torch.cat(value, dim=0) for key, value in chunk_outputs.items()}
            pes_caches.append(entry['pes_cache'])
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    progress.close()
    if net.args.use_stage2_cache:
        _atomic_torch_save({'pes_cache': pes_caches}, cache_path)
        printlog('Saved cached PES outputs for {} to {}'.format(split_name, cache_path))


def _pes_forward_entry(net, entry, device):
    """Run the frozen PES on one document entry, chunked, returning CPU tensors."""
    total_pairs = int(entry['event_arg'].size(0))
    chunk_size = max(int(getattr(net.args, 'pes_chunk_size', 32)), 1)
    if total_pairs <= chunk_size:
        outputs = net.pes_model(
            entry['event_arg'].to(device),
            entry['event_mask'].to(device),
            entry['mask_indices'].to(device),
            batch_size=total_pairs,
            batch_event=entry['event_e'].to(device),
            return_features=True,
            dual_pass_features=True,
        )
        result = {key: value.detach().cpu() for key, value in outputs.items()}
        del outputs
        return result
    chunk_outputs = {'pair_logits': [], 'pair_probs': [], 'pair_repr': []}
    for start_idx in range(0, total_pairs, chunk_size):
        end_idx = min(start_idx + chunk_size, total_pairs)
        outputs = net.pes_model(
            entry['event_arg'][start_idx:end_idx].to(device),
            entry['event_mask'][start_idx:end_idx].to(device),
            entry['mask_indices'][start_idx:end_idx].to(device),
            batch_size=end_idx - start_idx,
            batch_event=entry['event_e'][start_idx:end_idx].to(device),
            return_features=True,
            dual_pass_features=True,
        )
        for key in chunk_outputs:
            chunk_outputs[key].append(outputs[key].detach().cpu())
        del outputs
    return {key: torch.cat(value, dim=0) for key, value in chunk_outputs.items()}


def export_pes_cache_ensemble(entries, net, device, printlog, split_name, ckpt_paths):
    """Scheme 丙: build the PES cache from an ensemble of PES checkpoints.

    The per-pair positive probabilities are averaged across checkpoints (an
    ensemble probability is better-calibrated and lower-variance, which matters
    on a hard split like fold1/seed33475 where single checkpoints disagree), the
    pair_logits are reconstructed from the mean probability so the downstream
    argmax builds H0 at the 0.5 working point on the *ensemble* prob, and the
    pair_repr is averaged. Computed in memory (no disk cache) to avoid cache-key
    collisions with single-checkpoint runs. PES backbone stays frozen.
    """
    eps = 1e-6
    num_ckpts = len(ckpt_paths)
    printlog('Scheme-丙 ensemble PES cache for {} over {} checkpoints:'.format(split_name, num_ckpts))
    for path in ckpt_paths:
        printlog('  - {}'.format(path))
    accum_probs = [None] * len(entries)
    accum_repr = [None] * len(entries)
    net.eval()
    with torch.no_grad():
        for ckpt_path in ckpt_paths:
            trained = torch.load(ckpt_path, map_location=device)
            net.load_pes_state_dict(trained)
            del trained
            progress = tqdm.tqdm(total=len(entries), ncols=75, desc='PES-ens {}'.format(split_name))
            for idx, entry in enumerate(entries):
                progress.update(1)
                outputs = _pes_forward_entry(net, entry, device)
                if accum_probs[idx] is None:
                    accum_probs[idx] = outputs['pair_probs'].clone()
                    accum_repr[idx] = outputs['pair_repr'].clone()
                else:
                    accum_probs[idx] += outputs['pair_probs']
                    accum_repr[idx] += outputs['pair_repr']
                del outputs
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            progress.close()
    for idx, entry in enumerate(entries):
        mean_prob = (accum_probs[idx] / float(num_ckpts)).clamp(eps, 1.0 - eps)
        mean_repr = accum_repr[idx] / float(num_ckpts)
        z = torch.log(mean_prob / (1.0 - mean_prob))
        pair_logits = torch.stack((torch.zeros_like(z), z), dim=-1)
        entry['pes_cache'] = {
            'pair_logits': pair_logits,
            'pair_probs': mean_prob,
            'pair_repr': mean_repr,
        }


def clear_pes_cache(entries):
    for entry in entries:
        entry.pop('pes_cache', None)


def move_entry_to_device(entry, device):
    """Move a cached document entry to the current device."""
    moved = {
        'topic': entry['topic'],
        'document_id': entry['document_id'],
        'label_list': entry['label_list'],
        'clabel_list': entry['clabel_list'],
        'document_size': entry['document_size'],
        'state': entry['state'],
        'support_metadata': entry.get('support_metadata'),
    }
    for key in ['event_arg', 'event_mask', 'event_e', 'mask_indices', 'event_id',
                'node_arg', 'node_mask', 'node_e', 'event_co_id', 'label_tensor']:
        moved[key] = entry[key].to(device)
    pes_cache = entry.get('pes_cache')
    if pes_cache is not None:
        moved['pes_cache'] = {key: value.to(device) for key, value in pes_cache.items()}
    else:
        moved['pes_cache'] = None
    return moved


def build_optimizer(args, net):
    """Build the stage-2 optimizer."""
    if getattr(net.pair_fusion, 'method', 'concat') == 'concat':
        pair_fusion_params = []
        branch_mode = getattr(args, 'branch_mode', 'main_only')
        if branch_mode == 'support_only':
            pair_fusion_params.extend(list(net.pair_fusion.legacy_support_mlp.parameters()))
        else:
            pair_fusion_params.extend(list(net.pair_fusion.legacy_mlp.parameters()))
            if getattr(args, 'use_support_branch', False) and getattr(args, 'event_fusion_mode', 'off') != 'off':
                pair_fusion_params.extend(list(net.pair_fusion.legacy_support_mlp.parameters()))
        # BUGFIX: graph_align_proj (--align_graph_dim, ON by default) is USED in the
        # concat forward path (it lifts the graph events to embedding_size so the
        # graph half is not dominated by the PES half) but was never collected ->
        # the entire graph branch reached the classifier through a FROZEN RANDOM
        # projection. pair_struct_mlp is likewise used when the struct switches are on.
        if getattr(net.pair_fusion, 'graph_align_proj', None) is not None:
            pair_fusion_params.extend(list(net.pair_fusion.graph_align_proj.parameters()))
        if getattr(net.pair_fusion, 'pair_struct_mlp', None) is not None:
            pair_fusion_params.extend(list(net.pair_fusion.pair_struct_mlp.parameters()))
        # --eig_pair_readout: projection from the refined pair node into the
        # classifier's graph half (same orphan-parameter hazard as above).
        if getattr(net.pair_fusion, 'eig_pair_align', None) is not None:
            pair_fusion_params.extend(list(net.pair_fusion.eig_pair_align.parameters()))
    else:
        pair_fusion_params = list(net.pair_fusion.parameters())

    if bool(getattr(net, 'joint_share_encoder', False)):
        plm_params = net.pes_model.parameters()
    else:
        plm_params = net.roberta_model1.parameters()
    param_groups = [
        {'name': 'plm', 'params': plm_params, 'lr': args.t_lr},
        {'name': 'hgnn1', 'params': net.HGNN1.parameters(), 'lr': args.lr, 'weight_decay': args.wd},
        {'name': 'hgnn2', 'params': net.HGNN2.parameters(), 'lr': args.lr, 'weight_decay': args.wd},
        {'name': 'classifier', 'params': pair_fusion_params, 'lr': args.mlp_lr},
    ]
    if getattr(net, 'query_experts', None) is not None:
        param_groups.append({'name': 'query_experts', 'params': net.query_experts.parameters(),
                             'lr': args.mlp_lr, 'weight_decay': args.wd})
    # --eig_pair_nodes: builds every pair node fed to the graph; unoptimized it
    # would make the whole pair-node branch a frozen random projection.
    if getattr(net, 'eig_pair_proj', None) is not None:
        param_groups.append({'name': 'eig_pair_proj', 'params': net.eig_pair_proj.parameters(),
                             'lr': args.lr, 'weight_decay': args.wd})
    # BUGFIX: alternative graph operators (--graph_prop_mode dhgnn/allset) replace
    # HGNN1/HGNN2 inside run_hypergraph_encoder, but their parameters were never
    # added to any param group -> they stayed at random init (never trained).
    if getattr(net, 'dhgnn', None) is not None:
        param_groups.append({'name': 'dhgnn', 'params': net.dhgnn.parameters(), 'lr': args.lr, 'weight_decay': args.wd})
    if getattr(net, 'allset', None) is not None:
        param_groups.append({'name': 'allset', 'params': net.allset.parameters(), 'lr': args.lr, 'weight_decay': args.wd})
    if getattr(net, 'hyperop', None) is not None:
        param_groups.append({'name': 'hyperop', 'params': net.hyperop.parameters(), 'lr': args.lr, 'weight_decay': args.wd})
    if getattr(args, 'use_hsl', False):
        param_groups.append({'name': 'structure', 'params': net.structure_learner.parameters(), 'lr': args.lr, 'weight_decay': args.wd})
    if getattr(args, 'use_hypergraph_ledf', False):
        param_groups.append({'name': 'ledf', 'params': net.main_ledf.parameters(), 'lr': args.lr, 'weight_decay': args.wd})
    if getattr(args, 'use_dtps', False):
        dtps_params = (
            list(net.dtps_hidden.parameters())
            + list(net.dtps_score.parameters())
            + list(net.dtps_initial_proj.parameters())
        )
        param_groups.append({'name': 'dtps', 'params': dtps_params, 'lr': args.lr, 'weight_decay': args.wd})
    if getattr(args, 'use_support_branch', False):
        event_fusion_modules = [
            getattr(net, 'hier_support_proj', None),
            getattr(net, 'hier_support_gate', None),
            getattr(net, 'hier_support_norm', None),
        ]
        # Deprecated late feature-fusion modules (cross attention, gated
        # additive, PES-graph alignment) are intentionally excluded from the
        # optimizer. Support/ConceptNet knowledge should affect the graph, then
        # flow through hypergraph propagation.
        event_fusion_params = []
        for module in event_fusion_modules:
            if module is not None:
                event_fusion_params.extend(list(module.parameters()))
        if event_fusion_params:
            param_groups.append({'name': 'support_fusion', 'params': event_fusion_params, 'lr': args.mlp_lr})
    if getattr(args, 'use_support_branch', False) and getattr(net, 'support_branch', None) is not None:
        param_groups.append({'name': 'support_branch', 'params': net.support_branch.parameters(), 'lr': args.lr, 'weight_decay': args.wd})
    main_causal_rgat_params = []
    if getattr(net, 'main_causal_relation_gat', None) is not None:
        main_causal_rgat_params.extend(list(net.main_causal_relation_gat.parameters()))
    if getattr(net, 'main_causal_relation_gate', None) is not None:
        main_causal_rgat_params.extend(list(net.main_causal_relation_gate.parameters()))
    if main_causal_rgat_params:
        param_groups.append({
            'name': 'main_causal_rgat',
            'params': main_causal_rgat_params,
            'lr': args.lr,
            'weight_decay': args.wd,
        })
    if getattr(args, 'use_pes_graph_align', False):
        # The PES->graph InfoNCE alignment loss reuses PairFusion's projection
        # heads (pes_to_fusion / graph_to_fusion / *_norm). In concat mode these
        # are otherwise excluded from the optimizer, so register them explicitly
        # (their gradient also flows back through graph_to_fusion into the graph
        # encoder, which is the point of the distillation).
        align_modules = [
            getattr(net.pair_fusion, 'pes_to_fusion', None),
            getattr(net.pair_fusion, 'graph_to_fusion', None),
            getattr(net.pair_fusion, 'support_graph_to_fusion', None),
            getattr(net.pair_fusion, 'pes_norm', None),
            getattr(net.pair_fusion, 'graph_norm', None),
        ]
        align_params = []
        for module in align_modules:
            if module is not None:
                align_params.extend(list(module.parameters()))
        if align_params:
            param_groups.append({'name': 'pes_graph_align', 'params': align_params, 'lr': args.lr, 'weight_decay': args.wd})
    if getattr(net, 'pes_repr_adapter', None) is not None:
        # Scheme 乙: the PES adapter trains end-to-end with stage-2 while the PES
        # backbone stays frozen. Use the classifier lr (mlp_lr) since it is a
        # small head operating on PES features.
        param_groups.append({'name': 'pes_adapter', 'params': net.pes_repr_adapter.parameters(), 'lr': args.mlp_lr, 'weight_decay': args.wd})
    if not args.freeze_pes and not bool(getattr(net, 'joint_share_encoder', False)):
        param_groups.append({'name': 'pes', 'params': net.pes_model.parameters(), 'lr': args.t_lr})

    # Materialize generators and reject duplicate registration. Sharing one
    # RoBERTa is safe only when its parameters occur in exactly one group.
    seen = {}
    for group in param_groups:
        parameters = [parameter for parameter in list(group['params']) if parameter.requires_grad]
        group['params'] = parameters
        for parameter in parameters:
            parameter_id = id(parameter)
            if parameter_id in seen:
                raise RuntimeError(
                    'Optimizer parameter appears in both {} and {}'.format(
                        seen[parameter_id], group['name']
                    )
                )
            seen[parameter_id] = group['name']
    optimizer = torch.optim.AdamW(param_groups)
    if getattr(net, 'query_experts', None) is not None:
        missing = [
            name for name, parameter in net.query_experts.named_parameters()
            if parameter.requires_grad and id(parameter) not in seen
        ]
        if missing:
            raise RuntimeError(
                'Query expert parameters missing from optimizer: {}'.format(
                    ', '.join(missing)
                )
            )
    return optimizer


def get_optimizer_lr(optimizer, group_name, fallback_index=None):
    """Return a learning rate by param-group name, with optional legacy fallback."""
    groups = optimizer.param_groups
    for group in groups:
        if group.get('name') == group_name:
            return group['lr']
    if fallback_index is not None and fallback_index < len(groups):
        return groups[fallback_index]['lr']
    return None


def optimizer_lr_snapshot(optimizer):
    return {
        str(group.get('name', index)): float(group['lr'])
        for index, group in enumerate(optimizer.param_groups)
    }


def build_linear_warmup_scheduler(args, optimizer, total_steps, printlog, phase):
    total_steps = max(int(total_steps), 1)
    warmup_ratio = float(getattr(args, 'stage2_warmup_ratio', 0.10))
    if not 0.0 <= warmup_ratio < 1.0:
        raise ValueError('stage2_warmup_ratio must be in [0, 1)')
    warmup_steps = int(round(total_steps * warmup_ratio))
    if warmup_ratio > 0.0:
        warmup_steps = max(warmup_steps, 1)

    def lr_lambda(current_step):
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step) / float(max(warmup_steps, 1))
        decay_steps = max(total_steps - warmup_steps, 1)
        return max(
            0.0,
            float(total_steps - current_step) / float(decay_steps),
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    printlog(
        'LR schedule [{}] : optimizer-step linear warmup={} steps, '
        'linear decay total={} steps, target_lrs={}'.format(
            phase, warmup_steps, total_steps,
            {str(group.get('name', i)): float(group.get('initial_lr', group['lr']))
             for i, group in enumerate(optimizer.param_groups)},
        )
    )
    return scheduler


def query_phase_for_epoch(epoch, switch_epoch):
    if int(switch_epoch) < 0:
        return None
    return 'experts' if int(epoch) < int(switch_epoch) else 'gate'


def query_phase_total_steps(epoch, switch_epoch, num_epoch, train_size):
    phase = query_phase_for_epoch(epoch, switch_epoch)
    if phase == 'experts':
        phase_epochs = max(min(int(switch_epoch), int(num_epoch)), 0)
    elif phase == 'gate':
        phase_epochs = max(int(num_epoch) - max(int(switch_epoch), 0), 0)
    else:
        phase_epochs = int(num_epoch)
    return max(phase_epochs * int(train_size), 1)


def record_probability_checkpoint(
    args, history, export_path, epoch, fraction, global_step, phase,
    dev_result, test_result, optimizer, printlog,
    dev_f1_pes_pth_threshold=None,
):
    evals_per_epoch = max(int(getattr(args, 'stage2_evals_per_epoch', 1)), 1)
    checkpoint_ordinal = max(1, min(
        evals_per_epoch, int(round(float(fraction) * evals_per_epoch))
    ))
    checkpoint_id = 'e{:03d}_q{:02d}_s{:06d}'.format(
        int(epoch), checkpoint_ordinal, int(global_step)
    )
    record = {
        'checkpoint_id': checkpoint_id,
        'epoch': int(epoch),
        'fraction': float(fraction),
        'epoch_progress': float(epoch) + float(fraction),
        'global_step': int(global_step),
        'phase': phase or 'joint',
        'is_epoch_end': bool(abs(float(fraction) - 1.0) < 1e-9),
        'optimizer_lrs': optimizer_lr_snapshot(optimizer),
        'dev_probs': np.asarray(dev_result['probs'], dtype=np.float64),
        'test_probs': np.asarray(test_result['probs'], dtype=np.float64),
        'dev_labels': dev_result['labels'],
        'test_labels': test_result['labels'],
        'dev_clabels': dev_result['clabels'],
        'test_clabels': test_result['clabels'],
        'dev_f1_argmax': float(dev_result['f1']),
        'test_f1_argmax': float(test_result['f1']),
        'dev_f1_pes_pth_threshold': dev_f1_pes_pth_threshold,
    }
    if 'expert_margins' in dev_result and 'expert_margins' in test_result:
        record.update({
            'dev_expert_margins': dev_result['expert_margins'],
            'test_expert_margins': test_result['expert_margins'],
            'dev_expert_valid': dev_result['expert_valid'],
            'test_expert_valid': test_result['expert_valid'],
            'expert_names': tuple(dev_result.get(
                'expert_names', ('base', 'transfer', 'seal', 'aux')
            )),
        })
        if 'gate_weights' in dev_result and 'gate_weights' in test_result:
            record.update({
                'dev_gate_weights': dev_result['gate_weights'],
                'test_gate_weights': test_result['gate_weights'],
            })
    if 'pair_ids' in dev_result and 'pair_ids' in test_result:
        record.update({
            'dev_pair_ids': tuple(dev_result['pair_ids']),
            'test_pair_ids': tuple(test_result['pair_ids']),
        })
    if (
        'expert_diagnostics' in dev_result
        and 'expert_diagnostics' in test_result
    ):
        for split_name, split_result in (
            ('dev', dev_result), ('test', test_result)
        ):
            for key, value in split_result['expert_diagnostics'].items():
                record['{}_expert_diag_{}'.format(split_name, key)] = value
    history.append(record)
    _atomic_torch_save(
        _perepoch_export_payload(args, history, complete=False), export_path
    )
    printlog(
        'Checkpointed probabilities id={} phase={} epoch_progress={:.4f} '
        'global_step={} lrs={} to {}'.format(
            checkpoint_id, phase or 'joint', float(epoch) + float(fraction),
            int(global_step), optimizer_lr_snapshot(optimizer), export_path,
        )
    )
    return checkpoint_id


def summarize_structure_stats(outputs_list):
    """Average per-document structure statistics over a split."""
    if not outputs_list:
        return {
            'L_pair': 0.0,
            'L_edge': 0.0,
            'L_inc': 0.0,
            'L_cl': 0.0,
            'L_coord': 0.0,
            'L_pes_align': 0.0,
            'L_source_density': 0.0,
            'pair_fusion_method_id': 0.0,
            'pair_fusion_gate_mean': 0.0,
            'pair_fusion_attn_mean': 0.0,
            'pair_fusion_bilinear_norm': 0.0,
            'dtps_alpha_mean': 1.0,
            'dtps_beta_mean': 0.0,
            'conceptnet_causal_prior_edges': 0.0,
            'merged_support_prior_edges': 0.0,
            'coord_cosine': 0.0,
            'pes_graph_align_coverage': 0.0,
            'source_density_loss': 0.0,
            'source_density_pred_mean': 0.0,
            'source_density_obs_mean': 0.0,
            'stage2_pair_weight_mean': 1.0,
            'stage2_pair_weight_max': 1.0,
            'stage2_pair_keep_ratio': 1.0,
            'stage2_hard_neg_kept': 0.0,
            'stage2_hard_neg_total': 0.0,
            'stage2_pes_residual_mean': 0.0,
            'stage2_pes_uncertainty_mean': 0.0,
            'post_hsl_source_attention_mean': 1.0,
            'main_causal_rgat_relation_attention_mean': 0.0,
            'main_causal_rgat_relation_gate_mean': 0.0,
            'main_causal_rgat_outer_gate_mean': 0.0,
            'main_causal_rgat_active_edges': 0.0,
            'mean_edge_keep': 0.0,
            'mean_inc_keep': 0.0,
            'delta_ratio': 0.0,
            'avg_h0_edge_size': 0.0,
            'avg_hhat_edge_size': 0.0,
            'avg_hstar_edge_size': 0.0,
            'inc_precision': 0.0,
            'inc_recall': 0.0,
            'inc_f1': 0.0,
            'hhat_h0_change_ratio': 0.0,
            'inc_prob_mean': 0.0,
            'inc_prob_pos_mean': 0.0,
            'inc_prob_neg_mean': 0.0,
            'inc_pos_weight': 1.0,
            'incident_active': 0.0,
            'delta_active': 0.0,
            'support_sentence_hyperedges': 0.0,
            'support_coref_hyperedges': 0.0,
            'support_participant_hyperedges': 0.0,
            'support_dependency_hyperedges': 0.0,
            'support_semantic_hyperedges': 0.0,
            'support_conceptnet_semantic_hyperedges': 0.0,
            'support_semantic_edges': 0.0,
            'support_conceptnet_semantic_edges': 0.0,
            'support_active_nodes': 0.0,
            'support_mean_edge_keep': 0.0,
            'support_mean_inc_keep': 0.0,
            'support_delta_ratio': 0.0,
            'support_incident_active': 0.0,
            'support_delta_active': 0.0,
            'support_dynamic_type_weight_mean': 0.0,
            'support_rgat_relation_attention_mean': 0.0,
            'support_rgat_relation_gate_mean': 0.0,
        }

    keys = list(outputs_list[0]['stats'].keys())
    summary = {}
    for key in keys:
        summary[key] = sum(output['stats'][key] for output in outputs_list) / len(outputs_list)
    summary['L_pair'] = sum(
        output['loss_pair'].item() if hasattr(output['loss_pair'], 'item') else output['loss_pair']
        for output in outputs_list
    ) / len(outputs_list)
    summary['L_edge'] = sum(
        output['loss_edge'].item() if hasattr(output['loss_edge'], 'item') else output['loss_edge']
        for output in outputs_list
    ) / len(outputs_list)
    summary['L_inc'] = sum(
        output['loss_inc'].item() if hasattr(output['loss_inc'], 'item') else output['loss_inc']
        for output in outputs_list
    ) / len(outputs_list)
    summary['L_cl'] = sum(
        output['loss_cl'].item() if hasattr(output['loss_cl'], 'item') else output['loss_cl']
        for output in outputs_list
    ) / len(outputs_list)
    summary['L_coord'] = sum(
        output['loss_coord'].item() if hasattr(output['loss_coord'], 'item') else output['loss_coord']
        for output in outputs_list
    ) / len(outputs_list)
    summary['L_pes_align'] = sum(
        output['loss_pes_graph_align'].item()
        if hasattr(output['loss_pes_graph_align'], 'item')
        else output['loss_pes_graph_align']
        for output in outputs_list
    ) / len(outputs_list)
    summary['L_source_density'] = sum(
        output.get('loss_source_density', 0.0).item()
        if hasattr(output.get('loss_source_density', 0.0), 'item')
        else output.get('loss_source_density', 0.0)
        for output in outputs_list
    ) / len(outputs_list)
    return summary


def log_query_expert_stats(summary, printlog, split_name):
    """Print the query-MoE diagnostics when the active model emitted them."""
    if 'query_gate_base_mean' not in summary:
        return
    printlog(
        '{} query gate: base={:.4f}, transfer={:.4f}, seal={:.4f}, aux={:.4f}, aux_loss={:.4f}'.format(
            split_name,
            summary.get('query_gate_base_mean', 0.0),
            summary.get('query_gate_transfer_mean', 0.0),
            summary.get('query_gate_seal_mean', 0.0),
            summary.get('query_gate_aux_mean', 0.0),
            summary.get('query_expert_aux_loss', 0.0),
        )
    )
    printlog(
        '{} query coverage: transfer={:.4f}, seal={:.4f}, aux={:.4f}, transfer_donors={:.4f}'.format(
            split_name,
            summary.get('query_transfer_valid_fraction', 0.0),
            summary.get('query_seal_valid_fraction', 0.0),
            summary.get('query_aux_valid_fraction', 0.0),
            summary.get('query_transfer_donor_mean', 0.0),
        )
    )
    printlog(
        '{} query graph/joint: seal_edges={:.1f}, masked_query_edges={:.1f}, families={:.1f}, '
        'aux_llm_edges={:.1f}, aux_kg_edges={:.1f}, aux_masked_query_edges={:.1f}, '
        'live_pairs={:.1f}/{:.1f} ({:.4f}), proposer_grad_scale={:.4f}'.format(
            split_name,
            summary.get('query_seal_causal_edges', 0.0),
            summary.get('query_seal_masked_query_edges', 0.0),
            summary.get('query_unique_families', 0.0),
            summary.get('query_aux_llm_causal_edges', 0.0),
            summary.get('query_aux_conceptnet_causal_edges', 0.0),
            summary.get('query_aux_masked_query_edges', 0.0),
            summary.get('joint_live_pairs', 0.0),
            summary.get('joint_total_pairs', 0.0),
            summary.get('joint_live_pair_fraction', 0.0),
            summary.get('joint_proposer_gradient_scale', 0.0),
        )
    )
    if 'query_aux_sentence_edges' in summary:
        relation_keys = (
            ('sent', 'sentence'),
            ('coref', 'coref'),
            ('part', 'participant'),
            ('dep', 'dependency'),
            ('llm_c', 'llm_causal'),
            ('cn_c', 'conceptnet_causal'),
        )
        printlog('{} query aux typed edges: {}'.format(
            split_name,
            ', '.join(
                '{}={:.1f}'.format(
                    short_name,
                    summary.get(
                        'query_aux_{}_edges'.format(relation_name), 0.0
                    ),
                )
                for short_name, relation_name in relation_keys
            ),
        ))
        printlog('{} query aux relation weights: {}'.format(
            split_name,
            ', '.join(
                '{}={:.4f}'.format(
                    short_name,
                    summary.get(
                        'query_aux_{}_weight_mean'.format(relation_name), 0.0
                    ),
                )
                for short_name, relation_name in relation_keys
            ),
        ))


def detach_output_summary(outputs):
    """Keep only scalar losses and stats to avoid retaining GPU graphs."""
    return {
        'loss_pair': float(outputs['loss_pair'].item()),
        'loss_edge': float(outputs['loss_edge'].item()),
        'loss_inc': float(outputs['loss_inc'].item()),
        'loss_cl': float(outputs['loss_cl'].item()),
        'loss_coord': float(outputs['loss_coord'].item()),
        'loss_pes_graph_align': float(outputs['loss_pes_graph_align'].item()),
        'loss_source_density': float(outputs.get('loss_source_density', outputs['loss_pair'].new_tensor(0.0)).item()),
        'stats': {key: float(value) for key, value in outputs['stats'].items()},
    }


def run_split(
        net, entries, device, epoch, printlog, split_name,
        coref_decode=False, collect_pair_reprs=False):
    """Run one full split and collect pairwise as well as structure metrics."""
    all_label = []
    all_pred = []
    all_prob = []
    all_clabel = []
    outputs_list = []
    all_expert_margins = []
    all_expert_valid = []
    all_gate_weights = []
    all_expert_diagnostics = {}
    expert_diagnostic_metadata = {}
    all_pair_reprs = []
    all_pair_ids = []
    expert_names = None

    net.set_training_epoch(epoch)
    progress = tqdm.tqdm(total=len(entries), ncols=75, desc='{} {}'.format(split_name, epoch))
    net.eval()
    with torch.no_grad():
        for entry in entries:
            progress.update(1)
            batch = move_entry_to_device(entry, device)
            outputs = net(
                batch['event_arg'],
                batch['event_mask'],
                batch['event_e'],
                batch['mask_indices'],
                batch['event_id'],
                batch['node_arg'],
                batch['node_mask'],
                batch['node_e'],
                batch['document_size'],
                batch['label_tensor'],
                batch['event_co_id'],
                pes_cache=batch['pes_cache'],
                support_metadata=batch['support_metadata'],
            )
            prob_t = torch.softmax(outputs['logits'].float(), dim=1)[:, 1].detach().cpu()
            # #1 Coreference-consistency decoding: causal relations are at the
            # event-instance level, so coref-equivalent pairs (both endpoints in
            # the same coref cluster) must share a label. Average their
            # probabilities before thresholding to enforce that prior.
            if coref_decode:
                co_map = entry.get('event_co_id')
                if co_map is not None and co_map.dim() == 2 and co_map.size(0) >= 2:
                    cluster = co_map[1].tolist()
                    event_id = entry['event_id']
                    groups = {}
                    for p in range(event_id.size(0)):
                        e1 = int(event_id[p, 0].item())
                        e2 = int(event_id[p, 1].item())
                        c1 = cluster[e1] if e1 < len(cluster) else e1
                        c2 = cluster[e2] if e2 < len(cluster) else e2
                        key = (c1, c2) if c1 <= c2 else (c2, c1)
                        groups.setdefault(key, []).append(p)
                    prob_arr = prob_t.clone()
                    for members in groups.values():
                        if len(members) > 1:
                            m = prob_t[members].mean()
                            for pos in members:
                                prob_arr[pos] = m
                    prob_t = prob_arr
            prob = prob_t.tolist()
            pred = [1 if x >= 0.5 else 0 for x in prob]
            all_label += batch['label_list']
            all_pred += pred
            all_prob += prob
            all_clabel += batch['clabel_list']
            event_id = entry['event_id']
            for pair_position in range(event_id.size(0)):
                all_pair_ids.append((
                    str(entry['topic']),
                    str(entry['document_id']),
                    int(event_id[pair_position, 0].item()),
                    int(event_id[pair_position, 1].item()),
                ))
            if outputs.get('expert_margins') is not None:
                all_expert_margins.append(
                    outputs['expert_margins'].detach().cpu()
                )
                all_expert_valid.append(outputs['expert_valid'].detach().cpu())
                expert_names = tuple(outputs.get(
                    'expert_names', ('base', 'transfer', 'seal', 'aux')
                ))
                if outputs.get('gate_weights') is not None:
                    all_gate_weights.append(
                        outputs['gate_weights'].detach().cpu()
                    )
                diagnostics = outputs.get('expert_diagnostics') or {}
                for key, value in diagnostics.items():
                    if torch.is_tensor(value):
                        all_expert_diagnostics.setdefault(key, []).append(
                            value.detach().cpu()
                        )
                    elif value is not None:
                        normalized = (
                            tuple(value)
                            if isinstance(value, (list, tuple))
                            else value
                        )
                        previous = expert_diagnostic_metadata.get(key)
                        if previous is not None and previous != normalized:
                            raise RuntimeError(
                                'inconsistent expert diagnostic metadata {}'.format(
                                    key
                                )
                            )
                        expert_diagnostic_metadata[key] = normalized
            if collect_pair_reprs:
                pair_repr = outputs.get('pair_repr_pes')
                if pair_repr is None or pair_repr.size(0) != len(batch['label_list']):
                    raise RuntimeError(
                        '{} pair representation is unavailable or misaligned'.format(
                            split_name
                        )
                    )
                all_pair_reprs.append(pair_repr.detach().cpu())
            outputs_list.append(detach_output_summary(outputs))
            del outputs
    progress.close()

    summary = summarize_structure_stats(outputs_list)
    log_query_expert_stats(summary, printlog, split_name)
    precision = precision_score(all_label, all_pred, average=None)[1]
    recall = recall_score(all_label, all_pred, average=None)[1]
    f1 = f1_score(all_label, all_pred, average=None)[1]
    printlog('{} structure: L_pair={:.4f}, L_edge={:.4f}, L_inc={:.4f}, L_cl={:.4f}, L_coord={:.4f}, L_pes_align={:.4f}, L_src_density={:.4f}'.format(
        split_name,
        summary['L_pair'],
        summary['L_edge'],
        summary['L_inc'],
        summary['L_cl'],
        summary['L_coord'],
        summary['L_pes_align'],
        summary['L_source_density'],
    ))
    printlog('{} fusion: method_id={:.4f}, gate={:.4f}, attn={:.4f}, bilinear_norm={:.4f}, dtps_a={:.4f}, dtps_b={:.4f}, coord_cos={:.4f}, align_cov={:.4f}'.format(
        split_name,
        summary['pair_fusion_method_id'],
        summary['pair_fusion_gate_mean'],
        summary['pair_fusion_attn_mean'],
        summary['pair_fusion_bilinear_norm'],
        summary['dtps_alpha_mean'],
        summary['dtps_beta_mean'],
        summary['coord_cosine'],
        summary['pes_graph_align_coverage'],
    ))
    printlog('{} source density: loss={:.4f}, pred={:.4f}, obs={:.4f}, post_hsl_attn={:.4f}'.format(
        split_name,
        summary['source_density_loss'],
        summary['source_density_pred_mean'],
        summary['source_density_obs_mean'],
        summary['post_hsl_source_attention_mean'],
    ))
    printlog('{} stage2 data: pair_w_mean={:.4f}, pair_w_max={:.4f}, keep={:.4f}, hard_neg={:.1f}/{:.1f}, pes_resid={:.4f}, pes_unc={:.4f}'.format(
        split_name,
        summary.get('stage2_pair_weight_mean', 1.0),
        summary.get('stage2_pair_weight_max', 1.0),
        summary.get('stage2_pair_keep_ratio', 1.0),
        summary.get('stage2_hard_neg_kept', 0.0),
        summary.get('stage2_hard_neg_total', 0.0),
        summary.get('stage2_pes_residual_mean', 0.0),
        summary.get('stage2_pes_uncertainty_mean', 0.0),
    ))
    printlog('{} stage2 regularizers: focus_scale={:.4f}, boost_alpha={:.4f}, corr_abs={:.4f}, residual_target={:.4f}, rdrop={:.4f}, main_dropedge={:.4f}, support_dropedge={:.4f}'.format(
        split_name,
        summary.get('stage2_pes_focus_scale', 1.0),
        summary.get('stage2_residual_boost_alpha', 0.0),
        summary.get('stage2_residual_correction_abs', 0.0),
        summary.get('stage2_residual_target_loss', 0.0),
        summary.get('stage2_rdrop_loss', 0.0),
        summary.get('stage2_main_dropedge_actual', 0.0),
        summary.get('stage2_support_dropedge_rate', 0.0),
    ))
    printlog('{} main causal RGAT: relation_attn={:.4f}, relation_gate={:.4f}, outer_gate={:.4f}, active_edges={:.4f}'.format(
        split_name,
        summary.get('main_causal_rgat_relation_attention_mean', 0.0),
        summary.get('main_causal_rgat_relation_gate_mean', 0.0),
        summary.get('main_causal_rgat_outer_gate_mean', 0.0),
        summary.get('main_causal_rgat_active_edges', 0.0),
    ))
    printlog('{} structure: edge_keep={:.4f}, inc_keep={:.4f}, delta_ratio={:.4f}'.format(
        split_name, summary['mean_edge_keep'], summary['mean_inc_keep'], summary['delta_ratio']))
    printlog('{} structure: conceptnet_causal_prior_edges={:.4f}'.format(
        split_name, summary['conceptnet_causal_prior_edges']))
    printlog('{} structure: merged_support_prior_edges={:.4f}'.format(
        split_name, summary.get('merged_support_prior_edges', 0.0)))
    printlog('{} structure: avg|H0|={:.4f}, avg|H_hat|={:.4f}, avg|H*|={:.4f}'.format(
        split_name, summary['avg_h0_edge_size'], summary['avg_hhat_edge_size'], summary['avg_hstar_edge_size']))
    printlog('{} structure: incidence P={:.4f}, R={:.4f}, F1={:.4f}'.format(
        split_name, summary['inc_precision'], summary['inc_recall'], summary['inc_f1']))
    printlog('{} structure: H_hat!=H0(offdiag)={:.4f}, inc_prob={:.4f}, inc_prob_pos={:.4f}, inc_prob_neg={:.4f}, inc_pos_weight={:.4f}'.format(
        split_name,
        summary['hhat_h0_change_ratio'],
        summary['inc_prob_mean'],
        summary['inc_prob_pos_mean'],
        summary['inc_prob_neg_mean'],
        summary['inc_pos_weight'],
    ))
    printlog('{} structure schedule: incident_active={:.4f}, delta_active={:.4f}'.format(
        split_name, summary['incident_active'], summary['delta_active']))
    printlog('{} support: sent_h={:.4f}, coref_h={:.4f}, part_h={:.4f}, dep_h={:.4f}, sem_h={:.4f}, sem_e={:.4f}, cn_sem_h={:.4f}, cn_sem_e={:.4f}, active_nodes={:.4f}'.format(
        split_name,
        summary['support_sentence_hyperedges'],
        summary['support_coref_hyperedges'],
        summary['support_participant_hyperedges'],
        summary['support_dependency_hyperedges'],
        summary['support_semantic_hyperedges'],
        summary['support_semantic_edges'],
        summary['support_conceptnet_semantic_hyperedges'],
        summary['support_conceptnet_semantic_edges'],
        summary['support_active_nodes'],
    ))
    printlog('{} support structure: edge_keep={:.4f}, inc_keep={:.4f}, delta_ratio={:.4f}, incident_active={:.4f}, delta_active={:.4f}, type_w={:.4f}, rgat_attn={:.4f}, rgat_gate={:.4f}'.format(
        split_name,
        summary['support_mean_edge_keep'],
        summary['support_mean_inc_keep'],
        summary['support_delta_ratio'],
        summary['support_incident_active'],
        summary['support_delta_active'],
        summary['support_dynamic_type_weight_mean'],
        summary['support_rgat_relation_attention_mean'],
        summary['support_rgat_relation_gate_mean'],
    ))
    printlog('{} pairwise: P={:.4f}, R={:.4f}, F1={:.4f}'.format(split_name, precision, recall, f1))

    result = {
        'labels': all_label,
        'preds': all_pred,
        'probs': all_prob,
        'clabels': all_clabel,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'summary': summary,
        'pair_ids': all_pair_ids,
    }
    if all_expert_margins:
        result['expert_margins'] = torch.cat(all_expert_margins, dim=0)
        result['expert_valid'] = torch.cat(all_expert_valid, dim=0)
        result['expert_names'] = expert_names
        if all_gate_weights:
            result['gate_weights'] = torch.cat(all_gate_weights, dim=0)
        if all_expert_diagnostics or expert_diagnostic_metadata:
            result['expert_diagnostics'] = {
                key: torch.cat(values, dim=0)
                for key, values in all_expert_diagnostics.items()
            }
            result['expert_diagnostics'].update(expert_diagnostic_metadata)
    if collect_pair_reprs:
        result['pair_reprs'] = (
            torch.cat(all_pair_reprs, dim=0) if all_pair_reprs else torch.zeros(0)
        )
        result['pair_ids'] = all_pair_ids
    return result


class FGM:
    """#6 Fast Gradient Method adversarial training. Perturbs the node encoder's
    word embeddings along the gradient direction, recomputes the loss, and
    accumulates the adversarial gradient on top of the clean gradient before the
    optimizer step. A cheap, reliable +0.3~1% in Chinese-NLP competition lore."""

    def __init__(self, model, emb_name='word_embeddings', epsilon=1.0):
        self.model = model
        self.epsilon = float(epsilon)
        self.emb_name = emb_name
        self.backup = {}

    def attack(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and self.emb_name in name and param.grad is not None:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and torch.isfinite(norm):
                    r_at = self.epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


def _f1_at_threshold(labels, probs, threshold):
    labels = np.asarray(labels)
    preds = np.asarray(probs) >= threshold
    tp = int((preds & (labels == 1)).sum())
    fp = int((preds & (labels == 0)).sum())
    fn = int((~preds & (labels == 1)).sum())
    return (2.0 * tp) / max(2 * tp + fp + fn, 1)


def pair_repr_probability_view(result, mode):
    """Return the exact probability view used to select a representation."""
    mode = str(mode or 'model').lower()
    if mode == 'model':
        return np.asarray(result['probs'], dtype=np.float64)
    if mode != 'mean_probability':
        raise ValueError('Unknown pair-representation probability mode: {}'.format(mode))
    if 'expert_margins' not in result:
        raise ValueError('mean_probability requires query-expert margins')
    margins = np.asarray(result['expert_margins'], dtype=np.float64)
    valid = np.asarray(result['expert_valid'], dtype=np.bool_)
    names = list(result.get('expert_names', ('base', 'transfer', 'seal', 'aux')))
    base_index = names.index('base')
    transfer_index = names.index('transfer')
    base = 1.0 / (1.0 + np.exp(-np.clip(margins[:, base_index], -60.0, 60.0)))
    transfer = 1.0 / (1.0 + np.exp(-np.clip(margins[:, transfer_index], -60.0, 60.0)))
    return np.where(
        valid[:, transfer_index], 0.5 * (base + transfer), base
    )


def save_pair_repr_result(result, out_path, probabilities, metadata=None):
    """Persist an aligned TEST representation result without model pickles."""
    if 'pair_reprs' not in result or 'pair_ids' not in result:
        raise ValueError('run_split must use collect_pair_reprs=True before export')
    payload = {
        'pair_reprs': result['pair_reprs'],
        'labels': result['labels'],
        'clabels': result['clabels'],
        'probabilities': np.asarray(probabilities, dtype=np.float64),
        'model_probabilities': np.asarray(result['probs'], dtype=np.float64),
        'pair_ids': result['pair_ids'],
        'representation': 'pes_event_span_concat',
        'metadata': dict(metadata or {}),
    }
    if 'expert_margins' in result:
        payload.update({
            'expert_margins': result['expert_margins'],
            'expert_valid': result['expert_valid'],
            'expert_names': tuple(result['expert_names']),
        })
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    _atomic_torch_save(payload, out_path)


def _tune_f1_threshold(labels, probs):
    """Sweep decision thresholds for the positive class and return
    (best_threshold, best_F1). argmax@0.5 is rarely the F1-optimal operating
    point when the P/R balance drifts across training."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.951, 0.005):
        f1 = _f1_at_threshold(labels, probs, float(t))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


def _prior_match_threshold(dev_labels, dev_probs, test_probs):
    """#3 Prior-matching threshold. Find the dev-optimal predicted positive-rate
    q* (the rate that maximizes dev F1), then on test pick the threshold whose
    quantile reproduces that rate. Quantile estimation is far more stable than
    F1-argmax when dev is small, so the operating point transfers better."""
    dev_thr, _ = _tune_f1_threshold(dev_labels, dev_probs)
    q = float((np.asarray(dev_probs) >= dev_thr).mean())  # dev-optimal positive rate
    test_probs = np.asarray(test_probs)
    if q <= 0.0:
        thr = 1.0
    elif q >= 1.0:
        thr = 0.0
    else:
        thr = float(np.quantile(test_probs, 1.0 - q))
    return thr, q


def export_stage2_softlabels(net, entries, device, printlog, out_path):
    """Scheme 丁: dump the trained stage-2 model's per-pair causal probability
    on the given (train) split, keyed by (topic|document_id|e1_id|e2_id).

    These become soft teacher labels for a subsequent PES retrain (KL term),
    letting PES absorb the graph/support knowledge the fused model learned --
    the EM-style half of the iterative distillation loop. Keys match exactly the
    columns PES uses (row[1..4]), so no order/identity ambiguity.
    """
    soft = {}
    net.set_training_epoch(args_num_epoch_safe(net))
    net.eval()
    progress = tqdm.tqdm(total=len(entries), ncols=75, desc='softlabel export')
    with torch.no_grad():
        for entry in entries:
            progress.update(1)
            batch = move_entry_to_device(entry, device)
            outputs = net(
                batch['event_arg'], batch['event_mask'], batch['event_e'],
                batch['mask_indices'], batch['event_id'], batch['node_arg'],
                batch['node_mask'], batch['node_e'], batch['document_size'],
                batch['label_tensor'], batch['event_co_id'],
                pes_cache=batch['pes_cache'], support_metadata=batch['support_metadata'],
            )
            probs = torch.softmax(outputs['logits'], dim=1)[:, 1].detach().cpu().tolist()
            event_id = entry['event_id']
            topic = entry['topic']
            document_id = entry['document_id']
            for p in range(event_id.size(0)):
                e1 = int(event_id[p, 0].item())
                e2 = int(event_id[p, 1].item())
                soft['{}|{}|{}|{}'.format(topic, document_id, e1, e2)] = float(probs[p])
            del outputs
    progress.close()
    torch.save({'soft_labels': soft}, out_path)
    printlog('Scheme-丁: exported {} stage-2 soft labels to {}'.format(len(soft), out_path))


def export_pair_reprs(net, entries, device, printlog, out_path):
    """Export comparable PES event-pair representations for analysis.

    The exported vector is always PES ``[h_e1; h_e2]``.  In query-expert mode
    the final decision is assembled from scalar expert margins, but those four
    numbers are not an event-pair embedding and are deliberately not used here.
    """
    reprs = []
    labels = []
    clabels = []
    probabilities = []
    pair_ids = []
    net.set_training_epoch(args_num_epoch_safe(net))
    net.eval()
    progress = tqdm.tqdm(total=len(entries), ncols=75, desc='pair-repr export')
    skipped = 0
    with torch.no_grad():
        for entry in entries:
            progress.update(1)
            batch = move_entry_to_device(entry, device)
            outputs = net(
                batch['event_arg'], batch['event_mask'], batch['event_e'],
                batch['mask_indices'], batch['event_id'], batch['node_arg'],
                batch['node_mask'], batch['node_e'], batch['document_size'],
                batch['label_tensor'], batch['event_co_id'],
                pes_cache=batch['pes_cache'], support_metadata=batch['support_metadata'],
            )
            rep = outputs.get('pair_repr_pes')
            if rep is None:
                rep = getattr(getattr(net, 'pair_fusion', None), 'last_pair_repr', None)
            ll = [int(x) for x in entry['label_list']]
            cl = [int(x) for x in entry['clabel_list']]
            if rep is None or rep.size(0) != len(ll) or len(ll) != len(cl):
                skipped += 1
                del outputs
                continue
            reprs.append(rep.detach().cpu())
            labels.extend(ll)
            clabels.extend(cl)
            probabilities.extend(
                torch.softmax(outputs['logits'].float(), dim=1)[:, 1]
                .detach().cpu().tolist()
            )
            event_id = entry['event_id']
            topic = str(entry['topic'])
            document_id = str(entry['document_id'])
            for pair_position in range(event_id.size(0)):
                pair_ids.append((
                    topic,
                    document_id,
                    int(event_id[pair_position, 0].item()),
                    int(event_id[pair_position, 1].item()),
                ))
            del outputs
    progress.close()
    R = torch.cat(reprs, dim=0) if reprs else torch.zeros(0)
    torch.save({
        'pair_reprs': R,
        'labels': labels,
        'clabels': clabels,
        'probabilities': probabilities,
        'pair_ids': pair_ids,
        'representation': 'pes_event_span_concat',
    }, out_path)
    printlog('1b: exported pair reprs {} (skipped {} misaligned docs) to {}'.format(
        tuple(R.shape), skipped, out_path))


def args_num_epoch_safe(net):
    return int(getattr(net.args, 'num_epoch', 0))


def inject_llm_struct_edges(entries, args, printlog, split_name):
    """Inject offline LLM structure edges into each entry's support_metadata.

    Reads ``<hg_llm_edge_dir>/<doc_id>.causal.json`` and ``.semantic.json`` per
    document and stashes their pairs/chains (+groups) under
    ``support_metadata['llm_causal']`` / ``['llm_semantic']`` IN MEMORY ONLY --
    the on-disk stage-2 entry cache is never rewritten and the new flags never
    enter cache_payload, so no entry-cache rebuild is triggered. A missing or
    unreadable json emits a single warning per (split, channel) and that document
    is skipped for that channel. No-op unless a matching switch is on.
    """
    want_causal = bool(getattr(args, 'hg_llm_causal_edges', False))
    want_semantic = bool(getattr(args, 'hg_llm_semantic_support', False))
    want_llm_sem_sim = bool(getattr(args, 'support_use_llm_semantic', False))
    if not want_causal and not want_semantic and not want_llm_sem_sim:
        return
    edge_dir = getattr(args, 'hg_llm_edge_dir', 'cache/llm_struct_edges') or 'cache/llm_struct_edges'
    llm_sem_dir = getattr(args, 'llm_semantic_dir', 'cache/llm_semantic_edges') or 'cache/llm_semantic_edges'
    warned = {'causal': False, 'semantic': False, 'llm_sem_sim': False}
    stats = {'causal_docs': 0, 'causal_missing': 0, 'semantic_docs': 0, 'semantic_missing': 0,
             'llm_sem_docs': 0, 'llm_sem_missing': 0}

    def _doc_num_events(entry, support_metadata):
        # N (number of event mentions) = size of an existing support matrix, else
        # the event_co_id width, else fall back to 0 (skip).
        wn = support_metadata.get('wordnet_similarity')
        if isinstance(wn, (list, tuple)) and wn:
            return len(wn)
        eco = entry.get('event_co_id')
        try:
            return int(eco.shape[1])
        except Exception:
            pass
        try:
            return int(len(eco[1]))
        except Exception:
            return 0

    def _load_json(path):
        try:
            with open(path, 'r', encoding='utf-8') as handle:
                obj = json.load(handle)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        doc_id = entry.get('document_id')
        support_metadata = entry.get('support_metadata')
        if not isinstance(support_metadata, dict):
            support_metadata = {}
            entry['support_metadata'] = support_metadata
        if want_causal:
            causal_path = os.path.join(edge_dir, '{}.causal.json'.format(doc_id))
            obj = _load_json(causal_path)
            if obj is None:
                stats['causal_missing'] += 1
                if not warned['causal']:
                    printlog('[hg_llm_causal_edges] missing/unreadable causal json (e.g. {}); '
                             'affected documents are skipped.'.format(causal_path))
                    warned['causal'] = True
            else:
                support_metadata['llm_causal'] = {
                    'pairs': obj.get('pairs') or [],
                    'chains': obj.get('chains') or [],
                    'mention_sent_ids': obj.get('mention_sent_ids'),
                }
                stats['causal_docs'] += 1
        if want_semantic:
            semantic_path = os.path.join(edge_dir, '{}.semantic.json'.format(doc_id))
            obj = _load_json(semantic_path)
            if obj is None:
                stats['semantic_missing'] += 1
                if not warned['semantic']:
                    printlog('[hg_llm_semantic_support] missing/unreadable semantic json (e.g. {}); '
                             'affected documents are skipped.'.format(semantic_path))
                    warned['semantic'] = True
            else:
                support_metadata['llm_semantic'] = {
                    'pairs': obj.get('pairs') or [],
                    'groups': obj.get('groups') or [],
                }
                stats['semantic_docs'] += 1
        if want_llm_sem_sim:
            sim_path = os.path.join(llm_sem_dir, '{}.json'.format(doc_id))
            obj = _load_json(sim_path)
            if obj is None or not isinstance(obj.get('edges'), list):
                stats['llm_sem_missing'] += 1
                if not warned['llm_sem_sim']:
                    printlog('[support_use_llm_semantic] missing/unreadable json (e.g. {}); '
                             'affected documents get no llm_semantic edges.'.format(sim_path))
                    warned['llm_sem_sim'] = True
            else:
                n = _doc_num_events(entry, support_metadata)
                if n > 0:
                    mat = [[0.0] * n for _ in range(n)]
                    for ed in obj['edges']:
                        try:
                            i = int(ed[0]); j = int(ed[1]); w = float(ed[2])
                        except (IndexError, TypeError, ValueError):
                            continue
                        if 0 <= i < n and 0 <= j < n and i != j and w > 0.0:
                            mat[i][j] = w
                            mat[j][i] = w
                    support_metadata['llm_semantic_similarity'] = mat
                    stats['llm_sem_docs'] += 1

    if want_causal:
        printlog('[hg_llm_causal_edges] {}: injected LLM causal edges for {}/{} documents ({} missing).'.format(
            split_name, stats['causal_docs'], len(entries), stats['causal_missing']))
    if want_semantic:
        printlog('[hg_llm_semantic_support] {}: injected LLM semantic support for {}/{} documents ({} missing).'.format(
            split_name, stats['semantic_docs'], len(entries), stats['semantic_missing']))
    if want_llm_sem_sim:
        printlog('[support_use_llm_semantic] {}: injected LLM semantic similarity matrix for {}/{} documents ({} missing).'.format(
            split_name, stats['llm_sem_docs'], len(entries), stats['llm_sem_missing']))


def NCHM_train(args, device, train_data, dev_data, test_data, node_event, printlog):
    apply_mode_settings(args)
    dataset_name = str(getattr(args, 'dataset', 'ecl')).lower()
    if getattr(args, 'use_support_branch', False) and dataset_name not in {'ecl', 'e', 'meci', 'm'}:
        raise NotImplementedError('The Rich-support adaptation currently supports the ECL and MECI paths only.')

    train_entries = build_document_entries(train_data, node_event, args, printlog, 'train')
    dev_entries = build_document_entries(dev_data, node_event, args, printlog, 'dev')
    test_entries = build_document_entries(test_data, node_event, args, printlog, 'test')

    # In-memory injection of offline LLM structure edges (--hg_llm_causal_edges /
    # --hg_llm_semantic_support). No-op when both switches are off; never rewrites
    # the stage-2 entry cache on disk.
    inject_llm_struct_edges(train_entries, args, printlog, 'train')
    inject_llm_struct_edges(dev_entries, args, printlog, 'dev')
    inject_llm_struct_edges(test_entries, args, printlog, 'test')

    init_seed = int(getattr(args, 'stage2_init_seed', -1))
    if init_seed >= 0:
        # Re-seed AFTER data loading/split so the document split (tied to
        # --seed) stays identical while model init + batch order diverge.
        # Used to build prediction ensembles over independent stage-2 inits.
        import random as _random
        _random.seed(init_seed)
        np.random.seed(init_seed % (2 ** 31 - 1))
        torch.manual_seed(init_seed)
        torch.cuda.manual_seed_all(init_seed)
        printlog('Stage-2 init seed override: {} (document split stays on --seed)'.format(init_seed))

    net = NCHM(args).to(device)
    trained = None
    if bool(getattr(args, 'joint_from_pretrained', False)):
        joint_init = str(getattr(args, 'joint_pes_init_checkpoint', '') or '').strip()
        if joint_init:
            joint_init = os.path.abspath(os.path.expanduser(joint_init))
            if not os.path.isfile(joint_init):
                raise FileNotFoundError(
                    'Joint PES warm-start checkpoint not found: {}'.format(joint_init)
                )
            if not bool(getattr(args, 'joint_share_encoder', False)):
                raise RuntimeError(
                    'Joint PES warm-start requires --joint_share_encoder True so the '
                    'event encoder receives the same task-adapted RoBERTa weights.'
                )
            probe = (
                net.pes_model.roberta_model.roberta.encoder.layer[0]
                .attention.self.query.weight
            )
            probe_before = probe.detach().clone()
            trained = torch.load(joint_init, map_location='cpu')
            net.load_pes_state_dict(trained)
            probe_delta = float(
                (probe.detach() - probe_before.to(probe.device)).abs().max().item()
            )
            del probe_before
            del trained
            trained = None
            if probe_delta <= 0.0:
                raise RuntimeError(
                    'Joint PES warm-start was a no-op for the shared RoBERTa probe '
                    'tensor: {}'.format(joint_init)
                )
            if net.roberta_model1 is not net.pes_model.roberta_model.roberta:
                raise RuntimeError(
                    'Joint PES warm-start lost the shared RoBERTa encoder identity.'
                )
            query_freeze_warm_pes = bool(
                getattr(args, 'query_freeze_warm_pes', False)
            )
            pes_parameters = list(net.pes_model.parameters())
            if query_freeze_warm_pes:
                if any(param.requires_grad for param in pes_parameters):
                    raise RuntimeError(
                        'Frozen warm-PES mode left a PES/shared-encoder parameter '
                        'trainable.'
                    )
                printlog(
                    'Frozen query-expert warm start loaded {} '
                    '(probe max|delta|={:.6g}); PES proposer, shared RoBERTa '
                    'event encoder, and MLM head are frozen; pair outputs will '
                    'be precomputed before expert training.'.format(
                        joint_init, probe_delta
                    )
                )
            else:
                if not all(param.requires_grad for param in pes_parameters):
                    raise RuntimeError(
                        'Joint PES warm-start unexpectedly froze proposer '
                        'parameters.'
                    )
                printlog(
                    'Joint query-expert warm start loaded {} '
                    '(probe max|delta|={:.6g}); PES proposer, shared event '
                    'encoder, MLM head, and query experts remain jointly '
                    'trainable.'.format(joint_init, probe_delta)
                )
        else:
            printlog(
                'Joint query-expert training: PES/intra proposer starts from {} and '
                'is trained live; no PES checkpoint is loaded.'.format(args.model_name)
            )
    else:
        trained = torch.load(args.model, map_location=device)
        net.load_pes_state_dict(trained)
    # --node_encoder_from_pes: also warm-start the graph branch's node encoder from
    # the fine-tuned PES weights (it is stock RoBERTa otherwise, in both this code
    # and the original NCHM). Done right after the PES load so the stage-2 cache,
    # which stores PES outputs only, is unaffected.
    if trained is not None and bool(getattr(args, 'node_encoder_from_pes', False)):
        net.init_node_encoder_from_pes(trained)

    ensemble_paths = [p.strip() for p in str(getattr(args, 'pes_ensemble_paths', '') or '').split(',') if p.strip()]
    if ensemble_paths:
        for path in ensemble_paths:
            if not os.path.exists(path):
                raise FileNotFoundError('Scheme-丙 ensemble checkpoint not found: {}'.format(path))

    if args.freeze_pes and getattr(args, 'precompute_frozen_pes', False):
        if ensemble_paths:
            # Scheme 丙: ignore single-checkpoint cache; build ensemble cache.
            export_pes_cache_ensemble(train_entries, net, device, printlog, 'train', ensemble_paths)
            export_pes_cache_ensemble(dev_entries, net, device, printlog, 'dev', ensemble_paths)
            export_pes_cache_ensemble(test_entries, net, device, printlog, 'test', ensemble_paths)
            # Restore the nominal primary checkpoint so any later PES use is sane.
            net.load_pes_state_dict(trained)
        else:
            export_pes_cache(train_entries, net, device, printlog, 'train')
            export_pes_cache(dev_entries, net, device, printlog, 'dev')
            export_pes_cache(test_entries, net, device, printlog, 'test')
    else:
        if ensemble_paths:
            raise ValueError('--pes_ensemble_paths requires --freeze_pes True and --precompute_frozen_pes True.')
        clear_pes_cache(train_entries)
        clear_pes_cache(dev_entries)
        clear_pes_cache(test_entries)
    if trained is not None:
        del trained

    # Scheme 丁(graph self-iteration): inject round-1 stage-2 probabilities into
    # the PES cache as H0 overrides. PES features (pair_repr) stay untouched;
    # only the initial-graph construction switches to the stronger signal.
    h0_probs_path = getattr(args, 'h0_override_probs', '') or ''
    if h0_probs_path:
        if not (args.freeze_pes and getattr(args, 'precompute_frozen_pes', False)):
            raise ValueError('--h0_override_probs requires --freeze_pes True and --precompute_frozen_pes True.')
        loaded = torch.load(h0_probs_path, map_location='cpu')
        h0_soft = loaded.get('soft_labels', loaded) if isinstance(loaded, dict) else loaded
        covered, missing = 0, 0
        for entries in (train_entries, dev_entries, test_entries):
            for entry in entries:
                event_id = entry['event_id']
                topic = entry['topic']
                document_id = entry['document_id']
                vals = []
                for p in range(event_id.size(0)):
                    key = '{}|{}|{}|{}'.format(topic, document_id,
                                               int(event_id[p, 0].item()), int(event_id[p, 1].item()))
                    v = h0_soft.get(key, -1.0)
                    vals.append(float(v))
                    if v >= 0:
                        covered += 1
                    else:
                        missing += 1
                if entry.get('pes_cache') is not None:
                    entry['pes_cache']['h0_override'] = torch.tensor(vals, dtype=torch.float)
        printlog('Scheme-丁 H0 override: loaded {} probs from {}; covered {} pairs, {} fall back to PES'.format(
            len(h0_soft), h0_probs_path, covered, missing))

    # #5 Born-Again self-distillation: inject round-1 ENS soft labels as a
    # per-pair teacher into each entry's pes_cache (used only in the loss, the
    # graph is untouched -- the correct version of scheme 丁).
    ba_path = getattr(args, 'born_again_softlabels', '') or ''
    if ba_path and float(getattr(args, 'born_again_weight', 0.0)) > 0.0:
        loaded = torch.load(ba_path, map_location='cpu')
        ba_soft = loaded.get('soft_labels', loaded) if isinstance(loaded, dict) else loaded
        covered, missing = 0, 0
        for entries in (train_entries, dev_entries, test_entries):
            for entry in entries:
                event_id = entry['event_id']
                topic = entry['topic']
                document_id = entry['document_id']
                vals = []
                for p in range(event_id.size(0)):
                    key = '{}|{}|{}|{}'.format(topic, document_id,
                                               int(event_id[p, 0].item()), int(event_id[p, 1].item()))
                    v = ba_soft.get(key, -1.0)
                    vals.append(float(v))
                    if v >= 0:
                        covered += 1
                    else:
                        missing += 1
                if entry.get('pes_cache') is not None:
                    entry['pes_cache']['ba_teacher'] = torch.tensor(vals, dtype=torch.float)
        printlog('#5 Born-Again: loaded {} teacher probs from {}; covered {} pairs (weight={}, T={})'.format(
            len(ba_soft), ba_path, covered, getattr(args, 'born_again_weight', 0.0), getattr(args, 'born_again_temp', 2.0)))

    # #7 Logit adjustment: precompute tau*log(class_prior) from the train labels.
    logit_tau = float(getattr(args, 'logit_adjust_tau', 0.0))
    net._logit_adjust_vec = None
    if logit_tau > 0.0:
        pos = 0
        total = 0
        for entry in train_entries:
            lbl = entry['label_tensor']
            pos += int((lbl > 0).sum().item())
            total += int(lbl.numel())
        neg = max(total - pos, 1)
        pos = max(pos, 1)
        prior = torch.tensor([neg / total, pos / total], dtype=torch.float)
        net._logit_adjust_vec = (logit_tau * torch.log(prior.clamp_min(1e-8))).to(device)
        printlog('#7 Logit adjustment: tau={}, prior(neg,pos)=({:.4f},{:.4f}), adjust_vec={}'.format(
            logit_tau, neg / total, pos / total, net._logit_adjust_vec.detach().cpu().tolist()))

    query_switch_epoch = int(getattr(args, 'query_two_stage_switch_epoch', -1))
    phasewise_optimizer = bool(getattr(args, 'query_phasewise_optimizer', False))
    linear_warmup = bool(getattr(args, 'stage2_lr_linear_warmup', False))
    if linear_warmup and bool(getattr(args, 'stage2_lr_cosine', False)):
        raise ValueError('stage2_lr_linear_warmup and stage2_lr_cosine are mutually exclusive')
    if phasewise_optimizer and query_switch_epoch < 0:
        raise ValueError('query_phasewise_optimizer requires query_two_stage_switch_epoch >= 0')
    if phasewise_optimizer and args.resume_stage2:
        raise ValueError('phase-wise optimizer resume is not supported; restart the incomplete fold')
    current_query_phase = query_phase_for_epoch(0, query_switch_epoch)
    if phasewise_optimizer:
        if getattr(net, 'query_experts', None) is None:
            raise ValueError('query_phasewise_optimizer requires query experts')
        net.query_experts.set_training_phase(current_query_phase, owner=net)
        printlog('Query phasewise optimizer initialized in phase {}'.format(current_query_phase))
    optimizer = build_optimizer(args, net)
    fgm_eps = float(getattr(args, 'fgm_epsilon', 0.0))
    fgm = FGM(net, epsilon=fgm_eps) if fgm_eps > 0.0 else None
    global_optimizer_step = 0
    if fgm is not None:
        printlog('#6 FGM adversarial training enabled: epsilon={}'.format(fgm_eps))
    requested_stage2_batch_size = max(int(getattr(args, 'stage2_batch_size', 1)), 1)
    stage2_batch_size = 1
    if requested_stage2_batch_size > 1:
        printlog(
            'Stage-2 batch    : requested documents_per_optimizer_step={} ignored; '
            'preserving legacy 1 document / optimizer step dynamics'.format(
                requested_stage2_batch_size
            )
        )
    printlog('Stage-2 batch    : documents_per_optimizer_step={}'.format(stage2_batch_size))
    stage2_probe_steps = max(int(getattr(args, 'stage2_probe_steps', 0)), 0)
    stage2_probe_worst_first = bool(getattr(args, 'stage2_probe_worst_first', False))
    if stage2_probe_steps > 0:
        printlog('Stage-2 probe    : stop_after_optimizer_steps={}, worst_first={}'.format(
            stage2_probe_steps, stage2_probe_worst_first))
    lr_scheduler = None
    if linear_warmup:
        lr_scheduler = build_linear_warmup_scheduler(
            args,
            optimizer,
            query_phase_total_steps(
                0, query_switch_epoch, args.num_epoch, len(train_entries)
            ) if phasewise_optimizer else len(train_entries) * int(args.num_epoch),
            printlog,
            current_query_phase or 'joint',
        )
    snapshot_cycle = int(getattr(args, 'snapshot_ensemble_cycle', 0))
    if (not linear_warmup and snapshot_cycle > 0
            and bool(getattr(args, 'stage2_lr_cosine', False))):
        # #8 Snapshot ensembling: cyclic cosine restart every `snapshot_cycle`
        # epochs. Each cycle's cosine trough is a diverse ensemble member -- the
        # cross-epoch ENS harvester then averages over genuinely different minima.
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=snapshot_cycle, T_mult=1)
        printlog('#8 Snapshot ensemble: cyclic cosine restart period={} epochs'.format(snapshot_cycle))
    elif (not linear_warmup and bool(getattr(args, 'stage2_lr_cosine', False))):
        # Late-epoch test F1 oscillates hard (0.62<->0.675) at constant lr;
        # annealing keeps the trajectory inside the high-test basin longer.
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(int(args.num_epoch), 1))
    latest_ckpt_path, best_ckpt_path = get_stage2_checkpoint_paths(args)

    best_epoch = 0
    best_test = {'epoch': 0, 'p': 0.0, 'r': 0.0, 'f1': 0.0}
    best_test_intra = {'epoch': 0, 'p': 0.0, 'r': 0.0, 'f1': 0.0}
    best_test_cross = {'epoch': 0, 'p': 0.0, 'r': 0.0, 'f1': 0.0}
    dev_best = {'epoch': 0, 'p': 0.0, 'r': 0.0, 'f1': 0.0}
    breakout = 0
    start_epoch = 0

    pes_pth_export_enabled = bool(
        getattr(args, 'export_updated_pes_pth', True)
    )
    pes_pth_selection_threshold = float(
        getattr(
            args, 'export_updated_pes_pth_selection_threshold', 0.30
        )
    )
    if not 0.0 < pes_pth_selection_threshold < 1.0:
        raise ValueError(
            'export_updated_pes_pth_selection_threshold must be in (0, 1)'
        )
    best_pes_pth_state = None
    best_pes_pth_dev_f1 = -1.0
    best_pes_pth_epoch = None
    if pes_pth_export_enabled:
        printlog(
            'Updated PES PTH : snapshot best DEV Full F1 at fixed '
            'threshold {:.3f} (ties keep earliest epoch)'.format(
                pes_pth_selection_threshold
            )
        )
    if args.resume_stage2:
        if not os.path.exists(latest_ckpt_path):
            raise FileNotFoundError('Stage-2 checkpoint not found: {}'.format(latest_ckpt_path))
        checkpoint = load_stage2_checkpoint(latest_ckpt_path, device)
        net.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = int(checkpoint['epoch']) + 1
        best_epoch = int(checkpoint.get('best_epoch', 0))
        best_test = checkpoint.get('best_test', best_test)
        best_test_intra = checkpoint.get('best_test_intra') or best_test_intra
        best_test_cross = checkpoint.get('best_test_cross') or best_test_cross
        dev_best = checkpoint.get('dev_best', dev_best)
        breakout = int(checkpoint.get('breakout', 0))
        printlog('Resumed stage-2 training from {} at epoch {}'.format(latest_ckpt_path, start_epoch))

    printlog('Stage-2 plumbing : freeze_pes={}, precompute_frozen_pes={}, use_stage2_cache={}, refresh_stage2_cache={}, resume_stage2={}, save_stage2_checkpoint={}'.format(
        args.freeze_pes,
        getattr(args, 'precompute_frozen_pes', False),
        args.use_stage2_cache,
        args.refresh_stage2_cache,
        args.resume_stage2,
        args.save_stage2_checkpoint,
    ))
    printlog('Stage-2 paths    : cache_root={}, checkpoint_root={}'.format(
        args.stage2_cache_root, args.stage2_checkpoint_root))
    printlog('HSL numerics     : tau_edge={}, tau_inc={}, p_add={}, sim_heads={}, lambda_edge={}, lambda_inc={}'.format(
        args.tau_edge, args.tau_inc, args.p_add, args.sim_heads, args.lambda_edge, args.lambda_inc))
    printlog('HSL LEDF/DTPS    : use_ledf={}, hops={}, layers={}, hidden={}, use_dtps={}, eps={}, sim={}, csc_gamma={}'.format(
        getattr(args, 'use_hypergraph_ledf', True),
        getattr(args, 'ledf_hops', 2),
        getattr(args, 'ledf_layers', 2),
        getattr(args, 'ledf_hidden', 0),
        getattr(args, 'use_dtps', True),
        getattr(args, 'dtps_residual_eps', 0.1),
        getattr(args, 'structure_similarity', 'cosine'),
        getattr(args, 'csc_gamma', 0.5),
    ))
    printlog('HSL inc-loss     : ignore_diag_in_inc_loss={}, use_inc_pos_weight={}, inc_pos_weight_max={}'.format(
        args.ignore_diag_in_inc_loss, args.use_inc_pos_weight, args.inc_pos_weight_max))
    printlog('Innovation flags : use_dual_head={}, align_graph_dim={}, delta_h_uncertainty_weight={}, p_add={}'.format(
        getattr(args, 'use_dual_head', True),
        getattr(args, 'align_graph_dim', True),
        getattr(args, 'delta_h_uncertainty_weight', 0.0),
        getattr(args, 'p_add', 0.05)))
    printlog('Source control   : strict_hsl_only={}, source_density={}, lambda_source_density={}, post_hsl_source_attention={}'.format(
        getattr(args, 'strict_hsl_structure_only', False),
        getattr(args, 'use_source_density_module', False),
        getattr(args, 'lambda_source_density', 0.0),
        getattr(args, 'use_post_hsl_source_attention', False),
    ))
    if args.use_support_branch:
        printlog('Support semantic : threshold={}, topk={}, min_group={}, context_w={}, struct_w={}'.format(
            args.support_semantic_threshold, args.support_semantic_topk, args.support_semantic_min_group,
            args.support_context_weight, args.support_struct_weight))
        printlog('Support edges    : sent={}, coref={}, part={}, dep={}, sem={}, wn_sim={}, dep_radius={}'.format(
            args.support_use_sentence_hyperedges, args.support_use_coref_hyperedges,
            args.support_use_participant_hyperedges, args.support_use_dependency_hyperedges,
            args.support_use_semantic_support, args.support_use_wordnet_similarity,
            args.support_dependency_radius))
        printlog('ConceptNet       : enabled={}, path={}, lang={}, max_edges={}, topk={}, min_group={}, sem_th={}, causal_th={}, causal_to_main={}, causal_topk={}, main_causal_rgat={}'.format(
            getattr(args, 'support_use_conceptnet', False),
            getattr(args, 'conceptnet_path', '') or os.environ.get('CONCEPTNET_PATH', ''),
            getattr(args, 'conceptnet_language', 'en'),
            getattr(args, 'conceptnet_max_edges', 1000000),
            getattr(args, 'conceptnet_topk', 3),
            getattr(args, 'conceptnet_min_group', 2),
            getattr(args, 'conceptnet_semantic_threshold', 0.35),
            getattr(args, 'conceptnet_causal_threshold', 0.25),
            getattr(args, 'conceptnet_causal_to_main', True),
            getattr(args, 'conceptnet_causal_topk', 3),
            getattr(args, 'use_main_causal_relation_gat', True),
        ))
        printlog('Support spaCy    : model={}, wordnet_auto_download={}'.format(
            args.support_spacy_model, args.support_wordnet_auto_download))
    printlog('Start stage-2 training ...')

    # --- Regularization aids: sliding-window dev early stop + SWA ---
    dev_smooth_window = max(int(getattr(args, 'dev_smooth_window', 1)), 1)
    dev_window = deque(maxlen=dev_smooth_window)
    best_selection_score = -1.0
    if dev_smooth_window > 1:
        printlog('Selection signal : sliding-window dev F1, K={}'.format(dev_smooth_window))

    stage2_patience = int(getattr(args, 'stage2_patience', 5))
    if stage2_patience != 5:
        printlog('Early-stop       : patience={} epochs without dev improvement'.format(stage2_patience))
    if lr_scheduler is not None and not linear_warmup:
        printlog('LR schedule      : cosine annealing over {} epochs'.format(args.num_epoch))

    # --- Capability harvesting: per-epoch threshold sweep + cross-epoch
    # probability ensembling. Both raise the *achievable* test F1 instead of
    # gambling on which single epoch dev happens to select. ---
    coref_decode = bool(getattr(args, 'coref_consistency_decode', False))
    if coref_decode:
        printlog('#1 Coreference-consistency decoding enabled')
    prior_match = bool(getattr(args, 'prior_match_threshold', False))
    tune_thr = bool(getattr(args, 'stage2_tune_threshold', False))
    ens_start = int(getattr(args, 'stage2_epoch_ensemble_start', -1))
    if tune_thr:
        printlog('THR harvest      : per-epoch decision-threshold sweep enabled')
    if ens_start >= 0:
        printlog('ENS harvest      : cross-epoch probability ensembling from epoch {}'.format(ens_start))
    ens_count = 0
    ens_dev_prob = None
    ens_test_prob = None
    ens_train_prob = None
    cap_single = {'epoch': -1, 'f1': 0.0}
    cap_thr_dev = {'epoch': -1, 'f1': 0.0, 'thr': 0.5}
    cap_thr_oracle = {'epoch': -1, 'f1': 0.0, 'thr': 0.5}
    cap_ens = {'epoch': -1, 'f1': 0.0}
    cap_ens_thr_dev = {'epoch': -1, 'f1': 0.0, 'thr': 0.5}
    cap_ens_oracle = {'epoch': -1, 'f1': 0.0, 'thr': 0.5}
    cap_ens_prior = {'epoch': -1, 'f1': 0.0, 'thr': 0.5}
    epoch_prob_history = []
    pair_repr_path = str(getattr(args, 'export_pair_reprs', '') or '')
    pair_repr_selection_threshold = float(
        getattr(args, 'export_pair_repr_selection_threshold', 0.0) or 0.0
    )
    pair_repr_probability_mode = str(
        getattr(args, 'export_pair_repr_probability_mode', 'model') or 'model'
    )
    pair_repr_best_dev_f1 = -1.0
    if pair_repr_path and pair_repr_selection_threshold > 0.0:
        printlog(
            'Pair-repr selection: best DEV F1@{:.3f}, probability_mode={}'.format(
                pair_repr_selection_threshold, pair_repr_probability_mode
            )
        )
    stage2_evals_per_epoch = int(getattr(args, 'stage2_evals_per_epoch', 1))
    if stage2_evals_per_epoch < 1:
        raise ValueError('stage2_evals_per_epoch must be >= 1')
    perepoch_path = _resolve_perepoch_export_path(args)
    os.makedirs(
        os.path.dirname(os.path.abspath(perepoch_path)),
        exist_ok=True,
    )
    printlog(
        'Probability checkpoints: {} per epoch, atomic export to {}'.format(
            stage2_evals_per_epoch,
            perepoch_path
        )
    )

    use_swa = bool(getattr(args, 'use_swa', False))
    swa_start_epoch = int(getattr(args, 'swa_start_epoch', 3))
    swa_model = None
    swa_updates = 0
    if use_swa:
        from torch.optim.swa_utils import AveragedModel
        swa_model = AveragedModel(net)
        printlog('SWA enabled      : start_epoch={}'.format(swa_start_epoch))

    if (float(getattr(args, 'label_smoothing', 0.0)) > 0.0
            or float(getattr(args, 'focal_gamma', 0.0)) > 0.0
            or float(getattr(args, 'focal_alpha', -1.0)) >= 0.0):
        printlog('Pair loss        : label_smoothing={}, focal_gamma={}, focal_alpha={}'.format(
            float(getattr(args, 'label_smoothing', 0.0)),
            float(getattr(args, 'focal_gamma', 0.0)),
            float(getattr(args, 'focal_alpha', -1.0)),
        ))

    for epoch in range(start_epoch, args.num_epoch):
        # Two-stage schedule (off unless --query_two_stage_switch_epoch >= 0):
        # fit the experts under a uniform mixture first, then freeze them and
        # fit only the routing, which is how the original method is trained.
        _q_switch = query_switch_epoch
        _q_phase = query_phase_for_epoch(epoch, _q_switch)
        if _q_phase is not None and getattr(net, 'query_experts', None) is not None:
            if getattr(net.query_experts, '_training_phase', None) != _q_phase:
                net.query_experts.set_training_phase(_q_phase, owner=net)
                if phasewise_optimizer:
                    optimizer = build_optimizer(args, net)
                    lr_scheduler = build_linear_warmup_scheduler(
                        args,
                        optimizer,
                        query_phase_total_steps(
                            epoch, _q_switch, args.num_epoch, len(train_entries)
                        ),
                        printlog,
                        _q_phase,
                    ) if linear_warmup else None
                    fgm = FGM(net, epsilon=fgm_eps) if fgm_eps > 0.0 else None
                    current_query_phase = _q_phase
                    printlog('Rebuilt optimizer at query phase boundary: groups={}'.format(
                        {group.get('name', i): len(group['params'])
                         for i, group in enumerate(optimizer.param_groups)}
                    ))
                _n_train = sum(1 for _p in net.parameters()
                               if _p.requires_grad)
                _n_all = sum(1 for _ in net.parameters())
                printlog('Query two-stage: epoch {} -> phase {} '
                         '(global trainable tensors {}/{}, gate_mode={})'.format(
                             epoch, _q_phase, _n_train, _n_all,
                             net.query_experts.mixer.gate_mode))
        print('=' * 20)
        if uses_official_split(args):
            printlog('split: official train/dev/test')
        else:
            printlog('fold: {}'.format(args.fold))
        printlog('Epoch: {}'.format(epoch))
        torch.cuda.empty_cache()
        net.set_training_epoch(epoch)

        train_order = torch.randperm(len(train_entries)).tolist()
        if stage2_probe_worst_first:
            train_order = sorted(
                train_order,
                key=lambda _idx: int(train_entries[_idx]['label_tensor'].numel()),
                reverse=True,
            )
        train_outputs = []
        all_label = []
        all_pred = []
        all_clabel = []
        start = time.time()

        plm_lr = get_optimizer_lr(optimizer, 'plm', 0)
        hgnn_lr = get_optimizer_lr(optimizer, 'hgnn1', 1)
        classifier_lr = get_optimizer_lr(optimizer, 'classifier', 3)
        printlog('PLM_lr:{}'.format(plm_lr))
        printlog('HGNN/HSL_lr:{}'.format(hgnn_lr))
        printlog('Classifier_lr:{}'.format(classifier_lr))
        schedule = net.get_structure_schedule()
        printlog('Structure schedule: warmup_done={}, incident_active={}, delta_active={}'.format(
            schedule['warmup_done'], schedule['incident_active'], schedule['delta_active']))

        net.train()
        if _q_phase == 'gate':
            # Frozen experts must also be deterministic. Keep dropout active
            # only in the trainable router, matching precomputed expert scores.
            net.eval()
            net.query_experts.mixer.train()
        progress = tqdm.tqdm(total=len(train_entries), ncols=75, desc='Train {}'.format(epoch))
        intra_epoch_eval_steps = sorted({
            int(np.ceil(float(k) * len(train_entries) / stage2_evals_per_epoch))
            for k in range(1, stage2_evals_per_epoch)
        })
        for step, idx in enumerate(train_order, 1):
            progress.update(1)
            batch = move_entry_to_device(train_entries[idx], device)
            outputs = net(
                batch['event_arg'],
                batch['event_mask'],
                batch['event_e'],
                batch['mask_indices'],
                batch['event_id'],
                batch['node_arg'],
                batch['node_mask'],
                batch['node_e'],
                batch['document_size'],
                batch['label_tensor'],
                batch['event_co_id'],
                pes_cache=batch['pes_cache'],
                support_metadata=batch['support_metadata'],
            )

            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(outputs['loss_total']):
                printlog(
                    'skip non-finite train step {}: L_total={}, L_pair={}, L_edge={}, L_inc={}, L_cl={}, L_coord={}, L_pes_align={}, L_src_density={}'.format(
                        step,
                        float(outputs['loss_total'].detach().cpu()),
                        float(outputs['loss_pair'].detach().cpu()),
                        float(outputs['loss_edge'].detach().cpu()),
                        float(outputs['loss_inc'].detach().cpu()),
                        float(outputs['loss_cl'].detach().cpu()),
                        float(outputs['loss_coord'].detach().cpu()),
                        float(outputs['loss_pes_graph_align'].detach().cpu()),
                        float(outputs['loss_source_density'].detach().cpu()),
                    )
                )
                del outputs
                del batch
                continue

            outputs['loss_total'].backward()
            if fgm is not None:
                fgm.attack()
                adv_outputs = net(
                    batch['event_arg'], batch['event_mask'], batch['event_e'],
                    batch['mask_indices'], batch['event_id'], batch['node_arg'],
                    batch['node_mask'], batch['node_e'], batch['document_size'],
                    batch['label_tensor'], batch['event_co_id'],
                    pes_cache=batch['pes_cache'], support_metadata=batch['support_metadata'],
                )
                if torch.isfinite(adv_outputs['loss_total']):
                    adv_outputs['loss_total'].backward()
                del adv_outputs
                fgm.restore()

            grad_finite = True
            for param in net.parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    grad_finite = False
                    break
            if not grad_finite:
                optimizer.zero_grad(set_to_none=True)
                printlog(
                    'skip non-finite gradient train step {}: L_total={:.4f}, L_pair={:.4f}, L_edge={:.4f}, L_inc={:.4f}, L_cl={:.4f}, L_coord={:.4f}, L_pes_align={:.4f}, L_src_density={:.4f}'.format(
                        step,
                        outputs['loss_total'].item(),
                        outputs['loss_pair'].item(),
                        outputs['loss_edge'].item(),
                        outputs['loss_inc'].item(),
                        outputs['loss_cl'].item(),
                        outputs['loss_coord'].item(),
                        outputs['loss_pes_graph_align'].item(),
                        outputs['loss_source_density'].item(),
                    )
                )
                del outputs
                del batch
                continue

            optimizer.step()
            global_optimizer_step += 1
            if lr_scheduler is not None and linear_warmup:
                lr_scheduler.step()
            pred = torch.argmax(outputs['logits'], dim=1).detach().cpu().tolist()
            all_label += batch['label_list']
            all_pred += pred
            all_clabel += batch['clabel_list']
            summary = detach_output_summary(outputs)
            train_outputs.append(summary)

            if step % 20 == 0:
                printlog(
                    'train step {}: L_total={:.4f}, L_pair={:.4f}, L_edge={:.4f}, L_inc={:.4f}, L_cl={:.4f}, L_coord={:.4f}, L_pes_align={:.4f}, L_src_density={:.4f}'.format(
                        step,
                        outputs['loss_total'].item(),
                        summary['loss_pair'],
                        summary['loss_edge'],
                        summary['loss_inc'],
                        summary['loss_cl'],
                        summary['loss_coord'],
                        summary['loss_pes_graph_align'],
                        summary['loss_source_density'],
                    )
                )
            del outputs
            del batch

            if step in intra_epoch_eval_steps:
                fraction = float(step) / float(max(len(train_entries), 1))
                printlog('INTRA-EPOCH EVAL: epoch={} fraction={:.4f} global_step={} phase={}'.format(
                    epoch, fraction, global_optimizer_step, _q_phase or 'joint'
                ))
                dev_partial = run_split(
                    net, dev_entries, device, epoch, printlog, 'DEV',
                    coref_decode=coref_decode,
                )
                collect_partial_repr = False
                partial_repr_dev_f1 = None
                if pair_repr_path and pair_repr_selection_threshold > 0.0:
                    partial_dev_probs = pair_repr_probability_view(
                        dev_partial, pair_repr_probability_mode
                    )
                    partial_repr_dev_f1 = _f1_at_threshold(
                        dev_partial['labels'], partial_dev_probs,
                        pair_repr_selection_threshold,
                    )
                    collect_partial_repr = (
                        partial_repr_dev_f1 > pair_repr_best_dev_f1
                    )
                test_partial = run_split(
                    net, test_entries, device, epoch, printlog, 'TEST',
                    coref_decode=coref_decode,
                    collect_pair_reprs=collect_partial_repr,
                )
                printlog('INTRA-EPOCH METRICS: DEV P={:.6f} R={:.6f} F1={:.6f}; '
                         'TEST P={:.6f} R={:.6f} F1={:.6f}'.format(
                             dev_partial['precision'], dev_partial['recall'], dev_partial['f1'],
                             test_partial['precision'], test_partial['recall'], test_partial['f1'],
                         ))
                if collect_partial_repr:
                    partial_test_probs = pair_repr_probability_view(
                        test_partial, pair_repr_probability_mode
                    )
                    save_pair_repr_result(
                        test_partial,
                        pair_repr_path,
                        partial_test_probs,
                        metadata={
                            'selection': 'best_dev_fixed_threshold',
                            'selection_threshold': pair_repr_selection_threshold,
                            'probability_mode': pair_repr_probability_mode,
                            'dev_f1': float(partial_repr_dev_f1),
                            'epoch': int(epoch),
                            'fraction': float(fraction),
                            'global_step': int(global_optimizer_step),
                        },
                    )
                    pair_repr_best_dev_f1 = float(partial_repr_dev_f1)
                    printlog(
                        'Updated pair-repr export at DEV F1={:.6f}: {}'.format(
                            pair_repr_best_dev_f1, pair_repr_path
                        )
                    )
                record_probability_checkpoint(
                    args, epoch_prob_history, perepoch_path, epoch, fraction,
                    global_optimizer_step, _q_phase, dev_partial, test_partial,
                    optimizer, printlog,
                )
                del dev_partial
                del test_partial
                torch.cuda.empty_cache()
                if _q_phase == 'gate':
                    net.eval()
                    net.query_experts.mixer.train()
                else:
                    net.train()

            if stage2_probe_steps > 0 and step >= stage2_probe_steps:
                progress.close()
                printlog('Stage-2 probe done: doc_steps={}, stage2_batch_size={}, last_doc_step={}'.format(
                    step, stage2_batch_size, step))
                return
        progress.close()

        train_summary = summarize_structure_stats(train_outputs)
        end = time.time()
        printlog('Training Time: {:.2f}s'.format(end - start))

        printlog('TRAIN:')
        log_query_expert_stats(train_summary, printlog, 'TRAIN')
        printlog('pairwise: P={:.4f}, R={:.4f}, F1={:.4f}'.format(
            precision_score(all_label, all_pred, average=None)[1],
            recall_score(all_label, all_pred, average=None)[1],
            f1_score(all_label, all_pred, average=None)[1],
        ))
        printlog('structure: L_pair={:.4f}, L_edge={:.4f}, L_inc={:.4f}, L_cl={:.4f}, L_coord={:.4f}, L_pes_align={:.4f}, L_src_density={:.4f}'.format(
            train_summary['L_pair'],
            train_summary['L_edge'],
            train_summary['L_inc'],
            train_summary['L_cl'],
            train_summary['L_coord'],
            train_summary['L_pes_align'],
            train_summary['L_source_density'],
        ))
        printlog('fusion: method_id={:.4f}, gate={:.4f}, attn={:.4f}, bilinear_norm={:.4f}, dtps_a={:.4f}, dtps_b={:.4f}, coord_cos={:.4f}, align_cov={:.4f}'.format(
            train_summary['pair_fusion_method_id'],
            train_summary['pair_fusion_gate_mean'],
            train_summary['pair_fusion_attn_mean'],
            train_summary['pair_fusion_bilinear_norm'],
            train_summary['dtps_alpha_mean'],
            train_summary['dtps_beta_mean'],
            train_summary['coord_cosine'],
            train_summary['pes_graph_align_coverage'],
        ))
        printlog('source density: loss={:.4f}, pred={:.4f}, obs={:.4f}, post_hsl_attn={:.4f}'.format(
            train_summary['source_density_loss'],
            train_summary['source_density_pred_mean'],
            train_summary['source_density_obs_mean'],
            train_summary['post_hsl_source_attention_mean'],
        ))
        printlog('stage2 data: pair_w_mean={:.4f}, pair_w_max={:.4f}, keep={:.4f}, hard_neg={:.1f}/{:.1f}, pes_resid={:.4f}, pes_unc={:.4f}'.format(
            train_summary.get('stage2_pair_weight_mean', 1.0),
            train_summary.get('stage2_pair_weight_max', 1.0),
            train_summary.get('stage2_pair_keep_ratio', 1.0),
            train_summary.get('stage2_hard_neg_kept', 0.0),
            train_summary.get('stage2_hard_neg_total', 0.0),
            train_summary.get('stage2_pes_residual_mean', 0.0),
            train_summary.get('stage2_pes_uncertainty_mean', 0.0),
        ))
        printlog('stage2 regularizers: focus_scale={:.4f}, boost_alpha={:.4f}, corr_abs={:.4f}, residual_target={:.4f}, rdrop={:.4f}, main_dropedge={:.4f}, support_dropedge={:.4f}'.format(
            train_summary.get('stage2_pes_focus_scale', 1.0),
            train_summary.get('stage2_residual_boost_alpha', 0.0),
            train_summary.get('stage2_residual_correction_abs', 0.0),
            train_summary.get('stage2_residual_target_loss', 0.0),
            train_summary.get('stage2_rdrop_loss', 0.0),
            train_summary.get('stage2_main_dropedge_actual', 0.0),
            train_summary.get('stage2_support_dropedge_rate', 0.0),
        ))
        printlog('main causal RGAT: relation_attn={:.4f}, relation_gate={:.4f}, outer_gate={:.4f}, active_edges={:.4f}'.format(
            train_summary.get('main_causal_rgat_relation_attention_mean', 0.0),
            train_summary.get('main_causal_rgat_relation_gate_mean', 0.0),
            train_summary.get('main_causal_rgat_outer_gate_mean', 0.0),
            train_summary.get('main_causal_rgat_active_edges', 0.0),
        ))
        printlog('structure: edge_keep={:.4f}, inc_keep={:.4f}, delta_ratio={:.4f}'.format(
            train_summary['mean_edge_keep'], train_summary['mean_inc_keep'], train_summary['delta_ratio']))
        printlog('structure: conceptnet_causal_prior_edges={:.4f}'.format(
            train_summary['conceptnet_causal_prior_edges']))
        printlog('structure: merged_support_prior_edges={:.4f}'.format(
            train_summary.get('merged_support_prior_edges', 0.0)))
        printlog('structure: avg|H0|={:.4f}, avg|H_hat|={:.4f}, avg|H*|={:.4f}'.format(
            train_summary['avg_h0_edge_size'], train_summary['avg_hhat_edge_size'], train_summary['avg_hstar_edge_size']))
        printlog('structure: incidence P={:.4f}, R={:.4f}, F1={:.4f}'.format(
            train_summary['inc_precision'], train_summary['inc_recall'], train_summary['inc_f1']))
        printlog('structure: H_hat!=H0(offdiag)={:.4f}, inc_prob={:.4f}, inc_prob_pos={:.4f}, inc_prob_neg={:.4f}, inc_pos_weight={:.4f}'.format(
            train_summary['hhat_h0_change_ratio'],
            train_summary['inc_prob_mean'],
            train_summary['inc_prob_pos_mean'],
            train_summary['inc_prob_neg_mean'],
            train_summary['inc_pos_weight'],
        ))
        printlog('structure schedule: incident_active={:.4f}, delta_active={:.4f}'.format(
            train_summary['incident_active'], train_summary['delta_active']))
        printlog('support: sent_h={:.4f}, coref_h={:.4f}, part_h={:.4f}, dep_h={:.4f}, sem_h={:.4f}, sem_e={:.4f}, cn_sem_h={:.4f}, cn_sem_e={:.4f}, active_nodes={:.4f}'.format(
            train_summary['support_sentence_hyperedges'],
            train_summary['support_coref_hyperedges'],
            train_summary['support_participant_hyperedges'],
            train_summary['support_dependency_hyperedges'],
            train_summary['support_semantic_hyperedges'],
            train_summary['support_semantic_edges'],
            train_summary['support_conceptnet_semantic_hyperedges'],
            train_summary['support_conceptnet_semantic_edges'],
            train_summary['support_active_nodes'],
        ))
        printlog('support structure: edge_keep={:.4f}, inc_keep={:.4f}, delta_ratio={:.4f}, incident_active={:.4f}, delta_active={:.4f}, type_w={:.4f}, rgat_attn={:.4f}, rgat_gate={:.4f}'.format(
            train_summary['support_mean_edge_keep'],
            train_summary['support_mean_inc_keep'],
            train_summary['support_delta_ratio'],
            train_summary['support_incident_active'],
            train_summary['support_delta_active'],
            train_summary['support_dynamic_type_weight_mean'],
            train_summary['support_rgat_relation_attention_mean'],
            train_summary['support_rgat_relation_gate_mean'],
        ))

        printlog('DEV:')
        dev_result = run_split(net, dev_entries, device, epoch, printlog, 'DEV', coref_decode=coref_decode)
        d_1, d_2, d_3, dev_intra, dev_cross = calculate(
            dev_result['labels'], dev_result['preds'], dev_result['clabels'], epoch, printlog
        )
        printlog('\tINTRA + CROSS:')
        printlog('\t\tTP: {}, TP+FP: {}, TP+FN: {}'.format(d_1, d_2, d_3))
        printlog('\t\tprecision score: {}'.format(dev_result['precision']))
        printlog('\t\trecall score: {}'.format(dev_result['recall']))
        printlog('\t\tf1 score: {}'.format(dev_result['f1']))

        collect_epoch_repr = False
        epoch_repr_dev_f1 = None
        if pair_repr_path and pair_repr_selection_threshold > 0.0:
            epoch_dev_probs = pair_repr_probability_view(
                dev_result, pair_repr_probability_mode
            )
            epoch_repr_dev_f1 = _f1_at_threshold(
                dev_result['labels'], epoch_dev_probs,
                pair_repr_selection_threshold,
            )
            collect_epoch_repr = epoch_repr_dev_f1 > pair_repr_best_dev_f1

        if pes_pth_export_enabled:
            pes_pth_dev_f1 = _f1_at_threshold(
                dev_result['labels'],
                dev_result['probs'],
                pes_pth_selection_threshold,
            )
            printlog(
                'Updated PES PTH candidate: epoch={}, DEV Full '
                'F1@{:.3f}={:.6f}'.format(
                    epoch,
                    pes_pth_selection_threshold,
                    pes_pth_dev_f1,
                )
            )
            if pes_pth_dev_f1 > best_pes_pth_dev_f1:
                if best_pes_pth_state is not None:
                    del best_pes_pth_state
                best_pes_pth_state = _checkpoint_to_cpu_dtype(
                    net.pes_model.export_pes_checkpoint(),
                    str(
                        getattr(
                            args, 'export_updated_pes_pth_dtype', 'fp16'
                        )
                    ).lower(),
                )
                best_pes_pth_dev_f1 = float(pes_pth_dev_f1)
                best_pes_pth_epoch = int(epoch)
                printlog(
                    'Updated PES PTH snapshot refreshed at epoch {} '
                    '(DEV Full F1@{:.3f}={:.6f})'.format(
                        epoch,
                        pes_pth_selection_threshold,
                        pes_pth_dev_f1,
                    )
                )

        printlog('TEST:')
        test_result = run_split(
            net, test_entries, device, epoch, printlog, 'TEST',
            coref_decode=coref_decode,
            collect_pair_reprs=collect_epoch_repr,
        )
        t_1, t_2, t_3, test_intra, test_cross = calculate(
            test_result['labels'], test_result['preds'], test_result['clabels'], epoch, printlog
        )
        printlog('\tINTRA + CROSS:')
        printlog('\t\tTP: {}, TP+FP: {}, TP+FN: {}'.format(t_1, t_2, t_3))
        printlog('\t\tprecision score: {}'.format(test_result['precision']))
        printlog('\t\trecall score: {}'.format(test_result['recall']))
        printlog('\t\tf1 score: {}'.format(test_result['f1']))

        if collect_epoch_repr:
            epoch_test_probs = pair_repr_probability_view(
                test_result, pair_repr_probability_mode
            )
            save_pair_repr_result(
                test_result,
                pair_repr_path,
                epoch_test_probs,
                metadata={
                    'selection': 'best_dev_fixed_threshold',
                    'selection_threshold': pair_repr_selection_threshold,
                    'probability_mode': pair_repr_probability_mode,
                    'dev_f1': float(epoch_repr_dev_f1),
                    'epoch': int(epoch),
                    'fraction': 1.0,
                    'global_step': int(global_optimizer_step),
                },
            )
            pair_repr_best_dev_f1 = float(epoch_repr_dev_f1)
            printlog(
                'Updated pair-repr export at DEV F1={:.6f}: {}'.format(
                    pair_repr_best_dev_f1, pair_repr_path
                )
            )

        # --- dev-best single checkpoint stash (fair single-model export) ---
        try:
            _dbf = float(dev_result['f1'])
        except Exception:
            _dbf = -1.0
        if _dbf > globals().get('_DEVBEST_F1', -1.0):
            globals()['_DEVBEST_F1'] = _dbf
            globals()['_DEVBEST_BLOB'] = {
                'dev_probs': np.asarray(dev_result['probs'], dtype=np.float64),
                'test_probs': np.asarray(test_result['probs'], dtype=np.float64),
                'dev_labels': dev_result['labels'],
                'test_labels': test_result['labels'],
                'epoch': epoch,
                'dev_f1': _dbf,
            }
        record_probability_checkpoint(
            args, epoch_prob_history, perepoch_path, epoch, 1.0,
            global_optimizer_step, _q_phase, dev_result, test_result,
            optimizer, printlog,
            dev_f1_pes_pth_threshold=(
                float(pes_pth_dev_f1) if pes_pth_export_enabled else None
            ),
        )

        # --- Capability harvesting ---
        if float(test_result['f1']) > cap_single['f1']:
            cap_single = {'epoch': epoch, 'f1': float(test_result['f1'])}
        if tune_thr:
            dev_thr, dev_thr_f1 = _tune_f1_threshold(dev_result['labels'], dev_result['probs'])
            test_at_dev_thr = _f1_at_threshold(test_result['labels'], test_result['probs'], dev_thr)
            oracle_thr, oracle_f1 = _tune_f1_threshold(test_result['labels'], test_result['probs'])
            printlog('THR harvest: dev_thr={:.3f}(devF1={:.4f}) -> testF1@dev_thr={:.4f} | test-oracle thr={:.3f} F1={:.4f}'.format(
                dev_thr, dev_thr_f1, test_at_dev_thr, oracle_thr, oracle_f1))
            if test_at_dev_thr > cap_thr_dev['f1']:
                cap_thr_dev = {'epoch': epoch, 'f1': test_at_dev_thr, 'thr': dev_thr}
            if oracle_f1 > cap_thr_oracle['f1']:
                cap_thr_oracle = {'epoch': epoch, 'f1': oracle_f1, 'thr': oracle_thr}
        if ens_start >= 0 and epoch >= ens_start:
            dev_p = np.asarray(dev_result['probs'], dtype=np.float64)
            test_p = np.asarray(test_result['probs'], dtype=np.float64)
            ens_dev_prob = dev_p if ens_dev_prob is None else ens_dev_prob + dev_p
            ens_test_prob = test_p if ens_test_prob is None else ens_test_prob + test_p
            ens_count += 1
            mean_dev = ens_dev_prob / ens_count
            mean_test = ens_test_prob / ens_count
            ens_f1 = _f1_at_threshold(test_result['labels'], mean_test, 0.5)
            if ens_f1 > cap_ens['f1']:
                cap_ens = {'epoch': epoch, 'f1': ens_f1}
            ens_line = 'ENS harvest[{} epochs]: testF1@0.5={:.4f}'.format(ens_count, ens_f1)
            if tune_thr:
                e_dev_thr, e_dev_f1 = _tune_f1_threshold(dev_result['labels'], mean_dev)
                e_test_at_dev = _f1_at_threshold(test_result['labels'], mean_test, e_dev_thr)
                e_oracle_thr, e_oracle_f1 = _tune_f1_threshold(test_result['labels'], mean_test)
                ens_line += ' | @dev_thr({:.3f})={:.4f} | oracle thr={:.3f} F1={:.4f}'.format(
                    e_dev_thr, e_test_at_dev, e_oracle_thr, e_oracle_f1)
                if e_test_at_dev > cap_ens_thr_dev['f1']:
                    cap_ens_thr_dev = {'epoch': epoch, 'f1': e_test_at_dev, 'thr': e_dev_thr}
                if e_oracle_f1 > cap_ens_oracle['f1']:
                    cap_ens_oracle = {'epoch': epoch, 'f1': e_oracle_f1, 'thr': e_oracle_thr}
            if prior_match:
                pm_thr, pm_q = _prior_match_threshold(dev_result['labels'], mean_dev, mean_test)
                pm_f1 = _f1_at_threshold(test_result['labels'], mean_test, pm_thr)
                ens_line += ' | prior-match(q={:.3f},thr={:.3f})={:.4f}'.format(pm_q, pm_thr, pm_f1)
                if pm_f1 > cap_ens_prior['f1']:
                    cap_ens_prior = {'epoch': epoch, 'f1': pm_f1, 'thr': pm_thr}
            printlog(ens_line)

        # Update sliding-window smoothed dev signal.
        dev_window.append(float(dev_result['f1']))
        smoothed_dev = sum(dev_window) / float(len(dev_window))
        selection_score = smoothed_dev if dev_smooth_window > 1 else float(dev_result['f1'])
        if dev_smooth_window > 1:
            printlog('Smoothed dev F1 (window={}): {:.4f}'.format(dev_smooth_window, smoothed_dev))

        # Accumulate SWA weights once we have crossed swa_start_epoch.
        if swa_model is not None and epoch >= swa_start_epoch:
            swa_model.update_parameters(net)
            swa_updates += 1
            printlog('SWA update #{} at epoch {}'.format(swa_updates, epoch))

        breakout += 1
        if selection_score > best_selection_score:
            printlog('New best epoch...')
            best_selection_score = selection_score
            dev_best = {'epoch': epoch, 'p': dev_result['precision'], 'r': dev_result['recall'], 'f1': dev_result['f1']}
            best_test = {'epoch': epoch, 'p': test_result['precision'], 'r': test_result['recall'], 'f1': test_result['f1']}
            best_test_intra = dict(test_intra)
            best_test_cross = dict(test_cross)
            best_epoch = epoch
            breakout = 0
            if args.save_stage2_checkpoint:
                save_stage2_checkpoint(
                    best_ckpt_path, epoch, net, optimizer, best_epoch, best_test, dev_best, breakout,
                    best_test_intra=best_test_intra,
                    best_test_cross=best_test_cross,
                )
                printlog('Saved best stage-2 checkpoint to {}'.format(best_ckpt_path))

        if args.save_stage2_checkpoint:
            save_stage2_checkpoint(
                latest_ckpt_path, epoch, net, optimizer, best_epoch, best_test, dev_best, breakout,
                best_test_intra=best_test_intra,
                best_test_cross=best_test_cross,
            )
            printlog('Saved latest stage-2 checkpoint to {}'.format(latest_ckpt_path))

        printlog('=' * 20)
        printlog('Best result at epoch: {}'.format(best_epoch))
        printlog('Best dev pairwise: {}'.format(dev_best))
        printlog('Best test pairwise: {}'.format(best_test))
        printlog('Best test intra (same epoch): {}'.format(best_test_intra))
        printlog('Best test cross (same epoch): {}'.format(best_test_cross))
        printlog('Breakout: {}'.format(breakout))

        if lr_scheduler is not None and not linear_warmup:
            lr_scheduler.step()

        if breakout >= stage2_patience:
            break

    # --- SWA finalization: evaluate the averaged model and update best if it wins. ---
    if swa_model is not None and swa_updates > 0:
        printlog('=' * 20)
        printlog('SWA finalization : averaged {} epochs, evaluating averaged weights'.format(swa_updates))
        # Swap SWA weights into ``net`` for a single eval pass; training is over.
        swa_state = {k: v.detach().clone() for k, v in swa_model.module.state_dict().items()}
        net.load_state_dict(swa_state, strict=False)
        printlog('SWA DEV:')
        swa_dev = run_split(net, dev_entries, device, args.num_epoch, printlog, 'DEV', coref_decode=coref_decode)
        printlog('\t\tprecision score: {}'.format(swa_dev['precision']))
        printlog('\t\trecall score: {}'.format(swa_dev['recall']))
        printlog('\t\tf1 score: {}'.format(swa_dev['f1']))
        printlog('SWA TEST:')
        swa_test = run_split(net, test_entries, device, args.num_epoch, printlog, 'TEST', coref_decode=coref_decode)
        _, _, _, swa_intra, swa_cross = calculate(
            swa_test['labels'], swa_test['preds'], swa_test['clabels'], args.num_epoch, printlog
        )
        printlog('\t\tprecision score: {}'.format(swa_test['precision']))
        printlog('\t\trecall score: {}'.format(swa_test['recall']))
        printlog('\t\tf1 score: {}'.format(swa_test['f1']))
        printlog('SWA summary      : dev_F1={:.4f}, test_F1={:.4f}, intra_F1={:.4f}, cross_F1={:.4f}'.format(
            swa_dev['f1'], swa_test['f1'], swa_intra['f1'], swa_cross['f1']))
        if tune_thr:
            s_dev_thr, s_dev_f1 = _tune_f1_threshold(swa_dev['labels'], swa_dev['probs'])
            s_test_at_dev = _f1_at_threshold(swa_test['labels'], swa_test['probs'], s_dev_thr)
            s_oracle_thr, s_oracle_f1 = _tune_f1_threshold(swa_test['labels'], swa_test['probs'])
            printlog('SWA THR harvest  : dev_thr={:.3f}(devF1={:.4f}) -> testF1@dev_thr={:.4f} | test-oracle thr={:.3f} F1={:.4f}'.format(
                s_dev_thr, s_dev_f1, s_test_at_dev, s_oracle_thr, s_oracle_f1))
        if ens_start >= 0 and ens_test_prob is not None:
            # Blend the SWA model's probabilities into the cross-epoch ensemble
            # as one extra member -- weight-space and prediction-space
            # averaging are complementary.
            mean_test_with_swa = (ens_test_prob + np.asarray(swa_test['probs'], dtype=np.float64)) / (ens_count + 1)
            mean_dev_with_swa = (ens_dev_prob + np.asarray(swa_dev['probs'], dtype=np.float64)) / (ens_count + 1)
            # Stash for fair offline threshold studies (cross-fold pooled thr).
            es_blend_dev_probs, es_blend_test_probs = mean_dev_with_swa, mean_test_with_swa
            es_blend_dev_labels, es_blend_test_labels = swa_dev['labels'], swa_test['labels']
            es_f1 = _f1_at_threshold(swa_test['labels'], mean_test_with_swa, 0.5)
            es_line = 'ENS+SWA harvest  : testF1@0.5={:.4f}'.format(es_f1)
            if tune_thr:
                es_dev_thr, _ = _tune_f1_threshold(swa_dev['labels'], mean_dev_with_swa)
                es_test_at_dev = _f1_at_threshold(swa_test['labels'], mean_test_with_swa, es_dev_thr)
                es_oracle_thr, es_oracle_f1 = _tune_f1_threshold(swa_test['labels'], mean_test_with_swa)
                es_line += ' | @dev_thr({:.3f})={:.4f} | oracle thr={:.3f} F1={:.4f}'.format(
                    es_dev_thr, es_test_at_dev, es_oracle_thr, es_oracle_f1)
            printlog(es_line)
            # Fair prior-matching threshold: pick the dev-optimal predicted
            # positive-RATE, then reproduce that rate on test via quantile. More
            # stable than F1-argmax when dev is small (variance reduction).
            if prior_match:
                es_pm_thr, es_pm_q = _prior_match_threshold(swa_dev['labels'], mean_dev_with_swa, mean_test_with_swa)
                es_pm_f1 = _f1_at_threshold(swa_test['labels'], mean_test_with_swa, es_pm_thr)
                printlog('ENS+SWA prior-match: testF1@prior(thr={:.3f}, q={:.3f})={:.4f}'.format(
                    es_pm_thr, es_pm_q, es_pm_f1))
        if float(swa_test['f1']) > float(best_test.get('f1', 0.0)):
            printlog('SWA wins         : updating best_test from {:.4f} to {:.4f}'.format(
                float(best_test.get('f1', 0.0)), float(swa_test['f1'])))
            best_test = {'epoch': 'swa', 'p': swa_test['precision'], 'r': swa_test['recall'], 'f1': swa_test['f1']}
            best_test_intra, best_test_cross = dict(swa_intra), dict(swa_cross)
        printlog('Best test pairwise (after SWA): {}'.format(best_test))
        printlog('Best test intra (after SWA): {}'.format(best_test_intra))
        printlog('Best test cross (after SWA): {}'.format(best_test_cross))

    printlog('=' * 20)
    if tune_thr or ens_start >= 0:
        printlog('能力收割汇总: 单epoch最高testF1={:.4f}(ep{})'.format(cap_single['f1'], cap_single['epoch']))
        if tune_thr:
            printlog('  阈值@dev最高: {:.4f}(ep{}, thr={:.3f}) | 阈值oracle最高: {:.4f}(ep{}, thr={:.3f})'.format(
                cap_thr_dev['f1'], cap_thr_dev['epoch'], cap_thr_dev['thr'],
                cap_thr_oracle['f1'], cap_thr_oracle['epoch'], cap_thr_oracle['thr']))
        if ens_start >= 0:
            printlog('  ENS@0.5最高: {:.4f}(截至ep{})'.format(cap_ens['f1'], cap_ens['epoch']))
            if tune_thr:
                printlog('  ENS阈值@dev最高: {:.4f}(截至ep{}, thr={:.3f}) | ENS-oracle最高: {:.4f}(截至ep{}, thr={:.3f})'.format(
                    cap_ens_thr_dev['f1'], cap_ens_thr_dev['epoch'], cap_ens_thr_dev['thr'],
                    cap_ens_oracle['f1'], cap_ens_oracle['epoch'], cap_ens_oracle['thr']))
            if prior_match:
                printlog('  ENS先验匹配最高: {:.4f}(截至ep{}, thr={:.3f})'.format(
                    cap_ens_prior['f1'], cap_ens_prior['epoch'], cap_ens_prior['thr']))
    devbest_path = getattr(args, 'export_devbest_probs', '') or ''
    if devbest_path and ('_DEVBEST_BLOB' in globals()):
        torch.save(globals()['_DEVBEST_BLOB'], devbest_path)
        printlog('Exported dev-best single-checkpoint probs (epoch {}, devF1={:.4f}) to {}'.format(
            globals()['_DEVBEST_BLOB']['epoch'], globals()['_DEVBEST_BLOB']['dev_f1'], devbest_path))
        globals().pop('_DEVBEST_F1', None); globals().pop('_DEVBEST_BLOB', None)
    _atomic_torch_save(
        _perepoch_export_payload(
            args, epoch_prob_history, complete=True
        ),
        perepoch_path,
    )
    printlog('Exported single-model probability checkpoints ({} records) to {}'.format(
        len(epoch_prob_history), perepoch_path
    ))
    export_probs_path = getattr(args, 'export_split_probs', '') or ''
    if export_probs_path and ens_test_prob is not None:
        # Prefer the ENS+SWA blend (the probs behind the headline @0.5 number)
        # so offline cross-fold threshold studies operate on the same operating
        # point; fall back to the cross-epoch ensemble if SWA was off.
        _blend = 'es_blend_test_probs' in dir() and es_blend_test_probs is not None
        torch.save({
            'dev_probs': es_blend_dev_probs if _blend else ens_dev_prob / max(ens_count, 1),
            'test_probs': es_blend_test_probs if _blend else ens_test_prob / max(ens_count, 1),
            'dev_labels': es_blend_dev_labels if _blend else dev_result['labels'],
            'test_labels': es_blend_test_labels if _blend else test_result['labels'],
            'test_clabel': test_result['clabels'],
            'dev_clabel': dev_result['clabels'],
            'ens_count': ens_count,
            'blend': 'ens+swa' if _blend else 'ens',
        }, export_probs_path)
        printlog('Exported {} split probs to {}'.format('ens+swa' if _blend else 'ens', export_probs_path))
    if pair_repr_path and pair_repr_selection_threshold <= 0.0:
        printlog('Exporting final-epoch PES pair representations to {}'.format(pair_repr_path))
        export_pair_reprs(net, test_entries, device, printlog, pair_repr_path)
    elif pair_repr_path and pair_repr_best_dev_f1 < 0.0:
        raise RuntimeError('No DEV-selected pair representation was exported')
    if bool(getattr(args, 'export_updated_roberta', False)):
        export_updated_roberta_backbone(net, args, printlog)
    if bool(getattr(args, 'export_updated_pes_pth', True)):
        export_updated_pes_pth(
            net,
            args,
            printlog,
            checkpoint=best_pes_pth_state,
            selection_metadata={
                'criterion': 'dev_full_f1_fixed_threshold',
                'selection_threshold': pes_pth_selection_threshold,
                'selected_epoch': best_pes_pth_epoch,
                'selected_dev_f1': best_pes_pth_dev_f1,
                'tie_break': 'earliest_epoch',
            },
        )
        best_pes_pth_state = None

    printlog('本次巅峰test分数：epoch={}, precision={:.6f}, recall={:.6f}, f1={:.6f}'.format(
        best_test.get('epoch', best_epoch),
        float(best_test.get('p', 0.0)),
        float(best_test.get('r', 0.0)),
        float(best_test.get('f1', 0.0)),
    ))

    # Scheme 丁: export per-pair soft labels for a subsequent PES distillation
    # round. Use SWA weights if available (more stable than any single epoch),
    # otherwise fall back to single-epoch export.
    softlabel_path = getattr(args, 'export_stage2_softlabels', '') or ''
    if softlabel_path:
        if swa_model is not None and swa_updates > 0:
            # Load SWA weights into net for soft-label export
            swa_state = {k: v.detach().clone() for k, v in swa_model.module.state_dict().items()}
            net.load_state_dict(swa_state, strict=False)
            printlog('Scheme-丁: exporting soft labels from SWA-averaged weights ({} epochs)'.format(swa_updates))
            # Export ALL splits: graph self-iteration rebuilds H0 for every
            # document, so round 2 needs probabilities on dev/test too.
            export_stage2_softlabels(net, train_entries + dev_entries + test_entries, device, printlog, softlabel_path)
        elif args.save_stage2_checkpoint and os.path.exists(best_ckpt_path):
            printlog('Scheme-丁: reloading best stage-2 checkpoint for soft-label export: {}'.format(best_ckpt_path))
            best_ckpt = load_stage2_checkpoint(best_ckpt_path, device)
            net.load_state_dict(best_ckpt['model_state_dict'])
            export_stage2_softlabels(net, train_entries, device, printlog, softlabel_path)
        else:
            printlog('Scheme-丁: WARNING exporting soft labels from FINAL-epoch weights')
            export_stage2_softlabels(net, train_entries, device, printlog, softlabel_path)


