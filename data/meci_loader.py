# -*- coding: utf-8 -*-

import atexit
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


LANGUAGE_ALIASES = {
    'da': 'causal-da',
    'en': 'causal-en',
    'es': 'causal-es',
    'tr': 'causal-tr',
    'ur': 'causal-ur',
}


_COREf_WORKER_CLIENT = None
_COREF_WORKER_CONFIG = {
    'meci_coref_python': '',
    'meci_coref_conda_env': '',
    'meci_coref_cache_root': './cache/meci_coref',
    'meci_coref_build_cache': False,
    'refresh_meci_coref_cache': False,
    'meci_coref_inline': False,
}
_INLINE_COREF_PIPELINE = None


def load_meci_data(args):
    _configure_coref_worker(args)
    # Fixed to the full document-level MECI setting. The old intra switch is
    # kept at the parser boundary only for stale script compatibility.
    relation_scope = 'all'
    root = Path(args.meci_root)
    if not root.exists():
        raise FileNotFoundError('MECI root does not exist: {}'.format(root))

    language_dirs = _resolve_meci_languages(root, args.meci_languages)
    overlay_path = getattr(args, 'meci_aug_overlay', '')
    augmented_by_source = {}
    if overlay_path:
        from .meci_augmentation import read_overlay
        augmented_by_source = read_overlay(
            overlay_path, root, language_dirs, args.meci_positive_direction)
    train_documents = []
    dev_documents = []
    test_documents = []
    node_event = defaultdict(dict)

    for language_dir in language_dirs:
        for split_name in ('train', 'dev', 'test'):
            split_dir = root / language_dir / split_name
            if not split_dir.exists():
                raise FileNotFoundError('Missing MECI split directory: {}'.format(split_dir))
            for path in sorted(split_dir.glob('*.ann.tsvx')):
                document_id = '{}::{}'.format(split_name, path.stem)
                pair_rows, node_rows = _parse_meci_document(
                    path=path,
                    topic_id=language_dir,
                    document_id=document_id,
                    positive_direction=args.meci_positive_direction,
                    relation_scope=relation_scope,
                    coref_strategy=args.meci_coref_strategy,
                )
                node_event[language_dir][document_id] = node_rows
                if pair_rows:
                    if split_name == 'train':
                        train_documents.append(pair_rows)
                        if augmented_by_source:
                            from .meci_augmentation import restore_document
                            source_file = 'train/' + path.name
                            for entry in augmented_by_source.get(source_file, []):
                                aug_rows, aug_nodes = restore_document(entry, pair_rows, node_rows)
                                aug_id = document_id + entry['suffix']
                                node_event[language_dir][aug_id] = aug_nodes
                                train_documents.append(aug_rows)
                    elif split_name == 'dev':
                        dev_documents.append(pair_rows)
                    else:
                        test_documents.append(pair_rows)

    return train_documents, dev_documents, test_documents, dict(node_event)


def build_meci_coref_cache(args):
    if getattr(args, 'meci_coref_strategy', 'neuralcoref') != 'neuralcoref':
        raise ValueError(
            'build_meci_coref_cache only builds neuralcoref caches. '
            'Generate LLM or adjudicated caches separately; these strategies are read-only.'
        )
    _configure_coref_worker(args)
    root = Path(args.meci_root)
    if not root.exists():
        raise FileNotFoundError('MECI root does not exist: {}'.format(root))

    language_dirs = _resolve_meci_languages(root, args.meci_languages)
    pending_paths = []
    total_paths = 0

    for language_dir in language_dirs:
        if language_dir != 'causal-en':
            raise ValueError('Coreference cache generation is only supported for MECI English, got {}.'.format(language_dir))
        for split_name in ('train', 'dev', 'test'):
            split_dir = root / language_dir / split_name
            if not split_dir.exists():
                raise FileNotFoundError('Missing MECI split directory: {}'.format(split_dir))
            for path in sorted(split_dir.glob('*.ann.tsvx')):
                total_paths += 1
                cache_path = _get_coref_cache_path(path, language_dir)
                document_text = _read_document_text(path)
                if not _COREF_WORKER_CONFIG.get('refresh_meci_coref_cache', False):
                    if _load_cached_doc_clusters(cache_path, document_text) is not None:
                        continue
                pending_paths.append((language_dir, split_name, path, cache_path, document_text))

    print(
        'Building MECI coreference cache: total_documents={}, pending={}, skipped={}'.format(
            total_paths,
            len(pending_paths),
            total_paths - len(pending_paths),
        ),
        flush=True,
    )

    built = 0
    skipped = total_paths - len(pending_paths)
    pending_total = len(pending_paths)

    for index, (language_dir, split_name, path, cache_path, document_text) in enumerate(pending_paths, start=1):
        print(
            '[{}/{}] {} {}'.format(index, pending_total, split_name, path.name),
            flush=True,
        )
        doc_clusters = _run_neuralcoref(document_text)
        _save_cached_doc_clusters(cache_path, doc_clusters)
        built += 1

    return {'built': built, 'skipped': skipped}


def _resolve_meci_languages(root, spec):
    available = sorted(path.name for path in root.iterdir() if path.is_dir())
    if spec.strip().lower() == 'all':
        return available

    languages = []
    for raw_name in spec.split(','):
        name = raw_name.strip()
        if not name:
            continue
        name = LANGUAGE_ALIASES.get(name.lower(), name)
        if name not in available:
            raise ValueError(
                'Unknown MECI language subset "{}". Available options: {}'.format(
                    raw_name, ', '.join(available)
                )
            )
        languages.append(name)

    if not languages:
        raise ValueError('No valid MECI language subset was requested')
    return languages


def _parse_meci_document(path, topic_id, document_id, positive_direction, relation_scope, coref_strategy,
                         build_coref=True):
    with path.open('r', encoding='utf-8') as file_obj:
        rows = [row for row in csv.reader(file_obj, delimiter='\t', quoting=csv.QUOTE_NONE) if row]

    if not rows or rows[0][0] != 'Text':
        raise ValueError('Invalid MECI document without a Text row: {}'.format(path))

    sentence_infos = _build_sentence_infos(rows[0][1:])
    document_text = '\n'.join(rows[0][1:])
    event_rows = [row for row in rows if row[0] == 'Event']
    relation_rows = [row for row in rows if row[0] == 'Relation']

    event_meta_list = []
    event_meta_by_tag = {}
    ordered_event_rows = sorted(event_rows, key=lambda row: (int(row[4]), row[1]))
    for event_index, row in enumerate(ordered_event_rows):
        event_meta = _build_event_meta(
            row=row,
            event_index=event_index,
            sentence_infos=sentence_infos,
            topic_id=topic_id,
            document_id=document_id,
            path=path,
        )
        event_meta_list.append(event_meta)
        event_meta_by_tag[row[1]] = event_meta

    # Augmentation generation only needs events/relations. Training keeps the
    # original cached coreference clusters, as in the ESL augmentation path.
    coref = (_build_coref_clusters(event_meta_list, coref_strategy, document_text, topic_id, path)
             if build_coref else ('NONE',))
    node_rows = [coref]
    for event_meta in event_meta_list:
        node_rows.append(
            (
                0,
                topic_id,
                document_id,
                event_meta['index'],
                'EVENT',
                event_meta['mention'],
                event_meta['sentence_text'],
                event_meta['sentence_id'],
                event_meta['position_text'],
            )
        )

    pair_rows = []
    pair_index = 1
    for row in relation_rows:
        mapped_label = _map_meci_relation_label(row[3], positive_direction)
        if mapped_label is None:
            continue

        left = event_meta_by_tag.get(row[1])
        right = event_meta_by_tag.get(row[2])
        if left is None or right is None:
            raise ValueError('Missing event reference in {}: {}'.format(path, row))

        if relation_scope == 'intra' and left['sentence_id'] != right['sentence_id']:
            continue

        pair_rows.append(
            (
                pair_index,
                topic_id,
                document_id,
                left['index'],
                right['index'],
                'EVENT',
                'EVENT',
                left['mention'],
                right['mention'],
                mapped_label,
                left['sentence_text'],
                left['sentence_id'],
                right['sentence_text'],
                right['sentence_id'],
                left['position_text'],
                right['position_text'],
                left['index'],
                right['index'],
            )
        )
        pair_index += 1

    return pair_rows, node_rows


def _build_sentence_infos(sentences):
    sentence_infos = []
    global_offset = 0
    for sentence_index, sentence_text in enumerate(sentences, start=1):
        token_spans = []
        tokens = sentence_text.split()
        local_offset = 0
        for token_index, token in enumerate(tokens):
            token_start = local_offset
            token_end = token_start + len(token)
            token_spans.append((token_index, token_start, token_end))
            local_offset = token_end + 1

        sentence_infos.append(
            {
                'sentence_id': sentence_index,
                'text': sentence_text,
                'global_start': global_offset,
                'global_end': global_offset + len(sentence_text),
                'token_spans': token_spans,
            }
        )
        global_offset += len(sentence_text) + 1
    return sentence_infos


def _read_document_text(path):
    with path.open('r', encoding='utf-8') as file_obj:
        rows = [row for row in csv.reader(file_obj, delimiter='\t', quoting=csv.QUOTE_NONE) if row]
    if not rows or rows[0][0] != 'Text':
        raise ValueError('Invalid MECI document without a Text row: {}'.format(path))
    return '\n'.join(rows[0][1:])


def _build_event_meta(row, event_index, sentence_infos, topic_id, document_id, path):
    mention = row[2]
    global_start = int(row[4])
    sentence_info = _locate_sentence(sentence_infos, global_start, path, row)
    local_start = global_start - sentence_info['global_start']
    local_end = local_start + len(mention)
    token_indices = _find_token_indices(
        sentence_text=sentence_info['text'],
        token_spans=sentence_info['token_spans'],
        mention=mention,
        local_start=local_start,
        local_end=local_end,
        path=path,
        row=row,
    )
    position_text = _format_position_text(token_indices)

    return {
        'index': event_index,
        'topic_id': topic_id,
        'document_id': document_id,
        'event_tag': row[1],
        'annotation_id': row[1],
        'mention': mention,
        'sentence_text': sentence_info['text'],
        'sentence_id': sentence_info['sentence_id'],
        'position_text': position_text,
        'global_start': global_start,
        'global_end': global_start + len(mention),
    }


def _locate_sentence(sentence_infos, global_start, path, row):
    for sentence_info in sentence_infos:
        if sentence_info['global_start'] <= global_start < sentence_info['global_end']:
            return sentence_info

    for sentence_info in sentence_infos:
        if sentence_info['global_start'] <= global_start <= sentence_info['global_end']:
            return sentence_info

    raise ValueError(
        'Cannot map event offset {} to a sentence in {}: {}'.format(global_start, path, row)
    )


def _find_token_indices(sentence_text, token_spans, mention, local_start, local_end, path, row):
    token_indices = [
        token_index
        for token_index, token_start, token_end in token_spans
        if token_start < local_end and token_end > local_start
    ]
    if token_indices:
        return token_indices

    fallback_start = sentence_text.find(mention)
    if fallback_start >= 0:
        fallback_end = fallback_start + len(mention)
        token_indices = [
            token_index
            for token_index, token_start, token_end in token_spans
            if token_start < fallback_end and token_end > fallback_start
        ]
        if token_indices:
            return token_indices

    raise ValueError(
        'Cannot map event span to token indices in {}: {}'.format(path, row)
    )


def _format_position_text(token_indices):
    return ''.join('_{}'.format(token_index) for token_index in token_indices)


def _map_meci_relation_label(label, positive_direction):
    if label == 'NoRel':
        return 'NONE'
    if label == 'CauseEffect':
        return 'PRECONDITION'
    if label == 'EffectCause' and positive_direction == 'both':
        return 'FALLING_ACTION'
    return None


def _build_coref_clusters(event_meta_list, strategy, document_text, topic_id, source_path):
    if strategy in ('llm', 'adjudicated'):
        return _build_llm_coref_clusters(event_meta_list, document_text, topic_id, source_path, strategy)
    if strategy != 'neuralcoref':
        raise ValueError(
            'Unknown MECI coreference strategy {}.'.format(strategy)
        )
    return _build_neuralcoref_clusters(event_meta_list, document_text, topic_id, source_path)


def _build_llm_coref_clusters(event_meta_list, document_text, topic_id, source_path, method='llm'):
    """Read complete, source-bound event-ID clusters without invoking a model.

    Character spans verify annotation identity; they never select cluster members.
    In particular, nested event triggers do not acquire another trigger's cluster.
    """
    source_path = Path(source_path)
    cache_path = _get_coref_cache_path(source_path, topic_id)
    method_label = 'LLM' if method == 'llm' else method
    if not cache_path.is_file():
        raise RuntimeError(
            'Missing MECI {} coreference cache: {}. Generate this cache before '
            'training; this strategy never falls back to neuralcoref.'.format(method_label, cache_path)
        )
    try:
        with cache_path.open('r', encoding='utf-8') as file_obj:
            payload = json.load(file_obj)
    except (OSError, ValueError) as exc:
        raise ValueError('Invalid MECI {} coreference cache {}: {}'.format(method_label, cache_path, exc))

    def invalid(reason):
        raise ValueError('Invalid MECI {} coreference cache {}: {}'.format(method_label, cache_path, reason))

    if not isinstance(payload, dict) or payload.get('coref_method') != method:
        invalid("coref_method must be '{}'".format(method))
    if payload.get('prediction_status') != 'success':
        invalid("prediction_status must be 'success'")
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if payload.get('source_sha256') != source_sha256:
        invalid('source_sha256 does not match the original TSV bytes')

    event_by_id = {}
    for event_meta in event_meta_list:
        annotation_id = event_meta['annotation_id']
        if annotation_id in event_by_id:
            invalid('duplicate source annotation ID {}'.format(annotation_id))
        event_by_id[annotation_id] = event_meta
    event_spans = payload.get('event_spans')
    if not isinstance(event_spans, dict) or set(event_spans) != set(event_by_id):
        invalid('event_spans must cover exactly the source annotation IDs')
    for annotation_id, event_meta in event_by_id.items():
        span = event_spans[annotation_id]
        if not isinstance(span, dict):
            invalid('invalid event span for {}'.format(annotation_id))
        start = span.get('start_char')
        end = span.get('end_char')
        mention = span.get('text')
        if (type(start) is not int or type(end) is not int or not isinstance(mention, str)
                or start != event_meta['global_start'] or end != event_meta['global_end']
                or mention != event_meta['mention'] or not 0 <= start < end <= len(document_text)
                or document_text[start:end] != mention):
            invalid('event span does not match source annotation {}'.format(annotation_id))

    event_clusters = payload.get('event_clusters')
    if not isinstance(event_clusters, list):
        invalid('event_clusters must be a list; a successful empty result is []')
    assigned_ids = set()
    clusters = []
    for cluster in event_clusters:
        if not isinstance(cluster, list) or len(cluster) < 2:
            invalid('event_clusters must contain clusters with at least two event IDs')
        if any(not isinstance(event_id, str) or event_id not in event_by_id for event_id in cluster):
            invalid('event_clusters contains an unknown annotation ID')
        if len(set(cluster)) != len(cluster):
            invalid('an annotation ID occurs twice within a cluster')
        if assigned_ids.intersection(cluster):
            invalid('event_clusters must be disjoint')
        assigned_ids.update(cluster)
        clusters.append(sorted(event_by_id[event_id]['index'] for event_id in cluster))
    return sorted(clusters) if clusters else ('NONE',)


def _build_neuralcoref_clusters(event_meta_list, document_text, topic_id, source_path):
    if topic_id != 'causal-en':
        raise ValueError(
            'spaCy + Neuralcoref coreference is only wired for MECI English (causal-en), got {}.'.format(topic_id)
        )

    cache_path = _get_coref_cache_path(source_path, topic_id)
    doc_clusters = _load_cached_doc_clusters(cache_path, document_text)
    if doc_clusters is None:
        if not _COREF_WORKER_CONFIG.get('meci_coref_build_cache', False):
            raise RuntimeError(
                'Missing or stale MECI coreference cache: {}. Build it first with '
                '`python scripts/build_meci_coref_cache.py --dataset m --meci_languages en --meci_coref_conda_env <env>` '
                'or rerun once with `--meci_coref_build_cache true`.'.format(cache_path)
            )
        doc_clusters = _run_neuralcoref(document_text)
        _save_cached_doc_clusters(cache_path, doc_clusters)

    return _map_doc_clusters_to_event_clusters(doc_clusters, event_meta_list)


def _map_doc_clusters_to_event_clusters(doc_clusters, event_meta_list):
    raw_clusters = []
    for cluster in doc_clusters:
        event_ids = []
        for mention in cluster:
            for event_meta in event_meta_list:
                if _spans_overlap(
                    mention['start_char'],
                    mention['end_char'],
                    event_meta['global_start'],
                    event_meta['global_end'],
                ):
                    event_ids.append(event_meta['index'])
        deduped = sorted(set(event_ids))
        if len(deduped) > 1:
            raw_clusters.append(deduped)

    merged_clusters = _merge_overlapping_clusters(raw_clusters)
    if not merged_clusters:
        return ('NONE',)
    return merged_clusters


def _get_coref_cache_root():
    return Path(_COREF_WORKER_CONFIG.get('meci_coref_cache_root', './cache/meci_coref'))


def _get_coref_cache_path(source_path, topic_id):
    source_path = Path(source_path)
    return _get_coref_cache_root() / topic_id / source_path.parent.name / (source_path.stem + '.json')


def _load_cached_doc_clusters(cache_path, document_text):
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return None
    with cache_path.open('r', encoding='utf-8') as file_obj:
        payload = json.load(file_obj)
    if isinstance(payload, dict) and payload.get('coref_method') not in (None, 'neuralcoref'):
        return None
    clusters = payload.get('clusters') if isinstance(payload, dict) else None
    if not isinstance(clusters, list):
        return None
    # Older TSV parsing removed literal quotes and shifted cached char offsets.
    # Only reuse mentions whose exact spans still match the current source text.
    for cluster in clusters:
        if not isinstance(cluster, list):
            return None
        for mention in cluster:
            if not isinstance(mention, dict):
                return None
            start = mention.get('start_char')
            end = mention.get('end_char')
            text = mention.get('text')
            if type(start) is not int or type(end) is not int or not isinstance(text, str):
                return None
            if not 0 <= start < end <= len(document_text) or document_text[start:end] != text:
                return None
    return clusters


def _save_cached_doc_clusters(cache_path, doc_clusters):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'clusters': doc_clusters}
    with cache_path.open('w', encoding='utf-8') as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False)


def _run_neuralcoref(document_text):
    if _COREF_WORKER_CONFIG.get('meci_coref_inline', False):
        return _run_neuralcoref_inline(document_text)
    client = _get_coref_worker_client()
    return client.process(document_text)


def _run_neuralcoref_inline(document_text):
    nlp, extract_clusters = _get_inline_coref_pipeline()
    doc = nlp(document_text)
    return extract_clusters(doc)


def _get_inline_coref_pipeline():
    global _INLINE_COREF_PIPELINE
    if _INLINE_COREF_PIPELINE is None:
        from scripts.meci_neuralcoref_worker import _extract_clusters, _load_pipeline

        _INLINE_COREF_PIPELINE = (_load_pipeline(), _extract_clusters)
    return _INLINE_COREF_PIPELINE


def _get_coref_worker_client():
    global _COREf_WORKER_CLIENT
    if _COREf_WORKER_CLIENT is None:
        _COREf_WORKER_CLIENT = _NeuralCorefWorkerClient(_build_coref_worker_command())
        atexit.register(_COREf_WORKER_CLIENT.close)
    return _COREf_WORKER_CLIENT


def _configure_coref_worker(args):
    global _COREF_WORKER_CONFIG
    _COREF_WORKER_CONFIG = {
        'meci_coref_python': getattr(args, 'meci_coref_python', '').strip(),
        'meci_coref_conda_env': getattr(args, 'meci_coref_conda_env', '').strip(),
        'meci_coref_cache_root': getattr(args, 'meci_coref_cache_root', './cache/meci_coref'),
        'meci_coref_build_cache': getattr(args, 'meci_coref_build_cache', False),
        'refresh_meci_coref_cache': getattr(args, 'refresh_meci_coref_cache', False),
        'meci_coref_inline': getattr(args, 'meci_coref_inline', False),
    }


def _build_coref_worker_command():
    repo_root = Path(__file__).resolve().parents[1]
    worker_script = repo_root / 'scripts' / 'meci_neuralcoref_worker.py'
    if not worker_script.exists():
        raise FileNotFoundError('Missing external coreference worker script: {}'.format(worker_script))

    coref_python = _COREF_WORKER_CONFIG.get('meci_coref_python', '')
    conda_env = _COREF_WORKER_CONFIG.get('meci_coref_conda_env', '')

    if coref_python:
        return [coref_python, str(worker_script)]
    if conda_env:
        return ['conda', 'run', '--no-capture-output', '-n', conda_env, 'python', str(worker_script)]
    return [sys.executable, str(worker_script)]


class _NeuralCorefWorkerClient:
    def __init__(self, command):
        self.command = command
        self.process_handle = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8',
            bufsize=1,
        )
        ready_line = self.process_handle.stdout.readline()
        if not ready_line:
            return_code = self.process_handle.poll()
            raise RuntimeError(
                'Failed to start the external spaCy+Neuralcoref worker with command: {}.{}'.format(
                    command,
                    self._format_worker_failure_details(return_code=return_code),
                )
            )
        ready_payload = json.loads(ready_line)
        if not ready_payload.get('ok', False):
            raise RuntimeError(
                'External spaCy+Neuralcoref worker failed to start: {}'.format(ready_payload.get('error', 'unknown error'))
            )

    def process(self, document_text):
        if self.process_handle.stdin is None or self.process_handle.stdout is None:
            raise RuntimeError('External spaCy+Neuralcoref worker stdin/stdout is unavailable.')

        request = {'text': document_text}
        self.process_handle.stdin.write(json.dumps(request, ensure_ascii=False) + '\n')
        self.process_handle.stdin.flush()
        response_line = self.process_handle.stdout.readline()
        if not response_line:
            return_code = self.process_handle.poll()
            raise RuntimeError(
                'External spaCy+Neuralcoref worker exited unexpectedly while processing a MECI document.{}'.format(
                    self._format_worker_failure_details(return_code=return_code)
                )
            )
        response = json.loads(response_line)
        if not response.get('ok', False):
            raise RuntimeError(
                'External spaCy+Neuralcoref worker failed: {}'.format(response.get('error', 'unknown error'))
            )
        return response.get('clusters', [])

    def _format_worker_failure_details(self, return_code=None):
        details = []
        if return_code is not None:
            details.append(' returncode={}'.format(return_code))
        stderr_text = self._read_stderr_snippet()
        if stderr_text:
            details.append(' stderr={}'.format(stderr_text))
        if not details:
            return ''
        return ''.join(details)

    def _read_stderr_snippet(self):
        if self.process_handle is None or self.process_handle.stderr is None:
            return ''
        try:
            stderr_text = self.process_handle.stderr.read()
        except Exception:
            return ''
        stderr_text = (stderr_text or '').strip()
        if not stderr_text:
            return ''
        stderr_text = ' '.join(stderr_text.split())
        if len(stderr_text) > 500:
            stderr_text = stderr_text[:500] + '...'
        return stderr_text

    def close(self):
        if self.process_handle is None:
            return
        try:
            if self.process_handle.stdin is not None:
                self.process_handle.stdin.close()
        except Exception:
            pass
        try:
            self.process_handle.terminate()
        except Exception:
            pass
        self.process_handle = None


def _spans_overlap(left_start, left_end, right_start, right_end):
    return left_start < right_end and left_end > right_start


def _merge_overlapping_clusters(clusters):
    merged = []
    for cluster in clusters:
        cluster_set = set(cluster)
        if not cluster_set:
            continue
        attached = False
        for idx, existing in enumerate(merged):
            if cluster_set & existing:
                merged[idx] = existing | cluster_set
                attached = True
                break
        if not attached:
            merged.append(cluster_set)

    changed = True
    while changed:
        changed = False
        next_merged = []
        while merged:
            current = merged.pop()
            overlap_index = None
            for idx, existing in enumerate(merged):
                if current & existing:
                    overlap_index = idx
                    break
            if overlap_index is None:
                next_merged.append(current)
            else:
                merged[overlap_index] = merged[overlap_index] | current
                changed = True
        merged = next_merged

    return [sorted(cluster) for cluster in merged if len(cluster) > 1]
