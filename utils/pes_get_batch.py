import torch
from transformers import BartTokenizer, RobertaTokenizer
import numpy as np
import random


def _maybe_drop_coref_sentences(sent_dict, anchor_ids, dropout):
    """P5: train-only dropout of non-anchor coref context sentences.

    Anchor sentences (those holding the c1/c2 target events) are always kept;
    each additional coref-expanded sentence is removed with probability
    ``dropout``. Regularizes coref-heavy pairs without touching the events.
    """
    if dropout <= 0:
        return
    for sentence_id in list(sent_dict.keys()):
        if sentence_id in anchor_ids:
            continue
        if random.random() < dropout:
            del sent_dict[sentence_id]

def _normalize_row_indices(indices):
    """Convert arbitrary row indices into a plain Python index list."""
    if torch.is_tensor(indices):
        return indices.detach().cpu().view(-1).tolist()
    if isinstance(indices, np.ndarray):
        return indices.reshape(-1).tolist()
    if isinstance(indices, range):
        return list(indices)
    if isinstance(indices, (list, tuple)):
        return list(indices)
    return [int(indices)]


def _select_pair_rows(arg, indices):
    """Select pair rows robustly across numpy/list/tensor index variants."""
    rows = np.array(arg, dtype=object)
    if rows.ndim == 1:
        rows = np.expand_dims(rows, axis=0)
    return rows[_normalize_row_indices(indices)]


def _build_pes_tokenizer(args):
    backend = getattr(args, 'pes_backend', 'roberta_mlm')
    if backend == 'bart_cpatt':
        tokenizer = BartTokenizer.from_pretrained(
            getattr(args, 'pes_model_name', args.model_name),
            local_files_only=getattr(args, "local_files_only", True),
        )
    elif backend == 'deberta_cls':
        # DeBERTa-v3 uses a SentencePiece tokenizer ([MASK] mask token); load
        # via AutoTokenizer. The prompt template references tokenizer.mask_token
        # so the right mask string is used downstream.
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            local_files_only=getattr(args, "local_files_only", True),
        )
    else:
        tokenizer = RobertaTokenizer.from_pretrained(
            args.model_name,
            local_files_only=getattr(args, "local_files_only", True),
        )
    new_tokens = ['<A_1>', '<A_2>', '<c1>', '</c1>', '<c2>', '</c2>']
    tokenizer.add_tokens(new_tokens)
    return tokenizer


def _new_truncation_stats():
    return {
        'total': 0,
        'truncated': 0,
        'max_overflow': 0,
        'token_total': 0,
    }


def _encode_with_truncation_stats(tokenizer, truncation_stats, text, **kwargs):
    max_length = kwargs.get('max_length')
    add_special_tokens = kwargs.get('add_special_tokens', True)
    text_pair = kwargs.get('text_pair')
    token_count = len(tokenizer.encode(
        text,
        text_pair=text_pair,
        add_special_tokens=add_special_tokens,
        truncation=False,
    ))
    truncation_stats['total'] += 1
    truncation_stats['token_total'] += token_count
    if max_length is not None and token_count > max_length:
        truncation_stats['truncated'] += 1
        truncation_stats['max_overflow'] = max(
            truncation_stats['max_overflow'],
            token_count - max_length,
        )
    return tokenizer.encode_plus(text, **kwargs)


def _maybe_text_pair(args, text_pair):
    if getattr(args, 'pes_backend', 'roberta_mlm') == 'bart_cpatt':
        return None
    return text_pair


# tokenize sentence and get event idx
def pes_get_batch(arg, node_data, indices, args, return_metadata=False, training=False):
    tokenizer = _build_pes_tokenizer(args)
    # Backend-correct mask string for the prompt template (roberta '<mask>',
    # deberta '[MASK]'); falls back to '<mask>' if tokenizer has none.
    mask_str = (tokenizer.mask_token or '<mask>') + ' '
    # Ordinal verbalizer: template becomes "e1 <mask> caused e2", so the <mask>
    # predicts a certainty ADVERB (never..certainly) modifying an explicit causal
    # verb -- playing to the MLM's pretrained adverb knowledge. The 'caused ' after
    # the mask token does not affect mask-index lookup (found by token id).
    if getattr(args, 'pes_ordinal_verbalizer', False):
        mask_str = mask_str + 'caused '
    coref_dropout = float(getattr(args, 'pes_coref_dropout', 0.0)) if training else 0.0
    # Tokenize cache: when no stochastic per-call augmentation (coref_dropout==0),
    # a row's (input_ids, attention_mask, label, clabel, state) is deterministic,
    # so we can precompute once and reuse across all 12 epochs. Keyed by the row's
    # (topic, document, e1, e2). mask_index is recomputed at use time (cheap).
    tok_cache = getattr(args, '_pes_tok_cache', None)
    cache_ok = (tok_cache is not None) and (coref_dropout == 0.0)
    state_cau = []
    batch_idx = []
    batch_mask = []
    mask_indices = []
    label_b = []
    clabel_b = []
    truncation_stats = _new_truncation_stats()
    selected_rows = _select_pair_rows(arg, indices)
    mask_token_id_global = int(tokenizer.mask_token_id)
    is_bart_cpatt_global = getattr(args, 'pes_backend', 'roberta_mlm') == 'bart_cpatt'

    def _append_row(arg_1_idx, arg_1_mask, label_1, clabel_1, state_w_co):
        """Append one row's tensors to the batch (shared by cache-hit and fresh paths)."""
        nonlocal batch_idx, batch_mask, mask_indices
        label_b.append(label_1)
        clabel_b.append(clabel_1)
        state_cau.append(state_w_co)
        if len(batch_idx) == 0:
            batch_idx = arg_1_idx
            batch_mask = arg_1_mask
            if is_bart_cpatt_global:
                mask_indices = torch.zeros(1, dtype=torch.long)
            else:
                mi = torch.nonzero(arg_1_idx == mask_token_id_global, as_tuple=False)[0][1]
                mask_indices = torch.unsqueeze(mi, 0)
        else:
            batch_idx = torch.cat((batch_idx, arg_1_idx), dim=0)
            batch_mask = torch.cat((batch_mask, arg_1_mask), dim=0)
            if is_bart_cpatt_global:
                mask_indices = torch.cat((mask_indices, torch.zeros(1, dtype=torch.long)), dim=0)
            else:
                mi = torch.nonzero(arg_1_idx == mask_token_id_global, as_tuple=False)[0][1]
                mask_indices = torch.cat((mask_indices, torch.unsqueeze(mi, 0)), dim=0)

    for idx_pos, idx in enumerate(_normalize_row_indices(indices)):
        state_w_co = 0
        row = selected_rows[idx_pos]
        topic_id = row[1]
        document_id = row[2]
        e_1_id = row[3]
        e_2_id = row[4]
        # --- cache fast path ---
        if cache_ok:
            ckey = (topic_id, document_id, e_1_id, e_2_id)
            hit = tok_cache.get(ckey)
            if hit is not None:
                _append_row(hit[0], hit[1], hit[2], hit[3], hit[4])
                continue
        label_1 = 1
        clabel_1 = 1
        e1_id = row[14]
        e2_id = row[15]
        sentence1_id = row[11]
        sentence2_id = row[13]
        s_1 = row[10]
        s_2 = row[12]
        s_1 = s_1.split()
        s_2 = s_2.split()
        event_node_co = node_data[topic_id][document_id][0]
        event_node = node_data[topic_id][document_id][1:]
        s_3 = ''
        e1_id = e1_id.split("_")
        e2_id = e2_id.split("_")
        ##########句内情况##########
        if sentence1_id == sentence2_id:
            # 文档存在共指
            clabel_1 = 0
            temp = 'In these sentences , '
            if e1_id[1] < e2_id[1]:
                for kkk in e1_id[1:]:
                    temp += s_1[int(kkk)] + ' '
                temp += mask_str
                for kkk in e2_id[1:]:
                    temp += s_2[int(kkk)] + ' '
            else:
                for kkk in e2_id[1:]:
                    temp += s_2[int(kkk)] + ' '
                temp += mask_str
                for kkk in e1_id[1:]:
                    temp += s_1[int(kkk)] + ' '
            temp += '.'
            sent_dict = {}
            sent_dict.update({sentence1_id: [s_1]})
            sent_dict[sentence1_id].append([(int(e1_id[1]),'<c1>'),(int(e1_id[-1])+1,'</c1>'),(int(e2_id[1]),'<c2>'),(int(e2_id[-1])+1,'</c2>')])
            if type(event_node_co) == list:
                s_3 = ''
                sentence_list = []
                event_list = []
                for j, event in enumerate(event_node_co):
                    event_t = event.copy()
                    # e1有共指
                    if event_t.count(e_1_id) > 0:
                        event_t.remove(e_1_id)
                        # e1与e2共指
                        if event_t.count(e_2_id) > 0:
                            del sent_dict[sentence1_id][1]
                            sent_dict[sentence1_id].append([(int(e1_id[1]), '<c2> <c1>'), (int(e1_id[-1]) + 1, '</c1> </c2>'), (int(e2_id[1]), '<c2> <c1>'),(int(e2_id[-1]) + 1, '</c1> </c2>')])
                            state_w_co = 1
                            event_t.remove(e_2_id)
                            if len(event_t) > 0:
                                for e_co in event_t:
                                    sentence_id = event_node[e_co][7]
                                    event_id = event_node[e_co][3]
                                    event_pos = event_node[e_co][8]
                                    event_pos = event_pos.split("_")
                                    if sentence_id is not sentence1_id:
                                        if sentence_id not in sentence_list:
                                            sent = event_node[e_co][6]
                                            sent = sent.split()
                                            sentence_list.append(sentence_id)
                                            event_list.append(event_id)
                                            sent_dict.update({sentence_id: [sent]})
                                            sent_dict[sentence_id].append([(int(event_pos[1]), '<c2> <c1>'), (int(event_pos[-1]) + 1, '</c1> </c2>')])
                                        else:
                                            sent_dict[sentence_id][1].append((int(event_pos[1]), '<c2> <c1>'))
                                            sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c1> </c2>'))
                                    else:
                                        sent_dict[sentence_id][1].append((int(event_pos[1]), '<c2> <c1>'))
                                        sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c1> </c2>'))
                            else:
                                break
                        # e1与e2不共指
                        else:
                            for e_co in event_t:
                                sentence_id = event_node[e_co][7]
                                event_id = event_node[e_co][3]
                                event_pos = event_node[e_co][8]
                                event_pos = event_pos.split("_")
                                if sentence_id is not sentence1_id:
                                    if sentence_id not in sentence_list:
                                        sent = event_node[e_co][6]
                                        sent = sent.split()
                                        sentence_list.append(sentence_id)
                                        event_list.append(event_id)
                                        sent_dict.update({sentence_id: [sent]})
                                        sent_dict[sentence_id].append([(int(event_pos[1]), '<c1>'), (int(event_pos[-1]) + 1, '</c1>')])
                                    else:
                                        sent_dict[sentence_id][1].append((int(event_pos[1]), '<c1>'))
                                        sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c1>'))
                                else:
                                    sent_dict[sentence_id][1].append((int(event_pos[1]), '<c1>'))
                                    sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c1>'))
                    # e2有共指
                    if event_t.count(e_2_id) > 0:
                        event_t.remove(e_2_id)
                        for e_co in event_t:
                            sentence_id = event_node[e_co][7]
                            event_id = event_node[e_co][3]
                            event_pos = event_node[e_co][8]
                            event_pos = event_pos.split("_")
                            if sentence_id is not sentence2_id:
                                if sentence_id not in sentence_list:
                                    sent = event_node[e_co][6]
                                    sent = sent.split()
                                    sentence_list.append(sentence_id)
                                    event_list.append(event_id)
                                    sent_dict.update({sentence_id: [sent]})
                                    sent_dict[sentence_id].append([(int(event_pos[1]), '<c2>'), (int(event_pos[-1]) + 1, '</c2>')])
                                else:
                                    sent_dict[sentence_id][1].append((int(event_pos[1]), '<c2>'))
                                    sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c2>'))
                            else:
                                sent_dict[sentence_id][1].append((int(event_pos[1]), '<c2>'))
                                sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c2>'))
                _maybe_drop_coref_sentences(sent_dict, {sentence1_id}, coref_dropout)
                length_event = len(sent_dict)
                new_sent = sorted(sent_dict)
                for i, sent_co in enumerate(new_sent):
                    index = sent_dict[sent_co][1]
                    index = sorted(index, reverse=True)
                    for pos in index:
                        sent_dict[sent_co][0].insert(pos[0], pos[1])
                    temp_sent = " ".join(sent_dict[sent_co][0])
                    if length_event == i + 1:
                        s_3 += temp_sent
                    else:
                        s_3 += temp_sent + ' </s> '
                encode_dict = _encode_with_truncation_stats(
                    tokenizer,
                    truncation_stats,
                    s_3,
                    text_pair=_maybe_text_pair(args, temp),
                    add_special_tokens=True,
                    padding='max_length',
                    max_length=args.len_arg,
                    truncation=True,
                    return_attention_mask=True,
                    return_tensors='pt'
                )
            #  文档内不存在共指关系
            else:
                if int(e1_id[1]) > int(e2_id[1]):
                    s_1.insert(int(e1_id[1]), '<c1>')
                    s_1.insert(int(e1_id[1]) + len(e1_id), '</c1>')
                    s_1.insert(int(e2_id[1]), '<c2>')
                    s_1.insert(int(e2_id[1]) + len(e2_id), '</c2>')
                else:
                    s_1.insert(int(e2_id[1]), '<c2>')
                    s_1.insert(int(e2_id[1]) + len(e2_id), '</c2>')
                    s_1.insert(int(e1_id[1]), '<c1>')
                    s_1.insert(int(e1_id[1]) + len(e1_id), '</c1>')
                s_1 = " ".join(s_1)
                encode_dict = _encode_with_truncation_stats(
                    tokenizer,
                    truncation_stats,
                    s_1,
                    text_pair=_maybe_text_pair(args, temp),
                    add_special_tokens=True,
                    padding='max_length',
                    max_length=args.len_arg,
                    truncation=True,
                    return_attention_mask=True,
                    return_tensors='pt'
                )
        ##########句间情况##########
        else:
            temp = 'In these sentences , '
            if sentence1_id < sentence2_id:
                for kkk in e1_id[1:]:
                    temp += s_1[int(kkk)] + ' '
                temp += mask_str
                for kkk in e2_id[1:]:
                    temp += s_2[int(kkk)] + ' '
            else:
                for kkk in e2_id[1:]:
                    temp += s_2[int(kkk)] + ' '
                temp += mask_str
                for kkk in e1_id[1:]:
                    temp += s_1[int(kkk)] + ' '
            temp += '.'
            s_3 = ''
            sent_dict = {}
            sent_dict.update({sentence1_id: [s_1]})
            sent_dict[sentence1_id].append([(int(e1_id[1]),'<c1>'),(int(e1_id[-1])+1,'</c1>')])
            sent_dict.update({sentence2_id: [s_2]})
            sent_dict[sentence2_id].append([(int(e2_id[1]),'<c2>'),(int(e2_id[-1]) + 1,'</c2>')])
            # 文档存在共指关系
            if type(event_node_co) == list:
                sentence_list = []
                event_list = []
                for j, event in enumerate(event_node_co):
                    # 判别e1是否存在共指
                    if event.count(e_1_id) > 0:
                        # 如果e1存在共指
                        event_t = event.copy()
                        event_t.remove(e_1_id)
                        # 句间e1,e2共指
                        if event_t.count(e_2_id) > 0:
                            del sent_dict[sentence1_id][1]
                            del sent_dict[sentence2_id][1]
                            sent_dict[sentence1_id].append([(int(e1_id[1]), '<c2> <c1>'), (int(e1_id[-1]) + 1, '</c1> </c2>')])
                            sent_dict[sentence2_id].append([(int(e2_id[1]), '<c2> <c1>'), (int(e2_id[-1]) + 1, '</c1> </c2>')])
                            state_w_co = 1
                            event_t.remove(e_2_id)
                            if len(event_t) > 0:
                                for e_co in event_t:
                                    sentence_id = event_node[e_co][7]
                                    event_id = event_node[e_co][3]
                                    event_pos = event_node[e_co][8]
                                    event_pos = event_pos.split("_")
                                    # 判别共指的事件所在句子是否已经被记录
                                    if sentence_id is not sentence1_id and sentence_id is not sentence2_id:
                                        if sentence_id not in sentence_list:
                                            sent = event_node[e_co][6]
                                            sent = sent.split()
                                            sentence_list.append(sentence_id)
                                            event_list.append(event_id)
                                            sent_dict.update({sentence_id: [sent]})
                                            sent_dict[sentence_id].append([(int(event_pos[1]), '<c2> <c1>'), (int(event_pos[-1]) + 1, '</c1> </c2>')])
                                        else:
                                            sent_dict[sentence_id][1].append((int(event_pos[1]), '<c2> <c1>'))
                                            sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c1> </c2>'))
                                    else:
                                        sent_dict[sentence_id][1].append((int(event_pos[1]), '<c2> <c1>'))
                                        sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c1> </c2>'))
                            else:
                                break
                        # e1存在共指,e1与e2不共指
                        else:
                            for e_co in event_t:
                                sentence_id = event_node[e_co][7]
                                event_id = event_node[e_co][3]
                                event_pos = event_node[e_co][8]
                                event_pos = event_pos.split("_")
                                # 判别共指的事件所在句子是否已经被记录
                                if sentence_id is not sentence1_id and sentence_id is not sentence2_id:
                                    if sentence_id not in sentence_list:
                                        sent = event_node[e_co][6]
                                        sent = sent.split()
                                        sentence_list.append(sentence_id)
                                        event_list.append(event_id)
                                        sent_dict.update({sentence_id: [sent]})
                                        sent_dict[sentence_id].append([(int(event_pos[1]), '<c1>'), (int(event_pos[-1]) + 1, '</c1>')])
                                    else:
                                        sent_dict[sentence_id][1].append((int(event_pos[1]), '<c1>'))
                                        sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c1>'))
                                else:
                                    sent_dict[sentence_id][1].append((int(event_pos[1]), '<c1>'))
                                    sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c1>'))
                    else:
                        # e2存在共指,e1与e2不共指
                        if event.count(e_2_id) > 0:
                            event_t = event.copy()
                            event_t.remove(e_2_id)
                            for e_co in event_t:
                                sentence_id = event_node[e_co][7]
                                event_id = event_node[e_co][3]
                                event_pos = event_node[e_co][8]
                                event_pos = event_pos.split("_")
                                # 判别共指事件所在句子是否已经被记录
                                if sentence_id is not sentence1_id and sentence_id is not sentence2_id:
                                    if sentence_id not in sentence_list:
                                        sent = event_node[e_co][6]
                                        sent = sent.split()
                                        sentence_list.append(sentence_id)
                                        event_list.append(event_id)
                                        sent_dict.update({sentence_id: [sent]})
                                        sent_dict[sentence_id].append([(int(event_pos[1]), '<c2>'), (int(event_pos[-1]) + 1, '</c2>')])
                                    else:
                                        sent_dict[sentence_id][1].append((int(event_pos[1]), '<c2>'))
                                        sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c2>'))
                                else:
                                    sent_dict[sentence_id][1].append((int(event_pos[1]), '<c2>'))
                                    sent_dict[sentence_id][1].append((int(event_pos[-1]) + 1, '</c2>'))
                # e1,e2都不存在共指信息在其他句子
                if len(event_list) == 0:
                    s_1.insert(int(e1_id[1]), '<c1>')
                    s_1.insert(int(e1_id[1]) + len(e1_id), '</c1>')
                    s_2.insert(int(e2_id[1]), '<c2>')
                    s_2.insert(int(e2_id[1]) + len(e2_id), '</c2>')
                    s_1 = " ".join(s_1)
                    s_2 = " ".join(s_2)
                    if sentence1_id < sentence2_id:
                        encode_dict = _encode_with_truncation_stats(
                            tokenizer,
                            truncation_stats,
                            s_1 + ' </s> ' + s_2,
                            text_pair=_maybe_text_pair(args, temp),
                            add_special_tokens=True,
                            padding='max_length',
                            max_length=args.len_arg,
                            truncation=True,
                            return_attention_mask=True,
                            return_tensors='pt'
                        )
                    else:
                        encode_dict = _encode_with_truncation_stats(
                            tokenizer,
                            truncation_stats,
                            s_2 + ' </s> ' + s_1,
                            text_pair=_maybe_text_pair(args, temp),
                            add_special_tokens=True,
                            padding='max_length',
                            max_length=args.len_arg,
                            truncation=True,
                            return_attention_mask=True,
                            return_tensors='pt'
                        )
                # 处理共指信息
                else:
                    _maybe_drop_coref_sentences(sent_dict, {sentence1_id, sentence2_id}, coref_dropout)
                    length_event = len(sent_dict)
                    new_sent = sorted(sent_dict)
                    for i, sent_co in enumerate(new_sent):
                        index = sent_dict[sent_co][1]
                        index = sorted(index, reverse=True)
                        for pos in index:
                            sent_dict[sent_co][0].insert(pos[0], pos[1])
                        temp_sent = " ".join(sent_dict[sent_co][0])
                        if length_event == i + 1:
                            s_3 += temp_sent
                        else:
                            s_3 += temp_sent + ' </s> '
                    encode_dict = _encode_with_truncation_stats(
                        tokenizer,
                        truncation_stats,
                        s_3,
                        text_pair=_maybe_text_pair(args, temp),
                        add_special_tokens=True,
                        padding='max_length',
                        max_length=args.len_arg,
                        truncation=True,
                        return_attention_mask=True,
                        return_tensors='pt'
                    )
            else:
                s_1.insert(int(e1_id[1]), '<c1>')
                s_1.insert(int(e1_id[1]) + len(e1_id), '</c1>')
                s_2.insert(int(e2_id[1]), '<c2>')
                s_2.insert(int(e2_id[1]) + len(e2_id), '</c2>')
                s_1 = " ".join(s_1)
                s_2 = " ".join(s_2)
                if sentence1_id < sentence2_id:
                    encode_dict = _encode_with_truncation_stats(
                        tokenizer,
                        truncation_stats,
                        s_1 + ' </s> ' + s_2,
                        text_pair=_maybe_text_pair(args, temp),
                        add_special_tokens=True,
                        padding='max_length',
                        max_length=args.len_arg,
                        truncation=True,
                        return_attention_mask=True,
                        return_tensors='pt'
                    )
                else:
                    encode_dict = _encode_with_truncation_stats(
                        tokenizer,
                        truncation_stats,
                        s_2 + ' </s> ' + s_1,
                        text_pair=_maybe_text_pair(args, temp),
                        add_special_tokens=True,
                        padding='max_length',
                        max_length=args.len_arg,
                        truncation=True,
                        return_attention_mask=True,
                        return_tensors='pt'
                    )
        arg_1_idx = encode_dict['input_ids']
        arg_1_mask = encode_dict['attention_mask']
        if row[9] == 'NONE':
            label_1 = 0
        # store into tokenize cache (deterministic when coref_dropout==0)
        if cache_ok:
            tok_cache[(topic_id, document_id, e_1_id, e_2_id)] = (
                arg_1_idx, arg_1_mask, label_1, clabel_1, state_w_co)
        _append_row(arg_1_idx, arg_1_mask, label_1, clabel_1, state_w_co)
    result = batch_idx, batch_mask, mask_indices, label_b, clabel_b, state_cau
    if return_metadata:
        return result + ({'truncation': truncation_stats},)
    return result
