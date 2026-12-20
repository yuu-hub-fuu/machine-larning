import torch
from transformers import RobertaTokenizer


def _event_token_positions(position):
    pieces = [piece for piece in str(position).split("_") if piece != ""]
    token_positions = []
    for piece in pieces:
        try:
            token_positions.append(int(piece))
        except (TypeError, ValueError):
            continue
    if not token_positions:
        return 0, 1
    return min(token_positions), max(1, len(token_positions))


def _build_marked_sentence(sentence, start_word, word_count, marker):
    words = str(sentence).split()
    if not words:
        return marker + marker, []
    start_word = max(0, min(int(start_word), len(words)))
    end_word = max(start_word, min(start_word + max(1, int(word_count)), len(words)))
    marked_words = list(words)
    marked_words.insert(start_word, marker)
    marked_words.insert(end_word + 1, marker)
    marked_sentence = " ".join(marked_words)

    # Preserve the historical RoBERTa marker formatting used by this project.
    marked_sentence = marked_sentence.replace(" " + marker, marker)
    if start_word == 0:
        marked_sentence = marked_sentence.replace(marker + " ", marker, 1)
    return marked_sentence, words


def _encode_sentence(tokenizer, sentence, args):
    return tokenizer.encode_plus(
        sentence,
        add_special_tokens=True,
        padding="max_length",
        max_length=args.len_arg_node,
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt",
    )


def _strip_markers_and_span(input_ids, attention_mask, tokenizer):
    marker_id = tokenizer.bos_token_id
    if marker_id is None:
        return None
    marker_positions = torch.nonzero(input_ids[0] == marker_id, as_tuple=False).view(-1).tolist()
    if len(marker_positions) < 3:
        return None

    start_marker = marker_positions[1]
    end_marker = marker_positions[2]
    if end_marker <= start_marker:
        return None

    seq_len = input_ids.size(1)
    keep = torch.ones(seq_len, dtype=torch.bool, device=input_ids.device)
    keep[start_marker] = False
    keep[end_marker] = False

    stripped_ids = input_ids[0][keep]
    stripped_mask = attention_mask[0][keep]
    pad_len = seq_len - stripped_ids.size(0)
    if pad_len > 0:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
        stripped_ids = torch.cat(
            (
                stripped_ids,
                torch.full((pad_len,), int(pad_id), dtype=input_ids.dtype, device=input_ids.device),
            ),
            dim=0,
        )
        stripped_mask = torch.cat(
            (
                stripped_mask,
                torch.zeros(pad_len, dtype=attention_mask.dtype, device=attention_mask.device),
            ),
            dim=0,
        )

    span_start = start_marker
    span_end = end_marker - 1
    return stripped_ids.unsqueeze(0), stripped_mask.unsqueeze(0), span_start, span_end


def _fallback_span(tokenizer, words, start_word, word_count, attention_mask):
    if not words:
        return 0, 1
    start_word = max(0, min(int(start_word), len(words)))
    end_word = max(start_word, min(start_word + max(1, int(word_count)), len(words)))
    prefix_text = " ".join(words[:start_word])
    event_text = " ".join(words[start_word:end_word]) or words[min(start_word, len(words) - 1)]
    prefix_len = len(tokenizer.tokenize(prefix_text)) if prefix_text else 0
    event_len = max(1, len(tokenizer.tokenize(event_text)))
    span_start = 1 + prefix_len
    span_end = span_start + event_len
    valid_len = int(attention_mask[0].sum().item())
    valid_len = max(1, valid_len)
    span_start = max(0, min(span_start, valid_len - 1))
    span_end = max(span_start + 1, min(span_end, valid_len))
    return span_start, span_end


def _clamp_span(span_start, span_end, attention_mask):
    valid_len = int(attention_mask[0].sum().item())
    valid_len = max(1, valid_len)
    span_start = max(0, min(int(span_start), valid_len - 1))
    span_end = max(span_start + 1, min(int(span_end), valid_len))
    return span_start, span_end

def get_node(arg, args):
    tokenizer = RobertaTokenizer.from_pretrained(
        args.model_name,
        local_files_only=getattr(args, "local_files_only", True),
    )
    node_idx = []
    node_mask = []
    node_event = []
    event_id_list = []
    event_node_co = arg[0]
    event_node = arg[1:]
    length = len(event_node)
    event_id = list(range(length))
    temp = [None]*length
    z = 0
    has_coref_chains = False
    if isinstance(event_node_co, (list, tuple)):
        has_coref_chains = len(event_node_co) > 0 and event_node_co[0] != 'NONE'
    else:
        has_coref_chains = str(event_node_co) != 'NONE'
    if has_coref_chains:
        for i in range(length):
            if temp[i] == None:
                for j, event_co in enumerate(event_node_co):
                    if event_co.count(i) > 0:
                        for event in event_co:
                            temp[event] = i-z
                            assert i-z >= 0
                temp[i] = i-z
            else:
                z += 1
        for k in temp:
            assert k is not None
        event_id_list.append(event_id)
        event_id_list.append(temp)
    else:
        event_id_list.append(event_id)
        event_id_list.append(event_id)
    for idx, event_node_old in enumerate(event_node):
        start_word, word_count = _event_token_positions(event_node_old[8])
        marked_sentence, words = _build_marked_sentence(event_node_old[6], start_word, word_count, "<s>")
        encode_dict = _encode_sentence(tokenizer, marked_sentence, args)
        arg_1_idx = encode_dict['input_ids']
        arg_1_mask = encode_dict['attention_mask']

        stripped = _strip_markers_and_span(arg_1_idx, arg_1_mask, tokenizer)
        if stripped is not None:
            arg_1_idx, arg_1_mask, v1, v2 = stripped
            v1, v2 = _clamp_span(v1, v2, arg_1_mask)
        else:
            raw_sentence = str(event_node_old[6])
            encode_dict = _encode_sentence(tokenizer, raw_sentence, args)
            arg_1_idx = encode_dict['input_ids']
            arg_1_mask = encode_dict['attention_mask']
            v1, v2 = _fallback_span(tokenizer, words, start_word, word_count, arg_1_mask)
        arg_e_idx1 = torch.tensor([[v1, v2]])
        if len(node_idx) == 0:
            node_idx = arg_1_idx
            node_mask = arg_1_mask
            node_event = arg_e_idx1
        else:
            node_idx = torch.cat((node_idx, arg_1_idx), dim=0)
            node_mask = torch.cat((node_mask, arg_1_mask), dim=0)
            node_event = torch.cat((node_event, arg_e_idx1), dim=0)
    return node_idx, node_mask, node_event, event_id_list
