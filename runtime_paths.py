import os


_MECI_SHORT_NAMES = {
    'causal-da': 'da',
    'causal-en': 'en',
    'causal-es': 'es',
    'causal-tr': 'tr',
    'causal-ur': 'ur',
    'da': 'da',
    'en': 'en',
    'es': 'es',
    'tr': 'tr',
    'ur': 'ur',
}


def get_dataset_variant(args):
    dataset = _normalize_dataset_name(getattr(args, 'dataset', 'ecl'))
    if dataset == 'ecl':
        variant_suffix = _ecl_variant_suffix(args)
        return 'ecl{}'.format(variant_suffix)
    if dataset != 'meci':
        return dataset

    languages = getattr(args, 'meci_languages', 'en')
    short_languages = _normalize_meci_languages(languages)
    return 'meci-{}'.format('-'.join(short_languages))


def uses_official_split(args):
    return _normalize_dataset_name(getattr(args, 'dataset', 'ecl')) == 'meci'


def get_partition_tag(args, fold):
    if uses_official_split(args):
        return 'official-split'
    if _normalize_dataset_name(getattr(args, 'dataset', 'ecl')) == 'ecl':
        split_mode = str(getattr(args, 'ecl_split_mode', 'fold') or 'fold').lower()
        if split_mode != 'fold':
            return '{}-split'.format(_safe_tag(split_mode))
    return 'fold-{}'.format(fold)


def get_pes_model_filename(args, fold):
    dataset = _normalize_dataset_name(getattr(args, 'dataset', 'ecl'))
    seed_tag = 'seed-{}'.format(int(getattr(args, 'seed', 209)))
    sampling_tag = _ecl_sampling_suffix(args)
    backend = getattr(args, 'pes_backend', 'roberta_mlm')
    backend_tag = '' if backend == 'roberta_mlm' else '_{}'.format(_safe_tag(backend))
    if dataset == 'ecl':
        split_mode = str(getattr(args, 'ecl_split_mode', 'fold') or 'fold').lower()
        if split_mode != 'fold':
            return '{}_{}{}{}.pth'.format(get_partition_tag(args, fold), seed_tag, sampling_tag, backend_tag)
        return 'fold-{}_{}{}{}.pth'.format(fold, seed_tag, sampling_tag, backend_tag)
    return '{}-{}_{}{}.pth'.format(
        get_dataset_variant(args),
        get_partition_tag(args, fold),
        seed_tag,
        backend_tag,
    )


def resolve_pes_model_path(model_arg, args, fold):
    if model_arg.endswith('.pth'):
        return model_arg
    return os.path.join(model_arg, get_pes_model_filename(args, fold))


def namespace_root(root_path, args):
    if root_path.endswith('.pth'):
        return root_path
    dataset = _normalize_dataset_name(getattr(args, 'dataset', 'ecl'))
    if dataset == 'ecl':
        variant = get_dataset_variant(args)
        if variant == 'ecl':
            return root_path
        return os.path.join(root_path, variant)
    return os.path.join(root_path, get_dataset_variant(args))


def _normalize_meci_languages(language_spec):
    spec = language_spec.strip().lower()
    if spec == 'all':
        return ['all']

    short_names = []
    for raw_name in language_spec.split(','):
        name = raw_name.strip().lower()
        if not name:
            continue
        short_name = _MECI_SHORT_NAMES.get(name, name.replace('causal-', ''))
        if short_name not in short_names:
            short_names.append(short_name)
    return short_names or ['en']


def _normalize_dataset_name(dataset_name):
    dataset_name = str(dataset_name).lower()
    if dataset_name == 'e':
        return 'ecl'
    if dataset_name == 'm':
        return 'meci'
    return dataset_name


def _ecl_sampling_suffix(args):
    mode = str(getattr(args, 'ecl_pair_sampling', 'none') or 'none').lower()
    if mode in {'none', 'off', ''}:
        return ''
    if mode == 'cpatt_author_like':
        return '-cpatt-neg{}'.format(int(getattr(args, 'ecl_neg_per_doc', 20)))
    return '-{}'.format(_safe_tag(mode))


def _ecl_variant_suffix(args):
    split_mode = str(getattr(args, 'ecl_split_mode', 'fold') or 'fold').lower()
    split_suffix = '' if split_mode == 'fold' else '-{}'.format(_safe_tag(split_mode))
    return '{}{}'.format(split_suffix, _ecl_sampling_suffix(args))


def _safe_tag(value):
    return str(value).strip().lower().replace('/', '-').replace('\\', '-').replace(' ', '-')
