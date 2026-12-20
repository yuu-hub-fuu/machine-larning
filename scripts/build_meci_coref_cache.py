import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.meci_loader import build_meci_coref_cache
from parameter import parse_args


def main():
    args = parse_args()
    args.dataset = 'meci'
    args.meci_coref_build_cache = True
    args.meci_coref_inline = True
    summary = build_meci_coref_cache(args)
    print('MECI coreference cache complete: built={}, skipped={}'.format(summary['built'], summary['skipped']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
