"""Delete regenerable per-source power PDFs from all heatmap results folders.

Targets files matching "<title> - Power from <src>.pdf" and
"<title> - GP from <src>.pdf" anywhere under ./heatmap. These are rendered
unconditionally by heatmap.py from the channel matrices, so they can be
recreated whenever the .npz data is available.

Dry-run by default: lists what would be deleted. Pass --delete to actually
remove the files.
"""

import argparse
import re
from pathlib import Path

PATTERN = re.compile(r' - (Power|GP) from (T|P\d+)\.pdf$')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='./heatmap',
                        help='Root folder to scan (default: ./heatmap)')
    parser.add_argument('--delete', action='store_true',
                        help='Actually delete the files (default: dry run)')
    parser.add_argument('--power-only', action='store_true',
                        help='Only delete "Power from" PDFs, keep "GP from" ones')
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f'Root folder not found: {root}')

    targets = []
    for pdf in sorted(root.rglob('*.pdf')):
        m = PATTERN.search(pdf.name)
        if m is None:
            continue
        if args.power_only and m.group(1) != 'Power':
            continue
        targets.append(pdf)

    if not targets:
        print('No matching PDFs found.')
        return

    total_bytes = sum(p.stat().st_size for p in targets)
    for p in targets:
        print(('DELETE ' if args.delete else 'would delete ') + str(p))
        if args.delete:
            p.unlink()

    action = 'Deleted' if args.delete else 'Would delete'
    print(f'\n{action} {len(targets)} files ({total_bytes / 1024 / 1024:.1f} MB)')
    if not args.delete:
        print('Dry run only. Re-run with --delete to remove them.')


if __name__ == '__main__':
    main()
