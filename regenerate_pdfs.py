"""Regenerate the BER and SNR PDFs of existing heatmap.py results without
re-simulating anything: loads each result data npz and re-renders
"<scenario> - {BER,SNR} path loss {product,active}.pdf" (same filenames,
overwritten in place) through heatmap.py's own visualize_ber_maps /
visualize_snr_maps, so the output is identical to what a fresh heatmap.py run
would produce with the current style.

Imports heatmap.py, so it needs the full environment (Sionna/TF installed);
run it where heatmap.py runs.

Usage:
    python regenerate_pdfs.py                                   # every heatmap/*/data/*.npz
    python regenerate_pdfs.py heatmap/sionna_K4_N576_*/data/*.npz
"""
import glob
import sys
from pathlib import Path

import numpy as np

import heatmap as hm

# The result npz were pickled by heatmap.py running as __main__, so the
# pickled classes resolve against this script's __main__: point them at the
# real classes to get a fully functional HeatmapGenerator back.
_main = sys.modules['__main__']
_main.HeatmapGenerator = hm.HeatmapGenerator
_main.Grid = hm.Grid


def regenerate(npz_path: Path) -> None:
    bh = np.load(npz_path, allow_pickle=True)['ber_heatmap'][0]
    folder = npz_path.parent.parent
    hm.results_folder_pdf = str(folder / 'pdf')
    hm.results_folder_data = str(folder / 'data')
    hm.visualize_ber_maps(bh, npz_path.stem)
    hm.visualize_snr_maps(bh, npz_path.stem)


def main() -> None:
    patterns = sys.argv[1:] or ['heatmap/*/data/*.npz']
    paths = sorted({Path(p) for pat in patterns for p in glob.glob(pat)})
    if not paths:
        print('No result npz found.', file=sys.stderr)
        sys.exit(1)
    print(f'{len(paths)} result npz to re-render')
    for path in paths:
        print(f'-- {path}')
        try:
            regenerate(path)
        except Exception as e:  # one broken npz shouldn't kill the batch
            print(f'   failed: {type(e).__name__}: {e}', file=sys.stderr)


if __name__ == '__main__':
    main()
