"""Compress (and shrink) existing heatmap .npz files in place.

Result files (containing a pickled ``ber_heatmap``) drop the redundant
``channel_matrix`` copy and the compute-only RIS stacks before re-saving;
every other file keeps all its arrays. In compress mode (default) files are
re-saved DEFLATE-compressed; with ``--decompress`` they are re-saved STORED.
Files already in the target state are skipped, so re-running is a no-op. The
dropped data is not restored by --decompress (it is gone once compressed).

    python compress_heatmap_npz.py [ROOT ...]              # dry-run (compress)
    python compress_heatmap_npz.py [ROOT ...] --apply       # compress in place
    python compress_heatmap_npz.py [ROOT ...] --decompress --apply
"""

import argparse
import os
import sys
import zipfile

import numpy as np

import heatmap as _hm
import __main__ as _main

# The originals pickle these classes as ``__main__.*`` (heatmap.py was the main
# script). Rebind them into this __main__ for unpickling AND relabel their
# __module__ so re-pickling records ``__main__.*`` again, matching a native run
# and keeping the reload path's module-global resolution intact.
for _name in dir(_hm):
    _obj = getattr(_hm, _name)
    if isinstance(_obj, type):
        setattr(_main, _name, _obj)
        if getattr(_obj, "__module__", None) == "heatmap":
            _obj.__module__ = "__main__"


def _is_all(path: str, compress_type: int) -> bool:
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        return bool(infos) and all(i.compress_type == compress_type for i in infos)


def _build_payload(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    keys = set(data.files)
    if "ber_heatmap" not in keys:
        return {k: data[k] for k in keys}
    bh = _hm.strip_heatmap_for_persist(data["ber_heatmap"][0])
    payload = {"ber_heatmap": np.array([bh], dtype=object)}
    for k in keys - {"ber_heatmap"}:
        payload[k] = data[k]
    return payload


def _verify(path: str) -> None:
    data = np.load(path, allow_pickle=True)
    if "ber_heatmap" not in data.files:
        return
    bh = data["ber_heatmap"][0]
    assert bh.stat_grids, "stat_grids missing after migration"
    assert bh.points, "points missing after migration"
    _ = bh.grid
    assert bh.channel_matrix is None, "channel_matrix was not stripped"


def migrate(path: str, apply: bool, compress: bool) -> tuple[int, int, str]:
    old_size = os.path.getsize(path)
    target = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    if _is_all(path, target):
        return old_size, old_size, "skip (already " + (
            "compressed)" if compress else "decompressed)")

    tmp = path + ".migrating.npz"
    saver = np.savez_compressed if compress else np.savez
    try:
        saver(tmp, **_build_payload(path))
        _verify(tmp)
    except Exception as exc:  # noqa: BLE001
        if os.path.exists(tmp):
            os.remove(tmp)
        return old_size, old_size, f"ERROR failed: {exc}"

    new_size = os.path.getsize(tmp)
    if apply:
        os.replace(tmp, path)
        return old_size, new_size, "migrated"
    os.remove(tmp)
    return old_size, new_size, "dry-run"


def _fmt(nbytes: int) -> str:
    return f"{nbytes / 1e6:.1f} MB"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs="*", default=["heatmap"])
    ap.add_argument("--apply", action="store_true",
                    help="rewrite files in place (default: dry-run)")
    ap.add_argument("--decompress", action="store_true",
                    help="re-save STORED instead of compressed")
    args = ap.parse_args()
    compress = not args.decompress

    paths: list[str] = []
    for root in args.roots:
        if os.path.isfile(root) and root.endswith(".npz"):
            paths.append(root)
        else:
            for dirpath, _dirs, files in os.walk(root):
                paths += [os.path.join(dirpath, f) for f in files
                          if f.endswith(".npz") and not f.endswith(".migrating.npz")]
    paths.sort()

    if not paths:
        print("No .npz files found.")
        return

    mode = "APPLY" if args.apply else "DRY-RUN"
    verb = "compress" if compress else "decompress"
    print(f"[{mode}/{verb}] {len(paths)} .npz file(s)\n")
    total_old = total_new = errors = 0
    for p in paths:
        old, new, status = migrate(p, args.apply, compress)
        total_old += old
        total_new += new
        if status.startswith("ERROR"):
            errors += 1
        if status.startswith("skip"):
            continue
        print(f"  {status:9s} {_fmt(old):>10s} -> {_fmt(new):>10s} "
              f"({100 * new / old if old else 100:4.0f}%)  {p}")

    print(f"\nTotal: {_fmt(total_old)} -> {_fmt(total_new)} "
          f"({100 * total_new / total_old if total_old else 100:.0f}%), "
          f"saved {_fmt(total_old - total_new)}")
    if errors:
        print(f"⚠ {errors} file(s) failed verification and were left untouched.")
        sys.exit(1)


if __name__ == "__main__":
    main()
