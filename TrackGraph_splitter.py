#!/usr/bin/env python3
"""
Prepare and save a deterministic train/val(/test) split ONCE for the track-regression graphs.

Example
-------
python TrackGraph_splitter.py \
  --data-glob "/eos/atlas/atlascerngroupdisk/det-muon/muonSW/data_ml/track_graphs_mu200/TrackGraphDump_*.packed" \
  --val-fraction 0.1 --test-fraction 0.1 \
  --seed 12345 \
  --out /eos/atlas/atlascerngroupdisk/det-muon/muonSW/data_ml/track_graphs_mu200/split_track_graphs_mu200_seed12345.npz

Split level
-----------
Packed parts (TrackGraph_converter.py, <stem>.packed directories) are split by EVENT: the
candidates of one muon share segments, so a split by graph would put almost identical graphs
in train and validation. Every file is split on its own with the same fractions, so each sample
keeps its share in every split. Legacy files (one /graphs/<id> group per graph) are split by
graph, as before.

The global graph index is the trainer's: parts in sorted --data-glob order, graphs in part order.
Before splitting every matched part is checked; unreadable or invalid parts are excluded and
listed in a removal manifest. In training, load the .npz and build Subset(ds, train_idx/val_idx);
test_idx (empty unless --test-fraction > 0) is left for the final evaluation
(TrackGraph_results.ipynb).
"""

import argparse
import glob
import json
from pathlib import Path

import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trackgraph_data import CORE_ARRAYS, is_packed_part, open_part, read_info, read_meta  # noqa: E402

LEGACY_GRAPH_DATASETS = ("x", "edge_index", "edge_attr", "y_track")


# ----------------------------
# H5 health checks
# ----------------------------

def _check_packed(path, meta, check_mode):
    G = int(meta["n_graphs"])
    a = open_part(path, CORE_ARRAYS)
    x, ea, ei, nptr, eptr, y = (a[name] for name in ("x", "edge_attr", "edge_index", "node_ptr", "edge_ptr", "y_track"))
    if nptr.shape != (G + 1,) or eptr.shape != (G + 1,) or y.shape != (G, 3):
        raise ValueError(f"node_ptr {nptr.shape} / edge_ptr {eptr.shape} / y_track {y.shape} for {G} graphs")
    if x.ndim != 2 or ea.ndim != 2 or ei.ndim != 2 or ei.shape[0] != 2 or ea.shape[0] != ei.shape[1]:
        raise ValueError(f"x {x.shape}, edge_attr {ea.shape}, edge_index {ei.shape}")
    if check_mode == "open":
        return
    nptr, eptr = np.asarray(nptr), np.asarray(eptr)
    if nptr[0] != 0 or eptr[0] != 0 or nptr[-1] != x.shape[0] or eptr[-1] != ea.shape[0]:
        raise ValueError("node_ptr/edge_ptr do not span x/edge_attr")
    if np.any(np.diff(nptr) <= 0) or np.any(np.diff(eptr) < 0):
        raise ValueError("graph without nodes, or decreasing edge_ptr")
    gi = read_info(path, "graph_info")
    if "event" not in (gi.dtype.names or ()) or gi.shape != (G,):
        raise ValueError("graph_info has no event column for every graph (needed for the event-level split)")
    if not np.all(np.isfinite(y)):
        raise ValueError("non-finite y_track")
    if check_mode == "full":
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(ea)):
            raise ValueError("non-finite node or edge features")
        ei = np.asarray(ei)
        n_nodes = np.repeat(np.diff(nptr), np.diff(eptr))
        if ei.size and (ei.min() < 0 or np.any(ei[0] >= n_nodes) or np.any(ei[1] >= n_nodes)):
            raise ValueError("edge_index outside its graph's nodes")


def _check_legacy_graph(g, graph_key):
    missing = [name for name in LEGACY_GRAPH_DATASETS if name not in g]
    if missing:
        raise ValueError(f"/graphs/{graph_key} is missing datasets: {missing}")
    x, edge_index, edge_attr, y_track = (g[name] for name in LEGACY_GRAPH_DATASETS)
    if x.ndim != 2:
        raise ValueError(f"/graphs/{graph_key}/x has shape {x.shape}, expected 2D")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"/graphs/{graph_key}/edge_index has shape {edge_index.shape}, expected (2, E)")
    if edge_attr.ndim != 2 or edge_attr.shape[0] != edge_index.shape[1]:
        raise ValueError(f"/graphs/{graph_key}: edge_attr {edge_attr.shape} vs edge_index {edge_index.shape}")
    if y_track.shape != (3,):
        raise ValueError(f"/graphs/{graph_key}/y_track has shape {y_track.shape}, expected (3,)")


def check_part(path, check_mode="structure"):
    """
    Check one packed part or legacy H5 file. Returns a dict: layout ('packed' / 'legacy'),
    n_graphs, event ids per graph (packed only), the feature names and the target (packed only).

    check_mode:
      open      - open the file, check the layout and the shapes
      structure - also the per-graph structure (pointers, event ids, finite targets)
      full      - also read every feature and edge index
    """
    try:
        if is_packed_part(path):
            meta = read_meta(path)
            _check_packed(path, meta, check_mode)
            G = int(meta["n_graphs"])
            return {
                "layout": "packed",
                "n_graphs": G,
                "events": np.asarray(read_info(path, "graph_info")["event"], dtype=np.int64),
                "sample": str(meta.get("sample", "")),
                "x_feature_names": json.dumps(meta.get("x_feature_names")),
                "edge_attr_feature_names": json.dumps(meta.get("edge_attr_feature_names")),
                "target": str(meta.get("target", "")),
            }
        with h5py.File(path, "r") as f:
            if "graphs" not in f or not isinstance(f["graphs"], h5py.Group):
                raise ValueError("neither a packed part (meta.json) nor a legacy /graphs H5 file")
            keys = sorted(f["graphs"].keys())
            if not keys:
                raise ValueError("/graphs contains no graphs")
            if check_mode in ("structure", "full"):
                for key in keys:
                    g = f["graphs"][key]
                    if not isinstance(g, h5py.Group):
                        raise ValueError(f"/graphs/{key} is not an HDF5 group")
                    _check_legacy_graph(g, key)
                    if check_mode == "full":
                        for name in LEGACY_GRAPH_DATASETS:
                            _ = g[name][...]
            return {"layout": "legacy", "n_graphs": len(keys), "events": None, "sample": "",
                    "x_feature_names": "", "edge_attr_feature_names": "", "target": ""}
    except Exception as exc:
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc


def scan_h5_files(paths, check_mode):
    """Return (healthy_paths, bad_records, info_by_path)."""
    healthy, bad, info = [], [], {}
    print(f"[i] checking {len(paths)} H5 file(s), mode={check_mode}")
    for path in paths:
        try:
            res = check_part(path, check_mode=check_mode)
        except Exception as exc:
            bad.append((path, str(exc)))
            print(f"[BAD] {path} :: {exc}")
            continue
        healthy.append(path)
        info[path] = res
        print(f"[ok]  {path} :: {res['layout']} graphs={res['n_graphs']}")
    return healthy, bad, info


def write_bad_file_manifest(manifest_path, bad_records):
    """Write bad H5 paths and errors to a text file suitable for review/removal."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as out:
        out.write("# Corrupted or invalid HDF5 files excluded from the split.\n")
        out.write("# Review these paths, then remove or regenerate them.\n")
        out.write("# Format: absolute_path<TAB>error\n")
        for path, error in bad_records:
            clean_error = error.replace("\n", " ").replace("\t", " ")
            out.write(f"{Path(path).resolve()}\t{clean_error}\n")
    return manifest_path


# ----------------------------
# Split
# ----------------------------

def split_by_event(events, offset, fractions, rng):
    """Split one file's graphs by event; returns the global indices per split."""
    uniq = np.unique(events)
    rng.shuffle(uniq)
    n_val = int(round(fractions["val"] * len(uniq)))
    n_test = int(round(fractions["test"] * len(uniq)))
    val_ev, test_ev = uniq[:n_val], uniq[n_val:n_val + n_test]
    local = np.arange(len(events), dtype=np.int64)
    is_val = np.isin(events, val_ev)
    is_test = np.isin(events, test_ev)
    return {
        "train": offset + local[~is_val & ~is_test],
        "val": offset + local[is_val],
        "test": offset + local[is_test],
    }, len(uniq)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-glob", required=True,
                    help='Glob for the packed parts, e.g. "./data/track_graphs_mu200/TrackGraphDump_*.packed" '
                         '(or legacy H5 files)')
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--test-fraction", type=float, default=0.0,
                    help="held-out test split (events never used in training or model selection)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", required=True, help="Output split file (.npz)")
    ap.add_argument("--max-train-graphs", type=int, default=-1, help="Optional cap for train size (debug). -1=all.")
    ap.add_argument("--h5-check", choices=("open", "structure", "full"), default="structure",
                    help="health check of every part before splitting (see check_part)")
    ap.add_argument("--bad-files-out", default=None,
                    help="Removal manifest for corrupted/invalid H5 files. Default: <out>.bad_h5.txt")
    ap.add_argument("--fail-on-bad-files", action="store_true",
                    help="Write the bad-file manifest, then abort instead of excluding bad files.")
    args = ap.parse_args()

    fractions = {"val": float(args.val_fraction), "test": float(args.test_fraction)}
    if not (0.0 < fractions["val"] < 1.0) or not (0.0 <= fractions["test"] < 1.0) \
            or fractions["val"] + fractions["test"] >= 1.0:
        raise SystemExit(f"invalid fractions: val={fractions['val']} test={fractions['test']}")

    matched = sorted(glob.glob(args.data_glob))
    if not matched:
        raise SystemExit(f"No H5 files matched: {args.data_glob}")
    healthy, bad, info = scan_h5_files(matched, check_mode=args.h5_check)

    bad_manifest_path = Path(args.bad_files_out or f"{args.out}.bad_h5.txt")
    if bad:
        write_bad_file_manifest(bad_manifest_path, bad)
        print(f"[!] marked {len(bad)} bad H5 file(s) in: {bad_manifest_path}")
        print("[!] bad files will not be included in the split")
        if args.fail_on_bad_files:
            raise SystemExit(f"Found {len(bad)} bad H5 file(s); see {bad_manifest_path}")
    elif bad_manifest_path.exists():
        bad_manifest_path.unlink()  # no stale manifest for files that are healthy now
    if not healthy:
        raise SystemExit("No healthy H5 files remain after validation.")

    layouts = {info[p]["layout"] for p in healthy}
    if len(layouts) != 1:
        raise SystemExit(f"--data-glob mixes packed and legacy H5 files: {sorted(layouts)}")
    layout = layouts.pop()
    if layout == "packed":
        for key in ("x_feature_names", "edge_attr_feature_names", "target"):
            values = {info[p][key] for p in healthy}
            if len(values) != 1:
                raise SystemExit(f"the H5 files disagree on {key}: {sorted(values)}; convert them alike")

    counts = np.array([info[p]["n_graphs"] for p in healthy], dtype=np.int64)
    n = int(counts.sum())
    if n < 2:
        raise SystemExit(f"Not enough graphs to split: n={n}")
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])

    rng = np.random.RandomState(args.seed)
    parts = {"train": [], "val": [], "test": []}
    n_events = 0
    if layout == "packed":
        for path, off in zip(healthy, offsets):
            split, n_ev = split_by_event(info[path]["events"], int(off), fractions, rng)
            n_events += n_ev
            for k in parts:
                parts[k].append(split[k])
        idx = {k: np.concatenate(v) if v else np.zeros(0, np.int64) for k, v in parts.items()}
        # shuffled order: --max-train-graphs and the notebooks' prefixes then sample all files
        for k in idx:
            rng.shuffle(idx[k])
    else:
        perm = np.arange(n, dtype=np.int64)
        rng.shuffle(perm)
        n_val = max(1, int(fractions["val"] * n))
        n_test = int(fractions["test"] * n)
        idx = {"val": perm[:n_val], "test": perm[n_val:n_val + n_test], "train": perm[n_val + n_test:]}
    if idx["train"].size == 0 or idx["val"].size == 0:
        raise SystemExit(f"empty split: train={idx['train'].size} val={idx['val'].size}")
    if args.max_train_graphs > 0:
        idx["train"] = idx["train"][:args.max_train_graphs]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = np.array([Path(p).name for p in healthy], dtype=object)
    if len(set(names.tolist())) != len(names):
        raise SystemExit("Duplicate H5 basenames make relocation-safe split validation ambiguous. "
                         "Rename the files or keep them under one stable absolute path.")
    np.savez(
        out_path,
        train_idx=idx["train"].astype(np.int64),
        val_idx=idx["val"].astype(np.int64),
        test_idx=idx["test"].astype(np.int64),
        seed=np.int64(args.seed),
        val_fraction=np.float64(fractions["val"]),
        test_fraction=np.float64(fractions["test"]),
        split_level=np.array("event" if layout == "packed" else "graph", dtype=object),
        h5_layout=np.array(layout, dtype=object),
        data_glob=np.array(args.data_glob, dtype=object),
        split_schema_version=np.int64(3),
        h5_paths=np.array([str(Path(p).resolve()) for p in healthy], dtype=object),
        h5_file_names=names,
        h5_graph_counts=counts,
        h5_samples=np.array([info[p]["sample"] for p in healthy], dtype=object),
        x_feature_names=np.array(info[healthy[0]]["x_feature_names"], dtype=object),
        edge_attr_feature_names=np.array(info[healthy[0]]["edge_attr_feature_names"], dtype=object),
        target=np.array(info[healthy[0]]["target"], dtype=object),
        bad_h5_paths=np.array([str(Path(p).resolve()) for p, _ in bad], dtype=object),
        bad_h5_errors=np.array([e for _, e in bad], dtype=object),
        bad_h5_manifest=np.array(str(bad_manifest_path.resolve()) if bad else "", dtype=object),
        h5_check=np.array(args.h5_check, dtype=object),
        n_graphs=np.int64(n),
    )
    print(f"[ok] wrote split: {out_path}")
    print(f"[i] layout={layout} split by {'event' if layout == 'packed' else 'graph'}"
          + (f" ({n_events} events)" if layout == "packed" else ""))
    print(f"[i] graphs: total={n} train={idx['train'].size} val={idx['val'].size} test={idx['test'].size}")
    if layout == "packed":
        print(f"[i] target={info[healthy[0]]['target']} "
              f"edge features={json.loads(info[healthy[0]]['edge_attr_feature_names'])}")
    print(f"[i] seed={args.seed} val_fraction={fractions['val']} test_fraction={fractions['test']}")


if __name__ == "__main__":
    main()
