#!/usr/bin/env python3
"""
Convert the track-candidate dumps of TrackCandidateDumperAlg (ROOT tree "TrackCandidates",
Inference_EdgeClassifier/track_dumper) into packed graph parts (memory-mapped .npy) for train_TrackGraph.py.

What the dumps contain
----------------------
One tree entry per event. Every track candidate (= one seed) is already a graph, built in
Athena by TrackGraphBuilder from the edge classifier's graph, exactly as the reco gives it to
TrackGraphRegressorTool:
  - node_<feature>   10 node features (the classifier's: pos_m(3), dir(3), bucket(4))
  - edge_<feature>   7 edge features (the classifier model's own set: v2, or v1)
  - node_cand / edge_cand / edge_src / edge_dst   graph structure (local node indices)
  - cand_*           per-candidate labels, baseline start parameters, fit outcome
  - truth_*          the owning truth particles (indexed by cand_truthIdx)
Nothing is recomputed here: graphs, features and labels are copied as they are.

Target (y_track = [q*pT [GeV], eta, phi])
-----------------------------------------
  --target ms      (default) the owner at its earliest sim hit in the candidate's segments,
                   i.e. at the seed's front segment, where the fit's start parameters (whose
                   q/p the regressor replaces) are defined: cand_truthMs_{ptq,eta,phi}.
                   With this target keep MlMsTrackSeeder.RegressorMomentumLoss at 0 (its default).
  --target vertex  the owner at the production vertex (the old regressor's target):
                   truth_{ptq,eta,phi}[cand_truthIdx].

Selection (defaults = what the regressor sees in the reco, with a usable label)
------------------------------------------------------------------------------
  --sources 0        0 = ML-seeder seeds (the regressor's input in the reco); 1 = the standard
                     seeder's seeds on the same segments (source-1 duplicates of a source-0
                     segment set are dropped unless --keep-duplicates)
  --owner-pdg 13     |pdgId| of the owner ("any" for all owners); candidates without an owner
                     (cand_truthIdx = -1, i.e. cand_class 2) have no target and are always dropped
  --classes 0,1      0 = pure, 1 = partial
  --min-purity, --min-nodes, --require-ms-node

Output: one packed part per input ROOT file, <output-dir>/<input stem>.packed/ (format
"trackgraph_packed_v1" of trackgraph_data.py: uncompressed .npy arrays that the trainer
memory-maps), with G graphs, N nodes and E edges:
  x [N,10] float32, edge_attr [E,7] float32, edge_index [2,E] int32 (local to its graph),
  node_ptr [G+1] int64, edge_ptr [G+1] int64, y_track [G,3] float32
  graph_info [G] (structured)  event, cand, event_hash (2), every cand_* branch (prefix dropped:
                               source, class, purity, start_qOverP, fit_qOverP, truthMs_ptq, ...)
                               and the owner's truth_* (truth_ptq, truth_pdgId, ...)
  node_info [N] (structured)   fromOwner, truth_p, truth_qOverP, truth_eta, truth_phi
  edge_info [E] (structured)   classifierScore
  meta.json  x_feature_names, edge_attr_feature_names, edge_feature_set, target, y_track_names,
             sample, source_root, selection, skipped, n_graphs, n_nodes, n_edges, n_events
Graphs of one event are contiguous; TrackGraph_splitter.py splits by event.

Example
-------
python TrackGraph_converter.py \
  --input "/eos/atlas/atlascerngroupdisk/det-muon/muonSW/data_ml/MuonTrackDump_mu200/TrackGraphDump_*.root" \
  --output-dir /eos/atlas/atlascerngroupdisk/det-muon/muonSW/data_ml/track_graphs_mu200 \
  --jobs 16 2>&1 | tee log_converter.txt
"""

import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trackgraph_data import PACKED_SUFFIX, is_packed_part, write_packed_part  # noqa: E402

CONVERTER_VERSION = 3
TREE_NAME = "TrackCandidates"

NODE_FEATURE_NAMES = [
    "segmentPositionX_m", "segmentPositionY_m", "segmentPositionZ_m",
    "segmentDirectionX", "segmentDirectionY", "segmentDirectionZ",
    "bucket_chamberIndex", "bucket_layers", "bucket_sector", "bucket_segments",
]
EDGE_FEATURE_SETS = {
    # the edge classifier's own features of the current model (SegmentEdgeClassifierTool v2)
    "v2": ["deltaR_m", "meanR_deltaPhi_m", "deltaPositionZ_m", "distance_m", "cos_opening_angle",
           "min_abs_cos_dir_displacement", "same_sector"],
    # SegmentEdgeGraph::edgeFeatures (the first regressors' input)
    "v1": ["deltaPositionX_m", "deltaPositionY_m", "deltaPositionZ_m", "distance_m", "cos_opening_angle",
           "same_chamber", "same_sector"],
}
Y_TRACK_NAMES = ["ptq_GeV", "eta", "phi"]
TARGET_BRANCHES = {
    "ms": ("cand_truthMs_ptq", "cand_truthMs_eta", "cand_truthMs_phi"),
    "vertex": ("truth_ptq", "truth_eta", "truth_phi"),
}
# graph structure, not copied to graph_info / node_info / edge_info
STRUCTURE_BRANCHES = {"node_cand", "edge_cand", "edge_src", "edge_dst"}


def sample_name(path: Path) -> str:
    return re.sub(r"_part\d+$", "", path.stem)


def info_dtype(dtype: np.dtype) -> np.dtype:
    """HDF5-friendly storage type of a branch (bool as uint8)."""
    return np.dtype(np.uint8) if dtype == np.bool_ else dtype


def fill_value(dtype: np.dtype):
    if np.issubdtype(dtype, np.floating):
        return np.nan
    if np.issubdtype(dtype, np.signedinteger):
        return -1
    return 0


def flat(array) -> np.ndarray:
    """Jagged per-event branch -> flat numpy array."""
    return ak.to_numpy(ak.flatten(array, axis=1))


def local_index(counts: np.ndarray) -> np.ndarray:
    """0..n-1 within every group of the given sizes."""
    total = int(counts.sum())
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    return np.arange(total, dtype=np.int64) - starts


def parse_int_list(text: str, what: str):
    if text.strip().lower() in ("any", "all", ""):
        return None
    try:
        return sorted({int(v) for v in text.split(",") if v.strip()})
    except ValueError as exc:
        raise SystemExit(f"--{what}: expected a comma-separated list of integers or 'any', got {text!r}") from exc


def resolve_edge_features(branches, requested):
    if requested:
        names = EDGE_FEATURE_SETS.get(requested, None) or [n.strip() for n in requested.split(",") if n.strip()]
        missing = [n for n in names if f"edge_{n}" not in branches]
        if missing:
            raise ValueError(f"edge features {missing} are not in the dump")
        label = requested if requested in EDGE_FEATURE_SETS else "custom"
        return label, names
    for label, names in EDGE_FEATURE_SETS.items():
        if all(f"edge_{n}" in branches for n in names):
            return label, names
    raise ValueError("the dump has neither the v2 nor the v1 edge features")


def convert_file(root_path: str, out_dir: str, opts: dict) -> dict:
    t0 = time.time()
    root_path = Path(root_path)
    out_path = Path(out_dir) / f"{root_path.stem}{PACKED_SUFFIX}"
    if is_packed_part(out_path) and not opts["overwrite"]:
        return {"file": str(root_path), "status": "skipped (output exists)", "out": str(out_path)}

    tree = uproot.open(root_path)[TREE_NAME]
    branches = {k.split("[")[0]: k for k in tree.keys()}
    missing = [f"node_{n}" for n in NODE_FEATURE_NAMES if f"node_{n}" not in branches]
    missing += [b for b in ("node_cand", "edge_cand", "edge_src", "edge_dst", "cand_source", "cand_truthIdx",
                            "cand_nNodes", "cand_nEdges") if b not in branches]
    missing += [b for b in TARGET_BRANCHES[opts["target"]] if b not in branches]
    if missing:
        raise ValueError(f"{root_path}: missing branches {missing}")
    edge_set, edge_names = resolve_edge_features(branches, opts["edge_features"])

    cand_branches = sorted(b for b in branches if b.startswith("cand_"))
    truth_branches = sorted(b for b in branches if b.startswith("truth_"))
    node_info_branches = sorted(b for b in branches if b.startswith("node_") and b not in STRUCTURE_BRANCHES
                                and b[5:] not in NODE_FEATURE_NAMES)
    edge_info_branches = sorted(b for b in branches if b.startswith("edge_") and b not in STRUCTURE_BRANCHES
                                and b[5:] not in EDGE_FEATURE_SETS["v2"] + EDGE_FEATURE_SETS["v1"])
    read = (cand_branches + truth_branches + node_info_branches + edge_info_branches + sorted(STRUCTURE_BRANCHES)
            + [f"node_{n}" for n in NODE_FEATURE_NAMES] + [f"edge_{n}" for n in edge_names])
    entry_stop = opts["max_events"] if opts["max_events"] > 0 else None
    arr = tree.arrays([branches[b] for b in read], library="ak", entry_stop=entry_stop)
    arr = {b: arr[branches[b]] for b in read}
    event_hash = None
    if "CommonEventHash" in branches:
        event_hash = np.asarray(tree[branches["CommonEventHash"]].array(library="np", entry_stop=entry_stop))
        event_hash = event_hash.reshape(len(event_hash), -1).astype(np.uint64)

    n_events = len(arr["cand_source"])
    n_cand_ev = ak.to_numpy(ak.num(arr["cand_source"]))
    n_node_ev = ak.to_numpy(ak.num(arr["node_cand"]))
    n_edge_ev = ak.to_numpy(ak.num(arr["edge_cand"]))
    n_truth_ev = ak.to_numpy(ak.num(arr["truth_pdgId"])) if "truth_pdgId" in arr else np.zeros(n_events, np.int64)
    cand_off = np.cumsum(n_cand_ev) - n_cand_ev
    truth_off = np.cumsum(n_truth_ev) - n_truth_ev
    C = int(n_cand_ev.sum())

    # --- candidates
    cand = {b[5:]: flat(arr[b]) for b in cand_branches}
    cand["event"] = np.repeat(np.arange(n_events, dtype=np.int64), n_cand_ev)
    cand["cand"] = local_index(n_cand_ev).astype(np.int16)
    n_nodes = cand["nNodes"].astype(np.int64)
    n_edges = cand["nEdges"].astype(np.int64)

    # --- graph structure: nodes and edges are concatenated in candidate order
    node_gc = np.repeat(cand_off, n_node_ev) + flat(arr["node_cand"]).astype(np.int64)
    edge_gc = np.repeat(cand_off, n_edge_ev) + flat(arr["edge_cand"]).astype(np.int64)
    if (np.any(np.diff(node_gc) < 0) or np.any(np.diff(edge_gc) < 0)
            or not np.array_equal(np.bincount(node_gc, minlength=C), n_nodes)
            or not np.array_equal(np.bincount(edge_gc, minlength=C), n_edges)):
        raise ValueError(f"{root_path}: node/edge rows are not grouped by candidate as cand_nNodes/cand_nEdges say")
    edge_src = flat(arr["edge_src"]).astype(np.int64)
    edge_dst = flat(arr["edge_dst"]).astype(np.int64)
    edge_nn = n_nodes[edge_gc]
    if np.any(edge_src >= edge_nn) or np.any(edge_dst >= edge_nn):
        raise ValueError(f"{root_path}: edge_src/edge_dst outside their candidate's nodes")

    x_all = np.stack([flat(arr[f"node_{n}"]) for n in NODE_FEATURE_NAMES], axis=1).astype(np.float32)
    ea_all = (np.stack([flat(arr[f"edge_{n}"]) for n in edge_names], axis=1).astype(np.float32)
              if len(edge_src) else np.zeros((0, len(edge_names)), np.float32))

    # --- owner truth, gathered per candidate
    truth_idx = cand["truthIdx"].astype(np.int64)
    owned = truth_idx >= 0
    if np.any(truth_idx >= np.repeat(n_truth_ev, n_cand_ev)):
        raise ValueError(f"{root_path}: cand_truthIdx outside truth_*")
    tglob = np.where(owned, np.repeat(truth_off, n_cand_ev) + truth_idx, 0)
    for b in truth_branches:
        values = flat(arr[b])
        dt = info_dtype(values.dtype)
        col = np.full(C, fill_value(dt), dtype=dt)
        if values.size:
            col[owned] = values[tglob[owned]]
        cand[b] = col

    # --- target
    ycols = [b[5:] if b.startswith("cand_") else b for b in TARGET_BRANCHES[opts["target"]]]
    y_all = np.stack([cand[c] for c in ycols], axis=1).astype(np.float32)

    # --- selection
    reasons = {}
    sel = np.ones(C, dtype=bool)

    def cut(name, keep):
        nonlocal sel
        reasons[name] = int(np.count_nonzero(sel & ~keep))
        sel &= keep

    source = cand["source"].astype(np.int64)
    cut("source", np.isin(source, opts["sources"]))
    if not opts["keep_duplicates"] and "duplicateOf" in cand:
        cut("source-1 duplicate", ~((source == 1) & (cand["duplicateOf"] >= 0)))
    cut("no owner", owned)
    if opts["owner_pdg"] is not None and "truth_pdgId" in cand:
        cut("owner pdg", np.isin(np.abs(cand["truth_pdgId"].astype(np.int64)), opts["owner_pdg"]))
    if opts["classes"] is not None and "class" in cand:
        cut("class", np.isin(cand["class"].astype(np.int64), opts["classes"]))
    if opts["min_purity"] > 0:
        cut("purity", cand["purity"] >= opts["min_purity"])
    cut("nodes", n_nodes >= max(1, opts["min_nodes"]))
    if opts["require_ms_node"] and "truthMs_node" in cand:
        cut("MS target not a node", cand["truthMs_node"] >= 0)
    cut("non-finite target", np.all(np.isfinite(y_all), axis=1))
    cut("|ptq| = 0", np.abs(y_all[:, 0]) > 0)
    bad_x = np.zeros(C, bool)
    np.logical_or.at(bad_x, node_gc, ~np.all(np.isfinite(x_all), axis=1))
    bad_e = np.zeros(C, bool)
    if len(edge_gc):
        np.logical_or.at(bad_e, edge_gc, ~np.all(np.isfinite(ea_all), axis=1))
    cut("non-finite features", ~(bad_x | bad_e))

    gidx = np.flatnonzero(sel)
    node_keep = sel[node_gc]
    edge_keep = sel[edge_gc] if len(edge_gc) else np.zeros(0, bool)
    node_ptr = np.concatenate([[0], np.cumsum(n_nodes[gidx])]).astype(np.int64)
    edge_ptr = np.concatenate([[0], np.cumsum(n_edges[gidx])]).astype(np.int64)
    x = x_all[node_keep]
    edge_attr = ea_all[edge_keep]
    edge_index = np.stack([edge_src[edge_keep], edge_dst[edge_keep]]).astype(np.int32)
    y_track = y_all[gidx]

    selection = {k: opts[k] for k in ("target", "sources", "keep_duplicates", "owner_pdg", "classes", "min_purity",
                                      "min_nodes", "require_ms_node")}
    if event_hash is not None:
        cand["event_hash"] = event_hash[cand["event"]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_packed_part(
        out_path,
        {"x": x, "edge_attr": edge_attr, "edge_index": edge_index, "node_ptr": node_ptr, "edge_ptr": edge_ptr,
         "y_track": y_track},
        {
            "graph_info": {k: np.asarray(v)[gidx] for k, v in cand.items()},
            "node_info": {b[5:]: flat(arr[b])[node_keep] for b in node_info_branches},
            "edge_info": {b[5:]: flat(arr[b])[edge_keep] for b in edge_info_branches},
        },
        {
            "converter_version": CONVERTER_VERSION,
            "x_feature_names": NODE_FEATURE_NAMES,
            "edge_attr_feature_names": edge_names,
            "edge_feature_set": edge_set,
            "target": opts["target"],
            "y_track_names": Y_TRACK_NAMES,
            "sample": sample_name(root_path),
            "source_root": str(root_path.resolve()),
            "selection": selection,
            "skipped": reasons,
            "n_events": n_events,
        },
    )
    return {"file": str(root_path), "status": "ok", "out": str(out_path), "events": n_events, "candidates": C,
            "graphs": len(gidx), "nodes": len(x), "edges": int(edge_index.shape[1]), "skipped": reasons,
            "edge_set": edge_set, "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+", help="TrackGraphDump ROOT files or globs")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--target", choices=sorted(TARGET_BRANCHES), default="ms")
    ap.add_argument("--sources", default="0", help="cand_source values to keep (0 ML seeds, 1 standard seeds)")
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="keep source-1 seeds with the same segment set as a source-0 seed")
    ap.add_argument("--owner-pdg", default="13", help="|pdgId| of the owner, comma-separated, or 'any'")
    ap.add_argument("--classes", default="0,1", help="cand_class values (0 pure, 1 partial), or 'any'")
    ap.add_argument("--min-purity", type=float, default=0.0)
    ap.add_argument("--min-nodes", type=int, default=1)
    ap.add_argument("--require-ms-node", action="store_true",
                    help="keep only candidates whose MS-target segment is a graph node (cand_truthMs_node >= 0)")
    ap.add_argument("--edge-features", default="",
                    help="v2, v1 or comma-separated names (default: v2 if the dump has it, else v1)")
    ap.add_argument("--max-events", type=int, default=-1, help="events per file (-1 = all)")
    ap.add_argument("--jobs", type=int, default=1, help="files converted in parallel")
    ap.add_argument("--overwrite", action="store_true", help="rewrite outputs that already exist")
    args = ap.parse_args()

    files = sorted({p for pattern in args.input for p in glob.glob(pattern)})
    if not files:
        raise SystemExit(f"No ROOT files matched {args.input}")
    sources = parse_int_list(args.sources, "sources")
    opts = {
        "target": args.target,
        "sources": sources if sources is not None else [0, 1],
        "keep_duplicates": bool(args.keep_duplicates),
        "owner_pdg": parse_int_list(args.owner_pdg, "owner-pdg"),
        "classes": parse_int_list(args.classes, "classes"),
        "min_purity": float(args.min_purity),
        "min_nodes": int(args.min_nodes),
        "require_ms_node": bool(args.require_ms_node),
        "edge_features": args.edge_features.strip(),
        "max_events": int(args.max_events),
        "overwrite": bool(args.overwrite),
    }
    print(f"[i] {len(files)} file(s) -> {args.output_dir}")
    print(f"[i] selection: {json.dumps({k: v for k, v in opts.items() if k != 'overwrite'})}")

    totals = {"events": 0, "candidates": 0, "graphs": 0, "nodes": 0, "edges": 0}
    skipped_total, failed, edge_sets = {}, [], set()
    with cf.ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pool.submit(convert_file, f, args.output_dir, opts): f for f in files}
        for fut in cf.as_completed(futures):
            f = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:
                failed.append((f, f"{type(exc).__name__}: {exc}"))
                print(f"[FAIL] {f} :: {type(exc).__name__}: {exc}", flush=True)
                continue
            if res["status"] != "ok":
                print(f"[skip] {f} :: {res['status']}", flush=True)
                continue
            for k in totals:
                totals[k] += res[k]
            for k, v in res["skipped"].items():
                skipped_total[k] = skipped_total.get(k, 0) + v
            edge_sets.add(res["edge_set"])
            print(f"[ok] {Path(res['out']).name}: events={res['events']} candidates={res['candidates']} "
                  f"graphs={res['graphs']} nodes={res['nodes']} edges={res['edges']} ({res['seconds']:.1f}s)",
                  flush=True)

    print(f"[done] {totals}")
    print(f"[done] candidates removed, by first failing cut: {skipped_total}")
    if len(edge_sets) > 1:
        print(f"[!] the inputs mix edge feature sets {sorted(edge_sets)}: do not train on them together")
    if failed:
        print(f"[!] {len(failed)} file(s) failed:")
        for f, err in failed:
            print(f"    {f} :: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
