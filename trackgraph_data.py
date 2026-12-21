"""
Packed track-graph parts: the data format of the track regressor, from TrackGraph_converter.py
to train_TrackGraph.py, the splitter, the export check and the notebooks.

One directory <stem>.packed per converted dump, holding uncompressed .npy arrays that readers
memory-map (np.load(mmap_mode="r")): a DataLoader worker reads a graph with plain numpy slices and
all processes on a node share the page cache. Same layout as segclass_data (MuonSegmentClassifier).
With G graphs, N nodes and E edges:

  meta.json        format, n_graphs, n_nodes, n_edges, n_events, x_feature_names,
                   edge_attr_feature_names, edge_feature_set, target, y_track_names, sample,
                   source_root, selection, skipped
  x.npy            float32 [N, F]   node features (x_feature_names)
  edge_attr.npy    float32 [E, Fe]  edge features (edge_attr_feature_names)
  edge_index.npy   int32   [2, E]   node indices local to the edge's graph
  node_ptr.npy     int64   [G+1]    graph i has nodes node_ptr[i]:node_ptr[i+1]
  edge_ptr.npy     int64   [G+1]    and edges edge_ptr[i]:edge_ptr[i+1]
  y_track.npy      float32 [G, 3]   target (q*pT [GeV], eta, phi)
  graph_info.npy   structured [G]   labels per graph (event, cand, event_hash, cand_*, owner truth_*)
  node_info.npy    structured [N]   labels per node (fromOwner, truth_p, ...)
  edge_info.npy    structured [E]   labels per edge (classifierScore)

Only numpy: the converter and the splitter do not need torch.
"""

import json
import os
import shutil
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

PACKED_FORMAT = "trackgraph_packed_v1"
PACKED_SUFFIX = ".packed"
CORE_ARRAYS = ("x", "edge_attr", "edge_index", "node_ptr", "edge_ptr", "y_track")
INFO_GROUPS = ("graph_info", "node_info", "edge_info")


def is_packed_part(path) -> bool:
    return os.path.isfile(os.path.join(str(path), "meta.json"))


def read_meta(path) -> dict:
    with open(os.path.join(str(path), "meta.json")) as f:
        meta = json.load(f)
    if meta.get("format") != PACKED_FORMAT:
        raise ValueError(f"{path}: format {meta.get('format')!r}, expected {PACKED_FORMAT!r}")
    return meta


def to_structured(columns: Dict[str, np.ndarray], n: int) -> np.ndarray:
    """Columns of equal length -> one structured array (bool stored as uint8; 2D columns as sub-arrays)."""
    fields, data = [], {}
    for name, values in sorted(columns.items()):
        v = np.asarray(values)
        if v.dtype == np.bool_:
            v = v.astype(np.uint8)
        if v.shape[0] != n:
            raise ValueError(f"column {name} has {v.shape[0]} rows, expected {n}")
        fields.append((name, v.dtype, v.shape[1:]) if v.ndim > 1 else (name, v.dtype))
        data[name] = v
    out = np.zeros(n, dtype=fields)
    for name, v in data.items():
        out[name] = v
    return out


def write_packed_part(path, arrays: Dict[str, np.ndarray], info: Dict[str, Dict[str, np.ndarray]],
                      meta: dict) -> dict:
    """
    Write one part: the CORE_ARRAYS, the INFO_GROUPS (dicts of columns) and meta.json. Written to a
    temporary directory and renamed, so a reader never sees a half-written part.
    """
    path = str(path).rstrip("/")
    missing = [k for k in CORE_ARRAYS if k not in arrays]
    if missing:
        raise ValueError(f"missing arrays {missing}")
    G = int(arrays["y_track"].shape[0])
    N = int(arrays["x"].shape[0])
    E = int(arrays["edge_attr"].shape[0])
    if arrays["node_ptr"].shape != (G + 1,) or arrays["edge_ptr"].shape != (G + 1,):
        raise ValueError("node_ptr / edge_ptr must have n_graphs + 1 entries")
    if int(arrays["node_ptr"][-1]) != N or int(arrays["edge_ptr"][-1]) != E or arrays["edge_index"].shape != (2, E):
        raise ValueError("node_ptr / edge_ptr / edge_index do not match x / edge_attr")
    tmp = f"{path}.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for name in CORE_ARRAYS:
        np.save(os.path.join(tmp, name + ".npy"), np.ascontiguousarray(arrays[name]))
    rows = {"graph_info": G, "node_info": N, "edge_info": E}
    for group in INFO_GROUPS:
        np.save(os.path.join(tmp, group + ".npy"), to_structured(info.get(group, {}), rows[group]))
    full_meta = {"format": PACKED_FORMAT, "n_graphs": G, "n_nodes": N, "n_edges": E}
    full_meta.update(meta)
    with open(os.path.join(tmp, "meta.json"), "w") as f:
        json.dump(full_meta, f, indent=1)
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)
    return full_meta


def open_part(path, names: Sequence[str] = CORE_ARRAYS, mmap: bool = True) -> Dict[str, np.ndarray]:
    """Arrays of one part (memory-mapped by default)."""
    mode = "r" if mmap else None
    return {name: np.load(os.path.join(str(path), name + ".npy"), mmap_mode=mode) for name in names}


def read_info(path, group: str = "graph_info", mmap: bool = True) -> np.ndarray:
    """Structured label array of one part (graph_info, node_info or edge_info)."""
    if group not in INFO_GROUPS:
        raise ValueError(f"unknown info group {group!r}")
    return np.load(os.path.join(str(path), group + ".npy"), mmap_mode="r" if mmap else None)


def read_graph(part: Dict[str, np.ndarray], j: int):
    """(x, edge_index int64, edge_attr, y_track) of graph j of an opened part (copies, writable)."""
    a, b = int(part["node_ptr"][j]), int(part["node_ptr"][j + 1])
    c, d = int(part["edge_ptr"][j]), int(part["edge_ptr"][j + 1])
    return (np.array(part["x"][a:b], dtype=np.float32),
            np.array(part["edge_index"][:, c:d], dtype=np.int64),
            np.array(part["edge_attr"][c:d], dtype=np.float32),
            np.array(part["y_track"][j], dtype=np.float32))


def _ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Concatenation of arange(s, s + c) for every (s, c)."""
    counts = np.asarray(counts, dtype=np.int64)
    offsets = np.cumsum(counts) - counts
    return np.repeat(np.asarray(starts, dtype=np.int64) - offsets, counts) + np.arange(int(counts.sum()))


def gather_graphs(part: Dict[str, np.ndarray], locals_: Iterable[int]) -> Dict[str, np.ndarray]:
    """
    Graphs of one part as one disjoint batch, the inputs of the batched ONNX model
    (x, edge_index with batch node indices, edge_attr, batch, graphs) plus their y_track.
    """
    loc = np.asarray(list(locals_) if not isinstance(locals_, np.ndarray) else locals_, dtype=np.int64)
    nptr, eptr = np.asarray(part["node_ptr"]), np.asarray(part["edge_ptr"])
    n_cnt, e_cnt = nptr[loc + 1] - nptr[loc], eptr[loc + 1] - eptr[loc]
    node_rows, edge_rows = _ranges(nptr[loc], n_cnt), _ranges(eptr[loc], e_cnt)
    node_off = np.cumsum(n_cnt) - n_cnt
    return {
        "x": np.asarray(part["x"][node_rows], dtype=np.float32),
        "edge_index": np.asarray(part["edge_index"][:, edge_rows], dtype=np.int64) + np.repeat(node_off, e_cnt),
        "edge_attr": np.asarray(part["edge_attr"][edge_rows], dtype=np.float32),
        "batch": np.repeat(np.arange(len(loc), dtype=np.int64), n_cnt),
        "graphs": np.arange(len(loc), dtype=np.int64),
        "y_track": np.asarray(part["y_track"][loc], dtype=np.float32),
    }


def feature_names(meta: dict, key: str) -> Optional[list]:
    value = meta.get(key)
    if value is None:
        return None
    return json.loads(value) if isinstance(value, str) else list(value)
