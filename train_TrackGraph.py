#!/usr/bin/env python3
"""
train_TrackGraph_v2.py

Main changes vs v1:
- The training loss is explicit per target instead of a blind mean over all outputs.
- phi can be trained as a 2D angle head (sin(phi), cos(phi)) to avoid wrap/discontinuity issues.
- MAPE is reported only for the pt-like target by default; eta/phi instead use SMAPE,
  because percentage error is usually ill-defined around zero for eta and especially phi.
- Per-component losses are logged, so you can see whether one target dominates.
- Optional manual target weights allow you to stop one component from dominating.

The rest of the data format and most CLI conventions are kept close to v1.

Data
----
--data-glob takes the packed parts of TrackGraph_converter.py (<stem>.packed directories of
memory-mapped .npy arrays from the Athena track-candidate dumps, trackgraph_data.py) or the legacy
/graphs/<id> H5 files; --split-file is the .npz of TrackGraph_splitter.py for the same glob.
With packed parts the checkpoint records the
feature names (x_feature_names, edge_attr_feature_names) and the target definition, which
export_TrackGraph_onnx.py writes into the ONNX metadata read by TrackGraphRegressorTool.

Model inputs and heads (all computed inside the model, so part of the ONNX graph)
-------------------------------------------------------------------------------
--bending-features   signed r-z bending angles on every edge
--front-node         mark the seed's front segment (node flag, readout next to the pooling)
--canonical-frame    rotate every graph into its front segment's toroid octant (octant edges in
                     the sector gaps), octant_mirror also z -> -z with the charge flipped; angle
                     features in float32 instead of the cosines, float32 node encoder
--reflect-augment    training augmentation: phi reflection (the third toroid symmetry)
--pt-head            ptq: q*pT; qop: q/p; qop_linear: q/p linear in the bending angles with
                     learned coefficients. The q/p heads train on q/p and output q*pT as
                     1/(q/p cosh eta), so that Athena's p = |q*pT| cosh(eta) is exactly 1/|q/p|
--anchored-angles    eta and phi as residuals on the front segment's direction eta / position phi
--qop-uncertainty    q/p heads: per-candidate sigma of q/p, q/p trained on its likelihood (gaussian,
                     laplace; --nll-beta); extra ONNX output prediction_sigma. The epoch line reports
                     sigma_cov68, the fraction of candidates within 1 sigma (68.3% if calibrated,
                     75.7% for laplace)
Old checkpoints (without these keys) load as ptq head, no frame, no anchors.
The epoch line also reports qop_low_mape (MAPE of Athena's q/p below --low-pt-threshold, each
graph capped at 100%) and
q_flip (charge flips), the fair comparison between the q*pT and q/p heads.

Example
-------
torchrun --standalone --nproc_per_node=1 train_TrackGraph.py \
  --data-glob "/eos/atlas/atlascerngroupdisk/det-muon/muonSW/data_ml/track_graphs_mu200/TrackGraphDump_*.packed" \
  --split-file /eos/atlas/atlascerngroupdisk/det-muon/muonSW/data_ml/track_graphs_mu200/split_track_graphs_mu200_seed12345.npz \
  --save-dir ./ckpts --epochs 100 --batch-size 256 --num-workers 8 --wandb-mode disabled
"""

import argparse
import atexit
from collections import OrderedDict
import faulthandler
import gc
import glob
import json
import math
import os
import random
import signal
import sys
import threading
import time
import traceback
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
# EOS/FUSE is read-only for this training job; disabling HDF5 file locks avoids
# spurious lock/stat failures on shared filesystems. Override in the environment
# before launching if you need locking semantics.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

import wandb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trackgraph_data  # noqa: E402  (packed data format, next to this script)


# Runtime resources are explicitly registered so an interrupt can shut down
# persistent DataLoader workers and pin-memory threads before DDP teardown.
_runtime_dataloaders: List[Any] = []
_runtime_datasets: List[Any] = []
_termination_started = False


class _GracefulTermination(BaseException):
    def __init__(self, signum: int):
        super().__init__(f"received signal {int(signum)}")
        self.signum = int(signum)


def _termination_signal_handler(signum, _frame) -> None:
    global _termination_started
    # torchrun commonly escalates SIGINT -> SIGTERM while a worker is cleaning up.
    # Raise only on the first signal; ignore later escalation long enough for the
    # explicit DataLoader/DDP cleanup in __main__ to complete.
    if _termination_started:
        return
    _termination_started = True
    raise _GracefulTermination(int(signum))


def _install_termination_signal_handlers() -> None:
    if threading.current_thread() is not threading.main_thread():
        return
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _termination_signal_handler)
        except Exception:
            pass


def _register_runtime_dataset(ds: Any) -> Any:
    _runtime_datasets.append(ds)
    return ds


def _register_runtime_dataloader(loader: DataLoader) -> DataLoader:
    _runtime_dataloaders.append(loader)
    return loader


def _shutdown_dataloader(loader: DataLoader) -> None:
    # PyTorch currently exposes no public DataLoader.close().  Persistent workers
    # live on loader._iterator, whose private shutdown hook is what DataLoader's
    # own destructor uses.  Guard every access for compatibility across releases.
    iterator = getattr(loader, "_iterator", None)
    if iterator is None:
        return
    shutdown = getattr(iterator, "_shutdown_workers", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception:
            pass
    try:
        loader._iterator = None
    except Exception:
        pass


def _cleanup_runtime_resources() -> None:
    while _runtime_dataloaders:
        loader = _runtime_dataloaders.pop()
        _shutdown_dataloader(loader)

    while _runtime_datasets:
        ds = _runtime_datasets.pop()
        close_files = getattr(ds, "_close_files", None)
        if callable(close_files):
            try:
                close_files()
            except Exception:
                pass


# ----------------------------
# IO helpers
# ----------------------------

def _ensure_parent_dir(path: str) -> None:
    try:
        Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


def _torch_save_atomic_with_retries(
    obj: Dict[str, Any],
    final_path: str,
    *,
    retries: int = 6,
    base_sleep_s: float = 1.0,
) -> None:
    final_p = Path(final_path).expanduser().resolve()
    parent = final_p.parent
    tmp_p = parent / (final_p.name + ".tmp")

    last_err: Optional[Exception] = None
    for i in range(int(retries)):
        try:
            parent.mkdir(parents=True, exist_ok=True)
            torch.save(obj, str(tmp_p))
            os.replace(str(tmp_p), str(final_p))
            return
        except Exception as e:
            last_err = e
            try:
                if tmp_p.exists():
                    tmp_p.unlink()
            except Exception:
                pass
            sleep_s = base_sleep_s * (2 ** i)
            print(
                f"[ckpt] WARN: save failed (attempt {i+1}/{retries}) to {final_p}: "
                f"{type(e).__name__}: {e}. Retrying in {sleep_s:.1f}s",
                flush=True,
            )
            time.sleep(sleep_s)

    raise RuntimeError(
        f"[ckpt] Failed to save checkpoint to {final_p} after {retries} attempts: {last_err!r}"
    ) from last_err


def _build_save_path(args, run_id: str) -> str:
    base = os.path.basename(args.save)
    stem, ext = os.path.splitext(base)
    ext = ext if ext else ".pt"
    if args.save_dir is not None:
        os.makedirs(args.save_dir, exist_ok=True)
        return os.path.join(args.save_dir, f"{stem}_{run_id}{ext}")
    return os.path.join(os.path.dirname(args.save) or ".", f"{stem}_{run_id}{ext}")


def _append_line_atomic(path: str, line: str) -> None:
    _ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line.rstrip("\n") + "\n")


def _ordered_h5_names(paths) -> List[str]:
    """Return portable ordered file identifiers for split compatibility checks."""
    return [Path(str(path)).name for path in paths]


def _dataset_graph_counts_by_file(ds) -> List[int]:
    """Count indexed graphs per H5 file without reopening the files."""
    if hasattr(ds, "graph_counts_by_file"):
        return ds.graph_counts_by_file()
    counts = [0] * len(ds.h5_paths)
    for file_idx, _graph_key in ds.index:
        counts[int(file_idx)] += 1
    return counts


def _validate_split_compatibility(split, *, current_paths, ds) -> None:
    """Validate that a split still addresses the same ordered dataset after relocation.

    Absolute paths are accepted when unchanged.  If the dataset was copied to a new
    mount point, ordered basenames plus per-file graph counts (new split schema), or
    ordered basenames plus the total graph count (legacy schema), are used instead.
    """
    if "h5_paths" not in split.files:
        return

    saved_paths = [str(path) for path in split["h5_paths"].tolist()]
    current_abs_paths = [str(Path(path).resolve()) for path in current_paths]
    if saved_paths == current_abs_paths:
        return

    saved_names = (
        [str(name) for name in split["h5_file_names"].tolist()]
        if "h5_file_names" in split.files
        else _ordered_h5_names(saved_paths)
    )
    current_names = _ordered_h5_names(current_abs_paths)

    if len(set(saved_names)) != len(saved_names) or len(set(current_names)) != len(current_names):
        raise RuntimeError(
            "Split/data paths differ and basename-only relocation matching is ambiguous "
            "because duplicate H5 filenames are present. Regenerate the split at the "
            "current data location."
        )

    if saved_names != current_names:
        raise RuntimeError(
            "Split file is for different H5 files or ordering.\n"
            f"  split files:   {saved_names}\n"
            f"  current files: {current_names}\n"
            "Regenerate the split for the current --data-glob."
        )

    current_counts = _dataset_graph_counts_by_file(ds)
    if "h5_graph_counts" in split.files:
        saved_counts = [int(value) for value in split["h5_graph_counts"].tolist()]
        if saved_counts != current_counts:
            raise RuntimeError(
                "H5 filenames/order match after relocation, but per-file graph counts differ.\n"
                f"  split counts:   {saved_counts}\n"
                f"  current counts: {current_counts}\n"
                "The copied dataset is not identical; regenerate the split."
            )
    elif "n_graphs" in split.files:
        saved_total = int(np.asarray(split["n_graphs"]).item())
        if saved_total != len(ds):
            raise RuntimeError(
                "H5 filenames/order match after relocation, but the total graph count differs: "
                f"split={saved_total}, current={len(ds)}. Regenerate the split."
            )
    else:
        raise RuntimeError(
            "Split/data absolute paths differ and the split has no graph-count metadata "
            "to verify a safe relocation. Regenerate the split at the current data location."
        )

    if ddp_is_main():
        print(
            "[split] accepted relocated H5 dataset: ordered filenames and graph counts match "
            "the split metadata",
            flush=True,
        )


def _jsonable_error(exc: Exception) -> Dict[str, Any]:
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(),
    }


# ----------------------------
# DDP helpers
# ----------------------------

def ddp_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def ddp_rank() -> int:
    return dist.get_rank() if ddp_is_initialized() else 0


def ddp_world_size() -> int:
    return dist.get_world_size() if ddp_is_initialized() else 1


def ddp_is_main() -> bool:
    return ddp_rank() == 0


def ddp_setup():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))

        if not torch.cuda.is_available():
            raise SystemExit("[ddp] CUDA is not available but torchrun/DDP was requested.")

        n_visible = torch.cuda.device_count()
        if n_visible <= 0:
            raise SystemExit("[ddp] No CUDA devices visible.")

        if local_rank < 0 or local_rank >= n_visible:
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "<not set>")
            raise SystemExit(
                f"[ddp] LOCAL_RANK={local_rank} but only {n_visible} CUDA device(s) are visible. "
                f"CUDA_VISIBLE_DEVICES={cvd}."
            )

        os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)


def ddp_cleanup():
    if ddp_is_initialized():
        dist.destroy_process_group()


def ddp_all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    if ddp_is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def ddp_barrier():
    if ddp_is_initialized():
        dist.barrier()


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@contextmanager
def timed_section(name: str, device: torch.device, enabled: bool = True):
    t = {"seconds": 0.0}
    if not enabled:
        yield t
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    try:
        yield t
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t["seconds"] = time.perf_counter() - t0


# ----------------------------
# Dataset
# ----------------------------

class H5DatasetIndexError(RuntimeError):
    pass


_H5_RETRYABLE_PATTERNS = (
    "bad symbol table node signature",
    "can't retrieve stat info",
    "cannot retrieve stat info",
    "connection timed out",
    "errno = 2",
    "file signature not found",
    "input/output error",
    "no such file or directory",
    "stale file handle",
    "temporarily unavailable",
    "transport endpoint is not connected",
    "truncated file",
    "unable to get group info",
    "unable to open file",
    "unable to read superblock",
)


def _is_retryable_h5_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(p in msg for p in _H5_RETRYABLE_PATTERNS)


def _sleep_h5_retry(attempt: int, base_sleep_s: float) -> None:
    # Small jitter prevents all DDP ranks/workers from retrying EOS at once.
    delay = float(base_sleep_s) * (2 ** min(int(attempt), 8))
    delay *= random.uniform(0.75, 1.25)
    time.sleep(delay)


def _open_h5_file_with_retries(
    path: str,
    *,
    retries: int = 8,
    base_sleep_s: float = 0.5,
    swmr: bool = False,
) -> h5py.File:
    last_err: Optional[BaseException] = None
    for attempt in range(max(1, int(retries))):
        try:
            if swmr:
                return h5py.File(path, "r", swmr=True)
            return h5py.File(path, "r")
        except Exception as e:
            last_err = e
            if not _is_retryable_h5_error(e) or attempt + 1 >= int(retries):
                break
            _sleep_h5_retry(attempt, base_sleep_s)
    raise OSError(
        f"Cannot open H5 file after {int(retries)} attempt(s): {path}; "
        f"last error: {type(last_err).__name__}: {last_err}"
    ) from last_err


def _list_h5_graph_keys_with_retries(
    path: str,
    *,
    retries: int = 5,
    base_sleep_s: float = 0.5,
    swmr: bool = False,
) -> List[str]:
    last_err: Optional[BaseException] = None

    for attempt in range(max(1, int(retries))):
        try:
            with _open_h5_file_with_retries(path, retries=1, base_sleep_s=base_sleep_s, swmr=swmr) as f:
                if "graphs" not in f:
                    return []
                keys = list(f["graphs"].keys())
                keys.sort()
                return keys
        except Exception as e:
            last_err = e
            if not _is_retryable_h5_error(e) or attempt + 1 >= int(retries):
                break
            _sleep_h5_retry(attempt, base_sleep_s)

    raise H5DatasetIndexError(
        f"[h5-index] Cannot index H5 file: {path}\n"
        f"           Failed while reading '/graphs' keys.\n"
        f"           Last error: {type(last_err).__name__}: {last_err}\n"
        f"           This usually means the file is corrupt/truncated or EOS/NFS "
        f"returned inconsistent HDF5 metadata. Re-copy/regenerate this file, or "
        f"remove it from --data-glob and regenerate the split file."
    ) from last_err

class H5TrackGraphDataset(Dataset):
    """
    Expected structure:
      /graphs/<id>/x
      /graphs/<id>/edge_index
      /graphs/<id>/edge_attr
      /graphs/<id>/y_track   # [ptq, eta, phi]
    """

    def __init__(
        self,
        h5_paths,
        *,
        h5_index_retries: int = 5,
        h5_index_retry_sleep: float = 0.5,
        h5_open_retries: int = 8,
        h5_open_retry_sleep: float = 0.5,
        h5_read_retries: int = 5,
        h5_read_retry_sleep: float = 0.2,
        h5_max_open_files_per_worker: int = 8,
        h5_close_after_read: bool = False,
        h5_swmr: bool = False,
        bad_graphs_file: Optional[str] = None,
    ):
        self.h5_paths = list(h5_paths)
        if not self.h5_paths:
            raise ValueError("No H5 files provided.")

        self.h5_open_retries = int(h5_open_retries)
        self.h5_open_retry_sleep = float(h5_open_retry_sleep)
        self.h5_read_retries = int(h5_read_retries)
        self.h5_read_retry_sleep = float(h5_read_retry_sleep)
        self.h5_max_open_files_per_worker = int(h5_max_open_files_per_worker)
        self.h5_close_after_read = bool(h5_close_after_read)
        self.h5_swmr = bool(h5_swmr)

        self.index = []
        for fi, p in enumerate(self.h5_paths):
            try:
                keys = _list_h5_graph_keys_with_retries(
                    p,
                    retries=h5_index_retries,
                    base_sleep_s=h5_index_retry_sleep,
                    swmr=self.h5_swmr,
                )
            except Exception as e:
                if bad_graphs_file:
                    _append_line_atomic(
                        bad_graphs_file,
                        json.dumps({
                            "where": "h5_index",
                            "source_path": str(p),
                            "error": _jsonable_error(e),
                        }, sort_keys=True),
                    )
                raise
            for k in keys:
                self.index.append((fi, k))

        if not self.index:
            raise ValueError("No graphs found in provided H5 files.")

        # Per-process lazy LRU cache. Do not open all H5 files in every worker:
        # with n_jobs * DDP ranks * num_workers this causes huge EOS metadata bursts.
        self._files: Optional[OrderedDict[int, h5py.File]] = None
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_files"] = None
        state["_pid"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._files = None
        self._pid = None

    def __len__(self):
        return len(self.index)

    def _ensure_cache(self):
        pid = os.getpid()
        if self._files is not None and self._pid == pid:
            return
        self._close_files()
        self._pid = pid
        self._files = OrderedDict()
        atexit.register(self._close_files)

    def _open_file(self, fi: int) -> h5py.File:
        return _open_h5_file_with_retries(
            self.h5_paths[fi],
            retries=self.h5_open_retries,
            base_sleep_s=self.h5_open_retry_sleep,
            swmr=self.h5_swmr,
        )

    def _get_file(self, fi: int) -> h5py.File:
        self._ensure_cache()
        assert self._files is not None

        if fi in self._files:
            f = self._files.pop(fi)
            self._files[fi] = f
            return f

        f = self._open_file(fi)
        self._files[fi] = f

        max_open = max(1, int(self.h5_max_open_files_per_worker))
        while len(self._files) > max_open:
            _, old_f = self._files.popitem(last=False)
            try:
                old_f.close()
            except Exception:
                pass
        return f

    def _drop_file(self, fi: int) -> None:
        if self._files is None:
            return
        f = self._files.pop(fi, None)
        if f is not None:
            try:
                f.close()
            except Exception:
                pass

    def _close_files(self):
        if self._files is None:
            return
        for f in list(self._files.values()):
            try:
                f.close()
            except Exception:
                pass
        self._files = None

    def _read_graph_once(self, fi: int, k: str) -> Dict[str, Any]:
        if self.h5_close_after_read:
            with self._open_file(fi) as f:
                return self._materialize_graph(f, fi, k)
        return self._materialize_graph(self._get_file(fi), fi, k)

    def _materialize_graph(self, f: h5py.File, fi: int, k: str) -> Dict[str, Any]:
        g = f["graphs"][k]

        x = torch.from_numpy(g["x"][...]).float()
        edge_index = torch.from_numpy(g["edge_index"][...]).long()
        edge_attr = torch.from_numpy(g["edge_attr"][...]).float()

        if "y_track" not in g:
            raise RuntimeError(
                f"Missing 'y_track' in {self.h5_paths[fi]} /graphs/{k}. "
                f"Expected y_track = [ptq, eta, phi]."
            )
        y_track = torch.from_numpy(g["y_track"][...]).float()

        out = {
            "x": x,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "y_track": y_track,
            "graph_key": k,
            "source_path": self.h5_paths[fi],
        }

        if "original_node_ids" in g:
            out["original_node_ids"] = torch.from_numpy(g["original_node_ids"][...]).long()

        return out

    def __getitem__(self, idx):
        fi, k = self.index[idx]
        last_err: Optional[BaseException] = None

        for attempt in range(max(1, int(self.h5_read_retries))):
            try:
                return self._read_graph_once(fi, k)
            except Exception as e:
                last_err = e
                # A cached HDF5 handle can become stale on EOS/FUSE. Drop it and retry
                # instead of killing the DataLoader worker immediately.
                self._drop_file(fi)
                if not _is_retryable_h5_error(e) or attempt + 1 >= int(self.h5_read_retries):
                    break
                _sleep_h5_retry(attempt, self.h5_read_retry_sleep)

        raise RuntimeError(
            f"Cannot read graph after {int(self.h5_read_retries)} attempt(s): "
            f"{self.h5_paths[fi]} :: graphs/{k}; "
            f"last error: {type(last_err).__name__}: {last_err}"
        ) from last_err


class PackedTrackGraphDataset(Dataset):
    """
    Packed parts of TrackGraph_converter.py (<stem>.packed directories, trackgraph_data.py): every
    array is an uncompressed .npy file that each process memory-maps once, so reading a graph is a
    few numpy slices and all workers and DDP ranks on a node share the page cache. Graph i of a part
    has nodes node_ptr[i]:node_ptr[i+1] and edges edge_ptr[i]:edge_ptr[i+1] (edge_index local to it).

    meta.json names the features (x_feature_names, edge_attr_feature_names) and the target; they
    must agree across parts and are stored in the checkpoint for the ONNX export.
    """

    def __init__(
        self,
        part_paths,
        *,
        h5_index_retries: int = 5,
        h5_index_retry_sleep: float = 0.5,
        h5_open_retries: int = 8,
        h5_open_retry_sleep: float = 0.5,
        bad_graphs_file: Optional[str] = None,
        **_unused_h5_options,
    ):
        self.h5_paths = [str(p) for p in part_paths]  # name kept for the split checks and quarantine records
        if not self.h5_paths:
            raise ValueError("No packed parts provided.")
        self.open_retries = int(h5_open_retries)
        self.open_retry_sleep = float(h5_open_retry_sleep)
        counts: List[int] = []
        meta0: Optional[Dict[str, Any]] = None
        for p in self.h5_paths:
            last_err: Optional[BaseException] = None
            meta = None
            for attempt in range(max(1, int(h5_index_retries))):
                try:
                    meta = trackgraph_data.read_meta(p)
                    break
                except Exception as e:
                    last_err = e
                    if not _is_retryable_h5_error(e) or attempt + 1 >= int(h5_index_retries):
                        break
                    _sleep_h5_retry(attempt, h5_index_retry_sleep)
            if meta is None:
                if bad_graphs_file:
                    _append_line_atomic(bad_graphs_file, json.dumps(
                        {"where": "packed_index", "source_path": p, "error": _jsonable_error(last_err)},
                        sort_keys=True))
                raise H5DatasetIndexError(
                    f"[packed-index] Cannot read {p}/meta.json: {type(last_err).__name__}: {last_err}"
                ) from last_err
            if meta0 is None:
                meta0 = meta
            elif any(meta.get(k) != meta0.get(k) for k in ("x_feature_names", "edge_attr_feature_names", "target")):
                raise ValueError(
                    f"{p} has other features or another target than {self.h5_paths[0]}. "
                    "Convert all parts with the same options."
                )
            counts.append(int(meta["n_graphs"]))
        self._counts = np.asarray(counts, dtype=np.int64)
        self._starts = np.concatenate([[0], np.cumsum(self._counts)]).astype(np.int64)
        if int(self._starts[-1]) == 0:
            raise ValueError("No graphs found in the packed parts.")
        assert meta0 is not None
        self.x_feature_names = trackgraph_data.feature_names(meta0, "x_feature_names")
        self.edge_attr_feature_names = trackgraph_data.feature_names(meta0, "edge_attr_feature_names")
        self.target = meta0.get("target") or None
        self.y_track_names = trackgraph_data.feature_names(meta0, "y_track_names")
        self.edge_feature_set = meta0.get("edge_feature_set") or None
        self._parts: Dict[int, Dict[str, np.ndarray]] = {}
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_parts"] = {}
        state["_pid"] = None
        return state

    def __len__(self):
        return int(self._starts[-1])

    def graph_counts_by_file(self) -> List[int]:
        return [int(c) for c in self._counts]

    def locate(self, idx) -> Tuple[int, int]:
        """Global graph index -> (part index, graph index in the part)."""
        idx = int(idx)
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(f"graph index {idx} out of range for {len(self)} graphs")
        fi = int(np.searchsorted(self._starts, idx, side="right") - 1)
        return fi, idx - int(self._starts[fi])

    def _close_files(self):
        self._parts = {}

    def part(self, fi: int) -> Dict[str, np.ndarray]:
        """The memory-mapped arrays of part fi (opened once per process)."""
        pid = os.getpid()
        if self._pid != pid:
            self._parts = {}
            self._pid = pid
        arrays = self._parts.get(fi)
        if arrays is None:
            last_err: Optional[BaseException] = None
            for attempt in range(max(1, self.open_retries)):
                try:
                    arrays = trackgraph_data.open_part(self.h5_paths[fi])
                    break
                except Exception as e:
                    last_err = e
                    if not _is_retryable_h5_error(e) or attempt + 1 >= self.open_retries:
                        raise OSError(f"Cannot open packed part {self.h5_paths[fi]}: "
                                      f"{type(e).__name__}: {e}") from e
                    _sleep_h5_retry(attempt, self.open_retry_sleep)
            self._parts[fi] = arrays
        return arrays

    def __getitem__(self, idx):
        fi, local = self.locate(idx)
        x, edge_index, edge_attr, y = trackgraph_data.read_graph(self.part(fi), local)
        return {
            "x": torch.from_numpy(x),
            "edge_index": torch.from_numpy(edge_index),
            "edge_attr": torch.from_numpy(edge_attr),
            "y_track": torch.from_numpy(y),
            "graph_key": f"{local:08d}",
            "source_path": self.h5_paths[fi],
        }


def make_track_graph_dataset(paths, **kwargs):
    """Packed parts (TrackGraph_converter.py) or legacy /graphs/<id> H5 files."""
    paths = [str(p) for p in paths]
    if not paths:
        raise ValueError("No input files provided.")
    packed = [trackgraph_data.is_packed_part(p) for p in paths]
    if all(packed):
        return PackedTrackGraphDataset(paths, **kwargs)
    if any(packed):
        raise ValueError("--data-glob mixes packed parts and H5 files")
    return H5TrackGraphDataset(paths, **kwargs)


def collate_one(batch):
    # Kept for target-statistics estimation, which intentionally scans one graph at a time.
    assert len(batch) == 1
    return batch[0]


def collate_graphs(samples):
    """Batch independent variable-size graphs without introducing cross-graph edges.

    Nodes and edges are concatenated.  Each graph's local edge indices are shifted by
    its node offset, and ``batch_index`` records which graph each node belongs to.
    Targets are stacked to [B, 3].
    """
    if not samples:
        raise ValueError("Cannot collate an empty graph batch.")

    xs = []
    edge_indices = []
    edge_attrs = []
    ys = []
    batch_indices = []
    graph_keys = []
    source_paths = []
    original_node_ids = []

    node_offset = 0
    for graph_idx, sample in enumerate(samples):
        x = sample["x"]
        edge_index = sample["edge_index"]
        edge_attr = sample["edge_attr"]
        y = sample["y_track"]

        if x.ndim != 2 or x.shape[0] <= 0:
            raise ValueError(f"Graph {graph_idx} has invalid x shape {tuple(x.shape)}")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"Graph {graph_idx} has invalid edge_index shape {tuple(edge_index.shape)}")
        if edge_attr.ndim != 2 or edge_attr.shape[0] != edge_index.shape[1]:
            raise ValueError(
                f"Graph {graph_idx} has inconsistent edge_attr/edge_index shapes: "
                f"{tuple(edge_attr.shape)} vs {tuple(edge_index.shape)}"
            )
        if y.ndim != 1 or y.numel() != 3:
            raise ValueError(f"Graph {graph_idx} has invalid y_track shape {tuple(y.shape)}")

        n_nodes = int(x.shape[0])
        xs.append(x)
        edge_attrs.append(edge_attr)
        ys.append(y)
        batch_indices.append(torch.full((n_nodes,), graph_idx, dtype=torch.long))

        if edge_index.numel() > 0:
            edge_indices.append(edge_index + node_offset)
        else:
            edge_indices.append(edge_index)

        graph_keys.append(sample.get("graph_key", f"graph_{graph_idx}"))
        source_paths.append(sample.get("source_path", "<unknown_file>"))
        original_node_ids.append(sample.get("original_node_ids", None))
        node_offset += n_nodes

    x_batch = torch.cat(xs, dim=0)
    edge_index_batch = torch.cat(edge_indices, dim=1)
    edge_attr_batch = torch.cat(edge_attrs, dim=0)
    y_batch = torch.stack(ys, dim=0)
    batch_index = torch.cat(batch_indices, dim=0)

    return {
        "x": x_batch,
        "edge_index": edge_index_batch,
        "edge_attr": edge_attr_batch,
        "y_track": y_batch,
        "batch_index": batch_index,
        "num_graphs": len(samples),
        "graph_key": graph_keys,
        "source_path": source_paths,
        "original_node_ids": original_node_ids,
    }


def h5_worker_init_fn(worker_id: int) -> None:
    # Stagger first HDF5 open/stat calls across DataLoader workers. This keeps
    # parallelism but avoids synchronized EOS metadata storms at worker startup.
    try:
        jitter_s = float(os.environ.get("TRACKGRAPH_H5_WORKER_OPEN_JITTER_S", "0") or 0.0)
    except Exception:
        jitter_s = 0.0
    if jitter_s <= 0:
        return

    rank = int(os.environ.get("RANK", "0") or 0)
    local_rank = int(os.environ.get("LOCAL_RANK", "0") or 0)
    rng = random.Random(os.getpid() ^ ((worker_id + 1) * 0x9E3779B1) ^ (rank * 1009) ^ (local_rank * 9176))
    time.sleep(rng.uniform(0.0, jitter_s))


def _batch_id_string(batch: Dict[str, Any]) -> str:
    graph_key = batch.get("graph_key", "<unknown_graph>")
    source_path = batch.get("source_path", "<unknown_file>")
    if isinstance(graph_key, (list, tuple)):
        n = len(graph_key)
        preview = ", ".join(str(k) for k in graph_key[:3])
        if n > 3:
            preview += ", ..."
        return f"batch[{n}] graphs=({preview})"
    return f"{source_path} :: graphs/{graph_key}"


def validate_graph_batch(batch: Dict[str, Any], *, where: str = "") -> None:
    bid = _batch_id_string(batch)

    for req in ("x", "edge_index", "edge_attr", "y_track", "batch_index"):
        if req not in batch:
            raise RuntimeError(f"[validate:{where}] missing key '{req}' in batch {bid}")

    x = batch["x"]
    edge_index = batch["edge_index"]
    edge_attr = batch["edge_attr"]
    y = batch["y_track"]
    batch_index = batch["batch_index"]

    if x.ndim != 2:
        raise RuntimeError(f"[validate:{where}] x must have shape [N, F], got {tuple(x.shape)} in {bid}")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise RuntimeError(
            f"[validate:{where}] edge_index must have shape [2, E], got {tuple(edge_index.shape)} in {bid}"
        )
    if edge_attr.ndim != 2:
        raise RuntimeError(
            f"[validate:{where}] edge_attr must have shape [E, Fe], got {tuple(edge_attr.shape)} in {bid}"
        )
    if y.ndim != 2 or y.shape[1] != 3:
        raise RuntimeError(
            f"[validate:{where}] y_track must have shape [B, 3], got {tuple(y.shape)} in {bid}"
        )
    if batch_index.ndim != 1 or batch_index.shape[0] != x.shape[0]:
        raise RuntimeError(
            f"[validate:{where}] batch_index must have shape [N], got {tuple(batch_index.shape)} "
            f"for N={x.shape[0]} in {bid}"
        )
    if batch_index.dtype not in (torch.int32, torch.int64):
        raise RuntimeError(f"[validate:{where}] batch_index must be integer in {bid}")

    n_graphs = int(y.shape[0])
    if n_graphs <= 0:
        raise RuntimeError(f"[validate:{where}] batch has no graphs in {bid}")
    if x.shape[0] <= 0:
        raise RuntimeError(f"[validate:{where}] batch has no nodes in {bid}")

    batch_min = int(batch_index.min().item())
    batch_max = int(batch_index.max().item())
    if batch_min != 0 or batch_max != n_graphs - 1:
        raise RuntimeError(
            f"[validate:{where}] batch_index range must be [0,{n_graphs - 1}], "
            f"got [{batch_min},{batch_max}] in {bid}"
        )
    counts = torch.bincount(batch_index.to(torch.long), minlength=n_graphs)
    if counts.numel() != n_graphs or torch.any(counts == 0):
        raise RuntimeError(f"[validate:{where}] every graph must contain at least one node in {bid}")

    if edge_index.shape[1] != edge_attr.shape[0]:
        raise RuntimeError(
            f"[validate:{where}] edge count mismatch: edge_index has E={edge_index.shape[1]} "
            f"but edge_attr has E={edge_attr.shape[0]} in {bid}"
        )

    if edge_index.numel() > 0:
        if edge_index.dtype not in (torch.int32, torch.int64):
            raise RuntimeError(
                f"[validate:{where}] edge_index must be integer, got {edge_index.dtype} in {bid}"
            )
        ei_min = int(edge_index.min().item())
        ei_max = int(edge_index.max().item())
        n_nodes = int(x.shape[0])
        if ei_min < 0 or ei_max >= n_nodes:
            bad_mask = (edge_index < 0) | (edge_index >= n_nodes)
            bad_pos = bad_mask.nonzero(as_tuple=False)
            bad_preview = bad_pos[:8].tolist()
            raise RuntimeError(
                f"[validate:{where}] invalid edge_index in {bid}: "
                f"min={ei_min}, max={ei_max}, n_nodes={n_nodes}, "
                f"bad_positions={bad_preview}"
            )
        src_graph = batch_index[edge_index[0].long()]
        dst_graph = batch_index[edge_index[1].long()]
        if not torch.equal(src_graph, dst_graph):
            bad = (src_graph != dst_graph).nonzero(as_tuple=False)[:8].reshape(-1).tolist()
            raise RuntimeError(
                f"[validate:{where}] found cross-graph edges after collation in {bid}; "
                f"edge positions={bad}"
            )

    for name, t in (("x", x), ("edge_attr", edge_attr), ("y_track", y)):
        if not torch.isfinite(t).all():
            nz = (~torch.isfinite(t)).nonzero(as_tuple=False)
            preview = nz[:8].tolist()
            raise RuntimeError(
                f"[validate:{where}] non-finite values found in {name} for {bid}; positions={preview}"
            )

    if not x.is_contiguous():
        batch["x"] = x.contiguous()
    if not edge_index.is_contiguous():
        batch["edge_index"] = edge_index.contiguous()
    if not edge_attr.is_contiguous():
        batch["edge_attr"] = edge_attr.contiguous()
    if not y.is_contiguous():
        batch["y_track"] = y.contiguous()
    if not batch_index.is_contiguous():
        batch["batch_index"] = batch_index.contiguous()


# ----------------------------
# EMA
# ----------------------------

@dataclass
class EMA:
    decay: float
    shadow: dict

    @staticmethod
    def create(model: nn.Module, decay: float):
        raw = model.module if hasattr(model, "module") else model
        shadow = {k: v.detach().clone() for k, v in raw.state_dict().items()}
        return EMA(decay=decay, shadow=shadow)

    @torch.no_grad()
    def update(self, model: nn.Module):
        raw = model.module if hasattr(model, "module") else model
        msd = raw.state_dict()
        for k, v in msd.items():
            if k not in self.shadow:
                self.shadow[k] = v.detach().clone()
            else:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @contextmanager
    def apply_to(self, model: nn.Module):
        raw = model.module if hasattr(model, "module") else model
        with torch.no_grad():
            cur = raw.state_dict()
            backup = {}
            for k, v in cur.items():
                backup[k] = v.detach().clone()
                if k in self.shadow:
                    v.copy_(self.shadow[k])
        try:
            yield
        finally:
            with torch.no_grad():
                cur2 = raw.state_dict()
                for k, v in cur2.items():
                    if k in backup:
                        v.copy_(backup[k])


# ----------------------------
# Model blocks
# ----------------------------

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=128, n_layers=2, dropout=0.0):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden_dim
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CostumEdgeConvLayer(nn.Module):
    def __init__(self, nn_module: nn.Module, aggregation: str = "mean", add_self_loops: bool = True):
        super().__init__()
        self.nn = nn_module
        self.aggregation = aggregation
        self.add_self_loops = add_self_loops

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src = edge_index[0]
        dst = edge_index[1]

        if self.add_self_loops:
            self_loops = torch.arange(x.size(0), device=x.device).unsqueeze(0).repeat(2, 1)
            edge_index = torch.cat([edge_index, self_loops], dim=1)
            src = edge_index[0]
            dst = edge_index[1]

        edge_features = torch.cat([x[src], x[dst]], dim=-1)
        edge_out = self.nn(edge_features)

        aggregated_out = torch.zeros((x.size(0), edge_out.size(1)), device=x.device, dtype=edge_out.dtype)

        if self.aggregation == "mean":
            index = dst.unsqueeze(-1).expand_as(edge_out)
            aggregated_out.scatter_add_(0, index, edge_out)
            counts = torch.zeros(x.size(0), device=x.device, dtype=edge_out.dtype)
            counts.scatter_add_(0, dst, torch.ones_like(dst, dtype=edge_out.dtype))
            aggregated_out = aggregated_out / counts.clamp(min=1).unsqueeze(-1)
        elif self.aggregation == "max":
            aggregated_out = torch.full_like(aggregated_out, float("-inf"))
            index = dst.unsqueeze(-1).expand_as(edge_out)
            if hasattr(aggregated_out, "scatter_reduce_"):
                aggregated_out.scatter_reduce_(0, index, edge_out, reduce="amax", include_self=True)
            else:
                aggregated_out.scatter_(0, index, edge_out)
            aggregated_out = torch.where(torch.isfinite(aggregated_out), aggregated_out, torch.zeros_like(aggregated_out))
        elif self.aggregation == "sum":
            index = dst.unsqueeze(-1).expand_as(edge_out)
            aggregated_out.scatter_add_(0, index, edge_out)
        else:
            raise ValueError(f"Unsupported aggregation type: {self.aggregation}")

        return aggregated_out


class CustomGAT(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        dropout: float = 0.0,
        add_self_loops: bool = True,
        edge_dim: int = 0,
        edge_attention: bool = False,
        gatv2_edge_attention: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.add_self_loops = add_self_loops
        self.edge_dim = int(edge_dim or 0)
        self.edge_attention = bool(edge_attention)
        self.gatv2_edge_attention = bool(gatv2_edge_attention)
        if self.edge_attention and self.gatv2_edge_attention:
            raise ValueError(
                "GAT edge-bias attention and GATv2 source-destination-edge attention "
                "are mutually exclusive."
            )
        self.dropout = nn.Dropout(dropout)

        self.linear = nn.Linear(in_channels, heads * out_channels, bias=False)
        if self.gatv2_edge_attention:
            # These parameters belong to the baseline/edge-bias GAT scorer and
            # would be unused in DDP for the GATv2 scorer.
            self.register_parameter("attn_l", None)
            self.register_parameter("attn_r", None)
        else:
            self.attn_l = nn.Parameter(torch.empty(1, heads, out_channels))
            self.attn_r = nn.Parameter(torch.empty(1, heads, out_channels))
            nn.init.xavier_uniform_(self.attn_l)
            nn.init.xavier_uniform_(self.attn_r)

        if self.edge_attention:
            if self.edge_dim <= 0:
                raise ValueError("edge_dim must be positive when GAT edge attention is enabled")
            edge_hidden = max(8, 2 * self.edge_dim)
            self.edge_attn_encoder = nn.Sequential(
                nn.LayerNorm(self.edge_dim),
                nn.Linear(self.edge_dim, edge_hidden, bias=False),
                nn.SiLU(),
                nn.Linear(edge_hidden, heads, bias=False),
            )
        else:
            self.edge_attn_encoder = None

        if self.gatv2_edge_attention:
            if self.edge_dim <= 0:
                raise ValueError(
                    "edge_dim must be positive when GATv2 source-destination-edge "
                    "attention is enabled"
                )
            # Edge-GATv2-style attention:
            #   z_ij = W_src h_j + W_dst h_i + W_edge e_ij
            #   score_ij = a^T SiLU(z_ij)
            self.gatv2_attn_src = nn.Linear(
                in_channels, heads * out_channels, bias=False
            )
            self.gatv2_attn_dst = nn.Linear(
                in_channels, heads * out_channels, bias=False
            )
            self.gatv2_attn_edge = nn.Linear(
                self.edge_dim, heads * out_channels, bias=False
            )
            self.gatv2_attn_score = nn.Parameter(
                torch.empty(1, heads, out_channels)
            )
            # Keep the message/value path separate from the attention path:
            #   m_ij = SiLU(V_src h_j + V_dst h_i + V_edge e_ij)
            self.gatv2_msg_dst = nn.Linear(
                in_channels, heads * out_channels, bias=False
            )
            self.gatv2_msg_edge = nn.Linear(
                self.edge_dim, heads * out_channels, bias=False
            )
            nn.init.xavier_uniform_(self.gatv2_attn_src.weight)
            nn.init.xavier_uniform_(self.gatv2_attn_dst.weight)
            nn.init.xavier_uniform_(self.gatv2_attn_edge.weight)
            nn.init.xavier_uniform_(self.gatv2_attn_score)
            nn.init.xavier_uniform_(self.gatv2_msg_dst.weight)
            nn.init.xavier_uniform_(self.gatv2_msg_edge.weight)
        else:
            self.gatv2_attn_src = None
            self.gatv2_attn_dst = None
            self.gatv2_attn_edge = None
            self.register_parameter("gatv2_attn_score", None)
            self.gatv2_msg_dst = None
            self.gatv2_msg_edge = None

        if not concat:
            self.out_proj = nn.Linear(heads * out_channels, out_channels, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        edge_dropout_p: float = 0.0,
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        node_input = x
        x = self.linear(node_input).view(num_nodes, self.heads, self.out_channels)
        out_dtype = x.dtype
        x_f = x.float()

        if self.gatv2_edge_attention:
            if (
                self.gatv2_attn_src is None
                or self.gatv2_attn_dst is None
                or self.gatv2_attn_edge is None
                or self.gatv2_attn_score is None
                or self.gatv2_msg_dst is None
                or self.gatv2_msg_edge is None
            ):
                raise RuntimeError("GATv2 attention/message modules were not initialized.")
            gatv2_src_f = self.gatv2_attn_src(node_input).view(
                num_nodes, self.heads, self.out_channels
            ).float()
            gatv2_dst_f = self.gatv2_attn_dst(node_input).view(
                num_nodes, self.heads, self.out_channels
            ).float()
            gatv2_msg_dst_f = self.gatv2_msg_dst(node_input).view(
                num_nodes, self.heads, self.out_channels
            ).float()
        else:
            gatv2_src_f = None
            gatv2_dst_f = None
            gatv2_msg_dst_f = None

        if self.edge_attention or self.gatv2_edge_attention:
            if edge_attr is None:
                raise RuntimeError("Edge-aware GAT attention requires edge_attr.")
            if edge_attr.shape[0] != edge_index.shape[1]:
                raise RuntimeError(
                    f"edge_attr rows ({edge_attr.shape[0]}) do not match edges ({edge_index.shape[1]})."
                )
            if edge_attr.shape[1] != self.edge_dim:
                raise RuntimeError(
                    f"edge_attr dim ({edge_attr.shape[1]}) does not match configured edge_dim ({self.edge_dim})."
                )

        # Apply the same edge-dropout regularization used by the MPNN path.
        # For edge-aware attention the attributes are filtered with the topology.
        if self.training and edge_dropout_p > 0.0 and edge_index.shape[1] > 0:
            keep = torch.rand(edge_index.shape[1], device=edge_index.device) >= float(edge_dropout_p)
            if not bool(keep.any()):
                keep[torch.randint(0, edge_index.shape[1], (1,), device=edge_index.device)] = True
            edge_index = edge_index[:, keep]
            if edge_attr is not None:
                edge_attr = edge_attr[keep]

        if self.add_self_loops:
            self_loops = torch.arange(num_nodes, device=x.device).unsqueeze(0).repeat(2, 1)
            edge_index = torch.cat([edge_index, self_loops], dim=1)
            if self.edge_attention or self.gatv2_edge_attention:
                if edge_attr is None:
                    raise RuntimeError("Edge-aware GAT attention requires edge_attr.")
                # A zero vector is the neutral synthetic edge feature for self loops.
                loop_attr = torch.zeros(
                    (num_nodes, edge_attr.shape[1]),
                    device=edge_attr.device,
                    dtype=edge_attr.dtype,
                )
                edge_attr = torch.cat([edge_attr, loop_attr], dim=0)

        if self.edge_attention or self.gatv2_edge_attention:
            if edge_attr is None:
                raise RuntimeError("Edge-aware GAT attention requires edge_attr.")
            if edge_attr.shape[0] != edge_index.shape[1]:
                raise RuntimeError(
                    f"edge_attr rows ({edge_attr.shape[0]}) do not match edges ({edge_index.shape[1]})."
                )
            if edge_attr.shape[1] != self.edge_dim:
                raise RuntimeError(
                    f"edge_attr dim ({edge_attr.shape[1]}) does not match configured edge_dim ({self.edge_dim})."
                )

        src = edge_index[0]
        dst = edge_index[1]

        if self.gatv2_edge_attention:
            if (
                edge_attr is None
                or gatv2_src_f is None
                or gatv2_dst_f is None
                or self.gatv2_attn_edge is None
                or self.gatv2_attn_score is None
                or gatv2_msg_dst_f is None
                or self.gatv2_msg_edge is None
            ):
                raise RuntimeError("GATv2 attention/message inputs are unavailable.")
            edge_f = self.gatv2_attn_edge(edge_attr.float()).view(
                edge_attr.shape[0], self.heads, self.out_channels
            ).float()
            alpha_hidden = gatv2_src_f[src] + gatv2_dst_f[dst] + edge_f
            alpha = (F.silu(alpha_hidden) * self.gatv2_attn_score.float()).sum(dim=-1)
            msg_edge_f = self.gatv2_msg_edge(edge_attr.float()).view(
                edge_attr.shape[0], self.heads, self.out_channels
            ).float()
            messages = F.silu(x_f[src] + gatv2_msg_dst_f[dst] + msg_edge_f)
        else:
            if self.attn_l is None or self.attn_r is None:
                raise RuntimeError("Baseline GAT attention parameters are unavailable.")
            alpha_l = (x_f[src] * self.attn_l).sum(dim=-1)
            alpha_r = (x_f[dst] * self.attn_r).sum(dim=-1)
            alpha_raw = alpha_l + alpha_r
            if self.edge_attn_encoder is not None:
                if edge_attr is None:
                    raise RuntimeError("GAT edge-bias attention requires edge_attr.")
                alpha_raw = alpha_raw + self.edge_attn_encoder(edge_attr.float())
            alpha = F.leaky_relu(alpha_raw, negative_slope=0.2)
            messages = x_f[src]

        # Stable segment softmax.  The old TrackGraph implementation subtracted
        # one maximum per head over the entire batched graph.  Here each
        # destination node/head gets its own maximum, so disconnected graphs in
        # a mini-batch cannot affect one another through floating-point scaling.
        alpha_max = torch.full(
            (num_nodes, self.heads),
            -torch.inf,
            device=x.device,
            dtype=torch.float32,
        )
        if hasattr(alpha_max, "scatter_reduce_"):
            alpha_max.scatter_reduce_(
                0,
                dst.unsqueeze(-1).expand_as(alpha),
                alpha,
                reduce="amax",
                include_self=True,
            )
        else:  # compatibility fallback for older PyTorch versions
            for node_idx in range(num_nodes):
                mask = dst == node_idx
                if bool(mask.any()):
                    alpha_max[node_idx] = alpha[mask].max(dim=0).values
        alpha = torch.exp(alpha - alpha_max[dst])
        alpha_sum = torch.zeros((num_nodes, self.heads), device=x.device, dtype=torch.float32)
        alpha_sum.scatter_add_(0, dst.unsqueeze(-1).expand_as(alpha), alpha)
        alpha = alpha / alpha_sum[dst].clamp(min=1e-6)
        alpha = self.dropout(alpha)

        # Accumulate all attention heads in one scatter operation. The previous
        # Python loop launched one scatter_add kernel per head, which is expensive
        # for small/medium graphs where kernel-launch overhead is significant.
        weighted_messages = alpha.unsqueeze(-1) * messages
        out = torch.zeros(
            (num_nodes, self.heads, self.out_channels),
            device=x.device,
            dtype=torch.float32,
        )
        out.scatter_add_(
            0,
            dst.view(-1, 1, 1).expand_as(weighted_messages),
            weighted_messages,
        )

        if self.concat:
            return out.view(num_nodes, self.heads * self.out_channels).to(out_dtype)
        out = out.mean(dim=1)
        return self.out_proj(out.to(out_dtype))


class CustomSAGEConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, aggr: str = "mean", normalize: bool = True, bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.aggr = aggr
        self.normalize = normalize
        self.lin_neigh = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_self = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_neigh.weight)
        nn.init.xavier_uniform_(self.lin_self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        src = edge_index[0]
        dst = edge_index[1]

        agg_features = torch.zeros((num_nodes, self.in_channels), device=x.device, dtype=x.dtype)

        if self.aggr == "mean":
            agg_features.scatter_add_(0, dst.unsqueeze(-1).expand_as(x[src]), x[src])
            counts = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
            counts.scatter_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
            agg_features = agg_features / counts.clamp(min=1).unsqueeze(-1)
        elif self.aggr == "sum":
            agg_features.scatter_add_(0, dst.unsqueeze(-1).expand_as(x[src]), x[src])
        elif self.aggr == "max":
            agg_features = torch.full((num_nodes, self.in_channels), float("-inf"), device=x.device, dtype=x.dtype)
            index = dst.unsqueeze(-1).expand_as(x[src])
            if hasattr(agg_features, "scatter_reduce_"):
                agg_features.scatter_reduce_(0, index, x[src], reduce="amax", include_self=True)
            else:
                agg_features.scatter_(0, index, x[src])
            agg_features = torch.where(torch.isfinite(agg_features), agg_features, torch.zeros_like(agg_features))
        else:
            raise ValueError(f"Unsupported aggregation type: {self.aggr}")

        h_neigh = self.lin_neigh(agg_features)
        h_self = self.lin_self(x)
        h = h_self + h_neigh
        if self.bias is not None:
            h = h + self.bias
        if self.normalize:
            h = torch.where(torch.isfinite(h), h, torch.zeros_like(h))
            h = F.normalize(h, p=2.0, dim=-1)
        return h


class Edge_ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, dropout: float, aggr: str = "mean", add_self_loops: bool = True):
        super().__init__()
        self.project = nn.Linear(in_channels, hidden_channels) if in_channels != hidden_channels else None
        self.edge_conv1 = CostumEdgeConvLayer(
            nn.Sequential(
                nn.Linear(2 * hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            ),
            aggregation=aggr,
            add_self_loops=add_self_loops,
        )
        self.edge_conv2 = CostumEdgeConvLayer(
            nn.Sequential(
                nn.Linear(2 * hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            ),
            aggregation=aggr,
            add_self_loops=add_self_loops,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self.project is not None:
            x = self.project(x)
        identity = x
        x = F.relu(self.edge_conv1(x, edge_index))
        x = self.edge_conv2(x, edge_index)
        x = self.dropout(x)
        return identity + x


class GATResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        dropout: float = 0.2,
        edge_dim: int = 0,
        edge_attention: bool = False,
        gatv2_edge_attention: bool = False,
    ):
        super().__init__()
        self.project = nn.Linear(in_channels, out_channels * heads) if in_channels != out_channels * heads else None
        self.gat = CustomGAT(
            in_channels=(out_channels * heads if self.project else in_channels),
            out_channels=out_channels,
            heads=heads,
            dropout=dropout,
            add_self_loops=True,
            concat=True,
            edge_dim=edge_dim,
            edge_attention=edge_attention,
            gatv2_edge_attention=gatv2_edge_attention,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        edge_dropout_p: float = 0.0,
    ) -> torch.Tensor:
        if self.project is not None:
            x = self.project(x)
        identity = x
        x = F.relu(
            self.gat(
                x,
                edge_index,
                edge_attr=edge_attr,
                edge_dropout_p=edge_dropout_p,
            )
        )
        x = self.dropout(x)
        return identity + x


class SAGEResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, aggr: str = "mean", dropout: float = 0.2, normalize: bool = True):
        super().__init__()
        self.project = nn.Linear(in_channels, out_channels) if in_channels != out_channels else None
        self.conv = CustomSAGEConv(in_channels=out_channels, out_channels=out_channels, aggr=aggr, normalize=normalize)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self.project is not None:
            x = self.project(x)
        identity = x
        x = F.relu(self.conv(x, edge_index))
        x = self.dropout(x)
        return identity + x


class FourierEncoder(nn.Module):
    def __init__(self, xdim: int, base: float = 3.0, min_exp: int = -6, max_exp: int = 6):
        super().__init__()
        self.exps = list(range(int(min_exp), int(max_exp) + 1))
        divs = torch.tensor([float(base) ** e for e in self.exps], dtype=torch.float32)
        self.register_buffer("divs", divs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x3 = x.unsqueeze(-1) / self.divs.view(1, 1, -1)
        out = torch.cat([torch.sin(x3), torch.cos(x3)], dim=-1)
        return out.reshape(x.size(0), -1)


class EdgeMPNNLayer(nn.Module):
    def __init__(self, hdim, edim, msg_hidden=128, upd_hidden=128, dropout=0.0):
        super().__init__()
        self.edge_mlp = MLP(in_dim=2 * hdim + edim, out_dim=hdim, hidden_dim=msg_hidden, n_layers=2, dropout=dropout)
        self.node_mlp = MLP(in_dim=2 * hdim, out_dim=hdim, hidden_dim=upd_hidden, n_layers=2, dropout=dropout)
        self.norm = nn.LayerNorm(hdim)

    def forward(self, h, edge_index, edge_attr, edge_dropout_p: float = 0.0):
        E = edge_attr.size(0)
        if E == 0:
            agg = torch.zeros_like(h)
            h_upd = self.node_mlp(torch.cat([h, agg], dim=1))
            return self.norm(h + h_upd)

        src = edge_index[0]
        dst = edge_index[1]

        if self.training and edge_dropout_p > 0.0:
            keep = (torch.rand(E, device=edge_attr.device) >= edge_dropout_p)
            if keep.sum().item() == 0:
                j = torch.randint(0, E, (1,), device=keep.device).item()
                keep[j] = True
            src = src[keep]
            dst = dst[keep]
            edge_attr = edge_attr[keep]

        if edge_attr.size(0) == 0:
            agg = torch.zeros_like(h)
            h_upd = self.node_mlp(torch.cat([h, agg], dim=1))
            return self.norm(h + h_upd)

        h_src = h[src]
        h_dst = h[dst]
        m_in = torch.cat([h_src, h_dst, edge_attr], dim=1)
        m = self.edge_mlp(m_in)

        agg = torch.zeros((h.size(0), m.size(1)), device=h.device, dtype=m.dtype)
        agg.index_add_(0, dst, m.to(agg.dtype))
        if agg.dtype != h.dtype:
            agg = agg.to(h.dtype)

        h_upd = self.node_mlp(torch.cat([h, agg], dim=1))
        return self.norm(h + h_upd)


# ----------------------------
# Derived graph inputs and output heads
# ----------------------------
# Computed inside the model from the inputs Athena hands to the ONNX model (x, edge_index, batch),
# so they are part of the exported graph and TrackGraphRegressorTool needs no change: it passes
# exactly the edge classifier's node and edge features and gets (q*pT, eta, phi) back.

BENDING_FEATURE_NAMES = ("bend_dtheta_rz", "bend_alpha_src", "bend_alpha_dst")
POSITION_FEATURES = ("segmentPositionX_m", "segmentPositionY_m", "segmentPositionZ_m")
DIRECTION_FEATURES = ("segmentDirectionX", "segmentDirectionY", "segmentDirectionZ")
SECTOR_FEATURE = "bucket_sector"
# features of the legacy H5 files, which carry no names
LEGACY_X_FEATURE_NAMES = POSITION_FEATURES + DIRECTION_FEATURES + (
    "bucket_chamberIndex", "bucket_layers", SECTOR_FEATURE, "bucket_segments")
LEGACY_EDGE_FEATURE_NAMES = ("deltaPositionX_m", "deltaPositionY_m", "deltaPositionZ_m", "distance_m",
                             "cos_opening_angle", "same_chamber", "same_sector")
FRONT_NODE_MODES = ("none", "flag", "readout", "both")
# pt slot of the heads: q*pT (encoded by --pt-transform), q/p from the pooled graph, or q/p linear
# in the bending angles of the edges
PT_HEADS = ("ptq", "qop", "qop_linear")
CANONICAL_FRAMES = ("none", "octant", "octant_mirror")
# per-candidate uncertainty of q/p (q/p heads): none, or the likelihood of the q/p residual
QOP_UNCERTAINTIES = ("none", "gaussian", "laplace")
LOG_SIGMA_LIMIT = 5.0  # soft bound on log sigma, in units of the standardised q/p
OCTANT = math.pi / 4.0
QOP_MIN = 1e-5  # |q/p| floor [1/GeV] where q/p is turned into q*pT (p <= 100 TeV)
# How each edge feature goes into the canonical frame (rotation about z, mirror z -> -z): kept,
# sign flipped by the mirror, recomputed from the rotated positions, or replaced by the angle
# behind the cosine, computed in float32 (the cosines are ~1: in bf16, 83% of the
# cos_opening_angle values round to exactly 1).
EDGE_FRAME_RULES = {
    "deltaR_m": "keep", "distance_m": "keep", "same_sector": "keep", "same_chamber": "keep",
    "meanR_deltaPhi_m": "keep", "deltaPositionZ_m": "mirror",
    "deltaPositionX_m": "dpos_x", "deltaPositionY_m": "dpos_y",
    "cos_opening_angle": "opening_angle", "min_abs_cos_dir_displacement": "chord_angle",
}
# edge features that change sign under the reflection phi -> -phi (--reflect-augment); the others
# of EDGE_FRAME_RULES do not
EDGE_REFLECT_ODD = ("meanR_deltaPhi_m", "deltaPositionY_m")


def geometry_columns(x_feature_names) -> Tuple[List[int], List[int]]:
    """Columns of the segment position and direction in x (the edge classifier's order if unnamed)."""
    if not x_feature_names:
        return [0, 1, 2], [3, 4, 5]
    names = list(x_feature_names)
    missing = [n for n in POSITION_FEATURES + DIRECTION_FEATURES if n not in names]
    if missing:
        raise ValueError(f"the derived inputs need the node features {missing}")
    return [names.index(n) for n in POSITION_FEATURES], [names.index(n) for n in DIRECTION_FEATURES]


def sector_column(x_feature_names) -> int:
    """Column of bucket_sector in x, -1 without one."""
    names = list(x_feature_names) if x_feature_names else list(LEGACY_X_FEATURE_NAMES)
    return names.index(SECTOR_FEATURE) if SECTOR_FEATURE in names else -1


def _signed_asinh(z: torch.Tensor) -> torch.Tensor:
    # asinh written out (ONNX-exportable); odd, so antisymmetric features stay antisymmetric
    az = torch.abs(z)
    return torch.sign(z) * torch.log(az + torch.sqrt(az * az + 1.0))


def _radial_unit(p: torch.Tensor) -> torch.Tensor:
    rxy = torch.sqrt(p[:, 0] * p[:, 0] + p[:, 1] * p[:, 1]).clamp(min=1e-6)
    return torch.stack([p[:, 0] / rxy, p[:, 1] / rxy], dim=1)


def _rz(v: torch.Tensor, rhat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(z, r) components of v in the plane of z and the radial unit vector rhat: the toroid's bending plane."""
    return v[:, 2], v[:, 0] * rhat[:, 0] + v[:, 1] * rhat[:, 1]


def _turn(a: Tuple[torch.Tensor, torch.Tensor], b: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """
    Signed angle from the (z, r) vector a to b, in (-pi, pi]: theta_rz(b) - theta_rz(a) with
    theta_rz = atan2(r, z). Computed as atan2(cross, dot) and not as the difference of two
    atan2: the bends are a few mrad on angles of order 1 rad, and the direct form keeps them
    precise in float32 and identical in PyTorch and ONNX Runtime.
    """
    (az, ar), (bz, br) = a, b
    return torch.atan2(az * br - ar * bz, az * bz + ar * br)


def bending_angles(pos: torch.Tensor, direction: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """
    Signed bending of every directed edge src -> dst in the toroid's bending plane (r-z: the field
    is along phi), which carries the charge and 1/p. The edge classifier's features do not: the
    opening angle and the direction-displacement cosine are blind to its sign.
      dtheta_rz  theta_rz(dir_dst) - theta_rz(dir_src)   change of the segment direction
      alpha_src  theta_rz(chord) - theta_rz(dir_src)      turn from the src segment to the chord
      alpha_dst  theta_rz(dir_dst) - theta_rz(chord)      turn from the chord to the dst segment
    with theta_rz(v) = atan2(v.r_hat, v_z). A segment uses its own radial direction r_hat; the
    chord, oriented away from the IP, the radial direction of its midpoint. The reverse edge gets
    the opposite values (alpha_src and alpha_dst swapped). [E, 3] in rad.
    """
    src, dst = edge_index[0], edge_index[1]
    rz_dir = _rz(direction, _radial_unit(pos))
    a_src = (rz_dir[0][src], rz_dir[1][src])
    a_dst = (rz_dir[0][dst], rz_dir[1][dst])
    p_src, p_dst = pos[src], pos[dst]
    chord = p_dst - p_src
    mid = 0.5 * (p_src + p_dst)
    ones = torch.ones_like(chord[:, :1])
    outward = torch.where((chord * mid).sum(dim=1, keepdim=True) >= 0, ones, -ones)
    a_chord = _rz(chord * outward, _radial_unit(mid))
    return torch.stack([_turn(a_src, a_dst), _turn(a_src, a_chord), _turn(a_chord, a_dst)], dim=1)


def bending_edge_features(pos: torch.Tensor, direction: torch.Tensor, edge_index: torch.Tensor,
                          scale: float) -> torch.Tensor:
    """bending_angles as edge features: asinh(scale * angle), scale in 1/rad."""
    return _signed_asinh(scale * bending_angles(pos, direction, edge_index))


def _angle(a: torch.Tensor, b: torch.Tensor, line: bool = False) -> torch.Tensor:
    """
    Angle between the vectors a and b [K, 3] as atan2(|a x b|, a.b), precise for small angles (acos
    of a cosine near 1 is not); line: to the line along b, in [0, pi/2].
    """
    cx = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    cy = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    cz = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dot = (a * b).sum(dim=1)
    if line:
        dot = torch.abs(dot)
    return torch.atan2(torch.sqrt(cx * cx + cy * cy + cz * cz), dot)


def precise_edge_angles(pos: torch.Tensor, direction: torch.Tensor, edge_index: torch.Tensor):
    """
    The angles behind the edge classifier's two cosines, in float32:
      opening      between the src and dst segment directions              (cos_opening_angle)
      chord        largest angle of the two directions to the chord line   (min_abs_cos_dir_displacement)
    """
    src, dst = edge_index[0], edge_index[1]
    d_src, d_dst = direction[src], direction[dst]
    chord = pos[dst] - pos[src]
    return _angle(d_src, d_dst), torch.maximum(_angle(d_src, chord, True), _angle(d_dst, chord, True))


def first_node_mask(batch_index: torch.Tensor) -> torch.Tensor:
    """
    True for the first node of every graph. The nodes of a graph are contiguous and in seed order
    (TrackGraphBuilder::appendCandidate in the reco and the dumper, the packed parts, collate_graphs),
    so this is the seed's front segment, where the start parameters and the target are defined.
    """
    previous = torch.cat([batch_index[:1] - 1, batch_index[:-1]])
    return batch_index != previous


def front_values(values: torch.Tensor, batch_index: torch.Tensor, first: torch.Tensor,
                 template_g: torch.Tensor) -> torch.Tensor:
    """Values [N, K] of every graph's front node, [G, K] (zeros for a graph without nodes); template_g: zeros [G]."""
    k = values.size(1)
    index = batch_index[first].unsqueeze(1).expand(-1, k)
    return template_g.unsqueeze(1).repeat(1, k).scatter_add(0, index, values[first])


def octant_frame(front_pos: torch.Tensor, mirror: bool):
    """
    The canonical frame of every graph [G], from its front segment, after the symmetries of the
    ATLAS toroid (8 coils; the A and C sides, with the charge flipped): rotation by psi = k pi/4,
    the centre of the large sector 2k+1 of the front segment's octant k, then the mirror z -> -z
    where it sits at z < 0 (s_z = -1; always +1 without mirror). The octants run from -pi/16 to
    3pi/16 around psi: their edges sit in the sector gaps, not on the sector centres, where 21-27%
    of the segment positions pile up (no phi measurement) and the octant would be decided by
    rounding. Both symmetries hold in the data: the correlation of the r-z bending with the
    charge is the same on both sides, so the mirror flips the charge. The third symmetry, the
    reflection phi -> -phi, has its planes on the sector centres: it is a training augmentation
    (--reflect-augment), not a fold. Returns (octant k, psi, s_z).
    """
    phi = torch.atan2(front_pos[:, 1], front_pos[:, 0])
    octant = torch.floor((phi + 0.25 * OCTANT) / OCTANT)
    psi = octant * OCTANT
    one = torch.ones_like(phi)
    s_z = torch.where(front_pos[:, 2] >= 0, one, -one) if mirror else one
    return octant, psi, s_z


def to_frame(v: torch.Tensor, cos_psi: torch.Tensor, sin_psi: torch.Tensor, s_z: torch.Tensor) -> torch.Tensor:
    """Vectors v [K, 3] into the canonical frame (per row: rotation by -psi, then s_z on z)."""
    x = cos_psi * v[:, 0] + sin_psi * v[:, 1]
    y = cos_psi * v[:, 1] - sin_psi * v[:, 0]
    return torch.stack([x, y, s_z * v[:, 2]], dim=1)


def reflect_augment(x, edge_attr, y, edge_index, batch_index, *, prob: float, pos_cols, dir_cols,
                    sector_col: int, odd_edge_cols):
    """
    Training augmentation: reflect a random fraction prob of the graphs in the plane phi = 0
    (y -> -y), a symmetry of the toroid (its mirror planes run through the sector centres), with
    the target phi -> -phi (q and eta unchanged). The sector index i (centred at (i - 1) pi/8)
    goes to 2 - i mod 16, the phi-odd edge features change sign.
    """
    one = torch.ones(y.shape[0], device=y.device, dtype=x.dtype)
    sign_g = torch.where(torch.rand(y.shape[0], device=y.device) < float(prob), -one, one)
    sign = sign_g[batch_index]
    x = x.clone()
    x[:, int(pos_cols[1])] = x[:, int(pos_cols[1])] * sign
    x[:, int(dir_cols[1])] = x[:, int(dir_cols[1])] * sign
    if sector_col >= 0:
        sector = x[:, sector_col]
        x[:, sector_col] = torch.where(sign < 0, torch.remainder(17.0 - sector, 16.0) + 1.0, sector)
    if odd_edge_cols:
        edge_attr = edge_attr.clone()
        edge_sign = sign[edge_index[0]].to(edge_attr.dtype)
        for c in odd_edge_cols:
            edge_attr[:, c] = edge_attr[:, c] * edge_sign
    y = y.clone()
    y[:, 2] = y[:, 2] * sign_g.to(y.dtype)
    return x, edge_attr, y


class TrackGraphRegressorGNN(nn.Module):
    def __init__(
        self,
        xdim,
        edim,
        hdim=128,
        n_layers=4,
        dropout=0.1,
        layer_type: str = "mpnn",
        gat_heads: int = 4,
        gat_edge_attn: bool = False,
        gatv2_edge_attn: bool = True,
        sage_aggr: str = "mean",
        edgeconv_aggr: str = "mean",
        use_fourier=False,
        fourier_base=3.0,
        fourier_min_exp=-6,
        fourier_max_exp=6,
        graph_pool: str = "meanmax",
        phi_mode: str = "sincos",
        bending_features: bool = False,
        bending_scale: float = 100.0,
        front_node: str = "none",
        pos_cols=(0, 1, 2),
        dir_cols=(3, 4, 5),
        pt_head: str = "ptq",
        canonical_frame: str = "none",
        anchored_angles: bool = False,
        anchor_eta_scale: float = 0.01,
        anchor_phi_scale: float = 0.05,
        sector_col: int = -1,
        edge_feature_names=None,
        qop_uncertainty: str = "none",
    ):
        super().__init__()
        if front_node not in FRONT_NODE_MODES:
            raise ValueError(f"front_node={front_node!r}, expected one of {FRONT_NODE_MODES}")
        if pt_head not in PT_HEADS:
            raise ValueError(f"pt_head={pt_head!r}, expected one of {PT_HEADS}")
        if canonical_frame not in CANONICAL_FRAMES:
            raise ValueError(f"canonical_frame={canonical_frame!r}, expected one of {CANONICAL_FRAMES}")
        if qop_uncertainty not in QOP_UNCERTAINTIES:
            raise ValueError(f"qop_uncertainty={qop_uncertainty!r}, expected one of {QOP_UNCERTAINTIES}")
        if qop_uncertainty != "none" and pt_head == "ptq":
            raise ValueError("qop_uncertainty needs a q/p head (pt_head qop or qop_linear)")
        self.qop_uncertainty = str(qop_uncertainty)
        xdim = int(xdim)
        # derived inputs and heads (absent in older checkpoints: off, the q*pT head)
        self.bending_features = bool(bending_features)
        self.bending_scale = float(bending_scale)
        self.front_flag = front_node in ("flag", "both")
        self.front_readout = front_node in ("readout", "both")
        self.pt_head = str(pt_head)
        self.canonical_frame = str(canonical_frame)
        self.canonical = self.canonical_frame != "none"
        self.mirror = self.canonical_frame == "octant_mirror"
        self.anchored_angles = bool(anchored_angles)
        self.anchor_eta_scale = float(anchor_eta_scale)
        self.anchor_phi_scale = float(anchor_phi_scale)
        self.sector_col = int(sector_col) if self.canonical else -1
        self.needs_geometry = (self.bending_features or self.pt_head == "qop_linear" or self.canonical
                               or self.anchored_angles)
        self.needs_first = self.front_flag or self.front_readout or self.canonical or self.anchored_angles
        self.register_buffer("pos_cols", torch.as_tensor(list(pos_cols), dtype=torch.long), persistent=False)
        self.register_buffer("dir_cols", torch.as_tensor(list(dir_cols), dtype=torch.long), persistent=False)
        self.register_buffer("swap_alphas", torch.as_tensor([0, 2, 1], dtype=torch.long), persistent=False)
        self.edge_frame_rules: List[str] = []
        xdim_work = xdim
        if self.canonical:
            names = list(edge_feature_names) if edge_feature_names else list(LEGACY_EDGE_FEATURE_NAMES)
            if len(names) != int(edim):
                raise ValueError(f"{len(names)} edge feature names for edim={edim}")
            unknown = [n for n in names if n not in EDGE_FRAME_RULES]
            if unknown:
                raise ValueError(f"canonical_frame: no frame rule for the edge features {unknown}")
            self.edge_frame_rules = [EDGE_FRAME_RULES[n] for n in names]
            # node input: the positions and directions of x replaced by the frame's, then the
            # position relative to the front segment (3) and the sector relative to the octant (1;
            # the raw sector stays, so detector exceptions such as the feet sectors are learnable)
            cols = list(range(xdim))
            for i, c in enumerate(pos_cols):
                cols[int(c)] = xdim + i
            for i, c in enumerate(dir_cols):
                cols[int(c)] = xdim + 3 + i
            self.register_buffer("frame_cols", torch.as_tensor(cols, dtype=torch.long), persistent=False)
            xdim_work = xdim + 3 + (1 if self.sector_col >= 0 else 0)
        edim = int(edim) + (len(BENDING_FEATURE_NAMES) if self.bending_features else 0)
        self.fourier = None
        self.layer_type = layer_type
        self.gat_heads = gat_heads
        self.gat_edge_attn = bool(gat_edge_attn)
        self.gatv2_edge_attn = bool(gatv2_edge_attn)
        self.sage_aggr = sage_aggr
        self.edgeconv_aggr = edgeconv_aggr
        self.graph_pool = graph_pool
        self.phi_mode = phi_mode

        if use_fourier:
            self.fourier = FourierEncoder(xdim_work, base=fourier_base, min_exp=fourier_min_exp, max_exp=fourier_max_exp)
            xdim_in = xdim_work * 2 * (fourier_max_exp - fourier_min_exp + 1)
        else:
            xdim_in = xdim_work
        if self.front_flag:
            xdim_in += 1

        self.node_enc = MLP(xdim_in, hdim, hidden_dim=hdim, n_layers=2, dropout=dropout)
        self._gat_layer = False

        if layer_type == "mpnn":
            self.layers = nn.ModuleList([EdgeMPNNLayer(hdim, edim, dropout=dropout) for _ in range(n_layers)])
            self._uses_edge_attr = True
        elif layer_type == "edge_residual":
            self.layers = nn.ModuleList([
                Edge_ResidualBlock(in_channels=hdim, hidden_channels=hdim, dropout=dropout, aggr=edgeconv_aggr)
                for _ in range(n_layers)
            ])
            self._uses_edge_attr = False
        elif layer_type == "sage_residual":
            self.layers = nn.ModuleList([
                SAGEResidualBlock(in_channels=hdim, out_channels=hdim, aggr=sage_aggr, dropout=dropout)
                for _ in range(n_layers)
            ])
            self._uses_edge_attr = False
        elif layer_type == "gat_residual":
            if gat_edge_attn and gatv2_edge_attn:
                raise ValueError("--gat-edge-attn and --gatv2-edge-attn are mutually exclusive")
            if gat_heads <= 0:
                raise ValueError("--gat-heads must be >= 1")
            if hdim % gat_heads != 0:
                raise ValueError(f"hidden_dim={hdim} must be divisible by gat_heads={gat_heads}")
            per_head = hdim // gat_heads
            self.layers = nn.ModuleList([
                GATResidualBlock(
                    in_channels=hdim,
                    out_channels=per_head,
                    heads=gat_heads,
                    dropout=dropout,
                    edge_dim=edim,
                    edge_attention=gat_edge_attn,
                    gatv2_edge_attention=gatv2_edge_attn,
                )
                for _ in range(n_layers)
            ])
            # Even baseline GAT consumes edge_index under edge dropout. Edge-aware
            # variants additionally consume edge_attr in attention/messages.
            self._uses_edge_attr = bool(gat_edge_attn or gatv2_edge_attn)
            self._gat_layer = True
        else:
            raise ValueError(f"Unknown layer_type={layer_type}")

        pooled_dim = hdim if graph_pool in ("mean", "max") else 2 * hdim
        if self.front_readout:
            pooled_dim += hdim
        self.head_pt = MLP(pooled_dim, 1, hidden_dim=hdim, n_layers=2, dropout=dropout)
        self.head_eta = MLP(pooled_dim, 1, hidden_dim=hdim, n_layers=2, dropout=dropout)
        # anchored angles: one residual on the front segment's phi, whatever the phi loss
        phi_out_dim = 1 if (self.anchored_angles or phi_mode != "sincos") else 2
        self.head_phi = MLP(pooled_dim, phi_out_dim, hidden_dim=hdim, n_layers=2, dropout=dropout)
        if self.anchored_angles:
            # the residuals start at 0: training starts from the front segment's eta and phi
            for head in (self.head_eta, self.head_phi):
                nn.init.zeros_(head.net[-1].weight)
                nn.init.zeros_(head.net[-1].bias)
        if self.qop_uncertainty != "none":
            # log sigma of q/p per candidate, in units of the standardised q/p (separate head: the
            # checkpoints without it keep their weights)
            self.head_sigma = MLP(pooled_dim, 1, hidden_dim=hdim, n_layers=2, dropout=dropout)
        if self.pt_head == "qop_linear":
            # q/p = mean over the edges of (coefficients . bending angles) + a graph term: the form of a
            # linearised track fit, with coefficients (field integral, lever arm) from the embeddings
            self.edge_coef = MLP(2 * hdim + edim, len(BENDING_FEATURE_NAMES), hidden_dim=hdim, n_layers=2,
                                 dropout=dropout)

    def _pool_graph(self, h: torch.Tensor, batch_index: torch.Tensor, num_graphs: int) -> torch.Tensor:
        """Pool node embeddings independently for each graph in the mini-batch."""
        if h.size(0) == 0 or num_graphs <= 0:
            raise ValueError("Cannot pool an empty graph batch.")

        batch_index = batch_index.to(device=h.device, dtype=torch.long)
        counts = torch.bincount(batch_index, minlength=num_graphs).to(dtype=h.dtype).clamp(min=1.0)

        h_sum = h.new_zeros((num_graphs, h.size(1)))
        h_sum.index_add_(0, batch_index, h)
        h_mean = h_sum / counts.unsqueeze(1)

        if self.graph_pool == "mean":
            return h_mean

        h_max = h.new_full((num_graphs, h.size(1)), float("-inf"))
        expanded_index = batch_index.unsqueeze(1).expand_as(h)
        if hasattr(h_max, "scatter_reduce_"):
            h_max.scatter_reduce_(0, expanded_index, h, reduce="amax", include_self=True)
        else:  # compatibility fallback for older PyTorch versions
            for graph_idx in range(num_graphs):
                h_max[graph_idx] = h[batch_index == graph_idx].max(dim=0).values
        h_max = torch.where(torch.isfinite(h_max), h_max, torch.zeros_like(h_max))

        if self.graph_pool == "max":
            return h_max
        if self.graph_pool == "meanmax":
            return torch.cat([h_mean, h_max], dim=1)
        raise ValueError(f"Unsupported graph_pool={self.graph_pool}")

    def prepare_inputs(self, x, edge_index, edge_attr, batch_index, template_g):
        """
        What the layers and heads take from the model inputs, as a dict: the node input "x"
        (canonical frame, Fourier encoding, front-node flag), the edge input "edge_attr" (canonical
        frame, bending features), the front-node mask "first", and per graph the frame and the
        anchors. template_g: float32 zeros [G]. The geometry stays in float32 under autocast.
        """
        first = first_node_mask(batch_index) if self.needs_first else None
        ctx = {"first": first}
        x_work = x
        pos = direction = front_pos = s_z_edge = None
        if self.needs_geometry:
            pos = x.index_select(1, self.pos_cols).float()
            direction = x.index_select(1, self.dir_cols).float()
        if self.canonical:
            # Angles and distances do not change with the rotation and only change sign with the
            # mirror: they come from the original coordinates (rotating a 10 m position costs ~1 um
            # of rounding, ~1e-4 rad on the chord of two segments 1 cm apart). The frame's
            # coordinates only feed the node input; differences are taken before rotating.
            front_pos = front_values(pos, batch_index, first, template_g)
            octant, psi, s_z = octant_frame(front_pos, self.mirror)
            cos_psi, sin_psi = torch.cos(psi), torch.sin(psi)
            per_node = (cos_psi[batch_index], sin_psi[batch_index], s_z[batch_index])
            extra = [to_frame(pos - front_pos[batch_index], *per_node)]
            if self.sector_col >= 0:
                # sector i is centred at (i - 1) pi/8: offset from the octant's large sector 2k + 1,
                # in -8..7 (even: large sector, odd: small)
                sector = x[:, self.sector_col].float()
                offset = torch.remainder(sector - 2.0 * octant[batch_index] + 7.0, 16.0) - 8.0
                extra.append(offset.unsqueeze(1))
            framed = torch.cat([x.float(), to_frame(pos, *per_node), to_frame(direction, *per_node)], dim=1)
            x_work = torch.cat([framed.index_select(1, self.frame_cols)] + extra, dim=1)
            graph_e = batch_index[edge_index[0]]
            s_z_edge = s_z[graph_e]
            edge_attr = self._edge_attr_in_frame(edge_attr, edge_index, pos, direction,
                                                 (cos_psi[graph_e], sin_psi[graph_e], s_z_edge))
            ctx.update(mirror_sign=s_z, phi_rot=psi)
        if self.bending_features or self.pt_head == "qop_linear":
            angles = bending_angles(pos, direction, edge_index)
            if s_z_edge is not None:
                angles = angles * s_z_edge.unsqueeze(1)  # the mirror z -> -z flips every r-z turn
            if self.bending_features:
                edge_attr = torch.cat([edge_attr, _signed_asinh(self.bending_scale * angles).to(edge_attr.dtype)],
                                      dim=1)
            if self.pt_head == "qop_linear":
                ctx["beta"], ctx["outward"] = self._oriented_bending(angles, pos, edge_index)
        if self.anchored_angles:
            # eta of the front segment's direction, phi of its position (in the graph's frame)
            front_dir = front_values(direction, batch_index, first, template_g)
            if front_pos is None:
                front_pos = front_values(pos, batch_index, first, template_g)
            rxy = torch.sqrt(front_dir[:, 0] * front_dir[:, 0] + front_dir[:, 1] * front_dir[:, 1]).clamp(min=1e-9)
            eta_anchor = _signed_asinh(front_dir[:, 2] / rxy)
            phi_anchor = torch.atan2(front_pos[:, 1], front_pos[:, 0])
            if self.canonical:
                eta_anchor = ctx["mirror_sign"] * eta_anchor
                phi_anchor = phi_anchor - ctx["phi_rot"]   # in [-pi/16, 3pi/16)
            ctx["eta_anchor"], ctx["phi_anchor"] = eta_anchor, phi_anchor
        x_in = self.fourier(x_work) if self.fourier is not None else x_work
        if self.front_flag:
            x_in = torch.cat([x_in, first.to(x_in.dtype).unsqueeze(1)], dim=1)
        ctx["x"] = x_in
        ctx["edge_attr"] = edge_attr
        return ctx

    def _edge_attr_in_frame(self, edge_attr, edge_index, pos, direction, frame_e):
        """The edge features in the canonical frame (EDGE_FRAME_RULES); frame_e: (cos psi, sin psi, s_z) per edge."""
        src, dst = edge_index[0], edge_index[1]
        dpos = to_frame(pos[dst] - pos[src], *frame_e)
        opening, chord = precise_edge_angles(pos, direction, edge_index)
        columns = []
        for j, rule in enumerate(self.edge_frame_rules):
            column = edge_attr[:, j]
            if rule == "mirror":
                column = column * frame_e[2]
            elif rule == "dpos_x":
                column = dpos[:, 0]
            elif rule == "dpos_y":
                column = dpos[:, 1]
            elif rule == "opening_angle":
                column = _signed_asinh(self.bending_scale * opening)
            elif rule == "chord_angle":
                column = _signed_asinh(self.bending_scale * chord)
            columns.append(column.to(edge_attr.dtype))
        return torch.stack(columns, dim=1)

    def _oriented_bending(self, angles, pos, edge_index):
        """
        The bending angles of every edge seen from its inner segment (closer to the IP), so that the
        two directed edges of a pair give the same values, times bending_scale; and that mask.
        """
        src, dst = edge_index[0], edge_index[1]
        dist2 = (pos * pos).sum(dim=1)
        outward = dist2[dst] >= dist2[src]
        one = torch.ones_like(angles[:, 0])
        oriented = torch.where(outward, one, -one).unsqueeze(1) * angles
        oriented = torch.where(outward.unsqueeze(1), oriented, oriented.index_select(1, self.swap_alphas))
        return self.bending_scale * oriented, outward

    def encode_nodes(self, x_in):
        if self.canonical and torch.is_autocast_enabled(x_in.device.type):
            # float32 stem: the frame's positions keep sub-mm precision into the first layer (bf16
            # would round them by 5-23 mm, the size of a 10-100 GeV sagitta). Only entered under
            # autocast (training): the ONNX tracer does not need it.
            with torch.autocast(device_type=x_in.device.type, enabled=False):
                return self.node_enc(x_in.float())
        return self.node_enc(x_in)

    @staticmethod
    def front_embedding(h, batch_index, first, template):
        """Embedding of every graph's front node, [G, H] (zeros for a graph without nodes); template: zeros [G, H]."""
        idx = batch_index[first].unsqueeze(1).expand(-1, h.size(1))
        return template.scatter_add(0, idx, h[first])

    def heads(self, h, g, ctx, edge_index, batch_index, template_g):
        """
        Output heads, as a dict for physical_outputs: the pt slot, standardised, in the graph's frame,
        as "pt" (q*pT head) or "qop" (q/p heads); "eta" and "phi_raw", or with anchored angles
        "eta_frame" and "phi_frame" in the graph's frame; with the canonical frame, the frame per graph.
        """
        slot0 = self.head_pt(g).squeeze(-1)
        if self.pt_head == "qop_linear":
            src, dst = edge_index[0], edge_index[1]
            outward = ctx["outward"].unsqueeze(1)
            h_inner = torch.where(outward, h[src], h[dst])
            h_outer = torch.where(outward, h[dst], h[src])
            coef = self.edge_coef(torch.cat([h_inner, h_outer, ctx["edge_attr"]], dim=1))
            term = (coef.float() * ctx["beta"]).sum(dim=1)
            graph = batch_index[src]
            total = template_g.scatter_add(0, graph, term)
            count = template_g.scatter_add(0, graph, torch.ones_like(term))
            slot0 = slot0.float() + total / count.clamp(min=1.0)
        out = {("pt" if self.pt_head == "ptq" else "qop"): slot0}
        if self.qop_uncertainty != "none":
            raw = self.head_sigma(g).squeeze(-1).float()
            out["qop_log_sigma"] = LOG_SIGMA_LIMIT * torch.tanh(raw / LOG_SIGMA_LIMIT)
        eta = self.head_eta(g).squeeze(-1)
        phi_raw = self.head_phi(g)
        if self.anchored_angles:
            out["eta_frame"] = ctx["eta_anchor"] + self.anchor_eta_scale * eta.float()
            out["phi_frame"] = ctx["phi_anchor"] + self.anchor_phi_scale * phi_raw[:, 0].float()
        else:
            out["eta"] = eta
            out["phi_raw"] = phi_raw
        if self.canonical:
            for key in ("mirror_sign", "phi_rot"):
                out[key] = ctx[key]
        return out

    def forward(self, x, edge_index, edge_attr, batch_index, num_graphs: int, edge_dropout_p: float = 0.0):
        template_g = x.new_zeros(int(num_graphs), dtype=torch.float32)
        ctx = self.prepare_inputs(x, edge_index, edge_attr, batch_index, template_g)
        h = self.encode_nodes(ctx["x"])
        edge_attr = ctx["edge_attr"]
        for layer in self.layers:
            if self._gat_layer:
                h = layer(
                    h, edge_index,
                    edge_attr=edge_attr if self._uses_edge_attr else None,
                    edge_dropout_p=edge_dropout_p,
                )
            elif self._uses_edge_attr:
                h = layer(h, edge_index, edge_attr, edge_dropout_p=edge_dropout_p)
            else:
                h = layer(h, edge_index)

        g = self._pool_graph(h, batch_index=batch_index, num_graphs=int(num_graphs))
        if self.front_readout:
            batch_long = batch_index.to(device=h.device, dtype=torch.long)
            g = torch.cat([g, self.front_embedding(h, batch_long, ctx["first"],
                                                   h.new_zeros((int(num_graphs), h.size(1))))], dim=1)
        return self.heads(h, g, ctx, edge_index, batch_index, template_g)


# ----------------------------
# Stats / scaling
# ----------------------------

def _make_stats_loader(dataset, *, num_workers: int = 0):
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        collate_fn=collate_one,
    )


def encode_pt_target(pt: torch.Tensor, mode: str = "linear", asinh_scale: float = 10.0) -> torch.Tensor:
    """Map the physical/signed pt-like target to a regression-friendly coordinate."""
    mode = str(mode).lower()
    if mode == "linear":
        return pt
    if mode == "asinh":
        scale = max(float(asinh_scale), 1e-6)
        return torch.asinh(pt / scale)
    raise ValueError(f"Unsupported pt_transform={mode}")


def decode_pt_target(encoded_pt: torch.Tensor, mode: str = "linear", asinh_scale: float = 10.0) -> torch.Tensor:
    mode = str(mode).lower()
    if mode == "linear":
        return encoded_pt
    if mode == "asinh":
        scale = max(float(asinh_scale), 1e-6)
        return scale * _sinh(encoded_pt)
    raise ValueError(f"Unsupported pt_transform={mode}")


def _sinh(z: torch.Tensor) -> torch.Tensor:
    """sinh written out (the ONNX exporter has no aten::sinh), with its series where exp cancels."""
    z2 = z * z
    series = z * (1.0 + z2 / 6.0 * (1.0 + z2 / 20.0))
    return torch.where(torch.abs(z) < 0.05, series, 0.5 * (torch.exp(z) - torch.exp(-z)))


def _cosh(z: torch.Tensor) -> torch.Tensor:
    """cosh written out (the ONNX exporter has no aten::cosh)."""
    return 0.5 * (torch.exp(z) + torch.exp(-z))


def pt_slot_target(y: torch.Tensor, pt_head: str = "ptq", pt_transform: str = "linear",
                   pt_asinh_scale: float = 10.0) -> torch.Tensor:
    """
    What the pt slot regresses, from y = (q*pT, eta, phi) [B, 3]: the encoded q*pT for the q*pT
    head; for the q/p heads q/p = 1/(q*pT cosh eta) [1/GeV], what Athena takes from the regressor.
    """
    if pt_head == "ptq":
        return encode_pt_target(y[:, 0], mode=pt_transform, asinh_scale=pt_asinh_scale)
    return 1.0 / (y[:, 0] * torch.cosh(y[:, 1]))


@torch.no_grad()
def estimate_target_transform(
    train_ds,
    device: torch.device,
    mode: str = "none",
    max_events: int = -1,
    eps: float = 1e-6,
    pt_transform: str = "linear",
    pt_asinh_scale: float = 10.0,
    pt_head: str = "ptq",
) -> Tuple[torch.Tensor, torch.Tensor]:
    mode = str(mode).lower()
    eps = float(eps)

    if mode == "none":
        center = torch.zeros(2, dtype=torch.float32, device=device)
        scale = torch.ones(2, dtype=torch.float32, device=device)
        return center, scale

    n_total = len(train_ds)
    rank = ddp_rank()
    world = ddp_world_size()

    if world > 1 and mode in ("standard", "minmax"):
        local_indices = list(range(rank, n_total, world))
        if max_events > 0:
            local_cap = max(1, int(np.ceil(max_events / world)))
            local_indices = local_indices[:local_cap]
        local_ds = torch.utils.data.Subset(train_ds, local_indices)
    else:
        local_ds = train_ds

    def get_y2(batch):
        y = batch["y_track"].view(1, 3)
        slot0 = pt_slot_target(y, pt_head, pt_transform, pt_asinh_scale)[0]
        return torch.stack([slot0, y[0, 1]], dim=0)  # pt slot + eta; phi handled separately

    if mode == "standard":
        loader = _make_stats_loader(local_ds, num_workers=0)
        count = torch.zeros(1, dtype=torch.float64, device=device)
        sum_y = torch.zeros(2, dtype=torch.float64, device=device)
        sumsq_y = torch.zeros(2, dtype=torch.float64, device=device)

        for i, batch in enumerate(loader):
            if world == 1 and max_events > 0 and i >= max_events:
                break
            y = get_y2(batch).to(device=device, dtype=torch.float64).view(1, 2)
            count += 1.0
            sum_y += y.sum(dim=0)
            sumsq_y += (y * y).sum(dim=0)

        if ddp_is_initialized():
            ddp_all_reduce_sum(count)
            ddp_all_reduce_sum(sum_y)
            ddp_all_reduce_sum(sumsq_y)

        count = count.clamp(min=1.0)
        mean = sum_y / count
        var = (sumsq_y / count) - (mean * mean)
        var = torch.clamp(var, min=0.0)
        center = mean.to(torch.float32)
        scale = torch.sqrt(var).clamp(min=eps).to(torch.float32)
        return center, scale

    if mode == "minmax":
        loader = _make_stats_loader(local_ds, num_workers=0)
        local_min = torch.full((2,), float("inf"), dtype=torch.float32, device=device)
        local_max = torch.full((2,), float("-inf"), dtype=torch.float32, device=device)
        seen_any = False

        for i, batch in enumerate(loader):
            if world == 1 and max_events > 0 and i >= max_events:
                break
            y = get_y2(batch).to(device=device, dtype=torch.float32).view(2)
            local_min = torch.minimum(local_min, y)
            local_max = torch.maximum(local_max, y)
            seen_any = True

        if not seen_any:
            local_min = torch.zeros(2, dtype=torch.float32, device=device)
            local_max = torch.ones(2, dtype=torch.float32, device=device)

        if ddp_is_initialized():
            dist.all_reduce(local_min, op=dist.ReduceOp.MIN)
            dist.all_reduce(local_max, op=dist.ReduceOp.MAX)

        center = local_min
        scale = (local_max - local_min).clamp(min=eps)
        return center, scale

    if mode == "robust":
        # Robust quantiles are not reducible from per-rank quantiles. The old DDP
        # path therefore made every rank scan the entire HDF5 training subset,
        # duplicating EOS I/O and quantile work. Compute the exact same full-data
        # quantiles on rank 0 once, then broadcast the two small result tensors.
        if world == 1 or rank == 0:
            loader = _make_stats_loader(train_ds, num_workers=0)
            ys = []
            for i, batch in enumerate(loader):
                if max_events > 0 and i >= max_events:
                    break
                ys.append(get_y2(batch).float().view(1, 2))

            if len(ys) == 0:
                center = torch.zeros(2, dtype=torch.float32, device=device)
                scale = torch.ones(2, dtype=torch.float32, device=device)
            else:
                y = torch.cat(ys, dim=0).to(device)
                q25 = torch.quantile(y, 0.25, dim=0)
                q50 = torch.quantile(y, 0.50, dim=0)
                q75 = torch.quantile(y, 0.75, dim=0)
                center = q50
                scale = (q75 - q25).clamp(min=eps)
        else:
            center = torch.empty(2, dtype=torch.float32, device=device)
            scale = torch.empty(2, dtype=torch.float32, device=device)

        if ddp_is_initialized():
            dist.broadcast(center, src=0)
            dist.broadcast(scale, src=0)
        return center, scale

    raise ValueError(f"Unknown target scaling mode: {mode}")


def build_scheduler(opt, args, steps_per_epoch: int):
    if args.lr_schedule == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode="min",
            factor=args.lr_plateau_factor,
            patience=args.lr_plateau_patience,
            min_lr=args.lr_plateau_min_lr,
        )

    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    total_steps = max(1, int(args.epochs * steps_per_epoch))

    def lr_lambda(step: int):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)


def reset_optimizer_lr(opt, lr: float):
    for pg in opt.param_groups:
        pg["lr"] = lr


def load_best_checkpoint_into_model(model, ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.load_state_dict(ckpt["model_state"], strict=True)
    raw_model.to(device)


def _try_resume_from_checkpoint(
    *,
    ckpt_path: str,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    scheduler,
    scaler: torch.cuda.amp.GradScaler,
    ema: Optional[EMA],
    device: torch.device,
) -> Tuple[int, Optional[float], int, Optional[int], bool]:
    p = Path(ckpt_path)
    if not p.exists():
        return 1, None, 0, None, False

    ckpt = torch.load(str(p), map_location="cpu")
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.load_state_dict(ckpt["model_state"], strict=True)
    raw_model.to(device)

    if "optimizer_state" in ckpt:
        opt.load_state_dict(ckpt["optimizer_state"])
    if "scheduler_state" in ckpt and scheduler is not None:
        try:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        except Exception:
            pass
    if "scaler_state" in ckpt and scaler is not None and scaler.is_enabled():
        try:
            scaler.load_state_dict(ckpt["scaler_state"])
        except Exception:
            pass
    if ema is not None and "ema_shadow" in ckpt and isinstance(ckpt["ema_shadow"], dict):
        raw_state = raw_model.state_dict()
        fixed_shadow = {}
        for k, v in ckpt["ema_shadow"].items():
            if not torch.is_tensor(v):
                continue
            if k in raw_state:
                ref = raw_state[k]
                fixed_shadow[k] = v.detach().to(device=ref.device, dtype=ref.dtype).clone()
            else:
                fixed_shadow[k] = v.detach().to(device=device).clone()
        ema.shadow = fixed_shadow

    last_epoch = int(ckpt.get("epoch", 0))
    best_monitor = ckpt.get("best_monitor", None)
    bad_epochs = int(ckpt.get("bad_epochs", 0))
    best_ckpt_epoch = ckpt.get("best_ckpt_epoch", None)
    start_epoch = max(1, last_epoch + 1)
    return start_epoch, best_monitor, bad_epochs, best_ckpt_epoch, True


# ----------------------------
# Losses / metrics
# ----------------------------

def wrapped_angle_diff(pred_phi: torch.Tensor, target_phi: torch.Tensor, period: float = 2.0 * math.pi) -> torch.Tensor:
    half_period = 0.5 * float(period)
    return torch.remainder(pred_phi - target_phi + half_period, float(period)) - half_period


def angle_from_sincos(sin_cos: torch.Tensor) -> torch.Tensor:
    if sin_cos.ndim == 1:
        s = sin_cos[0]
        c = sin_cos[1]
    else:
        s = sin_cos[..., 0]
        c = sin_cos[..., 1]
    return torch.atan2(s, c)


def component_regression_loss(diff: torch.Tensor, loss_type: str = "smoothl1", beta: float = 1.0) -> torch.Tensor:
    if loss_type == "mse":
        return diff.pow(2)
    if loss_type == "l1":
        return diff.abs()
    if loss_type == "smoothl1":
        return F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=beta, reduction="none")
    raise ValueError(f"Unknown loss_type={loss_type}")


def parse_three_floats(text: str) -> Tuple[float, float, float]:
    vals = [float(v.strip()) for v in text.split(",")]
    if len(vals) != 3:
        raise ValueError("Expected three comma-separated floats.")
    return vals[0], vals[1], vals[2]


@torch.no_grad()
def compute_metric_components(
    pred_metric: torch.Tensor,
    target_metric: torch.Tensor,
    phi_period: float,
    *,
    low_pt_threshold: float = 100.0,
    pt_mape_floor: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Metric sums over a batch of graphs in physical target space."""
    if pred_metric.ndim != 2 or pred_metric.shape[1] != 3:
        raise ValueError(f"pred_metric must have shape [B,3], got {tuple(pred_metric.shape)}")
    if target_metric.shape != pred_metric.shape:
        raise ValueError(
            f"target_metric must match pred_metric shape {tuple(pred_metric.shape)}, "
            f"got {tuple(target_metric.shape)}"
        )

    diff = pred_metric - target_metric
    diff = diff.clone()
    diff[:, 2] = wrapped_angle_diff(pred_metric[:, 2], target_metric[:, 2], period=phi_period)

    abs_err = diff.abs()
    sq_err = diff.pow(2)

    physical_pt = target_metric[:, 0].abs()
    pt_denom = physical_pt.clamp(min=max(float(pt_mape_floor), 1e-12))
    pt_mape = 100.0 * abs_err[:, 0] / pt_denom
    low_pt_mask = (physical_pt < float(low_pt_threshold)).to(torch.float64)

    phi_denom = (pred_metric[:, 2].abs() + target_metric[:, 2].abs()).clamp(min=1e-6)
    phi_smape = 200.0 * abs_err[:, 2] / phi_denom

    # q/p as Athena computes it from the prediction: q / (|q*pT| cosh eta) -- what replaces the
    # seeder's start q/p. Its MAPE below the low-pT threshold, every graph's error capped at 100%
    # (a q*pT prediction near 0 would otherwise dominate, as q/p near 0 dominates the pT MAPE),
    # and the charge flips.
    pred64, true64 = pred_metric.to(torch.float64), target_metric.to(torch.float64)
    ptq_pred = torch.where(pred64[:, 0] >= 0, pred64[:, 0].clamp(min=1e-6), pred64[:, 0].clamp(max=-1e-6))
    qop_pred = 1.0 / (ptq_pred * torch.cosh(pred64[:, 1].clamp(-20.0, 20.0)))
    qop_true = 1.0 / (true64[:, 0] * torch.cosh(true64[:, 1]))
    qop_mape = 100.0 * ((qop_pred - qop_true).abs() / qop_true.abs()).clamp(max=1.0)
    q_flip = (torch.sign(pred64[:, 0]) != torch.sign(true64[:, 0])).to(torch.float64)

    return {
        "abs_err": abs_err.to(torch.float64).sum(dim=0),
        "sq_err": sq_err.to(torch.float64).sum(dim=0),
        "pt_mape": pt_mape.to(torch.float64).sum(),
        "pt_low_mape_sum": (pt_mape.to(torch.float64) * low_pt_mask).sum(),
        "low_pt_count": low_pt_mask.sum(),
        "phi_smape": phi_smape.to(torch.float64).sum(),
        "qop_low_mape_sum": (qop_mape * low_pt_mask).sum(),
        "q_flip": q_flip.sum(),
        "graph_count": torch.tensor(float(target_metric.shape[0]), device=target_metric.device, dtype=torch.float64),
    }


def physical_outputs(
    pred_dict: Dict[str, torch.Tensor],
    target_center_2: torch.Tensor,
    target_scale_2: torch.Tensor,
    phi_mode: str,
    *,
    pt_transform: str = "linear",
    pt_asinh_scale: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """
    The heads' outputs (TrackGraphRegressorGNN.heads) in physical space, taken back from the
    graph's canonical frame when there is one. Shared by the loss, the metrics and the ONNX export
    (only ops the exporter knows):
      slot0    the pt slot: encoded q*pT ("pt" head) or q/p [1/GeV] ("qop" heads)
      qop      q/p (q/p heads only)
      ptq      q*pT [GeV]; from q/p as 1/(q/p cosh eta), so that Athena's p = |q*pT| cosh(eta) is
               exactly 1/|q/p|, whatever the eta error
      eta, phi (phi in (-pi, pi] with the frame or the anchors), phi_vec (sin phi, cos phi)
      qop_sigma  per-candidate sigma of q/p [1/GeV] (with an uncertainty head)
    """
    mirror = pred_dict.get("mirror_sign")
    rot = pred_dict.get("phi_rot")
    qop_head = "qop" in pred_dict
    slot0 = pred_dict["qop" if qop_head else "pt"] * target_scale_2[0] + target_center_2[0]
    if "eta_frame" in pred_dict:
        eta = pred_dict["eta_frame"]
    else:
        eta = pred_dict["eta"] * target_scale_2[1] + target_center_2[1]
    if mirror is not None:
        # the z mirror flips eta and the charge (the toroid field is the same on both sides)
        slot0 = mirror * slot0
        eta = mirror * eta
    out = {"slot0": slot0, "eta": eta}
    if qop_head:
        qop = torch.where(slot0 >= 0, slot0.clamp(min=QOP_MIN), slot0.clamp(max=-QOP_MIN))
        out["qop"] = slot0
        if "qop_log_sigma" in pred_dict:
            # sigma of q/p [1/GeV] (the mirror does not change it)
            out["qop_sigma"] = torch.exp(pred_dict["qop_log_sigma"]) * target_scale_2[0]
        out["ptq"] = 1.0 / (qop * _cosh(eta))
    else:
        out["ptq"] = decode_pt_target(slot0, mode=pt_transform, asinh_scale=pt_asinh_scale)
    if "phi_frame" in pred_dict or phi_mode != "sincos":
        phi = pred_dict["phi_frame"] if "phi_frame" in pred_dict else pred_dict["phi_raw"][..., 0]
        if rot is not None:
            phi = rot + phi
        if rot is not None or "phi_frame" in pred_dict:
            phi = wrapped_angle_diff(phi, torch.zeros_like(phi))
        out["phi"] = phi
        out["phi_vec"] = torch.stack([torch.sin(phi), torch.cos(phi)], dim=-1)
    else:
        raw = pred_dict["phi_raw"]  # (sin, cos)
        if rot is not None:
            s, c = raw[..., 0], raw[..., 1]
            cos_rot, sin_rot = torch.cos(rot), torch.sin(rot)
            raw = torch.stack([s * cos_rot + c * sin_rot, c * cos_rot - s * sin_rot], dim=-1)
        out["phi"] = angle_from_sincos(raw)
        out["phi_vec"] = F.normalize(raw, dim=-1)
    return out


def decode_prediction_to_metric(
    pred_dict: Dict[str, torch.Tensor],
    target_center_2: torch.Tensor,
    target_scale_2: torch.Tensor,
    phi_mode: str,
    *,
    pt_transform: str = "linear",
    pt_asinh_scale: float = 10.0,
) -> torch.Tensor:
    """(q*pT [GeV], eta, phi) per graph, [G, 3]."""
    out = physical_outputs(pred_dict, target_center_2, target_scale_2, phi_mode,
                           pt_transform=pt_transform, pt_asinh_scale=pt_asinh_scale)
    return torch.stack([out["ptq"], out["eta"], out["phi"]], dim=-1)


def decode_qop_sigma(pred_dict: Dict[str, torch.Tensor], target_scale_2: torch.Tensor) -> torch.Tensor:
    """Per-candidate sigma of q/p [1/GeV], [G] (models with an uncertainty head)."""
    return torch.exp(pred_dict["qop_log_sigma"]) * target_scale_2[0]


def compute_total_loss(
    pred_dict: Dict[str, torch.Tensor],
    y: torch.Tensor,
    target_center_2: torch.Tensor,
    target_scale_2: torch.Tensor,
    *,
    loss_type: str,
    phi_mode: str,
    phi_period: float,
    phi_vec_weight: float,
    target_weights: torch.Tensor,
    pt_transform: str = "linear",
    pt_asinh_scale: float = 10.0,
    low_pt_threshold: float = 100.0,
    low_pt_loss_weight: float = 2.0,
    low_pt_relative_loss_weight: float = 0.25,
    pt_relative_floor: float = 5.0,
    qop_uncertainty: str = "none",
    nll_beta: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    if y.ndim != 2 or y.shape[1] != 3:
        raise ValueError(f"y must have shape [B,3], got {tuple(y.shape)}")
    out = physical_outputs(pred_dict, target_center_2, target_scale_2, phi_mode,
                           pt_transform=pt_transform, pt_asinh_scale=pt_asinh_scale)
    qop_head = "qop" in pred_dict
    slot0_true = pt_slot_target(y, "qop" if qop_head else "ptq", pt_transform, pt_asinh_scale)

    # Per graph before reducing the batch: the standardised pt slot (encoded q*pT or q/p) ...
    residual = (out["slot0"] - slot0_true) / target_scale_2[0]
    extra = {}
    if "qop_log_sigma" in pred_dict:
        # ... with an uncertainty head, the negative log-likelihood of the residual with the
        # candidate's sigma (both in standardised q/p; sigma is the standard deviation for both
        # shapes), weighted by sigma^(2 beta) without gradient (beta-NLL: beta = 0 is the plain NLL,
        # which tends to give up on the hard candidates; beta = 1 weights them like a squared error)
        log_sigma = pred_dict["qop_log_sigma"]
        if qop_uncertainty == "gaussian":
            nll = 0.5 * residual * residual * torch.exp(-2.0 * log_sigma) + log_sigma
        elif qop_uncertainty == "laplace":
            nll = math.sqrt(2.0) * residual.abs() * torch.exp(-log_sigma) + log_sigma
        else:
            raise ValueError(f"the model has an uncertainty head but qop_uncertainty={qop_uncertainty!r}")
        pt_base_per_graph = nll * torch.exp(2.0 * float(nll_beta) * log_sigma).detach()
        extra["qop_cover68"] = (residual.abs() < torch.exp(log_sigma)).to(residual.dtype).mean().detach()
    else:
        pt_base_per_graph = component_regression_loss(residual, loss_type=loss_type)
    physical_pt = y[:, 0].abs()
    low_pt = (physical_pt < float(low_pt_threshold)).to(dtype=pt_base_per_graph.dtype)
    region_weight = 1.0 + (float(low_pt_loss_weight) - 1.0) * low_pt

    # ... plus, below the low-pT threshold, the relative error: of q*pT (floored), or of q/p
    # (minus the relative error of p, to first order)
    if qop_head:
        pt_rel_diff = (out["qop"] - slot0_true) / slot0_true.abs().clamp(min=1e-6)
    else:
        rel_denom = physical_pt.clamp(min=max(float(pt_relative_floor), 1e-6))
        pt_rel_diff = (out["ptq"] - y[:, 0]) / rel_denom
    pt_relative_per_graph = component_regression_loss(pt_rel_diff, loss_type=loss_type)
    pt_per_graph = (
        region_weight * pt_base_per_graph
        + low_pt * float(low_pt_relative_loss_weight) * pt_relative_per_graph
    )
    pt_loss = pt_per_graph.mean()
    pt_base_loss = pt_base_per_graph.mean()
    pt_relative_loss = pt_relative_per_graph.mean()

    eta_per_graph = component_regression_loss((out["eta"] - y[:, 1]) / target_scale_2[1], loss_type=loss_type)
    eta_loss = eta_per_graph.mean()

    if phi_mode == "sincos":
        phi_target = torch.stack([torch.sin(y[:, 2]), torch.cos(y[:, 2])], dim=-1)
        phi_loss_vec = component_regression_loss(out["phi_vec"] - phi_target, loss_type=loss_type)
        phi_per_graph = float(phi_vec_weight) * phi_loss_vec.mean(dim=-1)
        phi_loss = phi_per_graph.mean()
    elif phi_mode == "scalar":
        diff_phi = wrapped_angle_diff(out["phi"], y[:, 2], period=phi_period)
        phi_per_graph = component_regression_loss(diff_phi, loss_type=loss_type)
        phi_loss = phi_per_graph.mean()
    else:
        raise ValueError(f"Unsupported phi_mode={phi_mode}")

    total = target_weights[0] * pt_loss + target_weights[1] * eta_loss + target_weights[2] * phi_loss
    pieces = {
        "loss_pt": pt_loss.detach(),
        "loss_pt_base": pt_base_loss.detach(),
        "loss_pt_relative": pt_relative_loss.detach(),
        "low_pt": low_pt.mean().detach(),
        "loss_eta": eta_loss.detach(),
        "loss_phi": phi_loss.detach(),
        **extra,
    }
    return total, pieces


def infer_dims_from_subset(subset) -> Tuple[int, int, int]:
    sample = subset[0]
    xdim = int(sample["x"].shape[1])
    edim = int(sample["edge_attr"].shape[1])
    ydim = int(sample["y_track"].shape[0])
    return xdim, edim, ydim


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def quarantine_bad_batch(
    batch: Dict[str, Any],
    exc: Exception,
    *,
    where: str,
    quarantine_file: str,
    skip_bad_graphs: bool,
) -> bool:
    bid = _batch_id_string(batch)
    payload = {
        "graph_id": bid,
        "where": where,
        "rank": ddp_rank(),
        "pid": os.getpid(),
        "error": _jsonable_error(exc),
    }
    try:
        _append_line_atomic(quarantine_file, json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass

    print(f"[rank{ddp_rank()}] quarantined bad graph: {bid} @ {where}", flush=True)
    return bool(skip_bad_graphs)


def _format_rank_prefix() -> str:
    return f"[rank{ddp_rank()}]"


def fail_fast_bad_batch(batch: Dict[str, Any], exc: Exception, where: str) -> None:
    msg = (
        f"{_format_rank_prefix()} fatal batch error during {where}: {_batch_id_string(batch)}\n"
        f"{type(exc).__name__}: {exc}"
    )
    print(msg, flush=True)
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass
    raise RuntimeError(msg) from exc


# ----------------------------
# Automatic batch size, sparse validation
# ----------------------------

def should_validate(epoch: int, epochs: int, val_every: int, val_every_last: int) -> bool:
    """Validate at multiples of val_every, in the last val_every_last epochs, and at the final epoch."""
    return (epoch % max(1, int(val_every)) == 0
            or epoch > int(epochs) - int(val_every_last)
            or epoch >= int(epochs))


def _probe_step(model, batch, device, args, use_amp, amp_dtype):
    """One forward/backward of a collated batch (all heads), for the batch-size probe."""
    x = batch["x"].to(device, non_blocking=True)
    edge_index = batch["edge_index"].to(device, non_blocking=True)
    edge_attr = batch["edge_attr"].to(device, non_blocking=True)
    batch_index = batch["batch_index"].to(device, non_blocking=True)
    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
        out = model(x, edge_index, edge_attr, batch_index, int(batch["y_track"].shape[0]),
                    edge_dropout_p=args.edge_dropout)
    loss = sum(v.float().sum() for v in out.values() if torch.is_tensor(v) and v.requires_grad)
    loss.backward()
    model.zero_grad(set_to_none=True)


def choose_auto_batch_size(model, train_ds, device, args, use_amp, amp_dtype) -> Tuple[int, str]:
    """
    Fastest batch size (graphs per GPU step) among --auto-batch-candidates whose worst-case batch
    (the B largest graphs of a random pool) stays under --auto-batch-mem-frac of the GPU memory.
    Sizes within --auto-batch-tolerance of the best throughput count as equal and the smallest
    wins (more optimizer steps, less learning-rate extrapolation). Same rule as
    train_SegmentClassifier.py; the track graphs are tiny, so the GPU step time decides, not memory.
    """
    cands = sorted(set(int(c) for c in args.auto_batch_candidates))
    # at least --auto-batch-min-steps optimizer steps per epoch: the track graphs are so small that
    # the fastest batch can leave a short (tuning) training set with a handful of steps
    world = max(1, ddp_world_size())
    allowed = [B for B in cands if len(train_ds) / (B * world) >= float(args.auto_batch_min_steps)] or cands[:1]
    dropped = [B for B in cands if B not in allowed]
    cands = allowed
    if device.type != "cuda":
        return cands[0], "no CUDA device: smallest candidate"
    rng = np.random.default_rng(12345)
    n_pool = min(int(args.auto_batch_pool), len(train_ds))
    pool = [train_ds[int(i)] for i in rng.choice(len(train_ds), size=n_pool, replace=False)]
    by_size = sorted(range(n_pool), key=lambda i: -int(pool[i]["x"].shape[0]))
    total = torch.cuda.get_device_properties(device).total_memory
    budget = float(args.auto_batch_mem_frac) * total
    was_training = model.training
    model.train()
    results = []
    for B in cands:
        if B > n_pool:
            break
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            _probe_step(model, collate_graphs([pool[i] for i in by_size[:B]]), device, args, use_amp, amp_dtype)
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            batches = [collate_graphs([pool[int(i)] for i in rng.choice(n_pool, size=B, replace=False)])
                       for _ in range(7)]
            for b in batches[:2]:  # warm-up (kernel selection, allocator)
                _probe_step(model, b, device, args, use_amp, amp_dtype)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for b in batches[2:]:
                _probe_step(model, b, device, args, use_amp, amp_dtype)
            torch.cuda.synchronize(device)
            gps = 5 * B / max(time.perf_counter() - t0, 1e-9)
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            results.append((B, float("inf"), 0.0))
            break
        results.append((B, peak, gps))
        if peak > budget:
            break
    model.train(was_training)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    fits = [(B, peak, gps) for B, peak, gps in results if peak <= budget]
    table = " ".join(f"{B}:{gps:.0f}graphs/s,{peak / 2**30:.2f}GB" if np.isfinite(peak) else f"{B}:OOM"
                     for B, peak, gps in results)
    if not fits:
        return cands[0], f"nothing fits {args.auto_batch_mem_frac:.0%} of {total / 2**30:.1f} GB ({table})"
    best = max(gps for _, _, gps in fits)
    chosen = min(B for B, _, gps in fits if gps >= (1.0 - float(args.auto_batch_tolerance)) * best)
    note = f" | not tried (< {args.auto_batch_min_steps} steps/epoch): {dropped}" if dropped else ""
    return chosen, f"{table} | budget {budget / 2**30:.1f} GB{note}"


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-glob", required=True)
    ap.add_argument("--split-file", required=True)

    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-train-graphs", type=int, default=-1)
    ap.add_argument("--max-val-graphs", type=int, default=-1,
                    help="Validate on a fixed random subset of this many val graphs (-1 = all). The subset "
                         "depends on --val-subset-seed only, so every run sees the same graphs.")
    ap.add_argument("--val-subset-seed", type=int, default=12345)
    ap.add_argument("--val-every", type=int, default=1,
                    help="Validate every N epochs (always in the last --val-every-last epochs and at the "
                         "final epoch). Early-stop patience still counts epochs.")
    ap.add_argument("--val-every-last", type=int, default=0,
                    help="Validate every epoch in the last K epochs.")

    ap.add_argument("--layer-type", default="mpnn", choices=["mpnn", "edge_residual", "sage_residual", "gat_residual"])
    ap.add_argument("--gat-heads", type=int, default=4)
    ap.add_argument("--gat-edge-attn", action="store_true", default=False,
                    help="Use edge_attr through a normalized edge encoder in baseline GAT attention logits.")
    ap.add_argument("--no-gat-edge-attn", dest="gat_edge_attn", action="store_false")
    ap.add_argument(
        "--gatv2-edge-attn",
        action="store_true",
        default=True,
        help=(
            "Use nonlinear source-destination-edge GATv2 attention and edge-conditioned "
            "messages. This is the recommended/default GAT mode, matching the "
            "DisplacedVertex architecture."
        ),
    )
    ap.add_argument("--no-gatv2-edge-attn", dest="gatv2_edge_attn", action="store_false")
    ap.add_argument("--sage-aggr", default="mean", choices=["mean", "sum", "max"])
    ap.add_argument("--edgeconv-aggr", default="mean", choices=["mean", "sum", "max"])
    ap.add_argument("--graph-pool", default="meanmax", choices=["mean", "max", "meanmax"])

    ap.add_argument("--loss-type", default="smoothl1", choices=["smoothl1", "mse", "l1"])
    ap.add_argument("--target-scale", choices=["none", "standard", "robust", "minmax"], default="robust")
    ap.add_argument("--target-scale-eps", type=float, default=1e-6)
    ap.add_argument("--target-stats-max-events", type=int, default=-1)
    ap.add_argument("--pt-transform", choices=["linear", "asinh"], default="asinh",
                    help="Transform the signed pt-like target before centering/scaling; asinh compresses the high-pt tail.")
    ap.add_argument("--pt-asinh-scale", type=float, default=10.0,
                    help="GeV-like scale for asinh(pt/scale). Only used with --pt-transform=asinh.")
    ap.add_argument("--low-pt-threshold", type=float, default=100.0,
                    help="Physical |pt-like| threshold used for low-pt weighting and metrics.")
    ap.add_argument("--low-pt-loss-weight", type=float, default=2.0,
                    help="Multiplier on the base pt loss for truth |pt| below --low-pt-threshold.")
    ap.add_argument("--low-pt-relative-loss-weight", type=float, default=0.25,
                    help="Weight of an auxiliary relative pt loss, active only below the low-pt threshold.")
    ap.add_argument("--pt-relative-floor", type=float, default=5.0,
                    help="Denominator floor for the low-pt relative training loss.")
    ap.add_argument("--pt-mape-floor", type=float, default=1.0,
                    help="Denominator floor for reported pt MAPE/low-pt MAPE.")

    ap.add_argument("--phi-mode", default="sincos", choices=["sincos", "scalar"], help="Use sin/cos head for phi by default.")
    ap.add_argument("--phi-period", type=float, default=(2.0 * math.pi))
    ap.add_argument("--phi-vec-weight", type=float, default=1.0, help="Extra multiplier for the sin/cos phi loss.")
    ap.add_argument("--target-loss-weights", default="1.0,1.0,1.0", help="Weights for ptq, eta, phi losses.")

    ap.add_argument("--save", default="track_graph_regressor_v2.pt")
    ap.add_argument("--seed", type=int, default=12345)

    ap.add_argument("--time", action="store_true", default=True)
    ap.add_argument("--no-time", dest="time", action="store_false")
    ap.add_argument(
        "--cuda-sync-debug",
        action="store_true",
        default=False,
        help=(
            "Synchronize CUDA after H2D copies and forward passes to localize asynchronous "
            "CUDA errors. This is useful for debugging but reduces throughput and GPU utilization."
        ),
    )
    ap.add_argument(
        "--epoch-memory-cleanup",
        action="store_true",
        default=False,
        help=(
            "Run gc.collect() and torch.cuda.empty_cache() after each train/validation phase. "
            "Normally leave this off so the CUDA caching allocator can reuse memory."
        ),
    )

    ap.add_argument("--batch-size", default="16",
                    help="Graphs per GPU per optimizer step, or 'auto': probe --auto-batch-candidates on the "
                         "GPU and take the fastest that fits --auto-batch-mem-frac")
    ap.add_argument("--auto-batch-candidates", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    ap.add_argument("--auto-batch-mem-frac", type=float, default=0.7,
                    help="Worst-case batch must stay under this fraction of the GPU memory.")
    ap.add_argument("--auto-batch-tolerance", type=float, default=0.05,
                    help="Sizes within this fraction of the best throughput count as equal; the smallest wins.")
    ap.add_argument("--auto-batch-min-steps", type=int, default=100,
                    help="Only candidates leaving at least this many optimizer steps per epoch.")
    ap.add_argument("--auto-batch-pool", type=int, default=4096,
                    help="Random train graphs read for the probe; the worst case is the largest B of them.")
    ap.add_argument("--lr-batch-scaling", default="none", choices=["none", "sqrt", "linear"],
                    help="Scale --lr from --lr-ref-batch to the batch size used: lr*sqrt(B/ref) (Adam rule), "
                         "lr*B/ref, or unchanged. When not none, the EMA decay is also given at --lr-ref-batch "
                         "(decay^(B/ref) per step: a fixed horizon in graphs).")
    ap.add_argument("--lr-ref-batch", type=int, default=16,
                    help="Batch size at which --lr (and --ema-decay) are defined when --lr-batch-scaling is not none.")
    ap.add_argument("--lr-max", type=float, default=None,
                    help="Upper limit on the lr after --lr-batch-scaling. Default: no limit.")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--pin-memory", action="store_true", default=True)
    ap.add_argument("--prefetch-factor", type=int, default=2)
    ap.add_argument("--persistent-workers", dest="persistent_workers", action="store_true", default=True)
    ap.add_argument("--no-persistent-workers", dest="persistent_workers", action="store_false")
    ap.add_argument("--worker-start-method", type=str, default="spawn", choices=["fork", "forkserver", "spawn"])

    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16"])

    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default="track_graph_regressor")
    ap.add_argument("--wandb-name", default=None)
    ap.add_argument("--wandb-dir", default=None)
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    ap.add_argument("--wandb-key", default=None)

    ap.add_argument("--early-stop", dest="early_stop", action="store_true", default=True)
    ap.add_argument("--no-early-stop", dest="early_stop", action="store_false")
    ap.add_argument("--early-stop-patience", type=int, default=30)
    ap.add_argument("--early-stop-min-delta", type=float, default=0.0)
    ap.add_argument(
        "--early-stop-monitor",
        choices=["val_loss", "val_rmse_mean", "val_pt_mape", "val_pt_low_mape", "val_eta_mae", "val_phi_smape",
                 "val_qop_low_mape"],
        default="val_qop_low_mape",
    )

    ap.add_argument("--lr-schedule", choices=["plateau", "cosine"], default="plateau")
    ap.add_argument("--lr-plateau-factor", type=float, default=0.5)
    ap.add_argument("--lr-plateau-patience", type=int, default=5)
    ap.add_argument("--lr-plateau-min-lr", type=float, default=0.0)
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)

    ap.add_argument("--reload-best-half-patience", dest="reload_best_half_patience", action="store_true", default=False)

    ap.add_argument("--fourier", dest="fourier", action="store_true", default=True)
    ap.add_argument("--no-fourier", dest="fourier", action="store_false")
    ap.add_argument("--fourier-base", type=float, default=3.0)
    ap.add_argument("--fourier-min-exp", type=int, default=-6)
    ap.add_argument("--fourier-max-exp", type=int, default=6)

    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--no-decay-norm-bias", action="store_true", default=True)
    ap.add_argument("--decay-norm-bias", dest="no_decay_norm_bias", action="store_false")

    ap.add_argument("--edge-dropout", type=float, default=0.0)
    ap.add_argument("--feat-noise-std", type=float, default=0.0)
    ap.add_argument("--bending-features", dest="bending_features", action="store_true", default=True,
                    help="add the signed bending angles in the r-z plane to every edge (computed in the model)")
    ap.add_argument("--no-bending-features", dest="bending_features", action="store_false")
    ap.add_argument("--bending-scale", type=float, default=100.0,
                    help="bending angles enter as asinh(scale * angle), scale in 1/rad")
    ap.add_argument("--front-node", choices=list(FRONT_NODE_MODES), default="both",
                    help="mark the seed's front segment (the first node of every graph, where the target is "
                         "defined): flag = node input flag, readout = its embedding next to the pooled one")
    ap.add_argument("--pt-head", choices=list(PT_HEADS), default="qop_linear",
                    help="pt slot: ptq = q*pT from the pooled graph (encoded by --pt-transform); qop = q/p from "
                         "the pooled graph; qop_linear = q/p linear in the bending angles of the edges, with "
                         "learned coefficients (needs no --bending-features). The q/p heads train on q/p and "
                         "give q*pT = 1/(q/p cosh eta)")
    ap.add_argument("--canonical-frame", choices=list(CANONICAL_FRAMES), default="octant_mirror",
                    help="turn every graph into the frame of its front segment's toroid octant (octant: rotation "
                         "by k pi/4; octant_mirror: also z -> -z with the charge flipped), with the cosine edge "
                         "features replaced by float32 angles and the node encoder in float32")
    ap.add_argument("--reflect-augment", type=float, default=0.5,
                    help="training augmentation: probability to reflect a graph in phi (y -> -y, target phi -> -phi), "
                         "a symmetry of the toroid; 0 = off")
    ap.add_argument("--qop-uncertainty", choices=list(QOP_UNCERTAINTIES), default="gaussian",
                    help="q/p heads: also predict the per-candidate sigma of q/p and train q/p on the negative "
                         "log-likelihood (gaussian or laplace) instead of --loss-type; exported as the extra "
                         "ONNX output prediction_sigma [1/GeV]")
    ap.add_argument("--nll-beta", type=float, default=0.0,
                    help="beta-NLL weight sigma^(2 beta): 0 = plain NLL, 1 = like a squared error")
    ap.add_argument("--anchored-angles", dest="anchored_angles", action="store_true", default=True,
                    help="predict eta and phi as residuals on the front segment's direction eta and position phi")
    ap.add_argument("--no-anchored-angles", dest="anchored_angles", action="store_false")
    ap.add_argument("--anchor-eta-scale", type=float, default=0.01, help="eta residual = scale * head output")
    ap.add_argument("--anchor-phi-scale", type=float, default=0.05, help="phi residual = scale * head output [rad]")

    ap.add_argument("--ema", action="store_true", default=True)
    ap.add_argument("--no-ema", dest="ema", action="store_false")
    ap.add_argument("--ema-decay", type=float, default=0.999)

    ap.add_argument("--run-id", default=None)
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--resume", dest="resume", action="store_true", default=False)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--skip-bad-graphs", action="store_true", default=True)
    ap.add_argument("--no-skip-bad-graphs", dest="skip_bad_graphs", action="store_false")
    ap.add_argument("--bad-graphs-file", default="bad_graphs.jsonl")
    ap.add_argument("--h5-index-retries", type=int, default=5)
    ap.add_argument("--h5-index-retry-sleep", type=float, default=0.5)
    ap.add_argument("--h5-open-retries", type=int, default=8)
    ap.add_argument("--h5-open-retry-sleep", type=float, default=0.5)
    ap.add_argument("--h5-read-retries", type=int, default=5)
    ap.add_argument("--h5-read-retry-sleep", type=float, default=0.2)
    ap.add_argument("--h5-max-open-files-per-worker", type=int, default=8)
    ap.add_argument("--h5-close-after-read", action="store_true", default=False)
    ap.add_argument("--h5-swmr", action="store_true", default=False)
    ap.add_argument("--worker-open-jitter-s", type=float, default=0.0)
    ap.add_argument("--code-version", default=None)

    args = ap.parse_args()

    if args.gat_edge_attn and args.gatv2_edge_attn:
        raise SystemExit(
            "--gat-edge-attn and --gatv2-edge-attn select different GAT attention modes; "
            "choose at most one."
        )
    if args.gat_edge_attn and args.layer_type != "gat_residual":
        raise SystemExit("--gat-edge-attn requires --layer-type gat_residual")
    if args.layer_type != "gat_residual":
        # Attention-mode flags are irrelevant for the other architecture families.
        # Keep checkpoint metadata unambiguous instead of recording the GATv2 default.
        args.gat_edge_attn = False
        args.gatv2_edge_attn = False

    args.batch_size_mode = "auto" if str(args.batch_size).lower() == "auto" else "fixed"
    if args.batch_size_mode == "fixed":
        try:
            args.batch_size = int(args.batch_size)
        except ValueError:
            raise SystemExit(f"--batch-size must be an integer or 'auto', got {args.batch_size!r}")
        if args.batch_size < 1:
            raise SystemExit(f"--batch-size must be >= 1, got {args.batch_size}")
    else:
        args.batch_size = None  # chosen after the model is built
        if min(args.auto_batch_candidates) < 1:
            raise SystemExit("--auto-batch-candidates must be >= 1.")
    if args.lr_ref_batch < 1:
        raise SystemExit("--lr-ref-batch must be >= 1.")
    if args.val_every < 1 or args.val_every_last < 0:
        raise SystemExit("--val-every must be >= 1 and --val-every-last >= 0.")
    if args.val_every > 1 and args.lr_schedule == "plateau":
        print(f"[warn] --val-every {args.val_every} with --lr-schedule plateau: the plateau scheduler only "
              f"steps on validated epochs, so its patience is in validations.", flush=True)
    if args.lr_max is not None and args.lr_max <= 0:
        raise SystemExit("--lr-max must be > 0.")
    args.lr_base = float(args.lr)
    args.ema_decay_base = float(args.ema_decay)

    try:
        faulthandler.enable(all_threads=True)
        faulthandler.register(signal.SIGBUS, all_threads=True, chain=True)
    except Exception:
        pass

    _install_termination_signal_handlers()

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_num_interop_threads(int(os.environ.get("TORCH_INTEROP_THREADS", "1")))

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    try:
        mp.set_start_method(args.worker_start_method, force=True)
    except RuntimeError:
        pass
    ctx = mp.get_context(args.worker_start_method)
    os.environ["TRACKGRAPH_H5_WORKER_OPEN_JITTER_S"] = str(float(args.worker_open_jitter_s))

    ddp_setup()

    if ddp_is_main():
        print(
            f"[final-dl] num_workers={args.num_workers} pin_memory={args.pin_memory} "
            f"persistent_workers={args.persistent_workers} prefetch_factor={args.prefetch_factor}",
            flush=True,
        )
        print(
            f"[h5] HDF5_USE_FILE_LOCKING={os.environ.get('HDF5_USE_FILE_LOCKING')} "
            f"open_retries={args.h5_open_retries} read_retries={args.h5_read_retries} "
            f"max_open_files_per_worker={args.h5_max_open_files_per_worker} "
            f"close_after_read={args.h5_close_after_read} swmr={args.h5_swmr} "
            f"worker_open_jitter_s={args.worker_open_jitter_s}",
            flush=True,
        )

    seed_all(args.seed + 1000 * ddp_rank())

    run_id = args.run_id
    if ddp_is_main() and run_id is None:
        run_id = time.strftime("%Y%m%d-%H%M%S")
    if ddp_is_initialized():
        obj = [run_id]
        dist.broadcast_object_list(obj, src=0)
        run_id = obj[0]

    paths = sorted(glob.glob(args.data_glob))
    if not paths:
        raise SystemExit(f"No H5 files matched: {args.data_glob}")

    index_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with timed_section("dataset_index", device=index_device, enabled=args.time) as tt:
        ds = _register_runtime_dataset(make_track_graph_dataset(
            paths,
            h5_index_retries=args.h5_index_retries,
            h5_index_retry_sleep=args.h5_index_retry_sleep,
            h5_open_retries=args.h5_open_retries,
            h5_open_retry_sleep=args.h5_open_retry_sleep,
            h5_read_retries=args.h5_read_retries,
            h5_read_retry_sleep=args.h5_read_retry_sleep,
            h5_max_open_files_per_worker=args.h5_max_open_files_per_worker,
            h5_close_after_read=args.h5_close_after_read,
            h5_swmr=args.h5_swmr,
            bad_graphs_file=args.bad_graphs_file,
        ))
    if ddp_is_main() and args.time:
        print(f"[time] dataset indexing: {tt['seconds']:.3f}s (rank0)")

    split = np.load(args.split_file, allow_pickle=True)
    train_idx = split["train_idx"].astype(np.int64)
    val_idx = split["val_idx"].astype(np.int64)

    _validate_split_compatibility(split, current_paths=paths, ds=ds)

    n = len(ds)
    if train_idx.size == 0 or val_idx.size == 0:
        raise RuntimeError(f"Split file has empty train/val: train={train_idx.size} val={val_idx.size}")
    if train_idx.min() < 0 or train_idx.max() >= n or val_idx.min() < 0 or val_idx.max() >= n:
        raise RuntimeError("Split indices out of range for current dataset.")

    if args.max_train_graphs > 0:
        train_idx = train_idx[:args.max_train_graphs]
    if 0 < args.max_val_graphs < val_idx.size:
        # a fixed random subset (its own seed, not --seed): the same graphs for every run, so runs with
        # different seeds or hyperparameters are compared on identical validation events
        rng = np.random.default_rng(int(args.val_subset_seed))
        val_idx = np.sort(rng.choice(val_idx, size=int(args.max_val_graphs), replace=False))

    # numpy indices: a list of millions of Python ints would be pickled to every spawned worker
    train_ds = torch.utils.data.Subset(ds, train_idx)
    val_ds = torch.utils.data.Subset(ds, val_idx)

    # Feature names and target of the data (packed parts); None for legacy H5 files, whose
    # features are the v1 set. Stored in the checkpoint: export_TrackGraph_onnx.py writes them
    # to the ONNX metadata that TrackGraphRegressorTool uses to pick its input features.
    x_feature_names = getattr(ds, "x_feature_names", None)
    edge_attr_feature_names = getattr(ds, "edge_attr_feature_names", None)
    target_definition = getattr(ds, "target", None) or "legacy"

    train_sampler = DistributedSampler(
        train_ds, num_replicas=ddp_world_size(), rank=ddp_rank(), shuffle=True, drop_last=True,
        seed=int(args.seed),  # the data order follows --seed (DistributedSampler's default is 0)
    ) if ddp_is_initialized() else None
    val_sampler = DistributedSampler(
        val_ds, num_replicas=ddp_world_size(), rank=ddp_rank(), shuffle=False, drop_last=False
    ) if ddp_is_initialized() else None

    device = (
        torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        if torch.cuda.is_available() and "LOCAL_RANK" in os.environ
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    if ddp_is_main():
        print(f"[i] ddp world_size={ddp_world_size()} device={device}")
        print(f"[i] graphs: train={len(train_ds)} val={len(val_ds)} total={len(ds)} split={args.split_file}")

    xdim, edim, ydim = infer_dims_from_subset(train_ds)
    ds._close_files()
    gc.collect()
    if ydim != 3:
        raise RuntimeError(f"Expected y_track dim=3, got {ydim}")
    if x_feature_names is not None and len(x_feature_names) != xdim:
        raise RuntimeError(f"x has {xdim} features but the files name {len(x_feature_names)}: {x_feature_names}")
    if edge_attr_feature_names is not None and len(edge_attr_feature_names) != edim:
        raise RuntimeError(
            f"edge_attr has {edim} features but the files name {len(edge_attr_feature_names)}: "
            f"{edge_attr_feature_names}"
        )
    if args.pt_head == "ptq" and args.qop_uncertainty != "none":
        if ddp_is_main():
            print(f"[i] --qop-uncertainty {args.qop_uncertainty} needs a q/p head: off for --pt-head ptq")
        args.qop_uncertainty = "none"
    needs_geometry = (args.bending_features or args.pt_head == "qop_linear" or args.canonical_frame != "none"
                      or args.anchored_angles or args.reflect_augment > 0)
    pos_cols, dir_cols = geometry_columns(x_feature_names) if needs_geometry else ([0, 1, 2], [3, 4, 5])
    sector_col = sector_column(x_feature_names) if args.canonical_frame != "none" else -1
    reflect_sector_col, reflect_edge_cols = -1, []
    if args.reflect_augment > 0:
        edge_names_known = list(edge_attr_feature_names or LEGACY_EDGE_FEATURE_NAMES)
        unknown = [n for n in edge_names_known if n not in EDGE_FRAME_RULES]
        if unknown:
            raise ValueError(f"--reflect-augment: unknown parity of the edge features {unknown}")
        reflect_sector_col = sector_column(x_feature_names)
        reflect_edge_cols = [i for i, n in enumerate(edge_names_known) if n in EDGE_REFLECT_ODD]
    if ddp_is_main():
        print(f"[i] derived inputs: bending_features={args.bending_features} (scale {args.bending_scale}/rad) "
              f"front_node={args.front_node} canonical_frame={args.canonical_frame}")
        print(f"[i] heads: pt_head={args.pt_head} anchored_angles={args.anchored_angles} "
              f"(scales eta {args.anchor_eta_scale}, phi {args.anchor_phi_scale} rad); "
              f"reflect_augment={args.reflect_augment} qop_uncertainty={args.qop_uncertainty} "
              f"(nll_beta {args.nll_beta})")
        print(f"[i] xdim={xdim} edim={edim} ydim={ydim}")
        print(f"[i] target={target_definition} edge features={edge_attr_feature_names or 'v1 (legacy H5)'}")

    model = TrackGraphRegressorGNN(
        xdim=xdim,
        edim=edim,
        hdim=args.hidden_dim,
        n_layers=args.layers,
        dropout=args.dropout,
        layer_type=args.layer_type,
        gat_heads=args.gat_heads,
        gat_edge_attn=args.gat_edge_attn,
        gatv2_edge_attn=args.gatv2_edge_attn,
        sage_aggr=args.sage_aggr,
        edgeconv_aggr=args.edgeconv_aggr,
        use_fourier=args.fourier,
        fourier_base=args.fourier_base,
        fourier_min_exp=args.fourier_min_exp,
        fourier_max_exp=args.fourier_max_exp,
        graph_pool=args.graph_pool,
        phi_mode=args.phi_mode,
        bending_features=args.bending_features,
        bending_scale=args.bending_scale,
        front_node=args.front_node,
        pos_cols=pos_cols,
        dir_cols=dir_cols,
        pt_head=args.pt_head,
        canonical_frame=args.canonical_frame,
        anchored_angles=args.anchored_angles,
        anchor_eta_scale=args.anchor_eta_scale,
        anchor_phi_scale=args.anchor_phi_scale,
        sector_col=sector_col,
        edge_feature_names=edge_attr_feature_names,
        qop_uncertainty=args.qop_uncertainty,
    ).to(device)

    # ---- batch size (auto: probe this architecture on this GPU), then lr and EMA ----
    if args.batch_size_mode == "auto":
        auto_note = None
        resume_path = _build_save_path(args, run_id)
        if args.resume and os.path.exists(resume_path):
            # a resumed run keeps the batch size it started with (scheduler and EMA depend on it)
            prev = torch.load(resume_path, map_location="cpu", weights_only=False)
            if prev.get("batch_size"):
                args.batch_size = int(prev["batch_size"])
                auto_note = f"from checkpoint {resume_path}"
            del prev
        if args.batch_size is None:
            probe_amp = bool(args.amp and device.type == "cuda")
            probe_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
            args.batch_size, auto_note = choose_auto_batch_size(model, train_ds, device, args, probe_amp, probe_dtype)
        if ddp_is_initialized():
            t = torch.tensor([args.batch_size], device=device, dtype=torch.long)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            args.batch_size = int(t.item())
        if ddp_is_main():
            print(f"[auto-batch] batch_size={args.batch_size} ({auto_note})", flush=True)
    lr_factor = {"none": 1.0, "sqrt": math.sqrt(args.batch_size / args.lr_ref_batch),
                 "linear": args.batch_size / args.lr_ref_batch}[args.lr_batch_scaling]
    args.lr = args.lr_base * lr_factor
    lr_capped = args.lr_max is not None and args.lr > float(args.lr_max)
    if lr_capped:
        args.lr = float(args.lr_max)
    if args.lr_batch_scaling != "none":
        # EMA decay given at --lr-ref-batch: same horizon in graphs whatever the batch size
        args.ema_decay = args.ema_decay_base ** (args.batch_size / args.lr_ref_batch)
    if ddp_is_main():
        print(f"[i] batch_size_per_gpu={args.batch_size} effective_global_batch={args.batch_size * ddp_world_size()} "
              f"lr={args.lr:.6g} (base {args.lr_base:.6g} x {lr_factor:.3f}, {args.lr_batch_scaling} from "
              f"{args.lr_ref_batch}{', capped at --lr-max' if lr_capped else ''}) ema_decay={args.ema_decay:.6f}",
              flush=True)

    if ddp_is_initialized():
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )

    raw_model = model.module if hasattr(model, "module") else model
    if args.no_decay_norm_bias:
        decay, no_decay = [], []
        for n, p in raw_model.named_parameters():
            if not p.requires_grad:
                continue
            if n.endswith(".bias") or ("norm" in n.lower()) or ("layernorm" in n.lower()):
                no_decay.append(p)
            else:
                decay.append(p)
        param_groups = [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
    else:
        param_groups = [{"params": raw_model.parameters(), "weight_decay": args.weight_decay}]

    try:
        opt = torch.optim.AdamW(param_groups, lr=args.lr, fused=True)
    except TypeError:
        opt = torch.optim.AdamW(param_groups, lr=args.lr)

    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    target_center_2, target_scale_2 = estimate_target_transform(
        train_ds,
        device=device,
        mode=args.target_scale,
        max_events=args.target_stats_max_events,
        eps=args.target_scale_eps,
        pt_transform=args.pt_transform,
        pt_asinh_scale=args.pt_asinh_scale,
        pt_head=args.pt_head,
    )
    ds._close_files()

    target_weights = torch.tensor(parse_three_floats(args.target_loss_weights), device=device, dtype=torch.float32)

    if ddp_is_main():
        print(f"[i] target_scale_mode={args.target_scale}", flush=True)
        print(f"[i] pt_transform={args.pt_transform} pt_asinh_scale={args.pt_asinh_scale}", flush=True)
        slot0_name = "encoded_pt" if args.pt_head == "ptq" else "q/p [1/GeV]"
        print(f"[i] target_center_linear={target_center_2.detach().cpu().numpy()}  # [{slot0_name}, eta]", flush=True)
        print(f"[i] target_scale_linear ={target_scale_2.detach().cpu().numpy()}  # [{slot0_name}, eta]", flush=True)
        print(f"[i] low_pt: threshold={args.low_pt_threshold} loss_weight={args.low_pt_loss_weight} "
              f"relative_weight={args.low_pt_relative_loss_weight} relative_floor={args.pt_relative_floor} "
              f"mape_floor={args.pt_mape_floor}", flush=True)
        print(f"[i] phi_mode={args.phi_mode} phi_period={args.phi_period}", flush=True)
        print(f"[i] target_loss_weights={target_weights.detach().cpu().tolist()}", flush=True)

    loader_kwargs = {
        "collate_fn": collate_graphs,
        "num_workers": int(args.num_workers),
        "pin_memory": args.pin_memory,
    }
    if args.num_workers > 0:
        loader_kwargs.update(
            multiprocessing_context=ctx,
            persistent_workers=args.persistent_workers,
            prefetch_factor=args.prefetch_factor,
            worker_init_fn=h5_worker_init_fn,
        )

    train_loader = _register_runtime_dataloader(DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        **loader_kwargs,
    ))
    val_loader = _register_runtime_dataloader(DataLoader(
        val_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        sampler=val_sampler,
        **loader_kwargs,
    ))

    if ddp_is_initialized():
        if len(train_loader) == 0:
            raise RuntimeError(
                f"DDP training has 0 batches per rank (train_ds={len(train_ds)} world_size={ddp_world_size()})."
            )
        if len(val_loader) == 0:
            raise RuntimeError(
                f"DDP validation has 0 batches per rank (val_ds={len(val_ds)} world_size={ddp_world_size()})."
            )

    steps_per_epoch = len(train_loader)
    scheduler = build_scheduler(opt, args, steps_per_epoch=steps_per_epoch)

    ema = EMA.create(model, decay=args.ema_decay) if args.ema else None

    wandb_run = None
    wandb_enabled = bool(args.wandb and ddp_is_main() and args.wandb_mode != "disabled")
    if wandb_enabled:
        if args.wandb_key is not None:
            os.environ["WANDB_API_KEY"] = args.wandb_key
        os.environ["WANDB_MODE"] = args.wandb_mode
        cfg = {
            **vars(args),
            "target_center_linear": target_center_2.detach().cpu().tolist(),
            "target_scale_linear": target_scale_2.detach().cpu().tolist(),
            "target_labels": ["pt_like", "eta", "phi"],
            "comparison_metrics": ["pt_low_mape", "eta_mae", "phi_smape"],
            "xdim": xdim,
            "edim": edim,
            "x_feature_names": x_feature_names,
            "edge_attr_feature_names": edge_attr_feature_names,
            "target_definition": target_definition,
        }
        try:
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_name,
                dir=args.wandb_dir,
                config=cfg,
            )
        except Exception as e:
            print(f"[wandb] init failed ({type(e).__name__}: {e}). Falling back to offline.")
            os.environ["WANDB_MODE"] = "offline"
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_name,
                dir=args.wandb_dir,
                config=cfg,
            )

    save_path = _build_save_path(args, run_id)
    if ddp_is_main():
        print(f"[i] checkpoint path: {save_path}")

    best_monitor: Optional[float] = None
    bad_epochs: int = 0
    best_ckpt_epoch: Optional[int] = None
    start_epoch: int = 1

    if ddp_is_main() and args.resume:
        start_epoch, best_monitor, bad_epochs, best_ckpt_epoch, resumed = _try_resume_from_checkpoint(
            ckpt_path=save_path,
            model=model,
            opt=opt,
            scheduler=scheduler,
            scaler=scaler,
            ema=ema,
            device=device,
        )
        if resumed:
            print(
                f"[resume] Resumed from {save_path}: start_epoch={start_epoch} "
                f"best_monitor={best_monitor} bad_epochs={bad_epochs} best_ckpt_epoch={best_ckpt_epoch}",
                flush=True,
            )
        else:
            print(f"[resume] No checkpoint found at {save_path}; starting fresh.", flush=True)

    if ddp_is_initialized():
        payload = [int(start_epoch), best_monitor, int(bad_epochs), (int(best_ckpt_epoch) if best_ckpt_epoch is not None else -1)]
        dist.broadcast_object_list(payload, src=0)
        start_epoch = int(payload[0])
        best_monitor = payload[1]
        bad_epochs = int(payload[2])
        best_ckpt_epoch = (int(payload[3]) if int(payload[3]) >= 0 else None)

    half_pat = max(1, args.early_stop_patience // 2) if (args.early_stop and args.reload_best_half_patience) else 0
    reloaded_this_plateau = False

    for epoch in range(int(start_epoch), args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        train_loss = torch.tensor(0.0, device=device)
        train_steps = torch.tensor(0.0, device=device)
        train_graphs = torch.tensor(0.0, device=device, dtype=torch.float64)
        train_loss_parts = torch.zeros(3, device=device, dtype=torch.float64)
        train_abs_err = torch.zeros(3, device=device, dtype=torch.float64)
        train_sq_err = torch.zeros(3, device=device, dtype=torch.float64)
        train_pt_mape_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
        train_pt_low_mape_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
        train_low_pt_count = torch.tensor(0.0, device=device, dtype=torch.float64)
        train_phi_smape_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
        train_qop_low_mape_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
        train_q_flip_sum = torch.tensor(0.0, device=device, dtype=torch.float64)

        with timed_section("train_epoch_total", device, enabled=args.time):
            for batch in train_loader:
                try:
                    validate_graph_batch(batch, where="train/cpu")
                    batch = move_batch_to_device(batch, device)
                    x = batch["x"]
                    edge_index = batch["edge_index"]
                    edge_attr = batch["edge_attr"]
                    batch_index = batch["batch_index"]
                    y = batch["y_track"].float()
                    if args.cuda_sync_debug and device.type == "cuda":
                        torch.cuda.synchronize(device)
                except Exception as e:
                    if quarantine_bad_batch(batch, e, where="train/load_or_h2d", quarantine_file=args.bad_graphs_file, skip_bad_graphs=args.skip_bad_graphs):
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        continue
                    fail_fast_bad_batch(batch, e, where="train/load_or_h2d")

                if args.reflect_augment > 0.0 and model.training:
                    x, edge_attr, y = reflect_augment(
                        x, edge_attr, y, edge_index, batch_index, prob=args.reflect_augment, pos_cols=pos_cols,
                        dir_cols=dir_cols, sector_col=reflect_sector_col, odd_edge_cols=reflect_edge_cols)
                if args.feat_noise_std > 0.0 and model.training:
                    x = x + args.feat_noise_std * torch.randn_like(x)

                batch_id = _batch_id_string(batch)
                if not torch.isfinite(x).all():
                    e = RuntimeError(f"Non-finite x after augmentation for {batch_id}")
                    if quarantine_bad_batch(batch, e, where="train/post_aug", quarantine_file=args.bad_graphs_file, skip_bad_graphs=args.skip_bad_graphs):
                        continue
                    raise e

                opt.zero_grad(set_to_none=True)
                try:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                        pred_dict = model(
                            x, edge_index, edge_attr, batch_index, int(y.shape[0]),
                            edge_dropout_p=args.edge_dropout,
                        )
                        loss, pieces = compute_total_loss(
                            pred_dict,
                            y,
                            target_center_2,
                            target_scale_2,
                            loss_type=args.loss_type,
                            phi_mode=args.phi_mode,
                            phi_period=args.phi_period,
                            phi_vec_weight=args.phi_vec_weight,
                            target_weights=target_weights,
                            pt_transform=args.pt_transform,
                            pt_asinh_scale=args.pt_asinh_scale,
                            low_pt_threshold=args.low_pt_threshold,
                            low_pt_loss_weight=args.low_pt_loss_weight,
                            low_pt_relative_loss_weight=args.low_pt_relative_loss_weight,
                            pt_relative_floor=args.pt_relative_floor,
                            qop_uncertainty=args.qop_uncertainty,
                            nll_beta=args.nll_beta,
                        )

                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss for {batch_id}")
                    if args.cuda_sync_debug and device.type == "cuda":
                        torch.cuda.synchronize(device)
                except Exception as e:
                    if quarantine_bad_batch(batch, e, where="train/forward", quarantine_file=args.bad_graphs_file, skip_bad_graphs=args.skip_bad_graphs):
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        continue
                    fail_fast_bad_batch(batch, e, where="train/forward")

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    opt.step()

                if ema is not None:
                    ema.update(model)
                if args.lr_schedule == "cosine":
                    scheduler.step()

                batch_graphs = float(y.shape[0])
                train_loss += loss.detach() * batch_graphs
                train_steps += 1.0
                train_graphs += batch_graphs
                train_loss_parts += (
                    torch.stack([pieces["loss_pt"], pieces["loss_eta"], pieces["loss_phi"]]).to(torch.float64)
                    * batch_graphs
                )

                pred_metric = decode_prediction_to_metric(
                    pred_dict, target_center_2, target_scale_2, args.phi_mode,
                    pt_transform=args.pt_transform, pt_asinh_scale=args.pt_asinh_scale,
                )
                metric_parts = compute_metric_components(
                    pred_metric, y, args.phi_period,
                    low_pt_threshold=args.low_pt_threshold, pt_mape_floor=args.pt_mape_floor,
                )
                train_abs_err += metric_parts["abs_err"]
                train_sq_err += metric_parts["sq_err"]
                train_pt_mape_sum += metric_parts["pt_mape"]
                train_pt_low_mape_sum += metric_parts["pt_low_mape_sum"]
                train_low_pt_count += metric_parts["low_pt_count"]
                train_phi_smape_sum += metric_parts["phi_smape"]
                train_qop_low_mape_sum += metric_parts["qop_low_mape_sum"]
                train_q_flip_sum += metric_parts["q_flip"]

                del x, edge_index, edge_attr, batch_index, y, pred_dict, loss, pieces, pred_metric, metric_parts

        if args.epoch_memory_cleanup:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        ddp_all_reduce_sum(train_loss)
        ddp_all_reduce_sum(train_steps)
        ddp_all_reduce_sum(train_graphs)
        ddp_all_reduce_sum(train_loss_parts)
        ddp_all_reduce_sum(train_abs_err)
        ddp_all_reduce_sum(train_sq_err)
        ddp_all_reduce_sum(train_pt_mape_sum)
        ddp_all_reduce_sum(train_pt_low_mape_sum)
        ddp_all_reduce_sum(train_low_pt_count)
        ddp_all_reduce_sum(train_phi_smape_sum)
        ddp_all_reduce_sum(train_qop_low_mape_sum)
        ddp_all_reduce_sum(train_q_flip_sum)

        train_loss_mean = (train_loss / torch.clamp(train_graphs, min=1.0)).item()
        train_loss_parts_mean = (train_loss_parts / torch.clamp(train_graphs, min=1.0)).cpu().numpy()
        train_mae = (train_abs_err / torch.clamp(train_graphs, min=1.0)).cpu().numpy()
        train_rmse = torch.sqrt(train_sq_err / torch.clamp(train_graphs, min=1.0)).cpu().numpy()
        train_pt_mape = (train_pt_mape_sum / torch.clamp(train_graphs, min=1.0)).item()
        train_low_pt_n = int(round(train_low_pt_count.item()))
        train_pt_low_mape = (train_pt_low_mape_sum / train_low_pt_count).item() if train_low_pt_n > 0 else float("nan")
        train_phi_smape = (train_phi_smape_sum / torch.clamp(train_graphs, min=1.0)).item()
        train_qop_low_mape = (train_qop_low_mape_sum / train_low_pt_count).item() if train_low_pt_n > 0 else float("nan")
        train_q_flip = 100.0 * (train_q_flip_sum / torch.clamp(train_graphs, min=1.0)).item()
        train_rmse_mean = float(np.mean(train_rmse))

        if not should_validate(epoch, args.epochs, args.val_every, args.val_every_last):
            # sparse validation: no val line (the tuner's parser needs "| val loss="), patience counts epochs
            if ddp_is_main():
                print(f"[epoch {epoch:03d}] train loss={train_loss_mean:.5f} "
                      f"pt_low_mape={train_pt_low_mape:.2f}% qop_low_mape={train_qop_low_mape:.2f}% "
                      f"eta_mae={train_mae[1]:.5f} | no validation (--val-every {args.val_every}) | "
                      f"lr={opt.param_groups[0]['lr']:.3e}", flush=True)
                if args.early_stop:
                    bad_epochs += 1
            continue

        model.eval()
        val_loss = torch.tensor(0.0, device=device)
        val_steps = torch.tensor(0.0, device=device)
        val_graphs = torch.tensor(0.0, device=device, dtype=torch.float64)
        val_loss_parts = torch.zeros(3, device=device, dtype=torch.float64)
        val_abs_err = torch.zeros(3, device=device, dtype=torch.float64)
        val_sq_err = torch.zeros(3, device=device, dtype=torch.float64)
        val_pt_mape_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
        val_pt_low_mape_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
        val_low_pt_count = torch.tensor(0.0, device=device, dtype=torch.float64)
        val_phi_smape_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
        val_qop_low_mape_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
        val_q_flip_sum = torch.tensor(0.0, device=device, dtype=torch.float64)
        val_cover_sum = torch.tensor(0.0, device=device, dtype=torch.float64)

        eval_ctx = ema.apply_to(model) if ema is not None else nullcontext()
        with eval_ctx:
            with torch.no_grad():
                for batch in val_loader:
                    try:
                        validate_graph_batch(batch, where="val/cpu")
                        batch = move_batch_to_device(batch, device)
                        x = batch["x"]
                        edge_index = batch["edge_index"]
                        edge_attr = batch["edge_attr"]
                        batch_index = batch["batch_index"]
                        y = batch["y_track"].float()
                        if args.cuda_sync_debug and device.type == "cuda":
                            torch.cuda.synchronize(device)
                    except Exception as e:
                        if quarantine_bad_batch(batch, e, where="val/load_or_h2d", quarantine_file=args.bad_graphs_file, skip_bad_graphs=args.skip_bad_graphs):
                            continue
                        fail_fast_bad_batch(batch, e, where="val/load_or_h2d")

                    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                        pred_dict = model(
                            x, edge_index, edge_attr, batch_index, int(y.shape[0]),
                            edge_dropout_p=0.0,
                        )
                        loss, pieces = compute_total_loss(
                            pred_dict,
                            y,
                            target_center_2,
                            target_scale_2,
                            loss_type=args.loss_type,
                            phi_mode=args.phi_mode,
                            phi_period=args.phi_period,
                            phi_vec_weight=args.phi_vec_weight,
                            target_weights=target_weights,
                            pt_transform=args.pt_transform,
                            pt_asinh_scale=args.pt_asinh_scale,
                            low_pt_threshold=args.low_pt_threshold,
                            low_pt_loss_weight=args.low_pt_loss_weight,
                            low_pt_relative_loss_weight=args.low_pt_relative_loss_weight,
                            pt_relative_floor=args.pt_relative_floor,
                            qop_uncertainty=args.qop_uncertainty,
                            nll_beta=args.nll_beta,
                        )

                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite val loss for {_batch_id_string(batch)}")
                    if args.cuda_sync_debug and device.type == "cuda":
                        torch.cuda.synchronize(device)

                    pred_metric = decode_prediction_to_metric(
                        pred_dict, target_center_2, target_scale_2, args.phi_mode,
                        pt_transform=args.pt_transform, pt_asinh_scale=args.pt_asinh_scale,
                    )
                    metric_parts = compute_metric_components(
                        pred_metric, y, args.phi_period,
                        low_pt_threshold=args.low_pt_threshold, pt_mape_floor=args.pt_mape_floor,
                    )

                    batch_graphs = float(y.shape[0])
                    val_loss += loss.detach() * batch_graphs
                    val_steps += 1.0
                    val_graphs += batch_graphs
                    val_loss_parts += (
                        torch.stack([pieces["loss_pt"], pieces["loss_eta"], pieces["loss_phi"]]).to(torch.float64)
                        * batch_graphs
                    )
                    val_abs_err += metric_parts["abs_err"]
                    val_sq_err += metric_parts["sq_err"]
                    val_pt_mape_sum += metric_parts["pt_mape"]
                    val_pt_low_mape_sum += metric_parts["pt_low_mape_sum"]
                    val_low_pt_count += metric_parts["low_pt_count"]
                    val_phi_smape_sum += metric_parts["phi_smape"]
                    val_qop_low_mape_sum += metric_parts["qop_low_mape_sum"]
                    val_q_flip_sum += metric_parts["q_flip"]
                    if "qop_cover68" in pieces:
                        val_cover_sum += pieces["qop_cover68"].to(torch.float64) * float(y.shape[0])

                    del x, edge_index, edge_attr, batch_index, y, pred_dict, loss, pieces, pred_metric, metric_parts

        if args.epoch_memory_cleanup:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        ddp_all_reduce_sum(val_loss)
        ddp_all_reduce_sum(val_steps)
        ddp_all_reduce_sum(val_graphs)
        ddp_all_reduce_sum(val_loss_parts)
        ddp_all_reduce_sum(val_abs_err)
        ddp_all_reduce_sum(val_sq_err)
        ddp_all_reduce_sum(val_pt_mape_sum)
        ddp_all_reduce_sum(val_pt_low_mape_sum)
        ddp_all_reduce_sum(val_low_pt_count)
        ddp_all_reduce_sum(val_phi_smape_sum)
        ddp_all_reduce_sum(val_qop_low_mape_sum)
        ddp_all_reduce_sum(val_q_flip_sum)
        ddp_all_reduce_sum(val_cover_sum)

        val_loss_mean = (val_loss / torch.clamp(val_graphs, min=1.0)).item()
        val_loss_parts_mean = (val_loss_parts / torch.clamp(val_graphs, min=1.0)).cpu().numpy()
        val_mae = (val_abs_err / torch.clamp(val_graphs, min=1.0)).cpu().numpy()
        val_rmse = torch.sqrt(val_sq_err / torch.clamp(val_graphs, min=1.0)).cpu().numpy()
        val_pt_mape = (val_pt_mape_sum / torch.clamp(val_graphs, min=1.0)).item()
        val_low_pt_n = int(round(val_low_pt_count.item()))
        val_pt_low_mape = (val_pt_low_mape_sum / val_low_pt_count).item() if val_low_pt_n > 0 else float("nan")
        val_phi_smape = (val_phi_smape_sum / torch.clamp(val_graphs, min=1.0)).item()
        val_qop_low_mape = (val_qop_low_mape_sum / val_low_pt_count).item() if val_low_pt_n > 0 else float("nan")
        val_q_flip = 100.0 * (val_q_flip_sum / torch.clamp(val_graphs, min=1.0)).item()
        # calibration of the uncertainty head: fraction of candidates within 1 sigma (68.3% if right;
        # 75.7% for laplace, whose sigma is also the standard deviation)
        val_sigma_cov68 = (100.0 * (val_cover_sum / torch.clamp(val_graphs, min=1.0)).item()
                           if args.qop_uncertainty != "none" else float("nan"))
        val_rmse_mean = float(np.mean(val_rmse))

        if args.lr_schedule == "plateau":
            scheduler.step(val_loss_mean)
        current_lr = opt.param_groups[0]["lr"]

        monitor_values = {
            "val_loss": val_loss_mean,
            "val_rmse_mean": val_rmse_mean,
            "val_pt_mape": val_pt_mape,
            "val_pt_low_mape": val_pt_low_mape,
            "val_eta_mae": float(val_mae[1]),
            "val_phi_smape": val_phi_smape,
            "val_qop_low_mape": val_qop_low_mape,
        }
        monitor_val = float(monitor_values[args.early_stop_monitor])
        improved = math.isfinite(monitor_val) and (best_monitor is None or monitor_val < best_monitor - args.early_stop_min_delta)

        if ddp_is_main():
            print(
                f"[epoch {epoch:03d}] "
                f"train loss={train_loss_mean:.5f} parts=({train_loss_parts_mean[0]:.5f},{train_loss_parts_mean[1]:.5f},{train_loss_parts_mean[2]:.5f}) "
                f"pt_mape={train_pt_mape:.2f}% pt_low_mape={train_pt_low_mape:.2f}% low_pt_n={train_low_pt_n} "
                f"eta_mae={train_mae[1]:.5f} eta_rmse={train_rmse[1]:.5f} phi_smape={train_phi_smape:.2f}% "
                f"rmse_mean={train_rmse_mean:.4f} qop_low_mape={train_qop_low_mape:.2f}% q_flip={train_q_flip:.2f}% | "
                f"val loss={val_loss_mean:.5f} parts=({val_loss_parts_mean[0]:.5f},{val_loss_parts_mean[1]:.5f},{val_loss_parts_mean[2]:.5f}) "
                f"pt_mape={val_pt_mape:.2f}% pt_low_mape={val_pt_low_mape:.2f}% low_pt_n={val_low_pt_n} "
                f"eta_mae={val_mae[1]:.5f} eta_rmse={val_rmse[1]:.5f} phi_smape={val_phi_smape:.2f}% "
                f"rmse_mean={val_rmse_mean:.4f} qop_low_mape={val_qop_low_mape:.2f}% q_flip={val_q_flip:.2f}% sigma_cov68={val_sigma_cov68:.1f}% | "
                f"lr={current_lr:.3e} | "
                f"{args.early_stop_monitor}={monitor_val:.6f} {'(best)' if improved else ''}"
            )

        if wandb_run is not None and ddp_is_main():
            wandb.log(
                {
                    "epoch": epoch,
                    "train/loss": train_loss_mean,
                    "train/loss_ptq": float(train_loss_parts_mean[0]),
                    "train/loss_eta": float(train_loss_parts_mean[1]),
                    "train/loss_phi": float(train_loss_parts_mean[2]),
                    "train/mae_ptq": float(train_mae[0]),
                    "train/mae_eta": float(train_mae[1]),
                    "train/mae_phi": float(train_mae[2]),
                    "train/ptq_mape": float(train_pt_mape),
                    "train/ptq_low_mape": float(train_pt_low_mape),
                    "train/low_pt_n": int(train_low_pt_n),
                    "train/phi_smape": float(train_phi_smape),
                    "train/rmse_ptq": float(train_rmse[0]),
                    "train/rmse_eta": float(train_rmse[1]),
                    "train/rmse_phi": float(train_rmse[2]),
                    "train/rmse_mean": train_rmse_mean,
                    "val/loss": val_loss_mean,
                    "val/loss_ptq": float(val_loss_parts_mean[0]),
                    "val/loss_eta": float(val_loss_parts_mean[1]),
                    "val/loss_phi": float(val_loss_parts_mean[2]),
                    "val/mae_ptq": float(val_mae[0]),
                    "val/mae_eta": float(val_mae[1]),
                    "val/mae_phi": float(val_mae[2]),
                    "val/ptq_mape": float(val_pt_mape),
                    "val/ptq_low_mape": float(val_pt_low_mape),
                    "val/qop_low_mape": float(val_qop_low_mape),
                    "val/q_flip": float(val_q_flip),
                    "val/sigma_cov68": float(val_sigma_cov68),
                    "val/low_pt_n": int(val_low_pt_n),
                    "val/phi_smape": float(val_phi_smape),
                    "val/rmse_ptq": float(val_rmse[0]),
                    "val/rmse_eta": float(val_rmse[1]),
                    "val/rmse_phi": float(val_rmse[2]),
                    "val/rmse_mean": val_rmse_mean,
                    "lr": current_lr,
                    args.early_stop_monitor: monitor_val,
                },
                step=epoch,
            )

        if ddp_is_main() and improved:
            best_monitor = monitor_val
            best_ckpt_epoch = epoch
            save_ctx = ema.apply_to(model) if ema is not None else nullcontext()
            _ensure_parent_dir(str(save_path))
            with save_ctx:
                raw_model = model.module if hasattr(model, "module") else model
                ckpt_obj = {
                    "model_state": raw_model.state_dict(),
                    "xdim": xdim,
                    "edim": edim,
                    "ydim": 3,
                    "x_feature_names": x_feature_names,
                    "edge_attr_feature_names": edge_attr_feature_names,
                    "target_definition": target_definition,
                    "bending_features": bool(args.bending_features),
                    "bending_scale": float(args.bending_scale),
                    "front_node": str(args.front_node),
                    "pos_cols": list(pos_cols),
                    "dir_cols": list(dir_cols),
                    "pt_head": str(args.pt_head),
                    "canonical_frame": str(args.canonical_frame),
                    "anchored_angles": bool(args.anchored_angles),
                    "anchor_eta_scale": float(args.anchor_eta_scale),
                    "anchor_phi_scale": float(args.anchor_phi_scale),
                    "sector_col": int(sector_col),
                    "reflect_augment": float(args.reflect_augment),
                    "qop_uncertainty": str(args.qop_uncertainty),
                    "nll_beta": float(args.nll_beta),
                    "val_sigma_cov68": val_sigma_cov68,
                    "hidden_dim": args.hidden_dim,
                    "layers": args.layers,
                    "dropout": args.dropout,
                    "layer_type": args.layer_type,
                    "gat_heads": args.gat_heads,
                    "gat_edge_attn": args.gat_edge_attn,
                    "gatv2_edge_attn": args.gatv2_edge_attn,
                    "sage_aggr": args.sage_aggr,
                    "edgeconv_aggr": args.edgeconv_aggr,
                    "graph_pool": args.graph_pool,
                    "batch_size": int(args.batch_size),
                    "batch_size_mode": str(args.batch_size_mode),
                    "lr_base": float(args.lr_base),
                    "lr_batch_scaling": str(args.lr_batch_scaling),
                    "lr_ref_batch": int(args.lr_ref_batch),
                    "loss_type": args.loss_type,
                    "fourier": args.fourier,
                    "fourier_base": args.fourier_base,
                    "fourier_min_exp": args.fourier_min_exp,
                    "fourier_max_exp": args.fourier_max_exp,
                    "target_scale_mode": args.target_scale,
                    "target_scale_eps": args.target_scale_eps,
                    "target_center_linear": target_center_2.detach().cpu(),
                    "target_scale_linear": target_scale_2.detach().cpu(),
                    "pt_transform": args.pt_transform,
                    "pt_asinh_scale": args.pt_asinh_scale,
                    "low_pt_threshold": args.low_pt_threshold,
                    "low_pt_loss_weight": args.low_pt_loss_weight,
                    "low_pt_relative_loss_weight": args.low_pt_relative_loss_weight,
                    "pt_relative_floor": args.pt_relative_floor,
                    "pt_mape_floor": args.pt_mape_floor,
                    "val_pt_mape": val_pt_mape,
                    "val_pt_low_mape": val_pt_low_mape,
                    "val_qop_low_mape": val_qop_low_mape,
                    "val_q_flip": val_q_flip,
                    "val_low_pt_n": val_low_pt_n,
                    "val_eta_mae": float(val_mae[1]),
                    "val_eta_rmse": float(val_rmse[1]),
                    "val_phi_smape": val_phi_smape,
                    "phi_mode": args.phi_mode,
                    "phi_period": args.phi_period,
                    "target_loss_weights": target_weights.detach().cpu(),
                    "best_monitor": best_monitor,
                    "early_stop_monitor": args.early_stop_monitor,
                    "best_ckpt_epoch": best_ckpt_epoch,
                    "run_id": run_id,
                    "weight_decay": args.weight_decay,
                    "edge_dropout": args.edge_dropout,
                    "feat_noise_std": args.feat_noise_std,
                    "ema": bool(ema is not None),
                    "ema_decay": args.ema_decay,
                    "lr_schedule": args.lr_schedule,
                    "warmup_epochs": args.warmup_epochs,
                    "min_lr_ratio": args.min_lr_ratio,
                    "code_version": args.code_version,
                    "epoch": int(epoch),
                    "bad_epochs": int(bad_epochs),
                    "optimizer_state": opt.state_dict(),
                    "scheduler_state": (scheduler.state_dict() if scheduler is not None else None),
                    "scaler_state": (scaler.state_dict() if (scaler is not None and scaler.is_enabled()) else None),
                    "ema_shadow": (ema.shadow if ema is not None else None),
                }
                _torch_save_atomic_with_retries(ckpt_obj, save_path, retries=6, base_sleep_s=1.0)

            print(
                f"  [*] saved best checkpoint to {save_path} "
                f"({args.early_stop_monitor}={best_monitor:.6f}, epoch={epoch})"
            )
            reloaded_this_plateau = False

        stop_now = False
        reload_now = False

        if args.early_stop and ddp_is_main():
            if improved:
                bad_epochs = 0
                reloaded_this_plateau = False
            else:
                bad_epochs += 1

            if args.reload_best_half_patience and (half_pat > 0) and (bad_epochs >= half_pat) and (not reloaded_this_plateau):
                if os.path.exists(save_path):
                    reload_now = True
                    reloaded_this_plateau = True
                    print(
                        f"[reload-best] No improvement for {bad_epochs} epochs (half_pat={half_pat}). "
                        f"Reloading best checkpoint (epoch={best_ckpt_epoch}) and resetting lr -> {args.lr:.3e}."
                    )
                else:
                    print(f"[reload-best] Wanted to reload at half_pat={half_pat}, but {save_path} not found.")

            if bad_epochs >= args.early_stop_patience:
                stop_now = True
                print(f"[early-stop] Triggered at epoch {epoch} (monitor={args.early_stop_monitor}).")

        reload_t = torch.tensor([1 if reload_now else 0], device=device, dtype=torch.int32)
        if ddp_is_initialized():
            dist.broadcast(reload_t, src=0)
        reload_now_all = bool(reload_t.item())

        if reload_now_all:
            ddp_barrier()
            load_best_checkpoint_into_model(model, save_path, device)
            reset_optimizer_lr(opt, args.lr)
            scheduler = build_scheduler(opt, args, steps_per_epoch=len(train_loader))
            if ema is not None:
                ema = EMA.create(model, decay=args.ema_decay)
            if scaler.is_enabled():
                scaler = torch.amp.GradScaler("cuda", enabled=True)
            if args.early_stop:
                bad_epochs = 0
            ddp_barrier()

        stop_t = torch.tensor([1 if stop_now else 0], device=device, dtype=torch.int32)
        if ddp_is_initialized():
            dist.broadcast(stop_t, src=0)
        if bool(stop_t.item()):
            break

    if wandb_run is not None and ddp_is_main():
        wandb.finish(quiet=True)


if __name__ == "__main__":
    _exit_code = 0
    try:
        main()
    except _GracefulTermination as e:
        _exit_code = 128 + int(e.signum)
        try:
            rank = ddp_rank()
        except Exception:
            rank = 0
        print(f"[shutdown] rank={rank} received signal {e.signum}; cleaning DataLoader workers and DDP.", flush=True)
    except KeyboardInterrupt:
        # Fallback for an interrupt that arrives before our handlers are installed.
        _exit_code = 128 + int(signal.SIGINT)
        print("[shutdown] KeyboardInterrupt; cleaning DataLoader workers and DDP.", flush=True)
    finally:
        # Ordering matters: pin-memory threads/workers can still own multiprocessing
        # queues/semaphores.  Stop them before destroying the NCCL process group.
        _cleanup_runtime_resources()
        ddp_cleanup()

    if _exit_code:
        raise SystemExit(_exit_code)
