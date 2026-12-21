#!/usr/bin/env python3
"""
Export a TrackGraph regressor checkpoint to a *batched*, metric-space ONNX model
for Athena (MuonML::TrackGraphRegressorTool, used by MuonR4::MlMsTrackSeeder).

ONNX contract ("trackgraph_batched_v1")
--------------------------------------
inputs
  x          float32 [N, 10]   node features, in the order of the x_feature_names metadata
                               (the edge classifier's: pos_m(3), dir(3), bucket_chamberIndex,
                               bucket_layers, bucket_sector, bucket_segments)
  edge_index int64   [2, E]    directed edges (row 0 = source, row 1 = destination),
                               node indices into x; edges never cross graphs
  edge_attr  float32 [E, 7]    edge features named by the edge_attr_feature_names metadata:
                               v2 (models trained on the TrackCandidateDumperAlg dumps, the
                               edge classifier's own features): deltaR_m, meanR_deltaPhi_m,
                               deltaPositionZ_m, distance_m, cos_opening_angle,
                               min_abs_cos_dir_displacement, same_sector;
                               v1 (models trained on the legacy H5 files): dpos_m(3), distance_m,
                               cos_opening_angle, same_chamber, same_sector
  batch      int64   [N]       graph index of every node (0 .. G-1)
  graphs     int64   [G]       0 .. G-1; only its length is used (it fixes G, so that
                               graphs without nodes are not silently dropped)
output
  prediction float32 [G, 3]    (q*pT [GeV], eta, phi) per graph, q = -1 for mu-; at the seed's
                               front segment (target_definition "ms") or at the production
                               vertex ("vertex", "legacy")
  prediction_sigma float32 [G] only for models with an uncertainty head (--qop-uncertainty):
                               the per-candidate sigma of q/p [1/GeV]. TrackGraphRegressorTool
                               asks for "prediction" by name, so the extra output changes nothing
                               there until it is read.

The feature names and the target come from the checkpoint (train_TrackGraph.py records them
from the packed parts); checkpoints of legacy H5 files have none and get the v1 names.
TrackGraphRegressorTool reads x_feature_names / edge_attr_feature_names to hand the model the
matching features, so they must describe what the model was trained on. For an "ms" model keep
MlMsTrackSeeder.RegressorMomentumLoss at 0 (its default): the prediction is already the momentum in
the spectrometer.

Message passing on a disjoint union of graphs is exactly per-graph message passing,
and the pooling below is per graph, so one batched call gives the same predictions
as one call per graph (checked on synthetic graphs and, with --check-data, on real graphs of a
packed part).

Derived inputs and heads (train_TrackGraph.py --bending-features, --front-node, --canonical-frame,
--pt-head, --anchored-angles) are computed inside the model from x, edge_index and batch, so they
are part of the ONNX graph and the contract above is unchanged. The front node is the first node
of every graph: TrackGraphBuilder appends the nodes of a graph contiguously and in seed order, so
it is the seed's front segment. A q/p head (--pt-head qop, qop_linear) still outputs q*pT, as
1/(q/p cosh eta): MlMsTrackSeeder's p = |q*pT| cosh(eta) then gives back exactly the predicted q/p.

Example
-------
python export_TrackGraph_onnx.py \
  --checkpoint tuning_track_graph_gatv2_mu200_lowpt/ckpts/track_graph_regressor_v2_refit_top01_from_t0084.pt \
  --output onnx_track_regressor/trackgraph_gatv2_mu200_lowpt_top01.onnx \
  --check-data /eos/atlas/atlascerngroupdisk/det-muon/muonSW/data_ml/track_graphs_mu200/TrackGraphDump_DiMuon_Pt10to100_MU200_part1.packed
"""

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

NODE_FEATURE_NAMES = [
    "segmentPositionX_m", "segmentPositionY_m", "segmentPositionZ_m",
    "segmentDirectionX", "segmentDirectionY", "segmentDirectionZ",
    "bucket_chamberIndex", "bucket_layers", "bucket_sector", "bucket_segments",
]
# edge features of checkpoints without names (trained on the legacy H5 files)
V1_EDGE_FEATURE_NAMES = [
    "deltaPositionX_m", "deltaPositionY_m", "deltaPositionZ_m",
    "distance_m", "cos_opening_angle", "same_chamber", "same_sector",
]
V2_EDGE_FEATURE_NAMES = [
    "deltaR_m", "meanR_deltaPhi_m", "deltaPositionZ_m", "distance_m", "cos_opening_angle",
    "min_abs_cos_dir_displacement", "same_sector",
]
INPUT_NAMES = ["x", "edge_index", "edge_attr", "batch", "graphs"]
OUTPUT_NAMES = ["prediction"]
SIGMA_OUTPUT = "prediction_sigma"


def output_names(model):
    return OUTPUT_NAMES + ([SIGMA_OUTPUT] if getattr(model, "qop_uncertainty", "none") != "none" else [])
CONTRACT = "trackgraph_batched_v1"
# ScatterElements(reduction="max"), used by the GAT segment softmax, needs opset 18.
OPSET = 18


def load_trainer(path: Path):
    # wandb is only needed for training
    if "wandb" not in sys.modules:
        try:
            import wandb  # noqa: F401
        except ImportError:
            sys.modules["wandb"] = types.SimpleNamespace()
    spec = importlib.util.spec_from_file_location("trackgraph_trainer_for_export", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def feature_names_from_checkpoint(ckpt):
    """(x_feature_names, edge_attr_feature_names, target_definition) of the training data."""
    x_names = ckpt.get("x_feature_names") or NODE_FEATURE_NAMES
    edge_names = ckpt.get("edge_attr_feature_names")
    if not edge_names:
        edge_names = V1_EDGE_FEATURE_NAMES
        print("[export] the checkpoint names no edge features (trained on legacy H5 files): writing the v1 names")
    target = str(ckpt.get("target_definition") or "legacy")
    if len(x_names) != int(ckpt["xdim"]) or len(edge_names) != int(ckpt["edim"]):
        raise ValueError(f"feature names ({len(x_names)} node, {len(edge_names)} edge) do not match the model "
                         f"(xdim={ckpt['xdim']}, edim={ckpt['edim']})")
    if target == "ms":
        print("[export] target 'ms' (truth at the seed's front segment): keep MlMsTrackSeeder.RegressorMomentumLoss = 0")
    return list(x_names), list(edge_names), target


def build_model(trainer, ckpt):
    kwargs = dict(
        xdim=int(ckpt["xdim"]),
        edim=int(ckpt["edim"]),
        hdim=int(ckpt["hidden_dim"]),
        n_layers=int(ckpt["layers"]),
        dropout=float(ckpt["dropout"]),
        layer_type=str(ckpt["layer_type"]),
        gat_heads=int(ckpt["gat_heads"]),
        sage_aggr=str(ckpt["sage_aggr"]),
        edgeconv_aggr=str(ckpt["edgeconv_aggr"]),
        use_fourier=bool(ckpt["fourier"]),
        fourier_base=float(ckpt["fourier_base"]),
        fourier_min_exp=int(ckpt["fourier_min_exp"]),
        fourier_max_exp=int(ckpt["fourier_max_exp"]),
        graph_pool=str(ckpt["graph_pool"]),
        phi_mode=str(ckpt["phi_mode"]),
    )
    # GAT attention flavour (absent in older checkpoints = trainer defaults)
    if "gat_edge_attn" in ckpt:
        kwargs["gat_edge_attn"] = bool(ckpt["gat_edge_attn"])
    if "gatv2_edge_attn" in ckpt:
        kwargs["gatv2_edge_attn"] = bool(ckpt["gatv2_edge_attn"])
    # derived inputs and heads computed inside the model (absent in older checkpoints = off, q*pT head)
    for key in ("bending_features", "bending_scale", "front_node", "pos_cols", "dir_cols", "pt_head",
                "canonical_frame", "anchored_angles", "anchor_eta_scale", "anchor_phi_scale", "sector_col",
                "qop_uncertainty"):
        if key in ckpt:
            kwargs[key] = ckpt[key]
    kwargs["edge_feature_names"] = ckpt.get("edge_attr_feature_names") or None
    model = trainer.TrackGraphRegressorGNN(**kwargs)
    # model_state is saved with the EMA weights applied (train_TrackGraph.py, best checkpoint)
    model.load_state_dict(ckpt["model_state"], strict=True)
    return model.eval()


class BatchedMetricWrapper(nn.Module):
    """
    Batched TrackGraphRegressorGNN forward + decode to (q*pT [GeV], eta, phi). The inputs, the heads
    and the decoding are the trainer's own (prepare_inputs, heads, decode_prediction_to_metric);
    message passing and pooling are written here with the graph count from the `graphs` input.
    """

    def __init__(self, base, center, scale, phi_mode, pt_transform, pt_asinh_scale, decode, decode_sigma=None):
        super().__init__()
        self.decode_sigma = decode_sigma
        self.with_sigma = getattr(base, "qop_uncertainty", "none") != "none"
        if base.layer_type not in ("mpnn", "gat_residual"):
            raise NotImplementedError(f"layer_type={base.layer_type!r} is not exportable here")
        self.base = base
        self.decode = decode
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32).reshape(2).clone())
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32).reshape(2).clone())
        self.phi_mode = str(phi_mode)
        self.pt_transform = str(pt_transform).lower()
        self.pt_asinh_scale = max(float(pt_asinh_scale), 1e-6)
        if self.pt_transform not in ("linear", "asinh"):
            raise NotImplementedError(f"pt_transform={pt_transform!r}")

    @staticmethod
    def _mpnn_layer(layer, h, edge_index, edge_attr):
        # Same as EdgeMPNNLayer.forward without the Python E == 0 branches: with zero edges
        # the scatter adds nothing, exactly as the trainer's explicit empty-edge path.
        src, dst = edge_index[0], edge_index[1]
        messages = layer.edge_mlp(torch.cat([h[src], h[dst], edge_attr], dim=1))
        index = dst.unsqueeze(1).expand(-1, h.size(1))
        agg = torch.zeros_like(h).scatter_add(0, index, messages.to(h.dtype))
        return layer.norm(h + layer.node_mlp(torch.cat([h, agg], dim=1)))

    def _pool(self, h, batch, graphs, first=None):
        member = batch.unsqueeze(1) == graphs.unsqueeze(0)          # [N, G]
        weight = member.to(h.dtype)
        counts = weight.sum(dim=0).clamp(min=1.0)                   # [G]
        mean = (weight.transpose(0, 1) @ h) / counts.unsqueeze(1)    # [G, H]
        pooled = self._pool_mode(h, member, mean)
        if self.base.front_readout:
            # the front node's embedding, from the same first-node rule as the trainer
            pooled = torch.cat([pooled, self.base.front_embedding(h, batch, first, torch.zeros_like(mean))], dim=1)
        return pooled

    def _pool_mode(self, h, member, mean):
        if self.base.graph_pool == "mean":
            return mean
        masked = torch.where(member.unsqueeze(2), h.unsqueeze(1),
                             torch.tensor(float("-inf"), dtype=h.dtype))  # [N, G, H]
        hmax = masked.amax(dim=0)
        hmax = torch.where(torch.isfinite(hmax), hmax, torch.zeros_like(hmax))
        if self.base.graph_pool == "max":
            return hmax
        if self.base.graph_pool == "meanmax":
            return torch.cat([mean, hmax], dim=1)
        raise ValueError(f"graph_pool={self.base.graph_pool!r}")

    def forward(self, x, edge_index, edge_attr, batch, graphs):
        base = self.base
        template_g = graphs.to(torch.float32) * 0.0                 # zeros [G]
        # canonical frame, Fourier encoding, front-node flag, bending and anchors, exactly as in training
        ctx = base.prepare_inputs(x, edge_index, edge_attr, batch, template_g)
        h = base.encode_nodes(ctx["x"])
        edge_attr = ctx["edge_attr"]
        for layer in base.layers:
            if base.layer_type == "mpnn":
                h = self._mpnn_layer(layer, h, edge_index, edge_attr)
            else:
                h = layer(h, edge_index, edge_attr=edge_attr if base._uses_edge_attr else None)
        g = self._pool(h, batch, graphs, ctx["first"])
        out = base.heads(h, g, ctx, edge_index, batch, template_g)
        prediction = self.decode(out, self.center, self.scale, self.phi_mode,
                                 pt_transform=self.pt_transform, pt_asinh_scale=self.pt_asinh_scale)
        if self.with_sigma:
            return prediction, self.decode_sigma(out, self.scale)
        return prediction


def edge_feature_columns(pos, d, bucket, ei, edge_names, rng):
    """Edge features by name, with the definitions of SegmentEdgeClassifierTool (v1 and v2)."""
    src, dst = ei[0], ei[1]
    dpos = pos[dst] - pos[src]
    dist = np.linalg.norm(dpos, axis=1)
    r = np.linalg.norm(pos[:, :2], axis=1)
    phi = np.arctan2(pos[:, 1], pos[:, 0])
    dphi = np.remainder(phi[dst] - phi[src] + np.pi, 2 * np.pi) - np.pi
    unit = dpos / np.maximum(dist, 1e-9)[:, None]
    collinearity = np.where(dist > 1e-9, np.minimum(np.abs(np.sum(d[src] * unit, axis=1)),
                                                    np.abs(np.sum(d[dst] * unit, axis=1))), 0.0)
    columns = {
        "deltaPositionX_m": dpos[:, 0], "deltaPositionY_m": dpos[:, 1], "deltaPositionZ_m": dpos[:, 2],
        "distance_m": dist,
        "cos_opening_angle": np.sum(d[src] * d[dst], axis=1),
        "same_chamber": (bucket[src, 0] == bucket[dst, 0]).astype(np.float32),
        "same_sector": (bucket[src, 2] == bucket[dst, 2]).astype(np.float32),
        "deltaR_m": r[dst] - r[src],
        "meanR_deltaPhi_m": 0.5 * (r[src] + r[dst]) * dphi,
        "min_abs_cos_dir_displacement": collinearity,
    }
    out = [columns[n] if n in columns else rng.normal(size=len(src)) for n in edge_names]
    return np.stack(out, axis=1).astype(np.float32).reshape(len(src), len(edge_names))


def synthetic_graph(rng, n_nodes, edge_names, complete=True):
    """Muon-like toy graph with the node/edge feature definitions of the Athena builder."""
    pos = rng.uniform(-10.0, 10.0, size=(n_nodes, 3)).astype(np.float32)
    d = rng.normal(size=(n_nodes, 3)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    bucket = np.stack([rng.integers(0, 17, n_nodes), rng.integers(3, 9, n_nodes),
                       rng.integers(1, 17, n_nodes), rng.integers(1, 5, n_nodes)], axis=1).astype(np.float32)
    x = np.concatenate([pos, d, bucket], axis=1)
    src, dst = [], []
    if complete:
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i != j:
                    src.append(i)
                    dst.append(j)
    ei = np.asarray([src, dst], dtype=np.int64).reshape(2, -1)
    ea = edge_feature_columns(pos, d, bucket, ei, edge_names, rng)
    return x, ei, ea


def load_part_graphs(path, x_names, edge_names, max_graphs=600):
    """The first graphs of a packed part (TrackGraph_converter.py), checked against the model's features."""
    import trackgraph_data
    meta = trackgraph_data.read_meta(path)
    file_x = trackgraph_data.feature_names(meta, "x_feature_names")
    file_e = trackgraph_data.feature_names(meta, "edge_attr_feature_names")
    if file_x != list(x_names) or file_e != list(edge_names):
        raise ValueError(f"{path} has features x={file_x}, edge={file_e}; the model has x={x_names}, edge={edge_names}")
    part = trackgraph_data.open_part(path)
    return [trackgraph_data.read_graph(part, i)[:3] for i in range(min(int(meta["n_graphs"]), int(max_graphs)))]


def concat_graphs(graphs):
    xs, eis, eas, batch = [], [], [], []
    offset = 0
    for gi, (x, ei, ea) in enumerate(graphs):
        xs.append(x)
        eis.append(ei + offset)
        eas.append(ea)
        batch.append(np.full(x.shape[0], gi, dtype=np.int64))
        offset += x.shape[0]
    return (np.concatenate(xs).astype(np.float32),
            np.concatenate(eis, axis=1).astype(np.int64),
            np.concatenate(eas).astype(np.float32),
            np.concatenate(batch),
            np.arange(len(graphs), dtype=np.int64))


def to_torch(args):
    return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in args)


def reference(trainer, model, ckpt, x, ei, ea, batch, n_graphs):
    """The trainer's model + decode: prediction [G, 3], and sigma [G] or None."""
    out = model(x, ei, ea, batch, n_graphs)
    scale = torch.as_tensor(ckpt["target_scale_linear"], dtype=torch.float32).reshape(2)
    prediction = trainer.decode_prediction_to_metric(
        out,
        torch.as_tensor(ckpt["target_center_linear"], dtype=torch.float32).reshape(2),
        scale,
        str(ckpt["phi_mode"]),
        pt_transform=str(ckpt.get("pt_transform", "linear")),
        pt_asinh_scale=float(ckpt.get("pt_asinh_scale", 10.0)),
    )
    return prediction, (trainer.decode_qop_sigma(out, scale) if "qop_log_sigma" in out else None)


def _split(outputs):
    """(prediction, sigma or None) from a wrapper/session result."""
    if isinstance(outputs, (tuple, list)):
        return outputs[0], (outputs[1] if len(outputs) > 1 else None)
    return outputs, None


def check(trainer, model, wrapper, ckpt, onnx_path, edge_names, real_graphs=None, n_batches=5, seed=12345):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4  # explicit: ORT then does not try to pin threads (fails in containers)
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    devs = {"wrapper vs trainer model+decode": [], "ONNX Runtime vs wrapper": [], "batched vs one graph per call": []}
    names = output_names(model)
    batches = []
    for b in range(n_batches):
        sizes = list(rng.integers(1, 9, size=int(rng.integers(1, 40))))
        graphs = [synthetic_graph(rng, int(n), edge_names, complete=bool(n > 1 and rng.random() > 0.1))
                  for n in sizes]
        if b == 0:
            graphs.append(synthetic_graph(rng, 3, edge_names, complete=False))  # graph without edges
        batches.append(graphs)
    if real_graphs:
        batches += [real_graphs[i:i + 200] for i in range(0, len(real_graphs), 200)]
    for graphs in batches:
        arrays = concat_graphs(graphs)
        tx = to_torch(arrays)
        with torch.inference_mode():
            wrapped, w_sigma = _split(wrapper(*tx))
            ref, r_sigma = reference(trainer, model, ckpt, tx[0], tx[1], tx[2], tx[3], len(graphs))
            # one graph at a time through the wrapper
            singles = [_split(wrapper(*to_torch(concat_graphs([g])))) for g in graphs]
        wrapped, ref = wrapped.numpy(), ref.numpy()
        single = np.vstack([s[0].numpy() for s in singles])
        onnx_out, o_sigma = _split(sess.run(names, dict(zip(INPUT_NAMES, arrays))))
        if onnx_out.shape != (len(graphs), 3):
            raise AssertionError(f"ONNX output shape {onnx_out.shape}, expected ({len(graphs)}, 3)")

        def dev(a, b_):
            """
            Per graph: for q*pT relative between pT = 1 GeV and 1 TeV, absolute in GeV below and in
            1/TeV (of q/pT, which Athena takes as q/p) above, where q/pT crosses 0 and a relative
            q*pT deviation means nothing; absolute for eta and phi (wrapped).
            """
            d = np.abs(a - b_)
            d[:, 2] = np.abs(np.remainder(a[:, 2] - b_[:, 2] + np.pi, 2 * np.pi) - np.pi)
            a0, b0 = a[:, 0].astype(np.float64), b_[:, 0].astype(np.float64)
            in_ptq = np.abs(a0 - b0) / np.maximum(np.abs(b0), 1.0)
            in_qopt = np.abs(1.0 / a0 - 1.0 / b0) / np.maximum(np.abs(1.0 / b0), 1e-3)
            d[:, 0] = np.minimum(in_ptq, in_qopt)
            return d.max(axis=1)

        def with_sigma(d, a, b_):
            """Add the relative deviation of sigma (models with an uncertainty head)."""
            if a is None:
                return d
            a, b_ = np.asarray(a, dtype=np.float64).reshape(-1), np.asarray(b_, dtype=np.float64).reshape(-1)
            return np.maximum(d, np.abs(a - b_) / np.abs(b_))

        devs["wrapper vs trainer model+decode"].append(
            with_sigma(dev(wrapped, ref), None if w_sigma is None else w_sigma.numpy(), r_sigma))
        devs["ONNX Runtime vs wrapper"].append(
            with_sigma(dev(onnx_out, wrapped), o_sigma, None if w_sigma is None else w_sigma.numpy()))
        devs["batched vs one graph per call"].append(
            with_sigma(dev(single, wrapped),
                       None if w_sigma is None else np.concatenate([s[1].numpy() for s in singles]),
                       None if w_sigma is None else w_sigma.numpy()))
    print(f"[check] {len(batches)} batches ({n_batches} synthetic, "
          f"{len(batches) - n_batches} of real graphs: {len(real_graphs or [])})")
    # An export error shows on many graphs; float32 rounding (ORT and PyTorch kernels differ in
    # the last bits) only moves a few graphs whose prediction sits where the trained function is
    # steep, by up to ~1e-4. Hence a bound on the 99.9% quantile and a looser one on the worst
    # graph; export errors give >~1e-1.
    tol_q, tol_max = 1e-3, 1e-2
    failed = []
    for name, values in devs.items():
        v = np.concatenate(values)
        q999, worst = float(np.quantile(v, 0.999)), float(v.max())
        print(f"[check] {name:31s}: 99.9% quantile {q999:.2e}, max {worst:.2e}")
        if q999 > tol_q or worst > tol_max:
            failed.append(name)
    if failed:
        raise AssertionError(f"parity check failed for {failed} (99.9% quantile <= {tol_q}, max <= {tol_max})")
    print("[check] OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--trainer", default=str(Path(__file__).resolve().parent / "train_TrackGraph.py"))
    ap.add_argument("--no-check", action="store_true", help="skip the PyTorch/ONNX Runtime parity check")
    ap.add_argument("--check-data", default=None,
                    help="packed part (<stem>.packed of TrackGraph_converter.py): also check parity on its first "
                         "graphs, and that its features are the model's")
    ap.add_argument("--check-graphs", type=int, default=600)
    args = ap.parse_args()
    export_checkpoint(args.checkpoint, args.output, trainer_path=args.trainer, run_check=not args.no_check,
                      check_data=args.check_data, check_graphs=args.check_graphs)


def export_checkpoint(checkpoint, output, *, trainer_path=None, run_check=True, check_data=None,
                      check_graphs=600):
    """Export one checkpoint to the batched Athena ONNX contract; returns the metadata written."""
    trainer = load_trainer(Path(trainer_path or Path(__file__).resolve().parent / "train_TrackGraph.py"))
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    x_names, edge_names, target = feature_names_from_checkpoint(ckpt)
    model = build_model(trainer, ckpt)
    wrapper = BatchedMetricWrapper(
        model, ckpt["target_center_linear"], ckpt["target_scale_linear"], ckpt["phi_mode"],
        ckpt.get("pt_transform", "linear"), ckpt.get("pt_asinh_scale", 10.0),
        trainer.decode_prediction_to_metric, getattr(trainer, "decode_qop_sigma", None)).eval()
    names = output_names(model)
    real_graphs = load_part_graphs(check_data, x_names, edge_names, check_graphs) if check_data else None

    rng = np.random.default_rng(7)
    example = concat_graphs([synthetic_graph(rng, n, edge_names) for n in (3, 4, 2)])
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            wrapper, to_torch(example), str(out), dynamo=False,
            opset_version=OPSET, do_constant_folding=True,
            input_names=INPUT_NAMES, output_names=names,
            dynamic_axes={"x": {0: "num_nodes"}, "edge_index": {1: "num_edges"},
                          "edge_attr": {0: "num_edges"}, "batch": {0: "num_nodes"},
                          "graphs": {0: "num_graphs"}, **{n: {0: "num_graphs"} for n in names}})

    import onnx
    m = onnx.load(str(out))
    # The scatter_reduce exporter wraps its result in a runtime rank check (If node) whose
    # else-branch output is annotated rank 1 instead of [N, heads]; ONNX Runtime then warns
    # "VerifyOutputSizes" on every call. Drop the shape annotations of all If-branch outputs
    # and of the intermediate tensors (graph inputs/outputs keep theirs).
    def clear_branch_shapes(graph):
        for node in graph.node:
            for attr in node.attribute:
                subgraphs = list(attr.graphs) + ([attr.g] if attr.HasField("g") else [])
                for sub in subgraphs:
                    for o in sub.output:
                        o.type.tensor_type.ClearField("shape")
                    del sub.value_info[:]
                    clear_branch_shapes(sub)
    clear_branch_shapes(m.graph)
    del m.graph.value_info[:]
    meta = {
        "contract": CONTRACT,
        "x_feature_names": json.dumps(x_names),
        "edge_attr_feature_names": json.dumps(edge_names),
        "output_names": json.dumps(["ptq_GeV", "eta", "phi"]),
        "target_definition": target,
        "checkpoint": str(Path(checkpoint).resolve()),
        "run_id": str(ckpt.get("run_id", "")),
        "layer_type": str(ckpt["layer_type"]),
        "pt_transform": str(ckpt.get("pt_transform", "linear")),
        "derived_inputs": json.dumps({"bending_features": bool(ckpt.get("bending_features", False)),
                                      "front_node": str(ckpt.get("front_node", "none")),
                                      "canonical_frame": str(ckpt.get("canonical_frame", "none")),
                                      "pt_head": str(ckpt.get("pt_head", "ptq")),
                                      "anchored_angles": bool(ckpt.get("anchored_angles", False)),
                                      "qop_uncertainty": str(ckpt.get("qop_uncertainty", "none"))}),
    }
    if SIGMA_OUTPUT in names:
        meta["sigma_output"] = f"{SIGMA_OUTPUT}: per-candidate sigma of q/p [1/GeV], [G]"
    for k, v in meta.items():
        entry = m.metadata_props.add()
        entry.key, entry.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, str(out))
    print(f"[export] wrote {out} (opset {OPSET}, contract {CONTRACT})")
    for k, v in meta.items():
        print(f"  {k}: {v}")

    if run_check:
        check(trainer, model, wrapper, ckpt, out, edge_names, real_graphs=real_graphs)
    return meta


if __name__ == "__main__":
    main()
