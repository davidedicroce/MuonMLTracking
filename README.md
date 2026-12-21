Have a look in https://codimd.web.cern.ch/oqZjGlHNQSySjW5bJiN8vw?view to check how to execute the code in lxplus

# Track regressor (q·pT, η, φ) from the Athena track-candidate dumps

The inputs are the dumps of `TrackCandidateDumperAlg` (`Inference_EdgeClassifier/track_dumper`, files
`TrackGraphDump_*.root`). Each track candidate (one seed) is a graph built in Athena from the edge classifier,
the same graph `TrackGraphRegressorTool` gets in the reco.

```bash
# 0. Setup
D=/eos/atlas/atlascerngroupdisk/det-muon/muonSW/data_ml

# 1. ROOT dumps -> packed parts (one <stem>.packed directory of .npy arrays per dump; target at the seed's front segment)
python TrackGraph_converter.py --input "$D/MuonTrackDump_mu200/TrackGraphDump_*.root" \
  --output-dir $D/track_graphs_mu200 --jobs 16

# 2. event-level train/val/test split
python TrackGraph_splitter.py --data-glob "$D/track_graphs_mu200/TrackGraphDump_*.packed" \
  --val-fraction 0.1 --test-fraction 0.1 --out $D/track_graphs_mu200/split_track_graphs_mu200_seed12345.npz

# 3. Tuning
cd /eos/project-i01/f/fcc-ml/ddicroce/ATLAS_MuonSpectrometer/KubeFlow/MuonMLTracking
L=/tmp/$USER/wp2p5/data/track_graphs_mu200
DB=/tmp/$USER/wp2p5/sqlite
OUT=/eos/project-i01/f/fcc-ml/ddicroce/ATLAS_MuonSpectrometer/KubeFlow/MuonMLTracking/tuning_track_graph_mu200_v4
mkdir -p $OUT
python -u tune_TrackGraph.py \
  --train-script ./train_TrackGraph.py \
  --data-glob "$L/TrackGraphDump_*.packed" \
  --split-file $L/split_track_graphs_mu200_seed12345.npz \
  --out-dir $OUT \
  --storage-path $DB/optuna_track_graph_mu200_v4.db --progress-db $DB/progress_track_graph_mu200_v4.sqlite \
  --study-name track_graph_mu200_v4 \
  --n-trials 120 --n-startup-trials 40 \
  --fast-max-train-graphs -1 --fast-max-val-graphs -1 \
  --fast-gpus-per-trial 1 --trials-per-gpu 2 --n-jobs 16 --num-workers 3 --pin-memory \
  --confirm-topk 8 --confirm-seeds 2 \
  --refit-topk 0 \
  --wandb-mode disabled 2>&1 | tee -a $OUT/log_tune_track_graph_mu200_v4.txt
# 4. Refit
cd /eos/project-i01/f/fcc-ml/ddicroce/ATLAS_MuonSpectrometer/KubeFlow/MuonMLTracking
L=/tmp/$USER/wp2p5/data/track_graphs_mu200
DB=/tmp/$USER/wp2p5/sqlite
OUT=/eos/project-i01/f/fcc-ml/ddicroce/ATLAS_MuonSpectrometer/KubeFlow/MuonMLTracking/tuning_track_graph_mu200_v4
python -u tune_TrackGraph.py --train-script ./train_TrackGraph.py \
  --data-glob "$L/TrackGraphDump_*.packed" --split-file $L/split_track_graphs_mu200_seed12345.npz \
  --out-dir $OUT \
  --storage-path $DB/optuna_track_graph_mu200_v4.db --progress-db $DB/progress_track_graph_mu200_v4.sqlite \
  --study-name track_graph_mu200_v4 \
  --refit-only \
  --confirm-topk 8 --confirm-seeds 2 \
  --refit-topk 8 --refit-epochs 200 \
  --refit-gpus-per-trial 8 --cuda-visible-devices 0,1,2,3,4,5,6,7 \
  --num-workers 3 --pin-memory --wandb-mode disabled \
  2>&1 | tee -a $OUT/log_refit_v4.txt

# 5. ONNX for Athena (feature names and target from the checkpoint), with parity checks on real graphs
python export_TrackGraph_onnx.py --checkpoint ./ckpts/<checkpoint>.pt --output onnx_track_regressor/<name>.onnx \
  --check-data $D/track_graphs_mu200/TrackGraphDump_DiMuon_Pt10to100_MU200_part1.packed

# Optional. training (or tune_TrackGraph.py with the same --data-glob / --split-file)
torchrun --standalone --nproc_per_node=1 train_TrackGraph.py \
  --data-glob "$D/track_graphs_mu200/TrackGraphDump_*.packed" \
  --split-file $D/track_graphs_mu200/split_track_graphs_mu200_seed12345.npz --save-dir ./ckpts --wandb-mode disabled
```



| File | Purpose |
|---|---|
| `TrackGraph_converter.py` | dumps → packed parts (`x`, `edge_attr`, `edge_index`, pointers, `y_track`, plus `graph_info` / `node_info` / `edge_info` labels); selection and target options in `--help` |
| `trackgraph_data.py` | the packed format: uncompressed `.npy` arrays per part, memory-mapped by the trainer (same layout as `segclass_data` of MuonSegmentClassifier) |
| `TrackGraph_splitter.py` | split by event (the candidates of one muon share segments), per file |
| `train_TrackGraph.py`, `tune_TrackGraph.py` | training and Optuna tuning; read packed parts and legacy H5 files |
| `export_TrackGraph_onnx.py` | batched ONNX (`trackgraph_batched_v1`) with `x_feature_names`, `edge_attr_feature_names`, `target_definition` |
| `TrackGraph_viewerNodes.ipynb` | the packed graphs: features, labels, targets, baseline start parameters, consistency checks |
| `TrackGraph_viewerEdges.ipynb` | the ROOT dumps: classifier scores and edge labels, candidate classes, event displays |
| `Event_viewGraphs.ipynb` | 3D event display and per-muon segment spreads from the ROOT dumps |
| `TrackGraph_results.ipynb` | evaluation through the exported ONNX model, per sample, against the baseline start q/p |

The notebooks take their paths from a config cell; `TG_*` environment variables override them.

Notes:
- The edge features are the classifier's own (v2) set. The export writes their names into the ONNX metadata, and
  `TrackGraphRegressorTool` uses those names to hand the model the matching features.
- Derived inputs, computed inside the model and so inside the exported ONNX graph (no Athena change):
  `--bending-features` adds three signed bending angles in the r–z plane to every edge (the charge and
  1/p, which the classifier's edge features do not carry), `--front-node` marks the seed's front segment
  (the first node of every graph, where the target is defined) as a node flag and a readout. Both are on
  by default; `--no-bending-features --front-node none` removes them.
- Heads and frame, also inside the model (no Athena change, same ONNX contract):
  `--pt-head qop_linear` (default) regresses q/p as a sum over the edges of learned coefficients times the
  bending angles (`qop`: q/p from the pooled graph; `ptq`: the old q*pT head). A q/p head still outputs q*pT,
  as 1/(q/p cosh eta), so the seeder's p = |q*pT| cosh(eta) gives back exactly the predicted q/p.
  `--canonical-frame octant_mirror` (default) rotates every graph into its front segment's toroid octant
  (octant edges in the sector gaps) and mirrors z < 0 to z > 0 with the charge flipped; the angle features
  are computed in float32 instead of the cosines and the node encoder runs in float32.
  `--reflect-augment 0.5` reflects half of the training graphs in phi (the third symmetry of the toroid;
  its planes run through the sector centres, where a fourth of the segment positions sit, so it is an
  augmentation and not a fold). `--anchored-angles` (default) predicts eta and phi as residuals on the
  front segment's direction eta and position phi.
  `--pt-head ptq --qop-uncertainty none --canonical-frame none --no-anchored-angles --reflect-augment 0` gives the
  previous model;
  older checkpoints load as such.
- `--qop-uncertainty gaussian` (default; `laplace`, `none`; q/p heads only) adds a per-candidate uncertainty: a head predicts sigma of
  q/p, and q/p is trained on the negative log-likelihood of its residual (`--nll-beta`: weight sigma^(2 beta),
  0 = plain likelihood (default), 1 = like a squared error) instead of `--loss-type`. The export adds the ONNX output
  `prediction_sigma` [G] (sigma of q/p in 1/GeV); `TrackGraphRegressorTool` asks for `prediction` by name, so
  nothing changes in Athena until it reads it (e.g. for the start covariance). The epoch line reports
  `sigma_cov68`, the fraction of candidates within 1 sigma (68.3% when calibrated; 75.7% for laplace, whose sigma
  is also the standard deviation).
- Tuning (`tune_TrackGraph.py`, defaults; the full protocol is in its docstring): fast trials on 400k graphs x
  10 epochs with one seed for all trials, validated on a fixed 60k-graph subset every 3 epochs; 2 trials per GPU;
  `--batch-size auto` (the trainer probes 128-2048 graphs per step; lr and EMA defined at 1024 and scaled);
  the top 10 are re-run with 2 new seeds (`--confirm-topk 10 --confirm-seeds 2`) and the refit takes the top 5
  of that ranking. The heads and the frame are fixed to the ablation winners; widen with the `--*-choices` options.
- The epoch line reports `qop_low_mape`, the MAPE of the q/p the seeder takes from the prediction (below
  `--low-pt-threshold`, each graph's error capped at 100%), and `q_flip`; the tuner's default objective is `qop_low_mape`, which compares the
  q*pT and q/p heads fairly (the pT MAPE punishes a q/p head for every prediction near q/p = 0).
- The default target (`--target ms`) is the owner muon at the seed's front segment, where the start parameters are
  defined. For such a model, keep `MlMsTrackSeeder.RegressorMomentumLoss` at 0 (its default). `--target vertex` gives the old
  production-vertex target.
