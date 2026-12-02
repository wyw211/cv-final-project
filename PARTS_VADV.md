# Parts local branch + view-adversarial loss (research branch `exp/part-local-branch`)

Off-matrix research on CARGO, after the PersonViT + 4-expert (PV4) final run. All design
choices were made on the CARGO train/val split (`CARGO_VAL*`, 250 held-out training
identities); the official CARGO test set was used once, for the final E120 run.

## 1. Why: DLFM is bypassed

Zero-training inference probe (`tools/analysis/dlfm_probe.py`, results in
`results/test/dlfm_probe_*.json`) on the C-F-FULL and official JX8 (C-R0) E120 checkpoints:

* the normalised DLFM adjacency gives the expert node a median self-weight of 0.99
  (cosine expert-patch ~0.001), so the graph ignores the patches;
* zeroing the GCN output, random patches or all patches change Plain ALL mAP by < 0.5;
  uniform edge weights lower it by ~4.

Cause: edges are fixed cosine similarities, detached (no gradient), clipped, plus identity,
and only node 0 is output.

## 2. What was added (all off by default)

| Option | Config key | What it does |
|---|---|---|
| Parts local branch | `MODEL.BACKBONE.LOCAL_BRANCH: parts`, `PART_NUM`, `PART_DIV_WEIGHT` | Replaces ETGM experts + DLFM by K=4 learnable part queries cross-attending to the patch tokens; each part projected to 768/K, concatenated (768-d local feature). Attention-overlap diversity loss `loss_part_div`. |
| View-adversarial (A1) | `MODEL.LOSSES.VIEW_ADV.{ENABLED,WEIGHT,GRL_SCALE}` | 2-layer MLP predicts aerial/ground from the invariant feature (global - view) through a gradient-reversal layer; training only. |
| Cross-view sampler (A2) | `DATALOADER.SAMPLER_TRAIN: CrossViewIdentitySampler` | P x K batches like NaiveIdentitySampler, but K/2 aerial + K/2 ground per identity. |
| Learned DLFM edges (D1) | `MODEL.BACKBONE.GRAPH_EDGE: learned` | Keeps ETGM + DLFM, but the expert node's edges are softmax attention (query/key projections, learnable self-loop logit), trained end to end. |

## 3. Val pilots (E20, PV4 recipe, `configs/CARGO/pilot_val_personvit_*.yml`)

Paired comparisons with a 95% CI from an identity bootstrap
(`tools/analysis/val_bootstrap.py`, all pairs in `results/val/bootstrap_pairs.json`).
Val mAP:

| Pilot | seeds | ALL | AG | AA | GG |
|---|---|---|---|---|---|
| PV4 (ETGM + DLFM) | 1 | 87.88 | 86.00 | 84.60 | 92.98 |
| + vadv 0.1 | 1 | 87.95 | 86.38 | 84.14 | 92.92 |
| parts | 2 (mean) | 87.92 | 85.78 | 84.54 | 92.95 |
| parts + vadv 0.1 | 2 (mean) | 88.04 | 86.20 | 84.41 | 92.94 |
| parts + vadv 0.3 | 1 | 87.98 | 86.17 | 84.27 | 92.89 |
| parts + xview | 1 | 87.77 | 86.03 | 84.42 | 92.39 |
| learned DLFM edges (D1) | 1 | 87.98 | 86.17 | 84.88 | 93.00 |
| learned DLFM edges, scaled cosine (D1b) | 1 | 87.99 | 86.19 | 84.71 | 92.84 |

* Seed noise under PersonViT init is small (parts seed1 - seed0: AG +0.02, ALL -0.13),
  unlike the JX init (baseline seed1 - seed0: ALL +1.00).
* vadv improves AG by ~+0.4 mAP on both local branches (all four parts-vs-parts+vadv pairs
  positive, +0.31..+0.52); other protocols unchanged. Weight 0.3 is no better than 0.1.
* parts matches the official local branch in accuracy and trains ~30% faster (57.7 vs
  82.8 min per pilot).
* xview lowers GG (-0.60, CI [-1.04, -0.20]); not used.
* Learned DLFM edges (D1) match PV4 (AG +0.17, CI [-0.40, 0.76]) and parts. But the edges
  barely trained: in the final checkpoint the query projection is still at its init scale
  (std 0.0206 vs 0.0208), the self-loop logit only reached 1.5e-4, and on val the expert
  node's weights are near uniform (median self-weight 0.022, normalised entropy 0.99).
  The unscaled dot-product logits start near 0 and, at LR 0.008, the edge parameters never
  left that regime, so D1 effectively tested "DLFM with uniform (mean-pooling) edges", not
  a learned graph. D1b (`GRAPH_EDGE: learned_cos`, `SOLVER.EDGE_LR_FACTOR: 10`) uses
  scaled-cosine logits (learnable scale, init 10) and 10x LR for the edge parameters; on a
  real training batch its relative update per step is ~15x larger than D1's.
* D1b's edges did become selective (`tools/analysis/edge_stats.py`, CARGO_VAL, median over
  images): normalised entropy 0.96 (share path) / 0.91 (view path) vs D1's 0.99 / 0.97; the
  top 8 of 64 patches carry 28% / 37% of the weight (uniform: 12%); the self-weight fell
  below uniform (0.007 / 0.001), so the expert node now aggregates patches rather than
  itself. Learned scale 10 -> 11.3, self-loop logit -0.022. Accuracy is unchanged: D1b vs
  PV4 ALL +0.11 [-0.17, 0.41], AG +0.20 [-0.44, 0.84]; vs D1 all |diff| <= 0.17; vs parts
  (2 seeds) AG +0.41/+0.42, CI includes 0. Conclusion: with PersonViT init, how the local
  branch pools patches (bypassed graph, uniform graph, learned graph, part queries) does
  not move val accuracy; parts is kept because it is the cheapest.
* Weight for E120 chosen by a rule fixed before the 0.3 pilot finished
  (`results/val/e120_weight_decision.txt`).

## 4. E120 (`configs/CARGO/visa_personvit_parts_vadv01.yml`, `tools/run_full_parts_vadv.sh`)

Same recipe as PV4 (PersonViT init, pretrained ViT at 0.2 x BASE_LR, 120 epochs, seed 0),
with parts + vadv 0.1. CARGO test, Plain, single evaluation at epoch 120
(`results/runs/final_parts_vadv01_120ep/`):

| Model | ALL R1/mAP | AG R1/mAP | AA R1/mAP | GG R1/mAP |
|---|---|---|---|---|
| Official JX8 | 68.91 / 64.59 | 69.15 / 68.16 | 77.50 / 66.99 | 85.71 / 82.02 |
| PV4 | 74.04 / 69.90 | 73.40 / 72.24 | 80.00 / 69.70 | 86.61 / 84.13 |
| **parts + vadv** | **78.85 / 72.35** | **77.66 / 73.62** | 75.00 / **74.19** | 86.61 / 83.91 |

Caveats: one seed; no test E120 for parts-only or vadv-only, so the split of the gain
between the two changes is inferred from val only; not registered in the CV_FINAL matrix.

## 5. Analysis scripts (`tools/analysis/`)

Written against a sibling working folder (`../dlfm_probe`) and, for `dlfm_probe.py`, the
CV_FINAL workspace; adjust paths before reuse.

* `dlfm_probe.py` - DLFM ablations at inference (baseline / no_dlfm / uniform / random64 / all patches).
* `featsplit.py`, `val_featsplit.py` - INV-only vs local-only vs concat retrieval.
* `val_bootstrap.py` - paired identity-bootstrap comparison of two pilots on val.
* `edge_stats.py` - learned-edge statistics (self-weight, entropy, top-k mass) of the DLFM expert node on val.
* `decide_and_launch.sh` - the pre-registered weight rule + E120 launch.
