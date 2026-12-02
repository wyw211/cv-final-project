"""Zero-training DLFM probe on the C-F-FULL E120 checkpoint (inference only, writes nothing in the repo)."""
import json, math, os, sys, time
from pathlib import Path

ROOT = Path(r"C:\Project\CV final project\CV_FINAL")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np
import torch
from visa_workspace.spec import SPECS
from visa_workspace.settings import local_settings, dataset_inputs
from visa_workspace.evaluation import checkpoint_proof, load_model, physical_camera, distance, score
from visa_workspace.datasets import test_manifest
import visa_workspace.srcps as srcps
import fastreid.modeling.backbones.vision_transformer_multiview_ViSA as vb

def main():
    global STATE, gen, orig_select, orig_gcn_forward

    RUN = os.environ.get("PROBE_RUN", "C-F-FULL")
    spec = SPECS[RUN]
    folder = next(p for p in (ROOT / ".local/runs" / RUN).iterdir() if (p / "E120.pth").is_file())
    path, lock, train = checkpoint_proof(folder, spec, folder.name)
    root, _ = dataset_inputs(spec, local_settings())
    test = test_manifest(spec, root, train)
    model, cfg = load_model(spec, lock["identity"], path)
    NATIVE_TOPK = not getattr(model.backbone, "workspace_e6", False)
    # Route non-E6 models through select_patches too; their baseline keeps the native top-64.
    model.backbone.workspace_e6 = True
    print("run", RUN, "native_topk", NATIVE_TOPK, flush=True)

    unique = {}
    for items in test["protocols"].values():
        for p, pid, cam, view in items["query"] + items["gallery"]:
            unique.setdefault(p, (str(root / p), pid, physical_camera(test["dataset"], p), view))

    from fastreid.data.common import CommDataset
    from fastreid.data.transforms import build_transforms
    from fastreid.data.build import fast_batch_collator
    data = CommDataset(list(unique.values()), build_transforms(cfg, is_train=False), relabel=False)
    loader = torch.utils.data.DataLoader(data, batch_size=32, shuffle=False, num_workers=4,
                                         collate_fn=fast_batch_collator)

    # ---- variant switches -------------------------------------------------------
    STATE = dict(variant="baseline", stats=[], collect=True)
    orig_select = srcps.select_patches
    orig_gcn_forward = vb.GraphConvolution.forward
    gen = torch.Generator(device="cuda")

    def patched_select(raw_inv, raw_spe, features, h, w, **kw):
        v = STATE["variant"]
        B, N = raw_inv.shape
        flags = torch.zeros(B, 2, dtype=torch.int8, device=raw_inv.device)
        if v == "random64":
            a = torch.rand(B, N, generator=gen, device=raw_inv.device).topk(64, dim=1).indices
            b = torch.rand(B, N, generator=gen, device=raw_inv.device).topk(64, dim=1).indices
            return a, b, flags
        if v == "all_patches":
            idx = torch.arange(N, device=raw_inv.device).expand(B, N).contiguous()
            return idx, idx, flags
        if NATIVE_TOPK:
            return raw_inv.topk(64, dim=-1).indices, raw_spe.topk(64, dim=-1).indices, flags
        return orig_select(raw_inv, raw_spe, features, h, w, **kw)

    def patched_gcn(self, feat, adj):
        v = STATE["variant"]
        if v == "no_dlfm":
            return torch.zeros_like(feat[:, :, 0, :])
        if v == "uniform_weights":
            adj = torch.ones_like(adj)
        if STATE["collect"] and v == "baseline":
            a = torch.clip(adj, min=0.0)
            n = a.size(-1)
            a = a + torch.eye(n, device=a.device)
            d = a.sum(-1).pow(-0.5)
            row0 = d[..., :1] * a[..., 0, :] * d  # normalized adjacency row of the expert node
            p = row0 / row0.sum(-1, keepdim=True)
            ent = -(p * p.clamp_min(1e-12).log()).sum(-1) / math.log(n)
            raw = a[..., 0, 1:] - 0  # cosine(expert, patch) (+0 off-diagonal)
            STATE["stats"].append(torch.stack([
                ent.flatten(), p[..., 0].flatten(), p[..., 1:].amax(-1).flatten(),
                raw.mean(-1).flatten(), raw.std(-1).flatten(), row0.sum(-1).flatten()], 1).float().cpu())
        return orig_gcn_forward(self, feat, adj)

    srcps.select_patches = patched_select
    vb.GraphConvolution.forward = patched_gcn

    def run(variant):
        STATE["variant"] = variant
        gen.manual_seed(0)
        feats = []
        t = time.monotonic()
        with torch.inference_mode():
            for i, batch in enumerate(loader):
                batch = {k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
                feats.append(model(batch).float().cpu())
                STATE["collect"] = i < 60  # ~1,900 images for weight statistics
        f = torch.cat(feats).numpy()
        lookup = dict(zip(unique, f))
        res = {}
        for proto, values in test["protocols"].items():
            rows = values["query"] + values["gallery"]
            nq = len(values["query"])
            x = np.stack([lookup[r[0]] for r in rows])
            r = score(distance(x, nq, "plain"), np.asarray([r[1] for r in rows]), np.asarray([r[2] for r in rows]), nq)
            res[proto] = [round(r["rank1_pct"], 2), round(r["map_pct"], 2)]
        print(f"{variant:16s} {res}  ({time.monotonic()-t:.0f}s)", flush=True)
        return res

    results = {}
    for v in sys.argv[2:] or ["baseline", "no_dlfm", "uniform_weights", "random64", "all_patches"]:
        results[v] = run(v)
        if v == "baseline" and STATE["stats"]:
            s = torch.cat(STATE["stats"])
            names = ["entropy_norm", "w_self", "w_max_patch", "cos_mean", "cos_std", "row_sum"]
            q = {n: [round(float(s[:, i].quantile(qq)), 4) for qq in (.05, .5, .95)] for i, n in enumerate(names)}
            results["weight_stats_q05_q50_q95"] = q
            print(json.dumps(q), flush=True)
        (OUT / "dlfm_probe.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()