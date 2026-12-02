"""Learned-edge stats of the DLFM expert node on CARGO_VAL (val only).
usage (cwd = ViSA): python edge_stats.py RUN_DIR [RUN_DIR ...]"""
import sys, os.path as osp, math, json
sys.path.insert(0, '.')
import torch
from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer
from fastreid.utils.checkpoint import Checkpointer
for run in sys.argv[1:]:
    cfg = get_cfg(); cfg.merge_from_file(osp.join(run, 'config.yaml'))
    cfg.MODEL.BACKBONE.PRETRAIN = False; cfg.TEST.NUM_WORKERS = 0; cfg.TEST.IMS_PER_BATCH = 64
    m = DefaultTrainer.build_model(cfg); Checkpointer(m).load(osp.join(run, 'model_final.pth')); m.eval()
    g = m.backbone.share_gcn
    calls = []
    g.register_forward_hook(lambda mod, i, o: calls.append(mod.last_edge_weights.float().reshape(-1, mod.last_edge_weights.shape[-1]).cpu()))
    loader, _ = DefaultTrainer.build_test_loader(cfg, 'CARGO_VAL')
    with torch.no_grad():
        for b in loader:
            m(b)
    res = {}
    for name, ws in (('share', calls[0::2]), ('view', calls[1::2])):
        w = torch.cat(ws); n = w.shape[-1]
        ent = -(w.clamp_min(1e-12) * w.clamp_min(1e-12).log()).sum(-1) / math.log(n)
        top = w[:, 1:].sort(-1, descending=True).values
        res[name] = dict(n_nodes=n, w_self_median=round(w[:, 0].median().item(), 4),
                         norm_entropy_median=round(ent.median().item(), 4),
                         top1_patch_median=round(top[:, 0].median().item(), 4),
                         top8_patch_mass_median=round(top[:, :8].sum(-1).median().item(), 4),
                         uniform=round(1 / n, 4))
    res['params'] = dict(self_logit=round(g.self_logit.item(), 5),
                         scale=round(g.edge_log_scale.exp().item(), 3) if hasattr(g, 'edge_log_scale') else None,
                         edge_q_std=round(g.edge_q.weight.std().item(), 5), edge_k_std=round(g.edge_k.weight.std().item(), 5))
    print(osp.basename(run.rstrip('/')), json.dumps(res), flush=True)
    del m; torch.cuda.empty_cache()
