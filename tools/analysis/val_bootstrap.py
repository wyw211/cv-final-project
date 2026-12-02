"""Paired comparison of E20 pilots on the CARGO VALIDATION protocols (never touches test).

Per-query AP / R1 for each run (concat retrieval feature, cosine), then the A-B difference
with a 95% CI from a bootstrap over query identities (queries of one identity are
resampled together, since they are correlated). Features are cached per run.

usage (cwd = ViSA repo):
  python val_bootstrap.py CACHE_DIR OUT.json RUN_A:RUN_B [RUN_A:RUN_B ...]
RUN_* are pilot folders containing config.yaml and model_final.pth."""
import sys, os, os.path as osp, json
sys.path.insert(0, '.')
import numpy as np, torch

NAMES = ['CARGO_VAL', 'CARGO_VAL_AG', 'CARGO_VAL_AA', 'CARGO_VAL_GG']
REPS = 5000


def l2n(x): return x / np.linalg.norm(x, axis=1, keepdims=True)


def features(run, cache):
    path = osp.join(cache, osp.basename(run.rstrip('/')) + '.npz')
    if osp.exists(path):
        return dict(np.load(path, allow_pickle=True)['d'].item())
    from fastreid.config import get_cfg
    from fastreid.engine import DefaultTrainer
    from fastreid.utils.checkpoint import Checkpointer
    cfg = get_cfg(); cfg.merge_from_file(osp.join(run, 'config.yaml'))
    cfg.MODEL.BACKBONE.PRETRAIN = False; cfg.TEST.NUM_WORKERS = 0; cfg.TEST.IMS_PER_BATCH = 64
    model = DefaultTrainer.build_model(cfg); Checkpointer(model).load(osp.join(run, 'model_final.pth')); model.eval()
    out = {}
    for name in NAMES:
        loader, nq = DefaultTrainer.build_test_loader(cfg, name)
        F, P, C = [], [], []
        with torch.no_grad():
            for b in loader:
                F.append(model(b).float().cpu()); P.append(b['targets'].cpu()); C.append(b['camids'].cpu())
        out[name] = (torch.cat(F).numpy(), torch.cat(P).numpy(), torch.cat(C).numpy(), nq)
    del model; torch.cuda.empty_cache()
    os.makedirs(cache, exist_ok=True)
    np.savez(path, d=np.array(out, dtype=object))
    return out


def per_query(F, P, C, nq):
    F = l2n(F); S = F[:nq] @ F[nq:].T
    pid, ap, r1 = [], [], []
    for i in range(nq):
        keep = ~((P[nq:] == P[i]) & (C[nq:] == C[i]))
        s, m = S[i][keep], (P[nq:][keep] == P[i])
        if m.sum() == 0: continue
        m = m[np.argsort(-s)]; hits = np.where(m)[0]
        pid.append(P[i]); ap.append(np.mean((np.arange(len(hits)) + 1) / (hits + 1))); r1.append(float(hits[0] == 0))
    return np.array(pid), 100 * np.array(ap), 100 * np.array(r1)


def paired(a, b, seed=0):
    pa, apa, r1a = a; pb, apb, r1b = b
    assert (pa == pb).all(), 'query order differs between runs'
    ids = np.unique(pa); groups = [np.where(pa == i)[0] for i in ids]
    rng = np.random.default_rng(seed)
    res = {}
    for key, xa, xb in (('mAP', apa, apb), ('R1', r1a, r1b)):
        d = xa - xb
        sums = np.array([d[g].sum() for g in groups]); counts = np.array([len(g) for g in groups])
        boot = []
        for _ in range(REPS):
            k = rng.integers(0, len(ids), len(ids))
            boot.append(sums[k].sum() / counts[k].sum())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        res[key] = dict(a=round(xa.mean(), 2), b=round(xb.mean(), 2), diff=round(d.mean(), 2),
                        ci95=[round(lo, 2), round(hi, 2)], p_le0=round(float(np.mean(np.array(boot) <= 0)), 4))
    return res


def main():
    cache, out_path, pairs = sys.argv[1], sys.argv[2], sys.argv[3:]
    results = json.load(open(out_path)) if osp.exists(out_path) else {}
    for pair in pairs:
        ra, rb = pair.split(':')
        fa, fb = features(ra, cache), features(rb, cache)
        tag = f'{osp.basename(ra.rstrip("/"))} - {osp.basename(rb.rstrip("/"))}'
        results[tag] = {n[10:] or 'ALL': paired(per_query(*fa[n]), per_query(*fb[n])) for n in NAMES}
        print(tag, json.dumps(results[tag]), flush=True)
        json.dump(results, open(out_path, 'w'), indent=1)


if __name__ == '__main__':
    main()
