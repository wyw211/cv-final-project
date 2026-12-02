"""INV-only vs local-only vs official concat on CARGO VALIDATION protocols (never touches test).
usage (cwd = ViSA repo): python val_featsplit.py OUT.json RUN_DIR [RUN_DIR ...]"""
import sys, os.path as osp, json
sys.path.insert(0, '.')
import numpy as np, torch

NAMES = ['CARGO_VAL', 'CARGO_VAL_AG', 'CARGO_VAL_AA', 'CARGO_VAL_GG']


def l2n(x): return x / np.linalg.norm(x, axis=1, keepdims=True)


def evaluate(F, P, C, nq):
    S = F[:nq] @ F[nq:].T
    aps, r1s = [], []
    for i in range(nq):
        keep = ~((P[nq:] == P[i]) & (C[nq:] == C[i]))
        s, m = S[i][keep], (P[nq:][keep] == P[i])
        if m.sum() == 0: continue
        m = m[np.argsort(-s)]; hits = np.where(m)[0]
        aps.append(np.mean((np.arange(len(hits)) + 1) / (hits + 1))); r1s.append(hits[0] == 0)
    return round(100 * float(np.mean(r1s)), 2), round(100 * float(np.mean(aps)), 2)


def main():
    from fastreid.config import get_cfg
    from fastreid.engine import DefaultTrainer
    from fastreid.utils.checkpoint import Checkpointer
    out_path, runs = sys.argv[1], sys.argv[2:]
    results = json.load(open(out_path)) if osp.exists(out_path) else {}
    for run in runs:
        tag = osp.basename(run.rstrip('/'))
        if tag in results: continue
        cfg = get_cfg(); cfg.merge_from_file(osp.join(run, 'config.yaml'))
        cfg.MODEL.BACKBONE.PRETRAIN = False; cfg.TEST.NUM_WORKERS = 0; cfg.TEST.IMS_PER_BATCH = 64
        model = DefaultTrainer.build_model(cfg); Checkpointer(model).load(osp.join(run, 'model_final.pth')); model.eval()
        res = {}
        for name in NAMES:
            loader, nq = DefaultTrainer.build_test_loader(cfg, name)
            F, P, C = [], [], []
            with torch.no_grad():
                for b in loader:
                    F.append(model(b).float().cpu()); P.append(b['targets'].cpu()); C.append(b['camids'].cpu())
            F, P, C = torch.cat(F).numpy(), torch.cat(P).numpy(), torch.cat(C).numpy()
            h = F.shape[1] // 2
            res[name] = dict(concat=evaluate(l2n(F), P, C, nq),
                             inv=evaluate(l2n(F[:, :h]), P, C, nq) if F.shape[1] == 1536 else None,
                             local=evaluate(l2n(F[:, h:]), P, C, nq) if F.shape[1] == 1536 else None)
        results[tag] = res
        print(tag, json.dumps(res), flush=True)
        json.dump(results, open(out_path, 'w'), indent=1)
        del model; torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
