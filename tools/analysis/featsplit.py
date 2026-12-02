import sys, os, json, numpy as np
from pathlib import Path
ROOT=Path(r"C:\Project\CV final project\CV_FINAL"); sys.path.insert(0,str(ROOT)); os.chdir(ROOT)
from visa_workspace.spec import SPECS
from visa_workspace.settings import local_settings, dataset_inputs
from visa_workspace.evaluation import checkpoint_proof, distance, score
from visa_workspace.datasets import test_manifest
for run in sys.argv[1:]:
    spec=SPECS[run]; folder=next(p for p in (ROOT/".local/runs"/run).iterdir() if (p/"features.npz").is_file())
    _,lock,train=checkpoint_proof(folder,spec,folder.name)
    root,_=dataset_inputs(spec,local_settings()); test=test_manifest(spec,root,train)
    z=np.load(folder/"features.npz"); f=dict(zip(z["paths"].tolist(),z["features"]))
    D=z["features"].shape[1]; h=D//2
    def l2(x): return x/np.linalg.norm(x,axis=1,keepdims=True)
    out={}
    for name,fn in [("concat",lambda x:x),("global",lambda x:x[:,:h]),("local",lambda x:x[:,h:]),
                    ("l2_each",lambda x:np.hstack([l2(x[:,:h]),l2(x[:,h:])]))]:
        out[name]={}
        for proto in ("ALL","AG","GG","AA"):
            v=test["protocols"][proto]; rows=v["query"]+v["gallery"]; nq=len(v["query"])
            x=fn(np.stack([f[r[0]] for r in rows])).astype(np.float32)
            r=score(distance(x,nq,"plain"),np.asarray([r[1] for r in rows]),np.asarray([r[2] for r in rows]),nq)
            out[name][proto]=(round(r["rank1_pct"],2),round(r["map_pct"],2))
    print(run,"dim",D,json.dumps(out),flush=True)
