"""Summarise the scene-plate stage statistics of one or more output folders."""
import sys, glob, json, os
import numpy as np

for d in sys.argv[1:]:
    tot = []
    for p in sorted(glob.glob(os.path.join(d, "chunk_*.json"))):
        j = json.load(open(p))
        k = j["keys"]
        r = np.array(j["rows"], float)
        z = r[:, k.index("zone")]
        hv = z >= 0.06
        pl = r[:, k.index("plate")]
        rs = r[:, k.index("restored")]
        ku = r[:, k.index("keys")]
        md = r[:, k.index("mode")] if "mode" in k else np.zeros(len(r))
        tot.append(r)
        print(f"{os.path.basename(d):12s} {os.path.basename(p)[6:-5]}: frames {len(r):4d}  heavy {int(hv.sum()):4d}  "
              f"with plate {int((ku[hv] >= 4).sum()):4d}  from plate {pl[hv].mean() * 100 if hv.any() else 0:5.2f}%  "
              f"original restored {rs[hv].mean() * 100 if hv.any() else 0:5.2f}%")
