#!/usr/bin/env python3

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

N_SHOW = 8
digits = load_digits()
X = digits.data / 16.0
y = digits.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
rng = np.random.default_rng(0)
sel = rng.choice(len(Xte), size=64, replace=False)
imgs = (Xte[sel] * 16).round().astype(int)[:N_SHOW]
labs = yte[sel][:N_SHOW]

cs = 0.30
pitch = 8 * cs + 0.7
out = []
for d in range(N_SHOW):
    scaled = [int(round(v / 16 * 100)) for v in imgs[d]]
    data = ",".join(str(s) for s in scaled)
    x0 = d * pitch
    out += [
        f"\\begin{{scope}}[shift={{({x0:.2f},0)}}]",
        f"  \\foreach \\v [count=\\i from 0] in {{{data}}}{{",
        f"    \\pgfmathtruncatemacro{{\\cc}}{{mod(\\i,8)}}",
        f"    \\pgfmathtruncatemacro{{\\rr}}{{7-int(\\i/8)}}",
        f"    \\fill[black!\\v] (\\cc*{cs},\\rr*{cs}) rectangle ++({cs},{cs});",
        f"  }}",
        f"  \\draw[gray] (0,0) rectangle ({8*cs:.2f},{8*cs:.2f});",
        f"  \\node[font=\\footnotesize] at ({4*cs:.2f},-0.38) {{oznaka: {int(labs[d])}}};",
        f"\\end{{scope}}",
    ]
print("\n".join(out))
