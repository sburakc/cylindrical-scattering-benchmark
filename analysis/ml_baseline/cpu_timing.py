"""CPU timing for the cost estimate of the learned baseline (short; not a training): how many seconds does one training step of the
G1b FNO (batch 20, forward + backward + AdamW) take on the CPU, and how much memory does it need? The time of a CPU-only (no GPU)
run is scaled from it.

FNO exactly as in G1b (fno.py): 4 spectral layers, width 32, 32 modes, padding 16; 6 input channels (in the learned baseline Y-geo has
TM + TE together -> one polarization channel is added to the 5 channels of G1b; the lifting layer is 1x1, its effect on the cost is
neglected [interpretation]). Random data (only the time is measured).
Usage: nice -n 10 python cpu_timing.py [threads ...]   (default 6 = number of performance cores of the Mac used)
Output: OUT/ml_baseline/cpu_timing.json
"""
import json
import os
import resource
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                                        # sibling modules paths.py, fno.py
from paths import OUT_ML                                                      # noqa: E402
import fno                                                                      # noqa: E402  FNO and loss of G1b
os.makedirs(OUT_ML, exist_ok=True)
FNO, relative_l2 = fno.FNO, fno.relative_l2

BS, WARM, MEAS = 20, 3, 8
result = dict(definition=f"one training step = batch {BS}, forward + relative_l2 loss + backward + AdamW; {WARM} warm-up steps are discarded, mean of the next {MEAS} steps",
              machine=os.popen("sysctl -n machdep.cpu.brand_string").read().strip(), torch=torch.__version__, measurement=[])
for nt in [int(a) for a in sys.argv[1:]] or [6]:
    torch.set_num_threads(nt)
    torch.manual_seed(0)
    model = FNO(cin=6, width=32, mode=32)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-6)
    x = torch.randn(BS, 6, 128, 128)
    y = torch.randn(BS, 2, 128, 128)
    m = (torch.rand(BS, 1, 128, 128) > 0.2).float()
    t = []
    for i in range(WARM + MEAS):
        t0 = time.time()
        opt.zero_grad()
        loss = relative_l2(model(x), y, m).mean()
        loss.backward()
        opt.step()
        t.append(time.time() - t0)
    with torch.no_grad():                                                       # inference (for the test splits)
        t1 = time.time()
        for _ in range(3):
            model(x)
        inf = (time.time() - t1) / 3
    s = dict(threads=nt, s_step=sum(t[WARM:]) / MEAS, s_step_min=min(t[WARM:]), s_step_max=max(t[WARM:]), s_inference_batch=inf,
             peak_RSS_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30, params=sum(p.numel() for p in model.parameters()))
    result['measurement'].append(s)
    print(json.dumps(s), flush=True)
json.dump(result, open(os.path.join(OUT_ML, 'cpu_timing.json'), 'w'), indent=1)
