"""Learned baseline, step 2 (training): FNO on the task Y-geo of the published ML set; training on B0, evaluation on B1, B2, B3,
B4Y (+ R10, R20) separately; 100 epochs x 2 seeds, IN SEQUENCE, Apple MPS, nice 10, <= 6 GB. Data: the flat arrays written by
prepare_ygeo.py (memory mapped).

SAME as the earlier test G1b (FNO and `relative_l2` from fno.py, the same code): 4 spectral layers, width 32, 32 modes, padding 16;
loss masked relative L2, `relative_l2(model(x) * m, y, m)`; AdamW lr 2e-3, wd 1e-6; OneCycleLR max_lr 2e-3, pct_start 0.1, stepped per
batch; batch 20; MPS float32; input channels Re u_i, Im u_i, mask, x/a, y/a (u_i = exp[j ka (x/a cos phi0 + y/a sin phi0)], grid
[-1.6a, 1.6a]^2, 128^2).
DIFFERENCES (from G1b): (1) 100 epochs (G1b 300; chosen for the run time); (2) TM + TE together -> 6th input channel polarization (TM 0,
TE 1, constant over the grid); (3) many shapes and ka in {5, 10, 20} (G1b: circle, square; ka 10, 40); (4) the data are not loaded into
memory: outputs from the memory map, inputs built on the device per batch; (5) the batch order is fixed by seed and epoch
(rng([1000 + seed, epoch])) -> after an interruption the run resumes with the same order; (6) after each epoch a checkpoint and a
quick evaluation on 256 samples each (subset of B0, B1, B2, B3, B4Y), at the end a full evaluation on all splits; (7) the MPS share is
limited to about 5 GB, the cache is emptied after each evaluation (memory only; does not change the numbers [interpretation]).
Evaluation: relative L2 per sample (masked); split x ka x polarization median, p90, mean; tiers (tier0/tier1/tier2 of the case
`tier` and of the near field `tier_near`) separately. Tier 2 cases are in the training set (all included).
Requires PyTorch with the Apple MPS device (as in the run of the article).
Usage:  nice -n 10 python train_fno_ygeo.py <data_folder> --seed 0 [--epochs 100] [--stop E] [--label name]
        --stop E: stop after E epochs (pilot); with a checkpoint the run resumes; rerunning a finished run only repeats the full evaluation.
Output: OUT/ml_baseline/ygeo_<label>.json (intermediate: every epoch; final: full evaluation), OUT/ml_baseline/ygeo_<label>_samples.npz
        (error per sample), <data_folder>/ckpt_<label>.pt (checkpoint).
"""
import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                          # sibling modules paths.py, fno.py
from paths import need, out_file                                # noqa: E402
arg = sys.argv[1:]
PREP_DIR = arg[0] if arg else ''


def option(name, default, kind=int):
    return kind(arg[arg.index(name) + 1]) if name in arg else default


SEED = option('--seed', 0)
EPOCHS = option('--epochs', 100)
STOP = option('--stop', 0)
LABEL = option('--label', f'seed{SEED}', str)
BS = 20
OUTPUT = out_file(f'ygeo_{LABEL}.json')
SAMPLES = out_file(f'ygeo_{LABEL}_samples.npz')
CKPT = os.path.join(PREP_DIR, f'ckpt_{LABEL}.pt')
SPLIT_NAMES = ['B0', 'B1', 'B2', 'B3', 'B4Y', 'R10', 'R20']

torch.manual_seed(SEED)
np.random.seed(SEED)
dev = torch.device("mps")
torch.mps.set_per_process_memory_fraction(min(1.0, 5.0e9 / torch.mps.recommended_max_memory()))
import fno                                                        # noqa: E402  FNO and loss of G1b
need(os.path.join(PREP_DIR, 'M.npy'), 'run prepare_ygeo.py <data_folder> first; usage: train_fno_ygeo.py <data_folder> --seed 0 [--epochs 100] [--stop E] [--label name]')
GPU_FLAG = os.environ.get("CYLSCAT_GPU_FLAG", os.path.join(os.path.expanduser("~"), ".cache", "cylscat", "GPU_FLAG"))   # present while the GPU is in use
FNO, relative_l2 = fno.FNO, fno.relative_l2

Y = {b: np.load(os.path.join(PREP_DIR, f'Y_{b}.npy'), mmap_mode='r') for b in SPLIT_NAMES}
META = {b: dict(np.load(os.path.join(PREP_DIR, f'meta_{b}.npz'))) for b in SPLIT_NAMES}
MASK = torch.from_numpy(np.load(os.path.join(PREP_DIR, 'M.npy')).astype(np.float32))       # (case, 128, 128), CPU; about 0.4 GB
g = (torch.arange(128, dtype=torch.float32) + 0.5) / 128 * 3.2 - 1.6
YN, XN = torch.meshgrid(g, g, indexing='ij')                                                # 'xy' layout: row y, column x
XN, YN = XN.to(dev), YN.to(dev)


def fetch(b, ix):
    ix = np.asarray(ix)
    o = np.argsort(ix)
    y = np.empty((len(ix), 2, 128, 128), np.float32)
    y[o] = Y[b][ix[o]]
    mt = META[b]
    m = MASK[torch.from_numpy(mt['case'][ix].astype(np.int64))].to(dev)[:, None]
    ka = torch.from_numpy(mt['ka'][ix].astype(np.float32)).to(dev)[:, None, None]
    phi = torch.from_numpy(mt['phi0'][ix].astype(np.float32)).to(dev)[:, None, None]
    pol = torch.from_numpy(mt['pol'][ix].astype(np.float32)).to(dev)[:, None, None]
    phase = ka * (XN[None] * torch.cos(phi) + YN[None] * torch.sin(phi))
    x = torch.stack([torch.cos(phase), torch.sin(phase), m[:, 0], XN.expand_as(phase), YN.expand_as(phase), pol.expand_as(phase)], dim=1)
    return x, torch.from_numpy(y).to(dev), m


memory = dict(mps_driver_max_GB=0.0, rss_max_GB=0.0)


def measure_memory():
    memory['mps_driver_max_GB'] = max(memory['mps_driver_max_GB'], torch.mps.driver_allocated_memory() / 2 ** 30)
    memory['rss_max_GB'] = max(memory['rss_max_GB'], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30)


def errors(model, b, ix):
    model.eval()
    out = np.empty(len(ix))
    with torch.no_grad():
        for i in range(0, len(ix), BS):
            x, y, m = fetch(b, ix[i:i + BS])
            out[i:i + BS] = relative_l2(model(x) * m, y, m).cpu().numpy()
    torch.mps.empty_cache()
    model.train()
    return out


def summary(e, mt):
    def s(mask):
        v = e[mask]
        return None if v.size == 0 else dict(n=int(v.size), median=float(np.median(v)), p90=float(np.percentile(v, 90)), mean=float(v.mean()),
                                              largest=float(v.max()))
    r = dict(all=s(np.ones(e.size, bool)))
    for ka in sorted(set(mt['ka'].tolist())):
        for pol, name in ((0, 'TM'), (1, 'TE')):
            r[f'ka{ka:g}_{name}'] = s((mt['ka'] == ka) & (mt['pol'] == pol))
    for k in (0, 1, 2):
        r[f'tier{k}'] = s(mt['tier'] == k)
        r[f'near_tier{k}'] = s(mt['tier_near'] == k)
    return {k: v for k, v in r.items() if v is not None}


rng_quick = np.random.default_rng(7)
QUICK = {b: np.sort(rng_quick.choice(len(Y[b]), size=min(256, len(Y[b])), replace=False)) for b in ('B0', 'B1', 'B2', 'B3', 'B4Y')}
model = FNO(cin=6, width=32, mode=32).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-6)
n_train = len(Y['B0'])
steps_per_epoch = math.ceil(n_train / BS)
total_step = EPOCHS * steps_per_epoch
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=total_step, pct_start=0.1)
log, start_epoch, time_before = [], 0, 0.0
if os.path.exists(CKPT):
    c = torch.load(CKPT, map_location='cpu', weights_only=False)
    model.load_state_dict(c['model'])
    opt.load_state_dict(c['opt'])
    sched.load_state_dict(c['sched'])
    log, start_epoch, time_before = c['log'], c['epoch'] + 1, c['time_s']
    print(f"resuming from the checkpoint: epoch {start_epoch}", flush=True)
npar = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
setting = dict(seed=SEED, epoch=EPOCHS, batch=BS, steps_per_epoch=steps_per_epoch, total_step=total_step, n_train=n_train, n_params_real=int(npar),
               n={b: int(len(Y[b])) for b in SPLIT_NAMES}, arch='G1b FNO: 4 spectral layers, width 32, 32 modes, padding 16; cin = 6',
               optimizer='AdamW 2e-3, wd 1e-6; OneCycle max_lr 2e-3, pct 0.1', loss='mean of relative_l2(model(x) * m, y, m)')
print(f"training {n_train}, {steps_per_epoch} steps/epoch, total {total_step}; parameters {npar}; start epoch {start_epoch}", flush=True)
os.makedirs(os.path.dirname(GPU_FLAG), exist_ok=True)
open(GPU_FLAG, 'w').write(f"cylscat ml_baseline FNO seed {SEED} pid {os.getpid()}\n")
try:
    t0 = time.time()
    model.train()
    for ep in range(start_epoch, EPOCHS):
        te = time.time()
        perm = np.random.default_rng([1000 + SEED, ep]).permutation(n_train)
        loss_sum, loss_trace = 0.0, []
        for i in range(0, n_train, BS):
            x, y, m = fetch('B0', perm[i:i + BS])
            opt.zero_grad(set_to_none=True)
            l = relative_l2(model(x) * m, y, m).mean()
            l.backward()
            opt.step()
            sched.step()
            loss_sum += l.item() * len(x)
            if (i // BS) % 100 == 0:
                measure_memory()
                loss_trace.append(round(loss_sum / (i + len(x)), 5))
        t_train = time.time() - te
        qm = {b: float(np.median(errors(model, b, QUICK[b]))) for b in QUICK}
        measure_memory()
        duration = time_before + time.time() - t0
        log.append(dict(epoch=ep, train_loss=loss_sum / n_train, loss_trace=loss_trace, quick_median=qm, s_step=t_train / steps_per_epoch,
                        epoch_s=time.time() - te, time_s=duration, lr=float(sched.get_last_lr()[0]), memory=dict(memory)))
        tmp = CKPT + '.tmp'
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, log=log, time_s=duration), tmp)
        os.replace(tmp, CKPT)
        json.dump(dict(status='running', setting=setting, log=log), open(OUTPUT, 'w'), indent=None)
        print(f"epoch {ep:3d}  loss {loss_sum / n_train:.5f}  quick median " + " ".join(f"{b} {v:.4f}" for b, v in qm.items()) +
              f"  {t_train / steps_per_epoch:.4f} s/step  epoch {time.time() - te:.0f} s  MPS {memory['mps_driver_max_GB']:.2f} GB", flush=True)
        if STOP and ep + 1 - start_epoch >= STOP:
            break
    done = len(log) and log[-1]['epoch'] == EPOCHS - 1
    if done:
        tb = time.time()
        result, samples = {}, {}
        for b in SPLIT_NAMES:
            e = errors(model, b, np.arange(len(Y[b])))
            samples[b] = e.astype(np.float32)
            result[b] = summary(e, META[b])
            print(b, json.dumps({k: round(v['median'], 5) for k, v in result[b].items() if k == 'all' or k.startswith('ka')}), flush=True)
        np.savez_compressed(SAMPLES, **samples)
        json.dump(dict(status='done', setting=setting, log=log, result=result, eval_s=time.time() - tb, memory=memory,
                       definition=dict(error='masked relative L2 (fno.relative_l2), sample = (case, phi0)', p90='90th percentile', tier='tier of the case (cases.jsonl tier)',
                                       near_tier='tier of the near field (tier_near)', B4Y='ka = 40 Y-phi0 grids (core shapes circle, square, L, U_1); no grid at ka = 40 in the ML set',
                                       R10_R20='ka = 10, 20 Y-phi0 grids of the same four shapes (comparison for the shape shift)')),
                  open(OUTPUT, 'w'), indent=1)
        print(f"done; evaluation {time.time() - tb:.0f} s", flush=True)
finally:
    if os.path.exists(GPU_FLAG):
        os.remove(GPU_FLAG)
