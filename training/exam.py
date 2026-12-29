"""The test: JIT-MPE's own scoring rules (Kobayashi 2026) on guitar.   python exam.py DATA MODEL.pt [OUT.json]
From JIT-MPE, unchanged: when an answer counts as given (a question every 10 ms, answers up to 50 ms late), the counting, the choice of level per
register and of the output. Different, because the music is ours: one practice set serves for both choices, clean sound only, whole semitones only.
The number is F1 per recording, averaged. The levels found on the practice set go into the app with export.py, so run this even without test recordings."""
import json, os, sys
import numpy as np, torch
from jit_mpe import calibrate as cal, select_heads as sel
from jit_mpe.eval import deadline as dl, scoring as sc, semitone as st
from jit_mpe.frontend import LABEL_OFFSET
from model import DELAYS, FRONT, HOP, RATE, Frontend, load
sc.counts = lambda truth, est: st.counts(st.activity(truth), st.activity(est))
CLOCK, MS = "scheduled_stale_hold", "50"

def recordings(data, split): return [r for r in json.load(open(os.path.join(data, "index.json"))) if r["split"] == split]
def group(r): return "Fading clips (IDMT)" if r["name"].startswith("idmt") else "Player 2, " + r["name"].split("_")[2]
def listen(model, data, recs):
    """His raw answers [frames, 88, 5] and which frames are silence, one recording at a time."""
    f = Frontend(windows=FRONT, chunk_rows=128).cuda()
    for r in recs:
        a = torch.from_numpy(np.load(os.path.join(data, r["name"] + ".npy")).astype(np.float32) / 32768).cuda(); frames = len(a) // HOP; x = torch.cat((a.new_zeros(f.max_length), a))[None]; state, out, quiet = None, [], []
        for t in range(0, frames, 256):
            n = min(256, frames - t); end = f.max_length + HOP * (t + 1)
            with torch.no_grad(): y, state = model(f(x, end, n), None, state)
            out.append(y[0].float().cpu().numpy()); quiet.append((x[0, end - 3763:end + HOP * (n - 1)].unfold(0, 3763, HOP).double().var(-1, unbiased=False) < dl.FLOOR).cpu().numpy())
        yield r, np.concatenate(out), np.concatenate(quiet)
def truth(r, frames): return st.note_frames(r["notes"], ((np.arange(frames) + 1) * HOP + LABEL_OFFSET) / RATE).astype(np.int8)

def practice(model, data):
    """A quick look while he learns: F1 on the practice set with the output that is 40 ms late, before any levels."""
    total = np.zeros(3)
    for r, z, _ in listen(model, data, recordings(data, "val")): p = z[2:, :, 2] >= 0; y = truth(r, len(z))[:len(p)] > 0; total += [(p & y).sum(), (p & ~y).sum(), (~p & y).sum()]
    return 200 * total[0] / max(1, 2 * total[0] + total[1] + total[2])

def main(data, path, out=None):
    model, V, counts = load(path), [], {}
    for r, z, _ in listen(model, data, recordings(data, "val")):
        d = "GuitarSet" if r["name"].startswith("gs") else "Guitar-TECHS"; y = truth(r, len(z)); V.append((d, z, y)); counts[d] = counts.get(d, 0) + cal.grid_counts(z, y, list(DELAYS))
    c = cal.choose(np.stack([counts[d] for d in sorted(counts)])[None], list(DELAYS)); level = np.zeros((88, 5))
    for k, (lo, hi) in cal.REGISTERS.items(): level[lo:hi] = c["registers"][k]
    full, streams, rows = {}, {}, []; split = lambda z: {d: (z + level >= 0)[..., h] for h, d in enumerate(DELAYS)}
    for d, z, y in V: u, v = sel.clip_counts(split(z), y, 0); full[d] = full.get(d, 0) + u; streams[d] = streams.get(d, 0) + v
    k = sorted(full); heads = sel.choose(list(DELAYS), np.stack([full[d] for d in k], -2), np.stack([streams[d] for d in k], -2))
    for r, z, quiet in listen(model, data, recordings(data, "test")):
        fr = dl.head_frames(split(z), np.zeros((len(z), 88)), quiet); q = np.arange(0, len(z) * HOP / RATE, .01)
        n = st.counts(st.note_frames(r["notes"], q), st.activity(dl.publish(fr, q, int(MS), CLOCK, int(heads[CLOCK][MS]))[0])); rows.append(dict(name=r["name"], group=group(r), counts=np.asarray(n).tolist()))
    out = out or os.path.splitext(path)[0] + ".exam.json"; json.dump(dict(calibration=c, heads=heads, rows=rows), open(out, "w")); means = []
    for g in sorted({r["group"] for r in rows}):
        s = 100 * np.asarray(sc.metrics(np.array([r["counts"] for r in rows if r["group"] == g], float))["f1"]); means.append(s.mean()); print(f"{g:26s} {len(s):4d} recordings {means[-1]:6.1f}")
    print(f"{'All, equal weight':26s} {len(rows):4d} recordings {np.mean(means):6.1f}" if rows else "no test recordings here (prepare.py --test)"); print("saved", out)
if __name__ == "__main__": main(*sys.argv[1:4])
