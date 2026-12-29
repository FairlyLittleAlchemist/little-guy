"""How calm is he? Counts drop-outs and flashes on the test recordings.   python jitter.py DATA MODEL.pt [EXAM.json]
  drop-out  a note goes away and is back within 0.1 s, although it was not picked again
  flash     a note is shown for 0.06 s or less
As in the app: the answer that is 40 ms late, the levels from exam.py (run that first), silence below -62 dB. With and without the app's hold rule."""
import json, os, sys
import numpy as np
from exam import listen, recordings
from model import HOP, RATE, load

QUIET, STEP = -62, HOP / RATE

def shown(z, loud, hold):
    """The notes on screen, [frames, 88]. hold: a note stays until it is clearly gone or something new is played (hold() in engine/littleguy.h)."""
    yes = z >= 0
    if not hold: return yes & loud[:, None]
    on, low, since, out = np.zeros(88, bool), np.zeros(88, int), 0, np.zeros(z.shape, bool)
    for t in range(len(z)):
        since = 0 if (yes[t] & ~on).any() else since + 1; low = np.where(yes[t], 0, low + 1)
        on = loud[t] & (yes[t] | (on & (z[t] >= -4) & ~((since <= 15) & (low >= 3)))); out[t] = on
    return out

def count(on, notes):
    drops = flashes = 0
    for n in range(88):
        c = np.diff(np.r_[0, on[:, n].astype(int), 0]); start, end = np.flatnonzero(c == 1), np.flatnonzero(c == -1); flashes += int((end - start <= 3).sum()); picks = np.array([s for s, _, k in notes if k - 21 == n])
        for gone, back in zip(end[:-1], start[1:]): drops += back - gone <= 5 and not ((picks > gone * STEP - .1) & (picks < back * STEP + .05)).any()
    return int(drops), flashes

def main(data, path, exam=None):
    level, total, minutes = np.zeros(88), {True: np.zeros(2), False: np.zeros(2)}, 0
    for k, v in json.load(open(exam or os.path.splitext(path)[0] + ".exam.json"))["calibration"]["registers"].items(): lo, hi = map(int, k.split("-")); level[lo - 21:hi - 20] = v[2]
    for r, z, _ in listen(load(path), data, recordings(data, "test")):
        x = np.load(os.path.join(data, r["name"] + ".npy"))[:len(z) * HOP].reshape(-1, HOP) / 32768; loud = 10 * np.log10(np.square(x).mean(1) + 1e-20) >= QUIET; playing = np.zeros(len(z), bool)
        for s, e, _ in r["notes"]: playing[int(s / STEP):int(e / STEP) + 1] = True
        minutes += playing.sum() * STEP / 60
        for hold in total: total[hold] += count(shown(z[:, :, 2] + level, loud, hold), r["notes"])
    print(f"{minutes:.0f} minutes of playing"); [print(f"{'with' if h else 'without'} hold: {d / minutes:.1f} drop-outs and {f / minutes:.1f} flashes a minute ({d:.0f} and {f:.0f})") for h, (d, f) in total.items()]
if __name__ == "__main__": main(*sys.argv[1:4])
