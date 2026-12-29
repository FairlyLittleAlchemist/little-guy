"""Teaches Little guy on true notes.
   from nothing:              python train.py DATA --name mine
   on from the released one:  python train.py DATA --name mine --from little-guy.pt --lr 3e-4 --steps 2500
   carry on after a stop:     the same line and --resume
Needs an NVIDIA card with 8 GB. The first run also builds the chords (chords.py). The result is runs/NAME.pt."""
import argparse, json, os, queue, threading, time

import numpy as np
import torch
from torch.nn import functional as F

import chords, exam
from model import DELAYS, FRONT, HOP, RATE, Frontend, LittleGuy

T, BURN = 192, 16           # a lesson is 192 frames of 20 ms, the first 16 only warm him up

class Data:
    def __init__(self, data, span):
        self.span = span
        self.recs = [r for r in exam.recordings(data, "train") if r["seconds"] > span / RATE + 0.5]
        self.audio = [np.load(os.path.join(data, r["name"] + ".npy"), mmap_mode="r") for r in self.recs]
        self.notes = [np.array(r["notes"], np.float64).reshape(-1, 3) for r in self.recs]
        # Guitar-TECHS (electric guitar) counts three times
        w = np.array([r["seconds"] * (3 if r["name"].startswith("gt") else 1) for r in self.recs]); self.w = w / w.sum()
        self.bank = {}      # what chords.py built before the training: sound, how long a piece is, the notes of every piece
        for kind in ("chords", "piles"): b = json.load(open(os.path.join(data, kind + ".json"))); self.bank[kind] = np.load(os.path.join(data, kind + ".npy"), mmap_mode="r"), b["long"], [np.array(n, np.float64).reshape(-1, 3) for n in b["notes"]]

    def real(self, g):
        best = -1
        for _ in range(3 if g.random() < 0.5 else 1):   # half the time, the fullest of three places
            j = g.choice(len(self.recs), p=self.w); b = int(g.integers(0, len(self.audio[j]) - self.span)); n = self.notes[j]
            n = n[(n[:, 0] > b / RATE) & (n[:, 0] < (b + self.span) / RATE)]
            much = 2 * (n[:, 2] <= 47).sum() + (np.diff(np.sort(n[:, 0])) < 0.03).sum()   # low strings and strums
            if much > best: best, i, a = much, j, b
        n = self.notes[i].copy(); n[:, :2] -= a / RATE
        return self.audio[i][a:a + self.span].astype(np.float32) / 32768, n[(n[:, 1] > 0) & (n[:, 0] < self.span / RATE)]

    def cut(self, kind, g):
        """A random place in the bank."""
        bank, long, built = self.bank[kind]; i = int(g.integers(len(built))); k = int(g.integers(0, long - self.span)); n = built[i].copy(); n[:, :2] -= k / RATE; a = i * long + k
        return bank[a:a + self.span].astype(np.float32) / 32768, n[(n[:, 1] > 0.03) & (n[:, 0] < self.span / RATE)]

    def made(self, g):
        """Built chords (chords.py). Half of them go through an amp and a room later on."""
        return self.cut("chords", g)

    def wild(self, g):
        """Anything at all, musical or not, whose true answer is known: random piles of whole recorded strings, or knocks, hiss and silence (no notes)."""
        if g.random() < 0.7: return self.cut("piles", g)
        S = self.span; x, notes = np.zeros(S, np.float32), []
        for _ in range(int(g.integers(0, 12))):
            k, n = int(g.integers(0, S - 9000)), int(g.integers(50, 9000))
            x[k:k + n] += (g.normal(size=n) * np.exp(-np.arange(n) / g.uniform(20, 3000)) * g.uniform(0.01, 0.3)).astype(np.float32)
        return x, np.array(notes, np.float64).reshape(-1, 3)

    def labels(self, notes, g, start):
        """y [T, 88]: is the note on. w [T, 88]: how much each answer counts."""
        y, w, decoy = np.zeros((T, 88), np.uint8), np.ones((T, 88), np.float32), np.zeros((T, 88), np.uint8)
        row = lambda t: int(np.clip(np.ceil(((t - start) * RATE - 441) / HOP - 1), 0, T))
        notes = notes[(notes[:, 2] >= 21) & (notes[:, 2] <= 108)]
        for s, e, n in notes:       # just ended
            y[row(e):row(e + 0.3), int(n) - 21] = 2
        for s, e, n in notes:
            a, b, k = row(s), row(e), int(n) - 21
            y[a:b, k] = 1
        for s, e, n in notes:       # the first quarter second matters most, and so do the neighbours
            a, k = row(s), int(n) - 21
            if s >= start - 0.1:
                lo, hi = max(0, k - 2), min(88, k + 3)
                w[a:a + 13, lo:hi] = np.maximum(w[a:a + 13, lo:hi], 2.5); w[a:a + 13, k] = 5
        if g.random() < 0.6 and len(notes):    # notes of chords that are almost right count more, so he learns to leave them out
            groups = []
            for s, e, n in notes[np.argsort(notes[:, 0])]:
                if e - s < 0.12: continue
                if groups and s - groups[-1][0] < 0.12: groups[-1][1].add(int(n))
                else: groups.append((s, {int(n)}))
            for s, want in groups:
                q, u = set(want), g.random()
                if u < 0.5:          # the decoy: one string wrong, a string too many, or another chord
                    v = g.random()
                    if v < 0.65:
                        n = g.choice(sorted(q)); q.discard(n); q.add(int(n + g.choice([-2, -1, -1, 1, 1, 2])))
                    elif v < 0.85: q.add(int(g.integers(40, 80)))
                    else: q = set(groups[g.integers(len(groups))][1])
                a, b = row(s - g.uniform(0.05, 0.6)), row(s + g.uniform(0.3, 1.0))
                decoy[a:b] = 0
                decoy[a:b, [n - 21 for n in q if 21 <= n <= 108]] = 1
            w[(decoy == 1) & (y == 0)] = 5   # in the decoy but not played
        # the notes he likes to make up: overtones of a sounding note, and the low strings
        on, risky = y == 1, np.zeros((T, 88), bool)
        for d in (12, 19, 24): risky[:, d:] |= on[:, :-d]; risky[:, :-d] |= on[:, d:]
        risky[:, :27] = True
        w[risky & (y == 0)] = np.maximum(w[risky & (y == 0)], 2.5)
        w[y == 2] = 1; w[:BURN] = 0       # a note that has ended is off
        return y == 1, w

def loader(data, batch, seed, made, threads=8):
    out = queue.Queue(12)
    def work(k):
        g = np.random.default_rng((seed, k)); lead = (data.span - HOP * T) / RATE
        while True:
            xs, ys, ws, amp = [], [], [], []
            for _ in range(batch):
                kind = "wild" if g.random() < 0.1 else "made" if g.random() < made else "real"; x, n = getattr(data, kind)(g); amp.append(kind == "made" and g.random() < 0.5)
                y, w = data.labels(n, g, lead); xs.append(x); ys.append(y); ws.append(w)
            out.put([torch.from_numpy(np.stack(v)) for v in (xs, ys, ws)] + [torch.tensor(amp)])
    for k in range(threads): threading.Thread(target=work, args=(k,), daemon=True).start()
    return out

def rough_up(x):
    """Other pickups, levels, hum, hiss and clipping."""
    B, S, dev = *x.shape, x.device
    r = lambda lo, hi, *s: torch.rand(B, *(s or (1,)), device=dev) * (hi - lo) + lo
    f = torch.fft.rfft(x)
    pos = torch.linspace(0, 1, f.shape[1], device=dev).clamp_min(1e-5).log2().div(17).add(1).clamp(0, 1) * 7
    knots, i = r(-7, 7, 9), pos.long().clamp(max=7)
    db = knots[:, i] * (1 - (pos - i)) + knots[:, i + 1] * (pos - i)
    x = torch.fft.irfft(f * 10 ** (db / 20), n=S)
    x = x / x.abs().amax(1, keepdim=True).clamp_min(1e-3) * 10 ** (r(-26, -1) / 20)
    t = torch.arange(S, device=dev)[None] / RATE
    mains = torch.where(torch.rand(B, 1, device=dev) < 0.7, 50.0, 60.0) * r(0.998, 1.002)
    hum = sum(torch.sin(2 * np.pi * k * mains * t + r(0, 6.28)) * r(0, 1) for k in (1, 2, 3, 4, 5, 7))
    x = x + hum * 10 ** (r(-85, -48) / 20) + torch.randn_like(x) * 10 ** (r(-95, -58) / 20)
    drive = r(1, 5)
    return torch.where(torch.rand(B, 1, device=dev) < 0.2, torch.tanh(x * drive) / drive, x)

def realistic(x):
    """An amp and a room for the built chords, on the graphics card. Timing stays in place."""
    B, S, dev = *x.shape, x.device
    r = lambda lo, hi, *s: torch.rand(B, *(s or (1,)), device=dev) * (hi - lo) + lo
    some = lambda p: torch.rand(B, 1, device=dev) < p
    level = lambda v: v / v.abs().amax(1, keepdim=True).clamp_min(1e-4)
    x = level(x)
    # fingers: a few short scrapes and clicks at random places
    t = torch.arange(S, device=dev)[None, None] / RATE; at, fall, loud = r(0, S / RATE, 6, 1), 10 ** r(-2.7, -1.2, 6, 1), 10 ** (r(-55, -28, 6, 1) / 20) * (torch.rand(B, 6, 1, device=dev) < 0.4)
    env = (torch.where(t >= at, torch.exp(-(t - at).clamp_min(0) / fall), 0) * loud).sum(1); hiss = torch.randn_like(x); x = x + env * (hiss - torch.roll(hiss, 1, 1))
    # compressor: quiet tails come up
    p = torch.nn.functional.pad(x[:, None] ** 2, (1023, 0)); env = torch.nn.functional.avg_pool1d(p, 1024, 1)[:, 0].clamp_min(1e-10).sqrt()
    gain = (env / 10 ** (r(-35, -12) / 20)).clamp_min(1) ** (1 / r(1.5, 6) - 1); x = level(torch.where(some(0.5), x * gain, x))
    # amp: from clean to crunchy
    drive, lean = torch.exp(r(0, 2.3)), r(-0.3, 0.3); x = level(torch.where(some(0.4), torch.tanh(drive * x + lean) - torch.tanh(lean), x))
    # speaker box and room, as one filter
    n = S + RATE // 2; f = torch.fft.rfftfreq(n, 1 / RATE, device=dev)[None].clamp_min(1)
    box = 1 / torch.sqrt(1 + (r(60, 110) / f) ** 4) / torch.sqrt(1 + (f / r(3500, 7000)) ** 6)
    db = sum(r(-6, 6) * torch.exp(-(torch.log2(f / torch.exp2(r(7, 12.3))) / r(0.2, 0.8)) ** 2) for _ in range(3)); box = torch.where(some(0.5), box * 10 ** (db / 20), torch.ones_like(box))
    m = RATE // 2; q = torch.arange(m, device=dev)[None] / RATE; room = torch.randn(B, m, device=dev) * torch.exp(-6.9 * q / r(0.1, 0.5)); room[:, :int(0.004 * RATE)] = 0
    room = room / room.norm(dim=1, keepdim=True) * 10 ** (r(-28, -9) / 20) * some(0.4); room[:, 0] = 1
    return torch.fft.irfft(torch.fft.rfft(x, n=n) * box * torch.fft.rfft(room, n=n), n=n)[:, :S]

def loss_of(z, y, w):
    """z [B, T, 88, 5]: output with delay d at row t describes row t - d."""
    total = 0
    for j, d in enumerate(DELAYS):
        a, b, c = z[:, d:, :, j].float(), y[:, :T - d], w[:, :T - d]
        total = total + (F.binary_cross_entropy_with_logits(a, b, reduction="none") * c).sum() / c.sum().clamp_min(1)
    return total / len(DELAYS)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data"); p.add_argument("--name", required=True); p.add_argument("--from", dest="source", help="start from this model"); p.add_argument("--resume", action="store_true")
    p.add_argument("--steps", type=int, default=8000); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--batch", type=int, default=24); p.add_argument("--parts", type=int, default=4, help="more parts need less memory, the update stays the same")
    p.add_argument("--made", type=float, default=0.5, help="share of built chords"); p.add_argument("--bank", type=float, default=5, help="hours of chords to build"); p.add_argument("--seed", type=int, default=1); p.add_argument("--check", type=int, default=1000, help="save and test every so many steps")
    a = p.parse_args(); os.makedirs("runs", exist_ok=True); torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True
    model, front, done, saved = LittleGuy(), Frontend(windows=FRONT, chunk_rows=4096).cuda(), 0, f"runs/{a.name}.resume.pt"
    usual = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "little-guy.pt"), map_location="cpu", weights_only=True)["model"]
    model.mean.copy_(usual["mean"]); model.std.copy_(usual["std"])      # the usual level of every band, from JIT-MPE: the only numbers a run from nothing takes over
    if a.source: model.load_state_dict(torch.load(a.source, map_location="cpu", weights_only=True)["model"])
    model = model.cuda(); params = list(model.parameters()); opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-3); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.08)
    if a.resume and os.path.exists(saved):
        c = torch.load(saved, map_location="cpu", weights_only=True); done = c["step"]; model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); torch.manual_seed(a.seed + done)
    chords.bank(a.data, a.bank); batches = loader(Data(a.data, front.max_length + HOP * T), a.batch, a.seed + 1000003 * done, a.made)
    print(f"{a.name}: {sum(q.numel() for q in params)} values, {a.steps} steps", flush=True); model.train(); since, seen = time.time(), []
    for step in range(done + 1, a.steps + 1):
        x, y, w, amp = (v.cuda(non_blocking=True) for v in batches.get())
        if amp.any(): x[amp] = realistic(x[amp])
        opt.zero_grad(set_to_none=True); loss = 0
        for part in torch.arange(a.batch, device="cuda").chunk(a.parts):
            with torch.no_grad(): f = front(rough_up(x[part]), front.max_length + HOP, T)
            some = loss_of(model(f)[0], y[part].float(), w[part]) / a.parts; some.backward(); loss = loss + some.detach()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 1.0)): opt.step()
        sched.step(); seen = seen[-49:] + [loss]
        if step % 10 == 0: spent = (time.time() - since) / 60; print(f"step {step} of {a.steps}  loss {torch.stack(seen).mean():.4f}  {spent:.1f} min gone, about {spent / (step - done) * (a.steps - step):.0f} min left", flush=True)
        if step % a.check == 0 or step == a.steps:
            state = {k: v.cpu() for k, v in model.state_dict().items()}; torch.save(dict(options=model.options, model=state, step=step), f"runs/{a.name}.pt")
            torch.save(dict(model=state, opt=opt.state_dict(), sched=sched.state_dict(), step=step), saved + ".new"); os.replace(saved + ".new", saved)
            torch.cuda.empty_cache(); model.eval(); print(f"   practice score {exam.practice(model, a.data):.1f}", flush=True); model.train(); torch.cuda.empty_cache()
    print("done. Now: python exam.py", a.data, f"runs/{a.name}.pt", flush=True)

if __name__ == "__main__": main()
