"""The chord builder. Guitar-TECHS player 1 recorded all 6 strings at frets 0 to 22, one note at a time, about 4 s each. A chord is up to six of
those, each on its own string, strummed with the gaps of real strums, and fingers stop them again. So the true notes are known exactly.
A string that is missing from the recording is made from formulas. No test recording is used."""
import collections, json, os
import numpy as np
R, OPEN = 44100, (40, 45, 50, 55, 59, 64)
NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
QUIET = 38          # a note counts as over when it has fallen this many dB from its loudest moment
X = -1
FIRST = {"E": (0,2,2,1,0,0), "Em": (0,2,2,0,0,0), "E7": (0,2,0,1,0,0), "Em7": (0,2,0,0,0,0), "Emaj7": (0,2,1,1,0,0), "Esus4": (0,2,2,2,0,0), "E9": (0,2,0,1,0,2), "A": (X,0,2,2,2,0), "Am": (X,0,2,2,1,0),
    "A7": (X,0,2,0,2,0), "Am7": (X,0,2,0,1,0), "Amaj7": (X,0,2,1,2,0), "Asus2": (X,0,2,2,0,0), "Asus2/E": (0,0,2,2,0,0), "Asus4": (X,0,2,2,3,0), "D": (X,X,0,2,3,2), "Dm": (X,X,0,2,3,1), "D7": (X,X,0,2,1,2),
    "Dm7": (X,X,0,2,1,1), "Dmaj7": (X,X,0,2,2,2), "Dsus2": (X,X,0,2,3,0), "Dsus4": (X,X,0,2,3,3), "D/F#": (2,0,0,2,3,2), "C": (X,3,2,0,1,0), "C7": (X,3,2,3,1,0), "Cmaj7": (X,3,2,0,0,0), "Cadd9": (X,3,2,0,3,3), "C/G": (3,3,2,0,1,0),
    "G": (3,2,0,0,0,3), "G (4 fingers)": (3,2,0,0,3,3), "G7": (3,2,0,0,0,1), "G/B": (X,2,0,0,3,3), "F": (1,3,3,2,1,1), "Fmaj7": (X,X,3,2,1,0), "B7": (X,2,1,2,0,2), "Am/G": (3,0,2,2,1,0), "Em9": (0,2,0,0,0,2), "All open": (0,0,0,0,0,0)}
MOVED = {"": [(0,2,2,1,0,0), (X,0,2,2,2,0), (X,X,0,2,3,2), (X,3,2,0,1,0)], "m": [(0,2,2,0,0,0), (X,0,2,2,1,0), (X,X,0,2,3,1)], "7": [(0,2,0,1,0,0), (X,0,2,0,2,0)], "m7": [(0,2,0,0,0,0), (X,0,2,0,1,0), (0,X,0,0,0,X)],
    "maj7": [(0,X,1,1,0,X), (X,0,2,1,2,0)], "sus4": [(0,2,2,2,0,0), (X,0,2,2,3,0)], "sus2": [(X,0,2,2,0,0)], "dim7": [(X,X,0,1,0,1)], "9": [(X,1,0,1,1,1)], "5": [(0,2,2,X,X,X), (0,2,X,X,X,X), (X,0,2,2,X,X), (X,0,2,X,X,X), (X,X,0,2,3,X)]}

def ring(f, a, turn, fade, n, M=512):
    """Sum of fading sines: hertz, loudness, phase, dB per second. All samples at once as one matrix product, so six strings take milliseconds."""
    w = 2j * np.pi * f / R - fade * np.log(10) / 20 / R; K = -(-n // M)
    return ((np.exp(np.outer(np.arange(K) * M, w)) * (a * np.exp(1j * turn))).astype(np.complex64) @ np.exp(np.outer(w, np.arange(M))).astype(np.complex64)).real.ravel()[:n]
def rings(f, a, turn, fade, n):
    """The same, but overtones that die early are not computed to the end."""
    live = (90 + 20 * np.log10(np.abs(a) / np.abs(a).max() + 1e-9)) / fade * R; live = np.maximum(live, 64); short = live < n / 4; out = np.zeros(n, np.float32)
    for s in (short, ~short):
        if s.any(): m = max(1, min(n, int(live[s].max()) + 1)); out[:m] += ring(f[s], a[s], turn[s], fade[s], m)
    return out
def fading(f, n, g, tail=1.0):
    """dB per second for every overtone: low strings ring long, high overtones die first."""
    return np.maximum(2.5, tail * 8 * 2 ** ((n - 45) / 26) + tail * g.uniform(8, 32) * (f - f[0]) / 1000) * np.exp(g.normal(0, .3, len(f)))
def damped(x, much):
    """The hand that holds a chord takes treble out while it rings: much = extra dB per second for every kHz (measured on 60 real chords: about 8)."""
    if len(x) < 4096: return x
    F = np.fft.rfft(x, n := 2 ** int(np.ceil(np.log2(len(x))))); f = np.fft.rfftfreq(n, 1 / R); t = np.arange(len(x)) / R; mid = (600, 1200, 2400, 4800); place = np.interp(np.log2(f + 1), np.log2(mid), range(4)); out = np.zeros(len(x), np.float32)
    for i, m in enumerate(mid): out += (np.fft.irfft(F * np.clip(1 - np.abs(place - i), 0, 1), n)[:len(x)] * 10 ** (-much * (m - 600) / 1000 * t / 20)).astype(np.float32)
    return out
def replucked(x, f0, g):
    """The same recorded string, as if picked at another spot. A pick at a fraction p of the string sends out a second, upside-down wave that comes p of a period later: it takes some overtones away. """
    d, much = int(g.uniform(.04, .46) / f0 * R), g.uniform(0, .7); y = x.copy(); y[d:] -= much * x[:-d]; y *= np.sqrt(np.square(x[:8820]).sum() / max(np.square(y[:8820]).sum(), 1e-9))
    return y.astype(np.float32)
def faded(x, habit, g):
    """Every string dies in its own way: most ring on, some fade fast, and now and then a finger touches one and it stops while the others go on. habit: how this string of this guitar tends to fade."""
    t = np.arange(len(x)) / R; u = g.random(); x = x * 10 ** (-np.maximum(-1.5, habit * (g.uniform(-1, 6) if u < .6 else g.uniform(6, 24))) * t / 20)
    if u > .88: a = g.uniform(.15, 2.2); x = x * np.where(t > a, np.exp(-np.maximum(0, t - a) / g.uniform(.02, .15)), 1)
    return x.astype(np.float32)
def name(shape):
    """Name of a moved shape: its lowest string is the root (the C shape's too)."""
    return NAMES[next(OPEN[k] + f for k, f in enumerate(shape) if f >= 0) % 12]

class Guitar:
    """One guitar with its strings, tuning and pickup; stays the same through a piece."""
    def __init__(self, g):
        self.cents = g.normal(0, 4, 6) + g.normal(0, 3); self.stretch = np.array([1.3, .7, .4, 1.1, .6, .4]) * 1e-4 * np.exp(g.normal(0, .3, 6)); self.even = g.normal(0, 1.8, 6); self.habit = np.exp(g.normal(0, .5, 6))
        self.pickup, self.second, self.mix = g.uniform(.05, .28), g.uniform(.05, .28), g.uniform(0, .5) * (g.random() < .5); self.dark, self.steep, self.tail = np.exp(g.uniform(np.log(750), np.log(2300))), g.uniform(4, 7), np.exp(g.normal(0, .3))
        self.high = g.uniform(0, .5); self.wound = g.uniform(0, .5)

class Sim:
    def __init__(self, data): self.whole = self.library(data, "P1")

    def library(self, data, player):
        """{"directinput" or "micamp": {(string, fret): sound}}, the notes that were played one by one, string after string."""
        out, index = {}, {r["name"]: r["notes"] for r in json.load(open(os.path.join(data, "index.json")))}
        for src in ("directinput", "micamp"):
            name = f"gt_{player}_singlenotes_allsinglenotes_{src}"; N = index.get(name, []); place = [(k, f) for k in range(6) for f in range(23)]
            if [n for *_, n in N] != [OPEN[k] + f for k, f in place]: continue      # not the recording we know
            x = np.asarray(np.load(os.path.join(data, name + ".npy")), np.float32) / 32768; out[src] = {}
            for i, (s, e, n) in zip(place, N):
                a = max(0, int((s - .05) * R)); y = x[a:int((s + .15) * R)]; loud = np.sqrt(np.convolve(y * y, np.ones(88) / 88, "same")); a += max(0, int(np.argmax(loud > .12 * loud.max())) - 90); c = x[a:int((e - .06) * R)].copy(); c[:60] *= np.linspace(0, 1, 60); out[src][i] = c
            mid = np.median([np.abs(c[:8820]).max() for c in out[src].values()]); out[src] = {k: c * (.16 / mid) for k, c in out[src].items()}
        return out
    # ---- one string
    def full(self, G, src, k, n, hard, length, g):
        """The recorded string itself, a few cents off like any guitar. Half the time a fret nearby, moved to the right pitch, and always picked at another spot, so the same chord never sounds the same twice. After the recording ends (3.7 s) it fades on."""
        fret = n - OPEN[k]
        if not 0 <= fret <= 22: return None
        near = fret + int(g.choice([-2, -1, 1, 2])) if g.random() < .5 else fret; near = fret if not 0 <= near <= 22 or fret == 0 or near == 0 else near; near = near if (k, near) in self.whole[src] else near + 1; c = self.whole[src][k, near]; far = 2 ** ((fret - near + (G.cents[k] * .7 + g.normal(0, 1.5)) / 100) / 12); n_ = int(length * R); x = np.interp(np.arange(min(n_, int((len(c) - 2) / far))) * far, np.arange(len(c)), c).astype(np.float32)
        x = replucked(x, 440 * 2 ** ((n - 69) / 12), g)
        soft = np.clip((1.1 - hard) * 1.1, 0, .9); x = x if soft == 0 else x * (1 - soft) + np.convolve(x, np.ones(13) / 13, "same").astype(np.float32) * soft          # a strum brushes a string more lightly than a single pluck, so it is duller
        x = damped(x, g.uniform(4, 12) * (.6 if fret == 0 else 1))
        if n_ > len(x): q = 2205; x[-q:] *= np.linspace(1, 0, q); x = np.pad(x, (0, n_ - len(x)))
        return x
    def maths(self, G, k, n, hard, pick, length, g, mute=0):
        """String k sounding MIDI note n: where it is picked and where the pickup sits decide which overtones are loud."""
        fret = n - OPEN[k]; f0 = 440 * 2 ** ((n - 69 + (G.cents[k] + g.normal(0, 1.5)) / 100) / 12); h = np.arange(1, 61); B = G.stretch[k] * 2 ** (fret / 6); f = f0 * h * np.sqrt(1 + B * h * h); h, f = h[f < 9500], f[f < 9500]
        at = lambda q: np.sin(np.pi * h * min(.5, q * 2 ** (fret / 12)))         # a fretted string is shorter, so the pickup sits further along it
        a = np.sin(np.pi * h * pick) / h * (at(G.pickup) + G.mix * at(G.second)) / (1 + (f / (G.dark * (.6 + .8 * hard))) ** G.steep) ** .5 * 10 ** (g.normal(0, 2.5, len(h)) / 20) + 1e-6
        d = fading(f, n, g, G.tail * (.75 if fret == 0 else 1)); d = d * (1 + 9 * mute) + 60 * mute; t0 = g.uniform(0, 2 * np.pi)
        # a string swings in two directions: one fades faster, and the two drift apart, which gives the slow wobble
        slow = g.uniform(.05, .4); off = g.uniform(.05, .5) * np.sqrt(h) * g.choice([-1, 1]); n_ = int(length * R); x = rings(np.concatenate([f, f + off]), np.concatenate([a, a * slow]), np.concatenate([t0 + 0 * h, t0 + g.uniform(0, 6.28, len(h))]), np.concatenate([d, d * .5]), n_)
        t = np.arange(n_) / R; sharp = hard ** 2 * g.uniform(0, 9) / 1200 * np.log(2)          # a hard pick starts a few cents sharp
        if sharp > 1e-3: x = np.interp(t + sharp * .15 * (1 - np.exp(-t / .15)), t, x).astype(np.float32)
        m = min(n_, int(.05 * R)); noise = g.normal(size=m); noise = np.convolve(noise, np.ones(q := int(g.integers(3, 14))) / q, "same") * np.exp(-t[:m] / g.uniform(.0015, .008))
        x = x * (1 - np.exp(-t / g.uniform(.0003, .0015))); x[:m] += (noise * np.abs(x[:4410]).max() * 10 ** (g.uniform(-26, -8) / 20)).astype(np.float32)
        return x

    # ---- a hand
    def grip(self, g):
        u = g.random()
        if u < .45: i = list(FIRST)[g.integers(len(FIRST))]; return i, FIRST[i]
        if u < .85:
            kind = list(MOVED)[g.choice(len(MOVED), p=np.array([6, 6, 3, 3, 2, 1, 1, .5, .5, 4]) / 27)]; s = MOVED[kind][g.integers(len(MOVED[kind]))]; up = int(g.integers(1, 11)); s = tuple(f + up if f >= 0 else X for f in s); return name(s) + kind, s
        base = int(g.integers(0, 10)); s = tuple(int(base + g.integers(0, 4)) if g.random() < .75 else 0 if g.random() < .3 else X for _ in OPEN)      # anything a hand can reach
        return ("Any grip", s) if sum(f >= 0 for f in s) > 1 else self.grip(g)
    def hits(self, shape, down, gap, g):
        """When each string is hit: (string, seconds). gap: middle time between two strings, None: drawn from the real strums."""
        S = [k for k, f in enumerate(shape) if f >= 0]
        if gap is None: gap = np.clip(np.exp(g.normal(np.log(.0075), .62)) if g.random() < .55 else np.exp(g.normal(np.log(.018), .4)), .0008, .06)      # GuitarSet players: 7.5 ms, player 1's slow chords: about 20 ms
        if not down: S = S[::-1]
        d = gap * np.exp(g.normal(0, .42, len(S))) * np.abs(np.diff(S, prepend=S[0])); return list(zip(S, np.cumsum(d)))
    def play(self, events, end, G, g, src):
        """events: (time, string, note, hardness 0-1, dB, pick place, mute), any order; each string rings until its next event (note None: a finger stops it). Sound from 0 to end, and the notes."""
        x, notes, lines = np.zeros(int(end * R) + R, np.float32), [], collections.defaultdict(list)
        for e in sorted(events, key=lambda e: e[0]): lines[e[1]].append(e)
        for k, L in lines.items():
            for i, (t, _, n, hard, db, pick, mute) in enumerate(L):
                if n is None or t >= end: continue
                stop = min(L[i + 1][0] if i + 1 < len(L) else end + .3, end + .3); fall = g.uniform(.004, .012) if i + 1 < len(L) and L[i + 1][2] is not None else g.uniform(.012, .05)       # the pick stops a string faster than a finger
                length = stop - t + 5 * fall; s = self.full(G, src, k, n, hard, length, g); own = s is not None
                if s is None: s = self.maths(G, k, n, hard, pick, length, g, mute)
                elif mute: s = s * np.exp(-np.arange(len(s)) / R * 14 * mute)
                s = faded(s, G.habit[k], g) if len(s) else s
                s = s * (10 ** ((db + G.even[k]) / 20) * (1 if own else .16 / max(np.abs(s[:8820]).max(), 1e-4))); c = int((stop - t) * R); s[c:] *= np.exp(-np.arange(len(s) - c) / R / fall); q = int(t * R); s = s[:len(x) - q]; x[q:q + len(s)] += s
                e = s[:min(c, len(s)) // 882 * 882].reshape(-1, 882); e = 10 * np.log10(np.square(e).mean(1) + 1e-12) if len(e) else np.array([0.]); loud = np.flatnonzero(e > max(e.max() - QUIET, -72)); over = min(stop, t + (loud[-1] + 1) * .02) if len(loud) else stop
                notes.append((t, over, n))
        return x[:int(end * R)], np.array(sorted(notes), np.float64).reshape(-1, 3)
    def thud(self, g):
        """A string held dead by the fretting hand: a short knock without a pitch."""
        m = int(.06 * R); q = int(g.integers(12, 40)); return (np.convolve(g.normal(size=m), np.ones(q) / q, "same") * np.exp(-np.arange(m) / R / g.uniform(.004, .014))).astype(np.float32)

    # ---- a player
    def strums(self, plan, g):
        """plan: [(seconds, shape, down or up, gap or None, hardness, dB, mute, only these strings or None)] -> events and knocks. Fingers lift a moment before the next chord; open strings may ring over."""
        E, dead, last = [], [], None
        for i, (t, shape, down, gap, hard, db, mute, only) in enumerate(plan):
            if last is not None and tuple(shape) != tuple(last):
                lift = t - min(g.uniform(.005, .11), .3 * (t - plan[i - 1][0]))
                for k in range(6):
                    if last[k] >= 0 and shape[k] != last[k] and not (last[k] == 0 and g.random() < .35): E.append((lift + g.uniform(-.004, .012), k, None, 0, 0, 0, 0))
            H = [q for q in self.hits(shape, down, gap, g) if only is None or q[0] in only]; pick, tilt = g.uniform(.07, .32), g.normal(0, 2.5); t0 = H[0][1] if H else 0
            for j, (k, d) in enumerate(H): E.append((max(0, t + d - t0), k, OPEN[k] + shape[k], hard, db + g.normal(0, 2) + tilt * (j / max(1, len(H) - 1) - .5) * 2, pick, mute))
            dead += [(t + g.uniform(0, .03), db) for k in range(6) if shape[k] < 0 and g.random() < .25]; last = shape
        return E, dead
    def piece(self, span, g):
        """A few seconds from the middle of somebody playing: ringing chords, rhythm, or picking. The start may lie before the piece, so old notes are already fading when it begins."""
        end = span / R; lead = g.uniform(0, 5); total = end + lead; G = Guitar(g)
        src = g.choice(["directinput", "directinput", "micamp"]); mood, t, plan, words, picked = g.choice(3, p=[.4, .42, .18]), g.uniform(0, .6), [], [], []; beat = 60 / g.uniform(65, 165); base = g.uniform(-10, 0); chords = [self.grip(g) for _ in range(int(g.integers(1, 5)))]; i = 0
        while t < total - .05:
            word, shape = chords[i % len(chords)] if g.random() < .8 else self.grip(g); i += 1; words.append((t, word)); hard = float(np.clip(g.normal(.5, .22), .05, 1)); db = base + 10 * (hard - .5) + g.normal(0, 1.5)
            if mood == 0: plan.append((t, shape, g.random() < .75, None, hard, db, 0, None)); t += float(np.exp(g.uniform(np.log(.7), np.log(6.5))))
            elif mood == 1:
                mute = g.uniform(.3, 1) if g.random() < .12 else 0
                for b in range(int(g.choice([2, 4, 4, 8]))):
                    if b == 0 or g.random() < .68:
                        down = b % 2 == 0; S = [k for k in range(6) if shape[k] >= 0]; few = None if down and g.random() < .75 else S[-int(g.integers(2, 5)):] if not down or g.random() < .5 else S[:int(g.integers(2, 5))]
                        plan.append((t + abs(g.normal(0, .012)), shape, down, None, hard, db + (0 if b % 4 == 0 else -2) + g.normal(0, 1), mute, few))
                    t += beat / 2
            else:
                S = [k for k in range(6) if shape[k] >= 0]; plan.append((t, shape, True, None, hard, db, 0, S[:1])); step = beat / g.choice([2, 2, 3, 4])
                for b in range(1, int(g.integers(4, 13))): picked.append((t + b * step + g.normal(0, .006), S[g.integers(len(S))], shape, hard, db + g.normal(0, 2))); 
                t += step * b + beat / 2
        E, dead = self.strums(plan, g); E += [(max(0, a), k, OPEN[k] + s[k], h, d, g.uniform(.07, .32), 0) for a, k, s, h, d in picked]; x, notes = self.play(E, total, G, g, src)
        for a, d in dead: s = self.thud(g) * 10 ** ((d + g.uniform(-14, 0)) / 20) * .3; q = int(a * R); s = s[:max(0, len(x) - q)]; x[q:q + len(s)] += s
        a = len(x) - span; x = x[a:]; notes[:, :2] -= a / R; notes = notes[(notes[:, 1] > .03) & (notes[:, 0] < end)]; return x, notes
    def pile(self, span, g):
        """Not music: up to six guitars pluck any string at any fret at any moment, 1 to 40 notes in every 4 seconds. Every note is a whole recorded string: it rings out, or a finger stops it. So knowing chord shapes does not help, only listening."""
        end = span / R; x, notes, lines = np.zeros(int(end * R), np.float32), [], collections.defaultdict(list)
        for w in np.arange(0, end, 4):
            for t in w + g.uniform(0, min(4, end - w), int(g.integers(1, 41))):
                k = int(g.integers(6)); E = lines[int(g.integers(6))]; E.append((float(t), k, OPEN[k] + int(g.integers(23)), float(g.uniform(.05, 1)), g.uniform(-12, 5), .2, 0))
                if g.random() < .5: E.append((float(t + g.uniform(.15, 3)), k, None, 0, 0, 0, 0))
        for E in lines.values(): y, n = self.play(E, end, Guitar(g), g, g.choice(["directinput", "directinput", "micamp"])); x += y; notes += n.tolist()
        return x, np.array(sorted(notes), np.float64).reshape(-1, 3)

# ---- a bank of built playing, made once before a training (building is slower than learning)
def _one(q):
    data, kind, seed, long = q; global _sim
    if "_sim" not in globals(): _sim = Sim(data)
    g = np.random.default_rng((29 if kind == "chords" else 31, seed)); x, n = _sim.piece(long, g) if kind == "chords" else _sim.pile(long, g)
    return (x * (.9 / max(np.abs(x).max(), .9)) * 32767).astype(np.int16), n.round(4).tolist()
def bank(data, hours=5, seconds=30, workers=None):
    """chords.npy and .json in the data folder: hours of somebody playing, in pieces of 30 seconds; piles.npy and .json: a fifth of that in random notes. Does nothing if they are there."""
    import multiprocessing, time; from concurrent.futures import ProcessPoolExecutor
    t = time.time(); long = seconds * R
    for kind, h in (("chords", hours), ("piles", hours / 5)):
        here, count = os.path.join(data, kind + ".json"), max(2, round(h * 3600 / seconds))
        if os.path.exists(here) and len(json.load(open(here))["notes"]) >= count: continue
        m = np.lib.format.open_memmap(os.path.join(data, kind + ".npy"), "w+", np.int16, (count * long,)); N = []
        with ProcessPoolExecutor(workers or min(10, os.cpu_count()), mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, (x, n) in enumerate(pool.map(_one, [(data, kind, s, long) for s in range(count)])):
                m[i * long:(i + 1) * long] = x; N.append(n)
                if i % 20 == 19: print(f"[{(time.time() - t) / 60:5.1f} min] built {i + 1} of {count} pieces of {kind}", flush=True)
        m.flush(); del m; json.dump(dict(long=long, notes=N), open(here + ".new", "w")); os.replace(here + ".new", here); print(f"[{(time.time() - t) / 60:5.1f} min] {h:g} hours of {kind} ready", flush=True)
