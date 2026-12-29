"""Gets the recordings and turns them into 44.1 kHz arrays plus notes [start s, end s, MIDI].
   python prepare.py DATA                 the lessons and the practice set (download 3.4 GB)
   python prepare.py DATA --test          the test recordings too (3.5 GB more, IDMT-SMT-Guitar may not be used commercially)
   python prepare.py DATA --raw FOLDER    where the downloads are or go (default DATA/raw)

Split by player, so testing is always on somebody the model never trained on:
  train  Guitar-TECHS players 1 and 3, GuitarSet players 00 to 04
  val    GuitarSet player 05 and four held-back chord files of player 1: progress and calibration
  test   Guitar-TECHS player 2, and 88 chords of IDMT-SMT-Guitar"""
import argparse, glob, hashlib, json, os, time, urllib.request, xml.etree.ElementTree as ET, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np, soundfile as sf, soxr
import midi

RATE = 44100
HELD_BACK = ("Drop3_m7", "Set1_dim", "Set2_7", "Set3_min")
LESSONS = {"3371780": ("annotation", "audio_mono-mic", "audio_mono-pickup_mix"), "14963133": ("P1_chords", "P1_scales", "P1_singlenotes", "P1_techniques", "P3_music")}
TEST = {"14963133": ("P2_chords", "P2_scales", "P2_singlenotes", "P2_techniques"), "7544110": ("IDMT-SMT-GUITAR_V2",)}

def download(raw, wanted):
    jobs = []
    for record, names in wanted.items():
        with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}", timeout=60) as r: files = {f["key"]: f for f in json.load(r)["files"]}
        jobs += [(name, files[name + ".zip"]) for name in names if not os.path.isdir(os.path.join(raw, name))]
    def get(job):
        name, f = job; path = os.path.join(raw, name + ".zip")
        for again in range(5):
            try:
                h = hashlib.md5()
                with urllib.request.urlopen(f["links"]["self"], timeout=120) as r, open(path, "wb") as out:
                    while part := r.read(1 << 20): out.write(part); h.update(part)
                if "md5:" + h.hexdigest() == f["checksum"]: break
                print("damaged, trying again:", name, flush=True)
            except OSError as e: print("trying again:", name, e, flush=True); time.sleep(20 * (again + 1))
        else: raise SystemExit("could not download " + name)
        with zipfile.ZipFile(path) as z: z.extractall(os.path.join(raw, name + ".part"))
        os.replace(os.path.join(raw, name + ".part"), os.path.join(raw, name)); os.remove(path); print("got", name, flush=True)
    os.makedirs(raw, exist_ok=True)
    with ThreadPoolExecutor(3) as pool: list(pool.map(get, jobs))

def onset_near(x, t):
    """Where the sound really starts near a labelled start: the largest jump in level within 150 ms."""
    a, hop = int((t - 0.2) * RATE), 220
    if a < 0 or a + 90 * hop > len(x): return None
    e = np.log10(np.square(x[a:a + 88 * hop].reshape(-1, hop)).mean(1) + 1e-9); rise = e[4:] - e[:-4]; k = int(rise.argmax())
    return (a + (k + 2) * hop) / RATE - t if rise[k] > 0.7 else None

def labels(path):
    if path.endswith(".mid"): return midi.notes(path)
    if path.endswith(".xml"): return sorted((float(e.findtext("onsetSec")), float(e.findtext("offsetSec")), int(e.findtext("pitch"))) for e in ET.parse(path).iter("event"))
    notes = []
    for a in json.load(open(path))["annotations"]:
        if a["namespace"] != "note_midi": continue
        d = a["data"]; rows = d if isinstance(d, list) else [dict(time=t, duration=u, value=v) for t, u, v in zip(d["time"], d["duration"], d["value"])]
        notes += [(r["time"], r["time"] + r["duration"], int(round(r["value"]))) for r in rows]
    return sorted(notes)

def convert(job):
    name, split, wav, label, out = job
    x, rate = sf.read(wav, dtype="float32", always_2d=True); x = x.mean(1)
    if rate != RATE: x = soxr.resample(x, rate, RATE)
    np.save(os.path.join(out, name + ".npy"), (np.clip(x, -1, 1) * 32767).astype(np.int16))
    notes = [(float(a), float(b), int(n)) for a, b, n in labels(label) if b > a]
    if split in ("train", "val") and label.endswith(".mid"):
        # These labels are a little off in time. onset_near itself reads 10 ms early. The test labels are left untouched.
        starts = [s for i, (s, _, _) in enumerate(notes) if i == 0 or s - notes[i - 1][0] > 0.4]; off = [o for o in (onset_near(x, s) for s in starts[:200]) if o is not None]
        if len(off) >= 5: late = float(np.median(off)) + 0.010; notes = [(a + late, b, n) for a, b, n in notes if b > a + late]
    return dict(name=name, split=split, seconds=len(x) / RATE, notes=notes)

def jobs(raw, out, test):
    find = lambda pattern: sorted(p.replace("\\", "/") for p in glob.glob(os.path.join(raw, "**", pattern), recursive=True) if "__MACOSX" not in p)
    for wav in find("audio/*/*.wav"):       # Guitar-TECHS: GROUP/audio/SOURCE/x_STEM.wav and GROUP/midi/midi_STEM.mid
        parts = wav.split("/"); group, source, stem = parts[-4], parts[-2], parts[-1][:-4].split("_", 1)[-1]; label = "/".join(parts[:-3]) + f"/midi/midi_{stem}.mid"
        if group[:3] not in ("P1_", "P2_", "P3_") or not os.path.exists(label): continue
        split = "test" if group.startswith("P2") else "val" if group == "P1_chords" and stem in HELD_BACK else "train"
        if source == "micamp" and split != "train" or split == "test" and not test: continue       # practice and test are on direct input
        yield f"gt_{group}_{stem}_{source}", split, wav, label, out
    wavs = {os.path.basename(p): p for p in find("*_mic.wav") + find("*_mix.wav")}
    for label in find("*.jams"):            # GuitarSet
        stem = os.path.basename(label)[:-5]
        for source in ("mic", "mix"):
            if not (stem.startswith("05") and source == "mic"): yield f"gs_{stem}_{source}", "val" if stem.startswith("05") else "train", wavs[f"{stem}_{source}.wav"], label, out
    for tag, folder in (("strat", "Fender Strat Clean Neck SC Chords"), ("ibanez", "Ibanez Power Strat Clean Bridge HU Chords")) if test else ():
        for label in find(f"dataset1/{folder}/annotation/*.xml"): stem = os.path.basename(label)[:-4]; yield f"idmt_{tag}_{stem.replace(' ', '_')}", "test", label.replace("/annotation/", "/audio/")[:-4] + ".wav", label, out

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("data"); p.add_argument("--raw"); p.add_argument("--test", action="store_true"); p.add_argument("--nodownload", action="store_true", help="use what is in --raw")
    a = p.parse_args(); raw = a.raw or os.path.join(a.data, "raw"); os.makedirs(a.data, exist_ok=True)
    if not a.nodownload: download(raw, LESSONS); a.test and download(raw, TEST)
    with ProcessPoolExecutor(max(1, min(12, os.cpu_count() - 2))) as pool: index = list(pool.map(convert, jobs(raw, a.data, a.test), chunksize=4))
    json.dump(index, open(os.path.join(a.data, "index.json"), "w"))
    for s in ("train", "val", "test"):
        r = [i for i in index if i["split"] == s]; print(f"{s:6s} {len(r):4d} recordings  {sum(i['seconds'] for i in r) / 3600:5.2f} h  {sum(len(i['notes']) for i in r):6d} notes")
