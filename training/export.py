"""Puts a trained Little guy into the app: one flat file of 32-bit floats for engine/littleguy.h.
   python export.py MODEL.pt MODEL.exam.json ../engine/little-guy.bin        then run build.ps1"""
import json, sys
import numpy as np, torch
model, exam, out = sys.argv[1:4]
s = torch.load(model, map_location="cpu", weights_only=True); o, m = s["options"], s["model"]
assert (o["kind"], o["d"], o["spectral"], o["depth"], o["reach"], o["inner"]) == ("T", 32, 2, 2, 48, 8)
flat, count = [], 0
def put(name, turn=False):      # turn: matrices are stored input first, which is quicker to multiply
    global count
    t = m[name].float(); t = t.T if turn else t; flat.append(t.contiguous().numpy().astype("<f4").ravel()); count += t.numel()
def line(n, bias=True): put(n + ".weight", True); bias and put(n + ".bias")
def norm(n): put(n + ".weight"); put(n + ".bias")
def attend(n): norm(n + ".norm"); line(n + ".qkv", False); line(n + ".out")
def feed(n): norm(n + ".net.0"); line(n + ".net.1"); line(n + ".net.3")
put("mean"); put("std"); line("embed"); put("where")
for i in range(2): put(f"spectral.{i}.0.bias"); attend(f"spectral.{i}.0"); feed(f"spectral.{i}.1")
put("prefer"); put("note"); norm("hn"); line("hq"); line("hkv"); line("hout"); put("hint.weight")
put("lag")
for i in range(2): attend(f"time.{i}"); feed(f"feed.{i}.0"); put(f"across.{i}.bias"); attend(f"across.{i}"); feed(f"feed.{i}.1")
norm("end"); line("out")
assert count == sum(v.numel() for v in m.values()), "a part was left out"
level = np.zeros(88, "<f4")      # what is added to each note's answer, from the exam's practice set
for r, v in json.load(open(exam))["calibration"]["registers"].items(): a, b = map(int, r.split("-")); level[a - 21:b - 20] = v[2]
data = b"LGUY0001" + np.concatenate(flat + [level]).astype("<f4").tobytes(); open(out, "wb").write(data); print(count, "values,", len(data), "bytes")
