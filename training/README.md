# Training (version 0.1)

This trains the version 0.1 model. Version 0.2 uses a different network, and its training code isn't here yet. Model files made here work with the app from the [v0.1.0 tag](https://github.com/FairlyLittleAlchemist/little-guy/tree/v0.1.0), not with the current one.

The scripts download the recordings, build the chords, train the model, test it and export it for the app.

You need an NVIDIA graphics card with 8 GB, Python 3.10 or newer, git, and about 20 GB of free disk space. It was made and tested on Windows 11 with an RTX 4070 laptop. Linux should work but was not tried.

## Do it

```
cd training
python -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python prepare.py data --test
python train.py data --name mine --from little-guy.pt --lr 3e-4 --steps 2500
python exam.py data runs/mine.pt
python export.py runs/mine.pt runs/mine.exam.json ../engine/little-guy.bin
```

Then run `build.ps1` in the main folder of the v0.1.0 tag, and the app has your version. The PyTorch line matters on Windows: without it you get a version that cannot use the graphics card.

| Step | Time on that laptop |
|---|---|
| Download (6.8 GB, or 3.4 GB without `--test`) | hours if Zenodo is slow |
| Prepare the recordings | under a minute |
| Build 5 hours of chords (first training only) | 5 to 10 minutes |
| Teach him more: 2,500 steps | about 35 minutes |
| Teach him from nothing: 8,000 steps | about 2 hours |
| Test | about 5 minutes |

To start from nothing, leave out `--from`, `--lr` and `--steps`. If a run stops, give the same line again with `--resume`.

## The recipe

**Who he is.** 86,885 learned numbers, and every learned layer is attention (`model.py`). He hears 300 frequency bands through three windows, every 20 ms. Each of the 88 notes looks at the places where its overtones lie, then at its own last second, then at the other notes. He gives five answers, for the sound of 0, 20, 40, 80 and 160 ms ago.

**His lessons.** Each lesson is 3.8 seconds long, and one step is 24 lessons.
- About 45%: real playing from Guitar-TECHS and GuitarSet. Electric guitar counts three times, and half the time the fullest of three places is picked.
- About 45%: chords built from real strings (`chords.py`). One player recorded every string at every fret, so a chord is up to six of those recordings, strummed with the timing of real strums. That way the true notes are known exactly. Half of them go through an amp and a room.
- About 10%: things that are not music. Mostly random piles of strings, so that knowing chord shapes does not help, plus knocks, hiss and silence.
- Every lesson gets another tone, level, hum and hiss, and sometimes clipping.

**What counts more.** The first quarter second of a note, its neighbours, notes that would turn the chord into a similar one, overtones, and low notes that are not there. When a note ends he has to let go of it.

**Settings.** AdamW, weight decay 0.001, one-cycle learning rate up to 0.001 (0.0003 when teaching on), gradients clipped at 1, 32-bit numbers. No other model is copied.

**Who is in which set.** Split by player, so he is never tested on somebody he learned from.

| Set | Players |
|---|---|
| Lessons | Guitar-TECHS 1 and 3, GuitarSet 00 to 04 |
| Practice (progress and levels) | GuitarSet 05, four held-back chord files of Guitar-TECHS 1 |
| Test | Guitar-TECHS 2, 88 fading chords of IDMT-SMT-Guitar |

## How the released one was really made

**You cannot get exactly him from nothing with this folder.** He had a longer road, and the code of his first three stages is not here, because it used an older chord builder that we threw away for sounding bad. Those stages also ignored the third of a second after a note ends, which we fixed later.

1. JIT-MPE as released was given guitar lessons by us.
2. Little guy started from nothing and copied that model's answers, also on random noises. The true notes counted for a fifth. 6,000 steps, and the version of step 3,500 went on.
3. True notes at full weight, plus a little copying from a bigger version of himself. 4,000 steps. This is `before-last-lessons.pt`.
4. 2,500 steps with the recipe above, at 0.0003. This is `little-guy.pt`, the one in the app. One difference: about 7% of these lessons were still random piles from the old builder.

To repeat stage 4 with today's lessons:

```
python train.py data --name again --from before-last-lessons.pt --lr 3e-4 --steps 2500
```

What we measured, one run each:

| | Main test (`exam.py`) | Our strum test |
|---|---|---|
| After stage 3 | **92.8** | 91.2 |
| After stage 4, released | 92.0 | **92.7** |
| From nothing with this recipe, but the older built chords | 90.7 | 91.5 |

- Stage 4 made him better at strums and made up about half as many notes, but it cost points on chords that fade away. The strum test is built with the same chord builder as his lessons, so it is a little kind to him. It is not in this folder.
- From nothing with today's built chords has not been run to the end yet, so there is no score for it.
- Another `--seed` can land a little higher or lower, so do not read much into small differences.

`exam.py` with `little-guy.pt` gives the version 0.1 scores, and `export.py` then gives exactly the file that is in the app.

## Files

| File | What |
|---|---|
| `prepare.py`, `midi.py` | downloads the recordings and turns them into sound and notes |
| `chords.py` | builds chords from single recorded strings |
| `model.py` | Little guy |
| `train.py` | the lessons |
| `exam.py` | the test, with JIT-MPE's scoring rules |
| `jitter.py` | counts how often notes blink |
| `export.py` | puts him into the app |
| `little-guy.pt`, `before-last-lessons.pt` | the released one, and him before his last lessons |

## Whose work this uses

The sound front end, the places of the overtones and the scoring rules are from [JIT-MPE](https://github.com/Frieve-A/jit-mpe) (MIT), which `requirements.txt` installs. The recordings belong to their makers and are not in this repository. GuitarSet and Guitar-TECHS are CC BY 4.0. IDMT-SMT-Guitar is CC BY-NC-ND 4.0: it is only used for testing, never for teaching, and you may not use it commercially. More in [THIRD_PARTY.md](../THIRD_PARTY.md).
