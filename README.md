# Little guy

A small Windows app that listens to your guitar and shows the chord you're playing.

<img src="app/screenshot.png" width="300" alt="Little guy showing an Am chord">

It uses a small neural network (about 110,000 parameters, 450 KB) and runs on the CPU. Everything happens on your PC and it works offline.

There's also a [Rocksmith 2014 version](https://github.com/FairlyLittleAlchemist/little-guy-rocksmith).

## Install

1. Download `LittleGuy.exe` from [Releases](../../releases/latest) and run it. There is no installer.
2. Click the device name at the bottom and pick your guitar input.

You need 64-bit Windows 10 or 11 and a guitar going into an audio interface. The exe isn't signed, so Windows may show a warning. Click *More info*, then *Run anyway*.

## Known issues

- It misses quiet notes, and sometimes notes that are doubled in big chords.
- It only knows which notes are sounding, not where you play them. The diagram shows the most likely place in standard tuning, so it can differ from your hand position. It's less reliable high on the neck.

## Accuracy

Frame F1 at 50 ms, using the scoring rules from the JIT-MPE paper. None of these recordings were used for training.

| | Recordings | Little guy 0.2 | JIT-MPE (released) | JIT-MPE (retrained on guitar) |
|---|---|---|---|---|
| Chords | 28 | 96.0 | 93.4 | 95.5 |
| Scales | 12 | 94.7 | 93.8 | 94.1 |
| Single notes | 1 | 95.5 | 93.2 | 94.2 |
| Techniques | 5 | 84.3 | 72.2 | 83.1 |
| Chords fading out, IDMT | 88 | 93.6 | 95.7 | 94.3 |
| Average of the five | 134 | 92.8 | 89.7 | 92.2 |

The released JIT-MPE wasn't made for guitar only, so that comparison isn't entirely fair to it. The gap to the retrained one is small, and each model was only trained once, so don't read too much into it. Little guy is also a bit bigger than JIT-MPE (about 111,000 parameters against 85,000).

The first four rows are player 2 from [Guitar-TECHS](https://zenodo.org/records/14963133). The last one is from [IDMT-SMT-Guitar](https://zenodo.org/records/7544110), which was only used for testing.

## Building

Install Visual Studio 2022 or newer with C++ and run `.\build.ps1`. The exe ends up in `out`.

- `engine`: the model and the C++ code that runs it
- `app`: the window, audio input and chord names
- `tools`: tests
- `training`: training code for version 0.1. Version 0.2 uses a different network and its training code isn't up yet.

## Credits

Built on JIT-MPE, and trained on GuitarSet and Guitar-TECHS. The diagram uses chord shapes from chords-db and note counts from GuitarSet and DadaGP. Details are in [THIRD_PARTY.md](THIRD_PARTY.md). MIT license.
