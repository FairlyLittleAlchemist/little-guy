# Little guy

Play a chord on your guitar and Little guy tells you which one it is, live.

<img src="app/screenshot.png" width="300" alt="The window: the chord name Am, a chord box and the notes">

He is a tiny neural network, about 87,000 numbers, so he runs on a normal processor. No graphics card, no internet, nothing to install.

## Get him

1. Download **LittleGuy.exe** from the [latest release](../../releases/latest) and open it.
2. Click the name at the bottom to pick your guitar input.
3. Play.

To remove him, delete the file.

You need 64-bit Windows 10 or 11 and a guitar plugged into an audio interface. Windows may say it does not know this program, because it is not signed: choose *More info*, then *Run anyway*.

## Scores

How well he hears notes, from 0 to 100 (F1: missed notes and made-up notes both cost points). He has 50 ms to answer. The test is 134 recordings that he never learned from, scored with JIT-MPE's own rules.

| | Recordings | Little guy | JIT-MPE as released | JIT-MPE's design, taught guitar by us |
|---|---|---|---|---|
| Chords | 28 | **95.8** | 93.4 | 95.2 |
| Scales | 12 | 94.2 | 93.8 | **94.6** |
| Single notes | 1 | **96.0** | 93.2 | 94.0 |
| Techniques (bends, palm mutes, harmonics) | 5 | **83.1** | 72.2 | 79.3 |
| Short clips that fade out | 88 | 91.1 | **95.7** | 93.5 |
| **All five, each counting the same** | 134 | **92.0** | 89.7 | 91.3 |

All three are about the same size.

- Against the released JIT-MPE he is ahead by 2.4 points (95% range 1.3 to 3.5). That one is not made for guitar alone, so guitar lessons help him here.
- Against the same design with guitar lessons he is ahead by 0.7 points (range -0.4 to 1.9). That is too close to call, and his last lessons were not the same as its lessons.
- He is clearly worse at notes that fade away.
- This is one training run of each of our two models, and the scores are for the model alone, without the smoothing in the app.

The first four rows are player 2 of [Guitar-TECHS](https://zenodo.org/records/14963133), the fading clips are from [IDMT-SMT-Guitar](https://zenodo.org/records/7544110).

## Good to know

- This is an early version. He misses notes, most often quiet ones and doubled notes in big chords.
- The chord box shows the lowest easy way to play the notes he hears, in standard tuning. He hears notes, not your hand, so you may be playing the same chord somewhere else on the neck.
- Your sound stays on your computer. Nothing is saved or sent.

## Teach him yourself

The whole recipe is open: getting the recordings, building the chords, the lessons, the test and putting him back into the app. See [training](training/README.md).

## Build it yourself

With Visual Studio 2022 or newer (C++ for x64), run `.\build.ps1`. The program ends up in `out\`.

| Folder | What |
|---|---|
| `engine` | Little guy himself: one C++ header without any libraries, and his 355 KB of numbers |
| `app` | the window, the guitar input and the chord names |
| `tools` | tests and the icon |
| `training` | how he was taught: the code, the recipe and his PyTorch weights |

## Thanks

JIT-MPE, GuitarSet and Guitar-TECHS made this possible: see [THIRD_PARTY.md](THIRD_PARTY.md). Little guy's own code is under the [MIT licence](LICENSE).
