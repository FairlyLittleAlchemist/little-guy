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

## Good to know

- This is an early version. He misses notes, most often quiet ones and doubled notes in big chords.
- The chord box shows the lowest easy way to play the notes he hears, in standard tuning. He hears notes, not your hand, so you may be playing the same chord somewhere else on the neck.
- Your sound stays on your computer. Nothing is saved or sent.

## Build it yourself

With Visual Studio 2022 or newer (C++ for x64), run `.\build.ps1`. The program ends up in `out\`.

| Folder | What |
|---|---|
| `engine` | Little guy himself: one C++ header without any libraries, and his 355 KB of numbers |
| `app` | the window, the guitar input and the chord names |
| `tools` | tests and the icon |

## Thanks

JIT-MPE, GuitarSet and Guitar-TECHS made this possible: see [THIRD_PARTY.md](THIRD_PARTY.md). Little guy's own code is under the [MIT licence](LICENSE).
