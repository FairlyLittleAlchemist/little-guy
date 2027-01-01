# Third-party code and data

**Code**
- [JIT-MPE](https://github.com/Frieve-A/jit-mpe) by Yoshiyuki Kobayashi (Frieve-A), MIT license. The audio front end and the first part of the network follow its design. The version 0.1 model in `training` was also first trained to copy its output. License: `engine/LICENSE-JIT-MPE.txt`.
- jit-mpe-live by Cesar, MIT license. `engine/Resampler.*` comes from it. License: `engine/LICENSE-jit-mpe-live.txt`.

- [chords-db](https://github.com/tombatossals/chords-db) by David Rubert, MIT license. Its guitar shapes are in `app/finger-table.h`. License: `app/LICENSE-chords-db.txt`.
- [DadaGP](https://github.com/dada-bots/dadaGP) (Sarmento, Kumar, Carr, Zukowski, Barthet, Yang, 2021), MIT license. The note counts in its repository were used for `app/finger-table.h`. The songs were not used. License: `app/LICENSE-DadaGP.txt`.

**Training data** (not included here)
- [GuitarSet](https://zenodo.org/records/3371780) (Xi, Bittner, Pauwels, Ye, Bello, 2018), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The counts in `app/finger-table.h` also come from it.
- [Guitar-TECHS](https://zenodo.org/records/14963133) (Pedroza, Abreu, Corey, Roman, 2025), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modified: single-string recordings were mixed into new chords, with amp and room effects added.

**Test data** (not included here, never used for training)
- [IDMT-SMT-Guitar](https://zenodo.org/records/7544110) by Fraunhofer IDMT
