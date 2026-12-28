# CALIPER

Each file is one version of the library: `notes` holds the notes in words and `skills` the routines in code.

| File | What it is |
|---|---|
| `caliper_frozen.json` | the frozen CALIPER of STARS* |
| `caliper_offline_plus.json` | the frozen CALIPER revised offline from the recorded test trials of boards A to D, for Offline+ STARS* |

In `caliper_offline_plus.json`, the block `source.consolidation` gives, for each component kind that was revised, the numbers of the changed paragraphs, counted in `caliper_frozen.json`, and the routines that were written.

A program reads a library from a knowledge directory, in which the file has the name of its version: copy `caliper_frozen.json` to `my_library/library/v001.json`, or `caliper_offline_plus.json` to `my_library/library/v002.json`, and start the program with `--knowledge-dir my_library --freeze-knowledge`.
