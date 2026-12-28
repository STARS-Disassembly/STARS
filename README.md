# STARS*: Staged Agentic Robotic Disassembly System with a Self-Improving Frontier Model

STARS* disassembles desktop motherboards on a real robot with one frontier model of fixed weights, GPT-6.2 Astra, from RGB views and the robot state. The core Astra reads the board and plans the task. For each part, a new Astra reads CALIPER, a library of notes in words and routines in code that the model wrote for itself, and brings the gripper to the start pose of a code-based skill in at most three decisions. The skill then removes and sorts the part without a model call. The model builds CALIPER by recursive self-improvement: online practice on one source board, offline updates from recorded trials, and an audit by another model before a person freezes it.

- Paper: [arXiv:2612.40330](https://arxiv.org/abs/2612.40330)
- Project page: [stars-disassembly.github.io](https://stars-disassembly.github.io)

## What is here

| Folder | What it holds |
|---|---|
| `src/frontier_disassembly/` | The robot programs. `frontier_approach` reads the board and carries out the approaches, the exploration, the online practice, and Direct Control. `frontier_then_skill` adds the code-based skill after an approach and goes through a whole board. `frontier_skill_test` tests a code-based skill from starts within the success region. `frontier_then_vla` hands over to a VLA after the model's decisions. The other modules are what these four import. |
| `src/frontier_disassembly/rsi/` | The offline steps of the self-improvement as commands: choose the trials, replay them, ask for a revision, keep it or not, assemble the next CALIPER, audit it, freeze it. |
| `caliper/` | The frozen CALIPER, and its offline revision for Offline+ STARS*. |
| `skills/` | Five code-based skills written by the model, one per component kind. |
| `regions/` | The success region of each component kind, as in Table I of the paper. |
| `configs/` | The configuration files that the programs and the tests read. |
| `tests/` | The tests, with a scripted model and simulated robot and cameras. |
| `docs/` | [The self-improvement, step by step](docs/RSI.md), [the audit](docs/AUDIT.md), [the trial records](docs/RECORD_FORMAT.md), [the interface of the robot runtime](docs/RUNTIME_INTERFACE.md). |

## Install

```
git clone https://github.com/STARS-Disassembly/STARS.git
cd STARS
pip install -e ".[test]"
```

Python 3.10 or newer. Install it editable (`-e`): the programs read `configs/` and write `data/` in this folder.

The model is reached through the Codex CLI, which must be installed and logged in for every command that asks the model: the robot programs except `frontier_skill_test`, and `rsi.replay`, `rsi.revise` and `rsi.demo_skill`. All other commands and all tests ask nobody.

## Without a robot

```
python -m pytest tests
SEA_VLA_ROOT=tests/runtime_stand_in python -m pytest tests/test_frontier_approach.py
python -m frontier_disassembly.rsi.keep --help
```

The first line runs the tests that need no robot runtime and skips the others. The second runs the tests of `frontier_approach` against a stand-in for the runtime, written from the interface document, with simulated devices only. The commands of `rsi/` read files and write files, and none of them contacts a robot or a camera.

## The self-improvement, in commands

One offline update of one component kind, here the RAM. [docs/RSI.md](docs/RSI.md) gives every step with its line of Algorithm 1 of the paper, and who starts or decides it.

```
python -m frontier_disassembly.rsi.cases   ram u1/ram_cases.json --new <runs>/run_<a> <runs>/run_<b>
python -m frontier_disassembly.rsi.replay  <library> u1/ram_cases.json u1/ram_base
python -m frontier_disassembly.rsi.revise  <library> u1/ram_cases.json u1/ram_answer --tests u1/ram_base
python -m frontier_disassembly.rsi.replay  u1/ram_answer/kdir u1/ram_cases.json u1/ram_revised
python -m frontier_disassembly.rsi.keep    u1/ram_cases.json u1/ram_base u1/ram_revised --out u1/ram_keep.json
python -m frontier_disassembly.rsi.assemble <library> <next library> --take u1/ram_answer:u1/ram_keep.json
python -m frontier_disassembly.rsi.freeze  <next library> --write
```

`cases` holds out every third trial of each session: these are replayed, but no request shows them. `keep` applies the rule of the paper: a revision is kept only if its replays are no worse on the earlier trials and better on the new ones, including the held-out third. Between `assemble` and `freeze` stand the audit ([docs/AUDIT.md](docs/AUDIT.md)) and further online practice on the robot.

## On a robot

The programs hold no driver. They load a second package, the robot runtime, for the arm, the gripper, the cameras, the joystick and the executor of the code-based skills. Our runtime, SEA-VLA, is not public. [docs/RUNTIME_INTERFACE.md](docs/RUNTIME_INTERFACE.md) says what the programs take from it and what you provide to run them on your own cell, and `tests/runtime_stand_in/` can serve as the skeleton.

A whole board with a frozen CALIPER, approach and then the code-based skill for part after part, and the approaches alone:

```
python -m frontier_disassembly.frontier_then_skill --live --confirm-hardware --level 3 --decisions 3 --core --freeze-knowledge --knowledge-dir <library> --no-g --end-to-end
python -m frontier_disassembly.frontier_approach   --live --confirm-hardware --level 3 --decisions 3 --core --freeze-knowledge --knowledge-dir <library> --auto-verdict
```

`--level 1` runs Direct Control, the same model without CALIPER. The text at the top of each program describes its options and keys.

The programs move a real arm. Read the part of the interface document on the stops before the first run, and keep the physical emergency stop within reach.

## What ran in the paper, and what was written for this release

- `frontier_approach` and `frontier_then_skill`, with the modules they import, are the programs that ran in the experiments. For the release, comments, paths, names, and a few messages and record texts were cleaned. No text, schema or limit that is sent to the model was changed.
- `frontier_skill_test` and `frontier_then_vla` are tested with simulated devices and have not run on the robot.
- The commands in `rsi/` were written for this release and are tested with a scripted model and synthetic records. Except for the revision of a skill from its tests, which is new, they are general forms of the scripts with which the offline updates of the paper were made.

## Words of the code and terms of the paper

| In the code | In the paper |
|---|---|
| Astra | the frontier model, GPT-6.2 Astra |
| core, `--core` | the core Astra |
| library, knowledge directory | CALIPER |
| skill, `SKILL` (in a library or a reply of the model) | a routine of CALIPER |
| native SEA CSV skill, pinned skill | the code-based skill |
| G, golden pose | the reference start pose |
| level 1 | Direct Control |
| level 2 | approach with the model's own library, without feedback |
| level 3 | approach with the library; with feedback after each trial, the online practice |
| consolidation | offline update |
| donor | SEA-VLA, the robot runtime |
| T1, T2, T3, T4 | the robot node, the camera node, the policy server of the VLA, the running program |

## Citation

```bibtex
@misc{liu2026stars,
  title = {{STARS*: Staged Agentic Robotic Disassembly System with a Self-Improving Frontier Model}},
  author = {Chang Liu and Sibo Tian and Jiuzhou Lei and Xiao Liang and Minghui Zheng},
  year = {2026},
  eprint = {2612.40330},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO}
}
```

## License

MIT, see [LICENSE](LICENSE).
