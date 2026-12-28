# Self-improvement, step by step

CALIPER is the library that the model writes for itself: notes in words and routines in code. The model writes it in online practice on the robot, revises it offline from many recorded trials, and a person freezes it. This page gives the steps of Algorithm 1 of the paper with the command for each. The offline steps are the modules of `frontier_disassembly.rsi`. They read files and write files, and none of them contacts a robot or a camera. Except for the revision of a skill from its tests, which is new, they are general forms of the scripts used for the paper. They were written for this release and tested with a scripted model and synthetic records.

Three commands ask the model: `replay`, `revise` and `demo_skill`. They use the same local Codex CLI as the robot programs, so it has to be installed and logged in, and they use its quota. All other commands ask nobody.

In the examples, `<runs>` is the output folder of the robot programs (`data/frontier_approach`) and `<work>` a folder of your own. Every command of `rsi` explains itself with `--help`.

## The steps and Algorithm 1

| Line | Step | Command | Who starts or decides |
|---|---|---|---|
| 5 | write the code-based skill from one demonstration | `rsi.demo_skill` | a person records the demonstration |
| 6 | test the skill on the robot, revise it until every test succeeds | `frontier_skill_test`, `rsi.demo_skill --previous --tests` | a person runs each test and says what became of the part |
| 8, 9 | explore, then online practice with no limit on decisions | `frontier_approach` | a person, at the robot |
| 11 | repeat with a limit of K decisions | `frontier_approach --decisions K` | |
| 12 | choose the trials, hold out every third | `rsi.cases` | a person chooses the runs |
| 13 | the model revises the section of one component kind | `rsi.revise` | |
| 14 | a new Astra replays the trials with the revision | `rsi.replay` | |
| 15 | keep the revision or not | `rsi.keep`, `rsi.assemble` | the rule decides |
| 16 | the auditor checks CALIPER and how it was produced | `rsi.audit_rebuild`, `rsi.audit_numbers`, `rsi.audit_split` | the auditor, see [AUDIT.md](AUDIT.md) |
| 17 | online practice revises CALIPER | `frontier_approach` | a person, at the robot |
| 18 | the auditor checks the revised CALIPER | as line 16 | the auditor |
| 19 | go on or stop | `rsi.count` gives the numbers | a person |
| 20 | freeze CALIPER | `rsi.freeze` | a person, after the auditor's final check |

## Before the first round

**The config.** `configs/rsi.example.json` lists the component kinds. For each kind it gives the mark with which its section in the notes begins (`section`), the beginnings of its routines' names (`skills`), and the kind in words (`part`). `shared_skills` are the routines that no kind owns. For other kinds, copy the file, change it, and give it with `--config` to every command that takes it.

`refused_descent_counts` is a choice of how to count. When the safety floor refuses the last descent, the arm stays above the part. With `true`, such a trial counts as inside if the pose the descent aimed at lies in the success region.

**The success regions.** They are taught with `frontier_approach` and are in every trial record. The commands judge a trial by the region in its own record. If you changed the success region of a kind after older trials were recorded, give `revise`, `keep` and `count` the new one with `--region KIND=FILE`. All trials of the kind are then judged by the same region. The files are in `data/success_regions/<kind>/`. If the parts of one kind have different regions, leave `--region` out: each trial is then judged by the region in its own record.

**The code-based skill (lines 5 and 6).**

```
python -m frontier_disassembly.rsi.demo_skill ram <work>/demo_ram <work>/skills_1/ram
python -m frontier_disassembly.frontier_skill_test --live --confirm-hardware --kind ram --candidate <work>/skills_1/ram
python -m frontier_disassembly.rsi.demo_skill ram <work>/demo_ram <work>/skills_2/ram \
    --previous <work>/skills_1/ram --tests <runs>/run_<id>/skill_test_summary.json
```

The last folder has the name of the kind, because the test program asks for it. The test program starts the skill from the centre of the success region and from the centres of its faces. Before each start it compares the skill's path with a skill of the same kind that was made by hand. Without such a skill it does not start, so on a new cell it cannot test the first skill of a kind. [RUNTIME_INTERFACE.md](RUNTIME_INTERFACE.md) describes the starts, the comparison and the summary file.

The second form of `demo_skill` gives the model the skill as it is and, for each test, the outcome with the side view and the wrist view taken after the skill ended. When every tested start succeeded, it asks nothing. The instructions in `rsi/texts/demo_skill.txt` describe our arm, gripper and executor. Edit them for another cell.

**The practice library (lines 8 and 9).**

```
python -m frontier_disassembly.frontier_approach --live --confirm-hardware --level 3 --knowledge-dir <work>/practice
```

The operator starts the exploration and the trials from the menu. Every version of the library is stored in `<work>/practice/library/`.

**Trials with the limit.** An offline update learns from trials that had the limit of K decisions (three in the paper), and the practice above has none. Before the first update, run trials with the practice library and the limit. They must run with the library alone, because this is what the update tells the model about them. The practice, however, stores the model's lessons beside the library (`<work>/practice/experience.jsonl`), and a launch at level 3 sends the lessons of its knowledge folder to the model, also with `--freeze-knowledge`. So copy the folder `library/` into a new folder and launch from there:

```
mkdir <work>/caliper_0
cp -r <work>/practice/library <work>/caliper_0/
python -m frontier_disassembly.frontier_approach --live --confirm-hardware --level 3 --knowledge-dir <work>/caliper_0 \
    --decisions 3 --freeze-knowledge
```

The update below starts from the same folder.

## One offline update

The example revises the section of the RAM. Repeat steps 1 to 4 for each component kind, then assemble once.

### 1. Choose the trials (line 12)

```
python -m frontier_disassembly.rsi.cases ram <work>/u1/ram_cases.json --new <runs>/run_<a> <runs>/run_<b>:0-19
```

`run_<b>:0-19` takes only the trials 0 to 19. The trials form sessions: one taught start pose with one frozen library, or, in online practice, one taught start pose. In every session every third trial, in time order, is held out. It is replayed later, but no request shows it to the model. New trials of which none is held out, in sessions of one or two trials, can never lead to a kept revision.

Trials that ended by a fault or a stop, that used fewer decisions than the limit, that ran without a limit, without a library or without a taught clearance height, or that ended with a strongly tilted gripper are left out, and the file says why. If no new trial remains, the command stops and writes no file. The file also has an empty `note` per session. What you write there, for example that the part is of another make, goes into the request.

From the second update on, add the case file of the update before:

```
python -m frontier_disassembly.rsi.cases ram <work>/u2/ram_cases.json --new <runs>/run_<c> --earlier <work>/u1/ram_cases.json
```

Its trials become an earlier group and keep their split, so a trial once held out stays held out.

### 2. Replay the trials with the library as it is

```
python -m frontier_disassembly.rsi.replay <work>/caliper_0 <work>/u1/ram_cases.json <work>/u1/ram_base --workers 4
```

A new Astra gets each trial as it was recorded, up to its last observation, with the given library in place of the recorded one and without lessons, and decides once. The command computes the pose this decision would reach and compares it with the reference start pose. One trial is one request. If some fail, start the command again: it asks only for what is missing. `--dry` writes the text of the first trial and asks nothing.

### 3. Ask for the revision (line 13)

```
python -m frontier_disassembly.rsi.revise <work>/caliper_0 <work>/u1/ram_cases.json <work>/u1/ram_answer --tests <work>/u1/ram_base
```

The component kind is the one of the case file. One request shows the model all shown trials of the case file at once: where each stood, how far the start pose truly was, what was decided and where it ended. The model answers with the paragraphs and routines it changes, or with no change. The answer is checked: it stays inside the section of the kind, its routines run, and by pattern it holds no record of a trial and no recorded depth. An answer that fails goes back with the reasons, up to three attempts in all.

`--dry` writes the whole request to a file and asks nothing. Read it once before the first real request. The command stores the text sent, the answer and the revised library in `<work>/u1/ram_answer/`. If a reply does not come, start the same command again. It asks from the beginning in a new thread, and the turns before stay in `turns.json`.

### 4. Replay with the revision and decide (lines 14 and 15)

```
python -m frontier_disassembly.rsi.replay <work>/u1/ram_answer/kdir <work>/u1/ram_cases.json <work>/u1/ram_revised --workers 4
python -m frontier_disassembly.rsi.keep <work>/u1/ram_cases.json <work>/u1/ram_base <work>/u1/ram_revised \
    --out <work>/u1/ram_keep.json --finding <work>/u1/ram_finding.txt
```

The rule is the paper's: a revision is kept only if its replays are no worse on the earlier trials and better on the new ones, including the third of the trials held out from every offline update. In counts of replays inside the success region:

| Trials | All of the group | Held-out third |
|---|---|---|
| the new trials | more | more |
| every earlier group, each on its own | no fewer | no fewer |

The same library asked twice does not always decide the same, so a difference of one or two trials says little about a small group.

If the revision is not kept, `--finding` writes what it lost, from the shown trials only. It does so only when the shown trials alone fail the rule. Otherwise the text would tell the model that the held-out trials failed, and the command says so and writes none. With a finding the model can be asked once more, in a new folder:

```
python -m frontier_disassembly.rsi.revise <work>/caliper_0 <work>/u1/ram_cases.json <work>/u1/ram_answer_2 \
    --tests <work>/u1/ram_base --finding <work>/u1/ram_finding.txt
```

Otherwise the section stays as it was.

### 5. Put the kept sections together (line 15)

```
python -m frontier_disassembly.rsi.assemble <work>/caliper_0 <work>/caliper_1 \
    --take <work>/u1/ram_answer:<work>/u1/ram_keep.json <work>/u1/cpu_answer:<work>/u1/cpu_keep.json
python -m frontier_disassembly.rsi.assemble --check <work>/caliper_1
```

An answer is taken only with a `keep.json` that says kept and that belongs to this answer. `COPY.json` in the new folder names everything that was taken, with hashes. Run `--check` before any further practice, because practice adds versions to the same folder.

### 6. The audit (line 16)

The auditor is another model or a person, not the model that wrote the library. [AUDIT.md](AUDIT.md) gives the criterion, the questions and the three tools. A finding goes back to the model with `revise --finding`. Nobody edits the library by hand.

## Practice again, and stop (lines 17 to 19)

The launch above with `--knowledge-dir <work>/caliper_1 --decisions 3` and without `--freeze-knowledge` continues the online practice with the revised library, and the auditor checks the result. With `--freeze-knowledge` it tests the library without changing it. Test from a folder without lessons: `<work>/caliper_1` as `assemble` wrote it, or, after a practice in it, a new folder with a copy of its `library/`. The results of a run as a table:

```
python -m frontier_disassembly.rsi.count <runs>/run_<d>
```

A person decides from these numbers whether another round follows. The trials of the tests can be the new trials of the next offline update.

## The freeze (line 20)

The library is frozen in a folder without lessons too, here `<work>/caliper`: a new folder with a copy of the last `library/`. After the auditor's final check a person freezes it:

```
python -m frontier_disassembly.rsi.freeze <work>/caliper --write --note "frozen by the operator after the final audit"
python -m frontier_disassembly.rsi.freeze <work>/caliper
```

The first command stores the hashes of the library, of the programs, of the active success regions and of the config that gives the region of a kind for which none was taught. The second compares them with the files as they are now and lists every difference. Run it before and after each test session. From here on every launch uses `--freeze-knowledge`.

## Files

[RECORD_FORMAT.md](RECORD_FORMAT.md) describes the trial records that the commands read and the files they write, for those who want to use them with records of another robot program.
