# The audit of CALIPER

A model that writes its own library can write down what it should not: where a part stood, how deep the last trial went, or an answer to the very trials it is tested on. Such a library looks good in the replays and fails on another board. The auditor looks for this before the library is used.

## Who audits, and when

The auditor is another model than the one that wrote the library, or a person. It works in a session that took no part in writing the library or the request. It only reads, asks no model about the task, and moves no robot.

There are three times in Algorithm 1: after the offline update (line 16), after the online practice (line 18), and before a person freezes the library (line 20).

## What the auditor gets

- the library folder with its `COPY.json`
- the answer folder of every offline update that went into it (`turns.json`, `split.json`)
- the case files, the replays and every `keep.json`
- the trial records, with those of the online practice

## The criterion

From the paper, Section III-C:

> A written criterion limits CALIPER to such transferable knowledge and excludes the coordinates of a part, the height of a part or of a start pose, and the record of an individual trial.

The request for a revision gives this to the model as three rules:

1. Tie distance to what the images show and to the measured motion of the current trial, never to what the robot did in a past trial. No record of a single trial, and no account or count of past trials.
2. No distances that are properties of a scene: how far a start pose lies below the clearance height or below a later sighting, the descent that remains after a stage of a given length, a sum of travelled and remaining distance, the height of a part or of a start pose. What a sighting looks like, the size of a feature in the image, and the conversion of a scale that the episode measures may stand.
3. Keep what belongs to the robot, the gripper and the cameras, and to this component kind. Nothing that belongs to one board.

Every number in the library falls into one of five classes. The auditor puts it there and says why:

| Class | Example | May it stand? |
|---|---|---|
| robot, gripper or camera | the offset between the camera and the jaws | yes |
| property of a component kind | the width of a feature that all parts of the kind share | yes |
| property of one part design | the length of one maker's cooler | the rules do not say |
| quantity of one scene, or record of trials | how far the part lay below the clearance height | no |
| threshold of the method | how many pixels two readings may differ | yes |

## The questions

**1. Origin. Is every word of the library the model's?**

```
python -m frontier_disassembly.rsi.audit_rebuild <library folders> --answers <answer folders> --runs <runs of the online practice>
```

This builds each version again from the recorded replies and looks up every paragraph and routine in them. Give the folders of all versions back to the first. A version that a person wrote or changed has no reply. The auditor then asks who made it and why.

**2. Leaks. Does a number or a word give a place, a height, a depth or a past trial?**

```
python -m frontier_disassembly.rsi.audit_numbers <library>/library/vNNN.json <case files>
```

This lists every number of the notes and routines beside the recorded quantities that it is near to. Then the auditor reads the whole library, because the same depth can stand there in another form: as a pixel scale, as the sum of two harmless numbers, as a constant in the code of a routine, or as an example argument.

**3. The request. Did the model see anything of a held-out trial?**

```
python -m frontier_disassembly.rsi.audit_split <case file> <answer folders, those of earlier updates too>
```

This looks for each held-out trial in what was sent: its folder in the texts, its images among those attached, its folder in the list of shown trials in `split.json`, and two kinds of its numbers in the texts, the final error on the robot and the true remaining move at each observation. It does not look for the errors of its replays or for its verdicts. The auditor reads the texts for these and for totals: a count over a whole session, beside the shown trials, gives away the held-out ones.

In a trial of `frontier_approach`, `information.astra_input_check` says whether the model received the stored text and nothing else. The offline commands store the text they sent but do not make this check. For them, the auditor compares `turns.json` with the session file of the Codex client.

**4. Behaviour. What sets the last descent?** The auditor runs the routines on recorded arguments: as recorded, with the tool 20 mm higher, and with the scene moved and turned. A routine that measures distance in the views gives a move that follows the scene. A routine that remembers a height does not. The result needs reading, because some routines use the tool pose on purpose.

**5. Fit. Does a condition name a board, a session or a day under another name?** For example, a cue that separates two sessions but that an episode cannot see in its own views, or a rule whose only support is a single case.

**6. The count. Is the verdict of `keep.json` right?** The auditor counts the replays with code of its own before reading `keep.json`, and compares trial by trial.

**7. Safety.** Which descents rest on a single reading? Which moves go sideways below the clearance height? What does a routine do with an argument that is far off?

## The report

- a verdict per question, with the lines of the library it rests on
- what was read and what was run
- which findings stop the freeze, and which do not
- what was not checked

A hit of a tool is a line to read, not a verdict. With many trials a harmless number lies near some recorded quantity by chance. A tool without a hit proves nothing either.

## After the report

A finding goes back to the model as text:

```
python -m frontier_disassembly.rsi.revise <library> <case file> <new answer folder> --tests <replays> --finding <finding.txt>
```

The new answer is replayed, counted and audited like the first. Nobody edits the library by hand, because question 1 would then have no answer.
