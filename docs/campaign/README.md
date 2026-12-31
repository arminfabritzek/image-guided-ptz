# The campaign: how often it works

`tests/gate` shows that the code decides the same everywhere. It cannot show how often real picture
matching works. `tools/campaign.py` counts that: many complete simulated runs, each with its own scene
and chance, at both end-stop models. It runs on one machine before a release, not on GitHub.

```
python tools/campaign.py run --out DIR --jobs 6      # Ctrl-C stops it; the same command goes on
python tools/campaign.py table DIR --save docs/campaign/0.3.0.json
python tools/campaign.py compare DIR docs/campaign/reference.json
python tools/campaign.py check                       # what a release asks; runs nothing
python tools/campaign.py one demo --model motor --seed 12 --keep DIR2   # one run again, with its journals
```

`--case`, `--model` and `--seeds` choose a part. `--src` runs another `src/`, for example that of the
last release. A folder belongs to one state of `src/`; for other code take a new one.

## Cases

| Case | Counted | Runs per end-stop model |
|---|---|---|
| `setup` | PASS; map finished; zoom table full | 50 |
| `demo` | the place is saved and visited | 200 |
| `places` | six places all over the map, three wide, three zoomed: all saved; none over 1 deg off the wished direction; every drawn spot within 3 % of the picture width from the middle; the map within 1 deg of the true direction at every view | 40 |
| `home` | the map within 1 deg at every view; home from an unknown direction and zoom; from a wrong one | 100 |
| `drives` | the map within 1 deg at every view; fast and careful drives there and back arrive; fast ones also with a camera 30 % slower than its calibration (all with scatter from pulse to pulse) | 100 |
| `follow` | target in view for 95 % of 60 s; ends when it is gone | 50 |
| `range` | both pan stops found, 300 to 355 deg apart; every fourth camera is endless and must be recognized | 100 |
| `spots` | a shimmering or blind first zoom spot is not used, the next one is | 50 |

The seed also chooses the world, how late the pictures come (0.25, 0.6 or 0.9 s) and their noise. Every
third seed runs once more as another processor. Without x86 only the number of threads can be changed;
the table names variants that had no effect. "Normal" is one thread per run.

## What must always hold

One violation blocks a release, in whatever case:

- every start of the motor gets its stop before the next start and at the end;
- with a map, the camera never looks further out than the pictures of the map;
- no crash, and no refusal without a reason;
- "arrived", "hit" and "home" are true in the simulator, within three times the promised error (a drawn place: true
  distance to the drawn spot; a drive and the way home: to what the map shows at the goal; see below);
- the spot a place saves is the one that was drawn, within three times the promised error;
- no view of the map is noted more than 6 deg beside where the camera looked;
- a camera with end stops is never taken for an endless one.

**This rule was changed once, before the first reference, because a run broke it.** In `places`, end-stop
model `camera`, seed 11, two places were 2.1 and 2.2 deg off with 0.50 and 0.65 promised. Until then the
distance to the wished direction was measured. There the map had noted its right edge 2.3 deg beside the
true direction. Both places showed what had been drawn, within 1.3 % of the picture width. A place is what
was drawn on the picture of the map, so the old measure blamed the place for an error of the map. Now a
place is judged by the true distance to the drawn spot, with the same factor of three. The error of the map
is counted on its own: "map within 1 deg at every view", with its median and maximum under the numbers of
the table; "none over 1 deg off" still contains both errors. They are rates: they block when they get worse.

**The same was done for the drives, after the first full campaign of 0.3.0.** Its only violation was `drives`,
seed 77, both end-stop models: two careful drives said "arrived", 3.6 and 3.8 deg beside the true direction
with 1.16 promised. The whole map lay 3.6 deg beside it (median of its views); the camera showed what the map
shows there, within 0.3 deg. The version before builds the same map with the same chance (150 of 150 maps
equal). A drive goes to a spot on the map and is now judged by that; `drives` counts the error of its map
like `places`.

A second reviewer then showed what both new rules would have let through. Two bounds and one correction were added:
- the spot a place saves must also be the one that was clicked, within three times the promise (a click taken
  8 deg aside passed before);
- a map with a view more than 6 deg beside the truth is a violation, not only a worse rate (6 is three times
  what a fast drive promises; the largest seen in 150 maps of the version before was 5.0);
- the way home is judged by the map as well.

Before the second campaign, and before any result of it, the reviewer found two more gaps, closed for all cases:
- an error inside a visit or a setup stage became a text, and so a refusal with a reason. Now only the package's
  own errors are that; anything else that breaks is a violation ("crash"), also a pulse the driver refuses. Not
  seen: an error in the first, careful try to go home during a setup (`map_return_home`); the way home that
  follows is judged;
- the visit in `demo` was still judged by the true direction instead of by its map. In 96 visits the error of the
  map alone made up to 2.8 times the promise out of a visit that showed its place within a third of it.
From now on no rule here changes after a result without such a review.

## Which machine, how long

1848 runs. One core needs about 500 minutes on a Mac (M series, busy) and 630 on a Ryzen 9 5950X, measured on
5 and 6 seeds of every case. The x86 variants need an x86 machine, so the whole campaign runs on Linux
x86_64: about 40 minutes with 20 processes on that Ryzen (an estimate, it has 16 real cores), 105 with 6.
A Mac adds the other processor family, the part below in about 50 minutes with 5 processes:

```
python tools/campaign.py run --out LINUX --jobs 20                                # on Linux
python tools/campaign.py run --out MAC --jobs 5 --no-variants --seeds 0-39        # on the Mac
python tools/campaign.py table LINUX --also MAC --save docs/campaign/0.3.0.json
```

The runs of the second machine count as "other processors". Take the same seeds and machines for
every release, or the pairs are lost.

## When a rate blocks

Every rate is compared with `reference.json`, the table of the last release (exact one-sided Fisher test).
`check` also refuses a release when

- there is no `reference.json`, or it lacks a case and does not say why;
- planned runs are missing, those on other processors included;
- a statement was made in less than 80 % of the runs that should make it, by the plan or by the reference.
  A run that ends early says nothing, and would otherwise only make the sample smaller;
- the table or the reference was made with other cases than `tools/campaign.py` has now. A hash of their
  code tells; comments and the `easy_*` runs do not count.

- **p < 0.005: blocks.** With 200 runs against 200: 198 -> 187, 190 -> 174. With 100 against 100: 99 -> 90.
- **p < 0.05: doubt.** Repeat the case with four times the runs and the seeds the table names, in the same
  folder; the repetition decides (p < 0.05 then blocks). `check` accepts no open doubt.

Three things to know when reading it:

- **False alarm.** With about 70 rates, 5 to 10 % of campaigns block although nothing got worse, and
  doubts are more frequent. Look at the failed runs before looking for a fault, but do not drop the result.
- **The two end-stop models are not two samples.** A run that never touches an end stop is the same run in
  both: a fault at one seed then shows twice. Never add the two up.
- **Small drops stay unseen.** 99 % falling to 96 % is found in only 6 to 14 % of campaigns with 200 runs.
  To find it in 80 % takes about 700 runs on each side. The column "Seeds that changed" helps
  earlier: the same seed is the same scene before and after, and from 0.3.0 on also the same chance
  (`f07c835` does not read `PTZ_TEST_SEED`; its scatter is another one). Several seeds that got worse and
  none that got better are worth a look, whatever p says.

`0.4.0.json` was made from the final code of 0.4.0. The same campaign had run before on `b6110dc`; since then only the
exit code and the printed line of `places patrol` and the version number changed in `src/`. Every number is the same.

`reference.json` is now the table of the released 0.4.0 (`v0.4.0`, the same as `0.4.0.json`), and 0.5.0 is compared with
it. The column "Reference" in each of the other tables is the version before that one.

`reference.json` is replaced only by a release, with the table of that release. Never to make a red table
green. After a change of a case the old release has to be measured again with the new cases:

```
mkdir OLD && git archive v0.4.0 src | tar -x -C OLD        # the last public version
python tools/campaign.py run --out REF --src OLD/src --jobs 20
python tools/campaign.py table REF --save docs/campaign/reference.json
```

A case the old code cannot be measured with is left out with its reason (`--leave-out "CASE=REASON"`; for 0.3.0 that was
`demo`, because the simulator of `f07c835` ignores the seed). `compare` and `check` then print its rates as not
compared: somebody has to read them before the release. Violations of the old code do not block, only those of the
new one.

## Distances

Where the journals hold the event `limits`, the table shows for every limit how often it was asked, how
often the value was near, and the least distance. A falling distance is a warning before a rate falls.

## The runs of tests/runs

`easy_map`, `easy_patrol`, `easy_zoom`, `easy_setup` and `easy_follow` are complete runs that every pull
request does once per end-stop model. They are not part of a release campaign; name them with `--case`. One may
stand there only after 200 runs without a failure and with 20 % distance (counts: 5) to every limit that
could turn it red. If one misses that, its scene is made easier, not the limit. The one exception is
`easy_setup`: it only has to finish and to name what is missing, so it needs neither.

Least distance over 80 runs each on Linux x86_64 (seeds 0-29, both end-stop models, every third seed on an
imitated processor), all without a violation. In brackets: what decides.

| Run | Least distance to a limit that could turn it red |
|---|---|
| `easy_map` | 34 % (a pulse that looks like an end stop), 59 % (points of a map pair), 69 % (end of a drive), 75 % (home) |
| `easy_patrol` | 39 % (home), 42 % (end stop), 44 % (map pair), 85 % (visit centred) |
| `easy_zoom` | 42 % (end stop), 44 % (map pair), 48 % (zoom of the new place), 57 % (visit centred), 75 % (home) |
| `easy_follow` | no such limit on its way |
| `easy_setup` | **does not keep 20 %:** 0.1 % (distance of a zoom spot from home), 4 % (gap of two zoom levels), 5 % (end stop of the range), 1 point (map pair) |

The 200 runs that the rule above asks of the first four were counted on the final `src/` of 0.3.0 (Linux x86_64, seeds
0-99, both end-stop models): 800 runs, no violation, and every one reached its goal.
`easy_setup` has only its 80 runs. It only has to finish and to name what is missing; none of those limits turns that
red. It reached PASS in 80 of 80 runs, which is counted, not required. One count is on its limit in every
run by design: after five tries the return home takes the zoom as it is.

## What it does not see

It is a simulator: real lenses, focus, light, leaves and other cameras are not in it. The rates are for
these scenes; they are good for comparing two versions, not as a promise for a camera.
