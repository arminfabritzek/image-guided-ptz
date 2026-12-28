# The tests

| Folder | Question | Pictures | When |
|---|---|---|---|
| `gate/` | does the code decide right? | exact stand-in, calculated by the simulator | every pull request |
| `gate/vision/` | do the picture functions see right? | real, a few fixed ones, wide tolerance | every pull request |
| `replay/` | do faults that once happened stay repaired? | recorded matches | every pull request |
| `runs/` | do the parts fit together? | real, a few complete easy runs | every pull request |
| `tools/campaign.py` | how often does it work? | real, many scenes and much noise | before a release |

```
pytest -n 4                                              # everything a pull request runs, about 5 minutes
PTZ_SIM_END_STOP=motor pytest -n 4                       # the other end-stop model
python tools/seeds.py tests/gate --seeds 0-99 --jobs 6   # does it hold for every chance?
python tools/faults.py --jobs 3                          # do the tests find real faults?
PYTHONPATH=src python tests/replay/prove.py              # red before its repair, green now (1)
```

(1) It fetches the old code from the history of the development repository. The public one starts later and
does not have these commits; there the cases still run with pytest.

## Why a stand-in

Real picture matching gives slightly different numbers on every processor, and many decisions lie close
to a limit. The same test then passed on one computer and failed on another. In `gate/` the simulator
hands over coded pictures. The matches are calculated from them, exactly, and everything behind them (map,
search, drives, setup, places, patrol) is the real code. A test chooses wrong or weak matches itself, with
the fixture `vision`, for example `vision.on("localize", nth=1).wrong(pan=25.0)`. A rule that never applied
fails the test. `src/image_guided_ptz/testing.py` explains the rest; other projects can use it too.

## Do the tests find anything?

`tools/faults.py` puts known faults into a copy of the package, one at a time: every fault that 0.3.0 repaired,
as it was, and built ones (Stop missing, wrong side, limit off, second look left out, wrong place called
arrived). The gate must turn red for each. For a few faults in the matching itself it need not: how often
matching works is a question for the campaign. When the package changes and a fault no longer fits, write it
anew for the new code (`tests/runs/test_faults_tool.py` says which). A new fault from a real camera belongs
into the table together with its repair.

## The same on every computer

`pytest tests/gate --ignore=tests/gate/vision --pulses FILE` writes down every pulse. On GitHub the job
`same` compares these lists between the machines, and between a normal and an imitated older processor. Any
difference is red, even when every test passed, and so are fewer than 1250 tests on a machine. `ci.yml` does this for Linux and decides; `macos.yml` compares
a Mac with a Linux machine, and says "No runner, nothing proven" when GitHub had no Mac. At home: `python3 tools/compare_pulses.py A B`.

## Settings

`PTZ_TEST_SEED` (chance, 0), `PTZ_SIM_END_STOP` (`camera` or `motor`), `PTZ_TEST_SHAKE` (for example
`1e-6`: changes every number of the stand-in a little; nothing may be decided differently).
