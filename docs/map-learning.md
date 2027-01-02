# Automatic map improvement

A map is made once, in one season and one light. With learning switched on, the map adds
further views of the same scene by itself (snow, leaves, another light) and closes gaps, from
ordinary drives and visits. The pictures of the setup are never changed.

Learning is **off** until an application switches it on. While it is off, everything
behaves exactly as without it: nothing is added and nothing learned is used. What was
learned stays on disk and is used again after switching on.

What to expect: it helps with light, thaw and changes within a season, and the gain is modest.
It does not carry a map from autumn over a night of snow; that needs a new or extended setup.
Figures: [decisions.md](decisions.md), "Automatic map improvement".

## API

All methods below belong to `image_guided_ptz.api.PlaceController`. Except `fill_gaps`
they never move the camera, never wait for a running drive and never raise `Busy`. Every
time is UTC in ISO format, every angle is in map degrees (as in `current_pose()`), every
value is JSON-ready.

```python
cam.map_learning()                 # the state, see below
cam.set_map_learning(True)         # switch on or off; kept in the data folder; returns the state
cam.undo_learned("v12")            # take one entry back; returns the list of removed entries
cam.undo_all_learned()             # take everything back; returns the list of removed entries
cam.learned_image("v12")           # path of the entry's picture (JPEG)
cam.map_areas()                    # areas the map cannot locate, see below
cam.fill_gaps(max_seconds=300)     # MOVES the camera: visit marked gaps and learn them
cam.add_listener(fn, events=("map_learned",))
```

### `map_learning()`

```python
{
  "enabled": True,
  "learned": [                     # newest first
    {
      "id": "v12",                 # never used again, also not after an undo
      "kind": "view",              # "view": another look of a mapped spot
                                   # "gap": a spot the map could not locate before
                                   # "place": another reference picture of a saved place
                                   # "home": another reference picture of the home view
      "place": None,               # the place's slug for kind "place", else None
      "pan": -41.2, "tilt": -8.7,  # where the picture looks
      "zoom": 1.0,
      "keyframe": 17,              # nearest view of the setup map (None if none is near)
      "taken_utc": "...",          # when the picture was taken
      "learned_utc": "...",        # when it was confirmed and added
      "brightness": 104.0,         # mean grey value, 0 to 255
      "reason": "weak match",      # "weak match", "gap"
      "matched": 31, "usual": 240, # matching points of that picture, and the usual number there
      "uses": 4,                   # how often it was the best match since
      "last_used_utc": "..."       # or None
    }
  ],
  "waiting": 2,                    # pictures that wait for a second one to confirm them
  "places": [                      # places whose position was read with a learned view
    {"slug": "tree", "name": "Tree", "view": "v12", "taken_back": False}
  ],
  "bytes": 4183212,                # disk space of all pictures in learned/, also forgotten ones
  "limits": {"entries": 96, "per_spot": 4, "bytes": 67108864},
  "history": [                     # newest first, at most 200
    {"utc": "...", "action": "learned", "id": "v12", "kind": "view", "place": None,
     "pan": -41.2, "tilt": -8.7, "reason": "weak match"}
  ]
}
```

`action` is one of `learned`, `undone` (by `undo_learned` or `undo_all_learned`),
`dropped` (a limit was reached; this was the least useful entry), `rejected` (it later
contradicted the map and was taken out by itself), `switched_on` and `switched_off`.
The numbers in `limits` may change between versions; read them, do not copy them.

### Undo

No learned view is ever placed with the help of another one, so nothing else rests on an
entry: `undo_learned(id)` removes exactly that one and returns it in a list. An unknown id
raises `KeyError`. A place that was created while only a learned view knew the position keeps
that position; it is listed under `places`, with `taken_back` true once the view is gone.
Such a place should be looked at and saved again.

While learning stays on, the spot of an entry that was taken back (or that place, or home) is
left alone for 14 days: nothing is learned within a third of a picture of it, and pictures
that were waiting there are thrown away. After that it may be learned again. To keep
everything away for good, switch learning off.

`undo_all_learned()` brings the map back to the state after the setup, lifts those blocks and
also removes pictures in `learned/` that no entry knows of any more, for example after
`learned.json` was damaged. Only the package's own files are deleted. The switch stays as it
is, so with learning on the next looks may teach the same again: switch it off first if that
is not wanted.

### `map_areas()`

```python
[
  {
    "kind": "gap",                   # "gap" or "not_locatable"
    "pan": -83.4, "tilt": -43.3,     # centre
    "pan_range": [-92.0, -74.8],     # the area, for drawing
    "tilt_range": [-48.4, -38.1],
    "tries": 2,                      # looks that could not be located there
    "first_utc": "...", "last_utc": "...",   # None for areas known from the setup
    "source": "drive"                # "setup" or "drive"
  }
]
```

- `gap`: the camera gets there, but no picture of the map matches. Learning may fill it;
  the area then disappears from the list.
- `not_locatable`: the picture shows too little that can be recognised again (plain
  ground, a wall, fresh snow). The camera can still be sent there, but its position cannot
  be confirmed there.

Areas known from the setup are listed even while learning is off. Drives add areas only
while it is on.

### `fill_gaps(max_seconds=300)`

Drives to the marked gaps, nearest first, takes pictures on the way that overlap each
other, and goes home. Blocks, holds the camera and raises `Busy` like every camera action;
raises `RuntimeError` while learning is off. A gap counts as filled once a second look at
least ten minutes later, from a slightly different direction, confirms the first. So one run
leaves pictures waiting, and it can take several. Only one step beyond what the setup map
knows can be measured (about a third of a picture); a gap further out stays marked and needs a
new or extended setup. It can start towards the next gap from an old position and lose its
way, so stay nearby. Returns

```python
{"ok": True, "visited": 3, "learned": ["v13"], "waiting": 2, "not_locatable": 1,
 "home": {...}, "seconds": 212.0, "reason": None}   # ok False: reason says why it ended early,
                                                    # for example "out of time"
```

### Event `map_learned`

After an entry was added: `{"event": "map_learned", "learned": {...}}` with the same
fields as in `map_learning()["learned"]`.

### Without a controller

`image_guided_ptz.learning.MapLearning(data_dir)` offers the same reading and undo methods
for a data folder (`state()`, `set_enabled(on)`, `undo(id)`, `undo_all()`, `image(id)`,
`areas()`). A running controller notices the change before its next look.

### Command line

```bash
image-guided-ptz map-learning --data-dir D            # state and areas as JSON
image-guided-ptz map-learning on --data-dir D         # or: off
image-guided-ptz map-learning undo v12 --data-dir D   # or: undo --all
```

No camera is needed, and a running application notices the change before its next look.
