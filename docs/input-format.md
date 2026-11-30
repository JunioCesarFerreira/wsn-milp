# Instance format

Instances are JSON files holding a single `problem` object, the same problem model
used by Simlab ([D-003](decisions.md#d-003)). Loader:
[`src/wsnmilp/instance.py`](../src/wsnmilp/instance.py).

```jsonc
{
  "problem": {
    "name": "problem2",
    "radius_of_reach": 50,          // R_com      (required)
    "radius_of_inter": 100,         // R_inter    (required)
    "radius_of_cov": 30,            // R_cov      (optional, target model; default R_com)
    "region": [xmin, ymin, xmax, ymax],
    "duration": 60,                 // optional; mobile horizon (default 60)
    "sink": [0, 0],                 // required
    "candidates": [[x, y], ...],    // candidate positions J
    "mobile_nodes": [               // optional; mobile model
      {
        "name": "node13",
        "source_code": "node.c",
        "speed": 5,
        "time_step": 1,
        "is_closed": true,          // closed loop over the segments
        "is_round_trip": false,     // open path traversed forth and back
        "path_segments": [["70", "44 + 31 * t"], ["70 - 140 * t", "75"]]
      }
    ],
    "targets": [                    // optional; target model
      {"id": "rect0_v0", "position": [-96.3, -226.2]}
    ]
  }
}
```

- `path_segments` holds parametric segments $(x(t), y(t))$ with $t\in[0,1]$. Each
  coordinate is a string expression in `t` that may use `np` and `math`. They are
  evaluated with a restricted `eval`, so only load instances from trusted sources.
- `radius_of_cov`, `duration` and `targets` extend the Simlab `problem` object.
  Check that Simlab ignores them, or adopt them there.
- Candidates are named `node1..nodeN` in input order. Model ids are `("j", "nodeK")`.

## Output

Each run writes to its output directory:

| File | Content |
|---|---|
| `output.json` | the input `problem` with `candidates` replaced by the **installed** positions, ready for Simlab |
| `summary.json` | parameters, solver and version, status, objective, bound, gap, runtime, model size, installed nodes, host info |
| `pic_*.png`, `routes*.gif` | figures, only with `--plots` / `--gif` |

## Legacy format

Files with a top-level `simulationModel` object (camelCase, `fixedMotes` /
`mobileMotes`) are converted on load:

- The fixed mote named `root` (case-insensitive; otherwise the first one) becomes the
  sink, and the remaining fixed motes become candidates.
- `functionPath`, `isClosed`, `isRoundTrip` and `timeStep` map to their snake_case
  equivalents.
- `targets` is read from inside `simulationModel` or from the top level.

The files in `notebooks/` still use this format.
