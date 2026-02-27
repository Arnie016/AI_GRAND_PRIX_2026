# AI GRAND PRIX 2026

Minimal starter for AI Grand Prix virtual qualifier autonomy.

## Files
- `src/autonomy_template.py` (single-file baseline loop)

## Includes
- Camera + telemetry timestamp alignment
- Fixed-rate control loop
- Monocular perception and tracking stubs
- Guidance + planner + PID skeleton
- Recovery mode + safety guards
- JSONL replay logging

## Run
```bash
python3 src/autonomy_template.py --duration 15 --hz 60 --log logs/replay.jsonl
```

## Note
- Current input is `MockAPI` (synthetic data). Replace with official simulator API when available.
