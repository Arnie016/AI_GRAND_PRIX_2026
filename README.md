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
Current input is `MockAPI` (synthetic data). Replace with official simulator API when available.

## Detailed Plan
### Week 1: API Integration and Deterministic Baseline
- Replace `MockAPI` with official simulator adapter (`poll_camera`, `poll_telemetry`, `send_command`)
- Validate timestamp alignment and fixed control loop timing
- Add deterministic replay checks from logged runs

Definition of done:
- 50 unattended runs complete with no crashes and no NaN commands
- Replay of same log produces identical command sequence (within tolerance)

### Week 2: Monocular Perception and Tracking
- Implement first gate detector for monocular stream
- Add VQ1 fallback heuristic for highlighted gates
- Harden temporal tracking with outlier rejection and confidence decay

Definition of done:
- VQ1 completion rate >= 99% across 100 runs
- Tracker remains stable through short visual dropouts

### Week 3: Control, Speed Policy, and Recovery
- Add confidence-aware speed capping (push only when confidence is high)
- Tune PID gains, command saturation, and slew limits
- Implement robust gate-loss recovery finite-state behavior

Definition of done:
- Recovery reacquire median <= 1.5s in forced gate-loss tests
- No unstable oscillation in nominal runs

### Week 4: VQ2 Robustness
- Stress test under clutter, lighting shifts, blur, and dropped frames
- Tune planner/guidance for visibility-first gate approach
- Expand failure taxonomy and convert top failures into regression scenarios

Definition of done:
- VQ2 completion rate >= 97% on 100 stress-test runs
- Collision and missed-gate trend is decreasing week-over-week

### Week 5: Performance Optimization
- Profile end-to-end latency on minimum-spec hardware target
- Optimize perception runtime and remove hot-loop allocations
- Reduce p99 loop spikes that destabilize control

Definition of done:
- `control_loop_latency_p99_ms` meets target budget
- Completion KPI stays stable while speed KPI improves

### Week 6: Submission Hardening
- Freeze dependencies and model artifacts
- Run repeated seeded benchmark suite for final candidate
- Prepare final submission package and runbook

Definition of done:
- Stable repeated performance across final benchmark runs
- Submission artifact is reproducible and ready

## KPIs (Track Daily)
- `completion_rate_vq2`
- `recovery_reacquire_time_median`
- `control_loop_latency_p99_ms`

## Team Workflow
1. Build in short feature branches.
2. Merge only with benchmark summary attached.
3. Do not increase speed targets when completion KPI regresses.
