# Per-synapse spike-arrival mechanism — CPU verification tests

Standalone pygenn scripts validating the `pre_arrival_syn_code` / `arrival_delay_var`
mechanism on the single-threaded CPU backend. Each exits non-zero on failure.

```bash
python test_arrival.py     # arrival dispatch: delay d -> arrival at step te+d+1
python test_arrival2.py    # decision 48: weight-update arrival step == dendritic-delay current step
python test_reset.py       # reset_arrival_state() clears pending spikes (no false arrivals next trial)
python test_stpreaxon.py   # st_pre_axon in learn-post equals the true per-synapse arrival time
```

Notes:
- GeNN's minimum inherent delay is 1 step, so a spike with per-synapse delay `d`
  arrives `d+1` steps after emission. The current delivered via `addToPostDelay(w, d)`
  uses the same convention, so the two coincide (verified by test_arrival2).
- Requires a CPU-only pygenn build of this fork:
  `env -u CUDA_PATH -u HIP_PATH pip install -e . --no-build-isolation`
