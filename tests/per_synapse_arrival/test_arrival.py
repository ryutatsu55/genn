"""Minimal CPU end-to-end test of the per-synapse spike-arrival mechanism.

Source neuron 0 fires once at step 0. It connects to 4 target neurons with
per-synapse delays d = 0,1,2,3. pre_arrival_syn_code records the arrival time
into t_arr. With dt=1.0 (t == step), the synapse with delay d must record
arrival at t = d (arrival = emission_step(0) + d).
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # keep generated CODE dir local & fresh
import numpy as np
import pygenn
from pygenn import GeNNModel

# --- Models -----------------------------------------------------------------
spike_once = pygenn.create_neuron_model(
    "spike_once",
    vars=[("fired", "uint8_t")],
    threshold_condition_code="fired < 1",
    reset_code="fired = 1;")

passive = pygenn.create_neuron_model(
    "passive",
    vars=[("V", "scalar")],
    sim_code="V += Isyn;")

arrival_wu = pygenn.create_weight_update_model(
    "arrival_test",
    vars=[("d", "uint8_t"), ("t_arr", "scalar")],
    pre_arrival_syn_code="t_arr = t;",
    arrival_delay_var="d")

# --- Build ------------------------------------------------------------------
model = GeNNModel("float", "arrival_test", backend="single_threaded_cpu")
model.dt = 1.0

src = model.add_neuron_population("Src", 1, spike_once, {}, {"fired": 0})
tgt = model.add_neuron_population("Tgt", 4, passive, {}, {"V": 0.0})
src.spike_recording_enabled = True

d_vals = np.array([0, 1, 2, 3], dtype=np.uint8)
sg = model.add_synapse_population(
    "Src_to_Tgt", "SPARSE", src, tgt,
    pygenn.init_weight_update(arrival_wu, {},
                              {"d": d_vals, "t_arr": np.full(4, -1.0, dtype=np.float32)}),
    pygenn.init_postsynaptic("DeltaCurr"))
sg.set_sparse_connections(np.array([0, 0, 0, 0], dtype=np.uint32),
                          np.array([0, 1, 2, 3], dtype=np.uint32))
sg.max_dendritic_delay_timesteps = int(d_vals.max()) + 1  # = 4

print("building...", flush=True)
model.build()
print("loading...", flush=True)
model.load(num_recording_timesteps=8)
print("loaded OK", flush=True)

# --- Run --------------------------------------------------------------------
for i in range(8):
    print(f"step {i}...", flush=True)
    model.step_time()
print("stepped OK", flush=True)

sg.vars["t_arr"].pull_from_device()
t_arr = np.asarray(sg.vars["t_arr"].values).ravel()

expected = np.array([1.0, 2.0, 3.0, 4.0])  # te(0)+d+1 (GeNN minimum-1-step convention)
print("delays d           :", d_vals)
print("t_arr (arrival t)  :", t_arr)
print("expected           :", expected)
ok = np.allclose(t_arr, expected)
print("PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
