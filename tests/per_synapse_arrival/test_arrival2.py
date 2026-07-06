"""Consistency test: the per-synapse weight-update arrival step must coincide with
the dendritic-delay CURRENT delivery step for the same delay d (decision 48).

Source fires once at step 0. For each delay d, we both:
  - record the weight-update arrival time  t_arr   (via pre_arrival_syn_code)
  - deliver a current pulse at delay d      (via addToPostDelay in pre_spike_syn_code)
and check the target integrates the current at exactly step == t_arr.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pygenn
from pygenn import GeNNModel

spike_once = pygenn.create_neuron_model(
    "spike_once", vars=[("fired", "uint8_t")],
    threshold_condition_code="fired < 1", reset_code="fired = 1;")

# target integrates current; record the first step V becomes non-zero externally
passive = pygenn.create_neuron_model(
    "passive", vars=[("V", "scalar")], sim_code="V += Isyn;")

wu = pygenn.create_weight_update_model(
    "arr_cur",
    vars=[("d", "uint8_t"), ("g", "scalar"), ("t_arr", "scalar")],
    pre_spike_syn_code="addToPostDelay(g, d);",   # current delivered at per-synapse delay d
    pre_arrival_syn_code="t_arr = t;",            # weight-update arrival time
    arrival_delay_var="d")

model = GeNNModel("float", "arr_cur", backend="single_threaded_cpu")
model.dt = 1.0
src = model.add_neuron_population("Src", 1, spike_once, {}, {"fired": 0})
tgt = model.add_neuron_population("Tgt", 4, passive, {}, {"V": 0.0})

d_vals = np.array([0, 1, 2, 3], dtype=np.uint8)
sg = model.add_synapse_population(
    "S", "SPARSE", src, tgt,
    pygenn.init_weight_update(wu, {}, {"d": d_vals, "g": np.full(4, 10.0, np.float32),
                                       "t_arr": np.full(4, -1.0, np.float32)}),
    pygenn.init_postsynaptic("DeltaCurr"))
sg.set_sparse_connections(np.zeros(4, np.uint32), np.arange(4, dtype=np.uint32))
sg.max_dendritic_delay_timesteps = int(d_vals.max()) + 1

model.build()
model.load()

NSTEP = 8
cur_arrival_step = np.full(4, -1)
for s in range(NSTEP):
    model.step_time()
    tgt.vars["V"].pull_from_device()
    V = np.asarray(tgt.vars["V"].values).ravel()
    for j in range(4):
        if cur_arrival_step[j] < 0 and V[j] > 0.0:
            cur_arrival_step[j] = s

sg.vars["t_arr"].pull_from_device()
t_arr = np.asarray(sg.vars["t_arr"].values).ravel()

print("delays d              :", d_vals)
print("weight-update arrival :", t_arr.astype(int))
print("current arrival step  :", cur_arrival_step)
ok = np.array_equal(t_arr.astype(int), cur_arrival_step)
print("CONSISTENT (weight-update step == current step)" if ok else "INCONSISTENT")
print("PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
