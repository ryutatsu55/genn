"""st_pre_axon in learn-post must give the true per-synapse arrival time.
Source fires at step 0 (arrival for delay d at step d+1). Target fires at step 5.
post_spike_syn_code records dt = t - st_pre_axon, which must equal 5 - (d+1) = 4 - d."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pygenn
from pygenn import GeNNModel

spike_once = pygenn.create_neuron_model(
    "spike_once", vars=[("fired", "uint8_t")],
    threshold_condition_code="fired < 1", reset_code="fired = 1;")

# fires exactly once, at step == spike_step
spike_at = pygenn.create_neuron_model(
    "spike_at", params=[("spike_step", "int")], vars=[("c", "int")],
    sim_code="c += 1;", threshold_condition_code="(c - 1) == spike_step", reset_code="")

wu = pygenn.create_weight_update_model(
    "arr_lp",
    vars=[("d", "uint8_t"), ("t_arr", "scalar"), ("dt_rec", "scalar")],
    pre_arrival_syn_code="t_arr = t;",
    post_spike_syn_code="dt_rec = st_pre_axon;",   # learn-post reads per-synapse arrival time
    arrival_delay_var="d")

m = GeNNModel("float", "arr_lp", backend="single_threaded_cpu")
m.dt = 1.0
s = m.add_neuron_population("Src", 1, spike_once, {}, {"fired": 0})
t = m.add_neuron_population("Tgt", 4, spike_at, {"spike_step": 5}, {"c": 0})
d = np.array([0, 1, 2, 3], np.uint8)
sg = m.add_synapse_population(
    "S", "SPARSE", s, t,
    pygenn.init_weight_update(wu, {}, {"d": d, "t_arr": np.full(4, -1.0, np.float32),
                                       "dt_rec": np.full(4, -1.0, np.float32)}),
    pygenn.init_postsynaptic("DeltaCurr"))
sg.set_sparse_connections(np.zeros(4, np.uint32), np.arange(4, dtype=np.uint32))
sg.max_dendritic_delay_timesteps = 4
m.build(); m.load()

for _ in range(8):
    m.step_time()

sg.vars["t_arr"].pull_from_device(); sg.vars["dt_rec"].pull_from_device()
t_arr = np.asarray(sg.vars["t_arr"].values).ravel().astype(int)
dt_rec = np.asarray(sg.vars["dt_rec"].values).ravel().astype(int)
expected = t_arr  # st_pre_axon must equal the true per-synapse arrival time
print("delays d          :", d)
print("t_arr (arrival)   :", t_arr)
print("st_pre_axon (in LP) :", dt_rec)
print("expected (== t_arr) :", expected)
ok = np.array_equal(dt_rec, expected)
print("PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
