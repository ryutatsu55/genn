"""reset_arrival_state() must clear pending source spikes so they cannot produce
false arrivals in a new trial. Source fires once at step 0; we step once (spike now
sits in the queue, not yet arrived), reset, then step further and confirm NO arrivals."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pygenn
from pygenn import GeNNModel

spike_once = pygenn.create_neuron_model(
    "spike_once", vars=[("fired", "uint8_t")],
    threshold_condition_code="fired < 1", reset_code="fired = 1;")
passive = pygenn.create_neuron_model("passive", vars=[("V", "scalar")], sim_code="V += Isyn;")
wu = pygenn.create_weight_update_model(
    "arr", vars=[("d", "uint8_t"), ("t_arr", "scalar")],
    pre_arrival_syn_code="t_arr = t;", arrival_delay_var="d")


def build():
    m = GeNNModel("float", "arr", backend="single_threaded_cpu")
    m.dt = 1.0
    s = m.add_neuron_population("Src", 1, spike_once, {}, {"fired": 0})
    t = m.add_neuron_population("Tgt", 4, passive, {}, {"V": 0.0})
    d = np.array([0, 1, 2, 3], np.uint8)
    sg = m.add_synapse_population(
        "S", "SPARSE", s, t,
        pygenn.init_weight_update(wu, {}, {"d": d, "t_arr": np.full(4, -1.0, np.float32)}),
        pygenn.init_postsynaptic("DeltaCurr"))
    sg.set_sparse_connections(np.zeros(4, np.uint32), np.arange(4, dtype=np.uint32))
    sg.max_dendritic_delay_timesteps = 4
    m.build(); m.load()
    return m, sg


def t_arr_of(sg):
    sg.vars["t_arr"].pull_from_device()
    return np.asarray(sg.vars["t_arr"].values).ravel().astype(int)

# Control: no reset -> arrivals happen at steps 1,2,3,4
m, sg = build()
for _ in range(8):
    m.step_time()
ctrl = t_arr_of(sg)
print("control (no reset)   :", ctrl)

# With reset after step 0 (spike is queued but has not arrived yet)
m2, sg2 = build()
m2.step_time()                 # step 0: Src fires, spike enters queue; nothing arrived yet
early = t_arr_of(sg2)
m2.reset_arrival_state()       # clear the pending spike
m2.timestep = 0
for _ in range(8):
    m2.step_time()
after = t_arr_of(sg2)
print("after step0 (queued) :", early)
print("with reset           :", after)

ok = np.array_equal(ctrl, [1, 2, 3, 4]) and np.all(early == -1) and np.all(after == -1)
print("PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
