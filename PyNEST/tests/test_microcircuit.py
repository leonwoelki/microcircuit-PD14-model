# -*- coding: utf-8 -*-
#
# test_microcircuit.py
#
# This file is part of https://github.com/INM-6/microcircuit-PD14-model
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Unit test including network creation, connection and simulation.
"""

#####################
import json
import warnings

import nest
import numpy as np
import pytest

## import model implementation
import microcircuit
from microcircuit.model import Model

## import parameter definitions
from microcircuit.parameter_definitions import Parameters

## statistics of truncated, discretized delay distributions
from test_delay_distributions import (
    NUM_SE,
    chisquare_pvalue,
    expected_moments,
    expected_pmf,
)

#####################


def test_simulation():

    params = Parameters()

    ## set scaling factor of simulation
    scaling_factor = 0.2
    params.N_scaling = scaling_factor
    params.K_scaling = scaling_factor

    ## set simulation time
    params.t_sim = 100.0

    def run_simulation():

        ## create instance of the model
        model = Model(params)

        ## create all nodes (neurons, devices)
        model.create_nodes()

        ## connect nework
        model.connect()

        ## simulation
        model.simulate(params.t_sim)

        return not None

    try:
        result = run_simulation()

    except Exception as e:
        pytest.fail(f"Simulation raised an exception: {e}")

    assert result is not None

    print("======================================")
    print("")
    print("Test passed")
    print("")
    print("microcircuit.simulate() runs correctly")
    print("")
    print("======================================")


def run_and_evaluate(data_path, rec_dev, scaling):
    """Runs a short simulation, evaluates it and stores the metadata."""

    params = Parameters(
        data_path=data_path,
        rec_dev=rec_dev,
        N_scaling=scaling,
        K_scaling=scaling,
        t_sim=100.0,
        print_time=False,
    )

    model = Model(params)
    model.create_nodes()
    model.connect()
    model.simulate(params.t_sim)
    model.evaluate([0.0, params.t_sim], [0.0, params.t_sim])
    model.store_metadata()


def test_evaluate_without_spike_recorder(tmp_path):
    """Evaluation is skipped, but metadata is stored, if no spike recorder was used."""

    run_and_evaluate(tmp_path, rec_dev=[], scaling=0.05)

    assert not (tmp_path / "raster_plot.png").exists()
    assert not (tmp_path / "box_plot.png").exists()
    assert (tmp_path / "params.json").is_file()


def test_evaluate_with_spike_recorder(tmp_path):
    """Evaluation creates the raster plot and the box plot if a spike recorder was used."""

    run_and_evaluate(tmp_path, rec_dev=["spike_recorder"], scaling=0.1)

    assert (tmp_path / "raster_plot.png").is_file()
    assert (tmp_path / "box_plot.png").is_file()


def test_nested_data_path_is_created(tmp_path):
    """Missing parent directories of `data_path` are created."""

    data_path = tmp_path / "parent" / "data"
    Model(Parameters(data_path=data_path, print_time=False))

    assert data_path.is_dir()


@pytest.mark.parametrize(
    "cv_field, delay_distribution",
    [
        ("weight_cv", "truncated_normal"),
        ("delay_cv", "truncated_normal"),
        ("delay_cv", "lognormal"),
        ("delay_th_cv", "truncated_normal"),
    ],
)
def test_connect_with_zero_cv(tmp_path, cv_field, delay_distribution):
    """A coefficient of variation of 0 gives homogeneous weights or delays (also on NEST <= 3.10)."""

    params = Parameters(
        data_path=tmp_path,
        rec_dev=[],
        N_scaling=0.05,
        K_scaling=0.05,
        thalamic_input=True,
        print_time=False,
        delay_distribution=delay_distribution,
        **{cv_field: 0.0},
    )

    model = Model(params)
    model.create_nodes()
    model.connect()

    synapse_property = "weight" if cv_field == "weight_cv" else "delay"
    # L4E (index 2) receives both recurrent and thalamic input; weight_cv applies to both,
    # delay_cv only to the recurrent and delay_th_cv only to the thalamic connections
    sources = {
        "weight_cv": [model.pops[0], model.thalamic_population],
        "delay_cv": [model.pops[0]],
        "delay_th_cv": [model.thalamic_population],
    }[cv_field]
    for source in sources:
        conns = nest.GetConnections(source=source, target=model.pops[2])
        assert len(conns) > 0
        assert len(set(conns.get(synapse_property))) == 1


@pytest.mark.parametrize(
    "V0_params",
    [
        {"V0_type": "original", "V0_std_original": 0.0},
        {"V0_type": "optimized", "V0_std_optimized": (0.0,) * 8},
    ],
)
def test_create_with_zero_V0_std(tmp_path, V0_params):
    """A standard deviation of 0 gives homogeneous initial membrane potentials (also on NEST <= 3.10)."""

    params = Parameters(
        data_path=tmp_path,
        rec_dev=[],
        N_scaling=0.05,
        print_time=False,
        **V0_params,
    )

    model = Model(params)
    model.create_nodes()

    for pop in model.pops:
        assert len(set(pop.get("V_m"))) == 1


def test_run_from_yaml(tmp_path):
    """`microcircuit.run()` accepts a YAML file, runs all phases and returns the timers."""

    params_file = tmp_path / "params.yaml"
    params_file.write_text(
        "N_scaling: 0.1\n"
        "K_scaling: 0.1\n"
        "t_presim: 100.0\n"
        "t_sim: 100.0\n"
        "print_time: false\n"
        f"data_path: {tmp_path / 'data'}\n"
    )

    timers = microcircuit.run(params_file)

    for phase in [
        "initialize",
        "create",
        "connect",
        "presimulate",
        "simulate",
        "evaluate",
        "total",
    ]:
        assert timers[phase] >= 0.0
    assert timers["real_time_factor"] > 0.0
    assert timers["memory"] > 0.0
    assert (tmp_path / "data" / "params.json").is_file()
    assert (tmp_path / "data" / "raster_plot.png").is_file()


###############################################################################
## kernel parameters


def tiny_params(data_path, **kwargs):
    """Tiny network that builds quickly."""

    return Parameters(
        data_path=data_path,
        rec_dev=["spike_recorder"],
        N_scaling=0.05,
        K_scaling=0.05,
        t_presim=0.0,
        t_sim=100.0,
        print_time=False,
        **kwargs,
    )


def test_pure_kernel_param_reaches_nest(tmp_path):
    """A kernel parameter without model counterpart is set in NEST."""

    Model(tiny_params(tmp_path), {"use_compressed_spikes": False, "adaptive_target_buffers": False})

    assert nest.GetKernelStatus("use_compressed_spikes") is False
    assert nest.GetKernelStatus("adaptive_target_buffers") is False


def test_kernel_params_overlapping_with_model_params_reach_nest(tmp_path):
    """Overlapping kernel parameters set the model parameters, which NEST then receives."""

    with pytest.warns(UserWarning):
        model = Model(
            tiny_params(tmp_path),
            {"resolution": 0.2, "rng_seed": 7, "local_num_threads": 2},
            explicit_params=set(),
        )

    assert model.params.sim_resolution == 0.2
    assert nest.GetKernelStatus("resolution") == 0.2
    assert nest.GetKernelStatus("rng_seed") == 7
    assert nest.GetKernelStatus("local_num_threads") == 2


def test_override_warning_is_attributed_to_the_caller(tmp_path):
    """The warning points to the user code, not to model.py."""

    with pytest.warns(UserWarning, match="overrides") as record:
        Model(tiny_params(tmp_path), {"rng_seed": 7}, explicit_params=set())

    assert [w.filename for w in record] == [__file__]


def test_tics_per_ms_and_resolution_in_one_call(tmp_path):
    """tics_per_ms has to be set together with resolution, which is why nest.set() is called once."""

    with pytest.warns(UserWarning):
        Model(
            tiny_params(tmp_path), {"resolution": 0.001, "tics_per_ms": 2000}, explicit_params=set()
        )

    assert nest.GetKernelStatus("tics_per_ms") == 2000.0
    assert nest.GetKernelStatus("resolution") == 0.001


def test_total_num_virtual_procs_consistent_with_threads(tmp_path):
    """local_num_threads is always set: total_num_virtual_procs must agree with it."""

    Model(tiny_params(tmp_path, local_num_threads=2), {"total_num_virtual_procs": 2})
    assert nest.GetKernelStatus("total_num_virtual_procs") == 2
    assert nest.GetKernelStatus("local_num_threads") == 2

    with pytest.raises(ValueError, match="total_num_virtual_procs"):
        Model(tiny_params(tmp_path, local_num_threads=2), {"total_num_virtual_procs": 4})


def test_unknown_kernel_param_fails_before_anything_is_built(tmp_path):
    data_path = tmp_path / "data"

    with pytest.raises(ValueError, match="unknown_kernel_param"):
        Model(tiny_params(data_path), {"unknown_kernel_param": 1})

    assert not data_path.exists()


def test_read_only_kernel_param_fails(tmp_path):
    with pytest.raises(ValueError, match="biological_time"):
        Model(tiny_params(tmp_path), {"biological_time": 3.0})


def test_kernel_param_with_wrong_type_fails(tmp_path):
    with pytest.raises(ValueError, match="use_compressed_spikes"):
        Model(tiny_params(tmp_path), {"use_compressed_spikes": "maybe"})


def test_model_accepts_dict_and_yaml_for_params_and_kernel_params(tmp_path):
    kernel_file = tmp_path / "kernel.yaml"
    kernel_file.write_text("use_compressed_spikes: false\n")
    params = {"N_scaling": 0.05, "K_scaling": 0.05, "data_path": str(tmp_path / "data")}

    model = Model(params, kernel_file)
    assert nest.GetKernelStatus("use_compressed_spikes") is False
    assert model.kernel_params == {"use_compressed_spikes": False}

    params_file = tmp_path / "params.yaml"
    params_file.write_text(f"N_scaling: 0.05\nK_scaling: 0.05\ndata_path: {tmp_path / 'data'}\n")
    Model(params_file, "{use_compressed_spikes: true}")
    assert nest.GetKernelStatus("use_compressed_spikes") is True


def test_model_with_missing_params_file_raises_file_not_found(tmp_path, monkeypatch):
    """A mistyped file name is not taken for an inline mapping."""

    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="params.yml"):
        Model("params.yml")


@pytest.mark.parametrize("kind", ["instance", "dict", "yaml"])
@pytest.mark.parametrize("value", [0.1, 0.05])  # equal to the model parameter and different
def test_conflicting_kernel_param_raises(tmp_path, kind, value):
    """A parameter set in params and in kernel_params is an error for all kinds of params."""

    mapping = {"N_scaling": 0.05, "K_scaling": 0.05, "sim_resolution": 0.1}
    mapping["data_path"] = str(tmp_path / "data")
    if kind == "instance":
        params = Parameters(**mapping)
    elif kind == "dict":
        params = mapping
    else:
        params = tmp_path / "params.yaml"
        params.write_text("".join(f"{k}: {v}\n" for k, v in mapping.items()))

    with pytest.raises(ValueError, match="can only be set once"):
        Model(params, {"resolution": value})

    assert not (tmp_path / "data").exists()


def test_data_path_override_puts_output_and_metadata_in_one_folder(tmp_path):
    """data_path from kernel_params is the model's data_path and does not go to NEST."""

    data_path = tmp_path / "from_kernel_params"
    params = Parameters(N_scaling=0.05, K_scaling=0.05, t_presim=0.0, t_sim=100.0, print_time=False)

    with pytest.warns(UserWarning, match="data_path"):
        model = Model(params, {"data_path": str(data_path)})
    model.create_nodes()
    model.connect()
    model.simulate(params.t_sim)
    model.store_metadata()

    assert model.params.data_path == data_path
    assert params.data_path != data_path
    assert (data_path / "params.json").is_file()
    assert list(data_path.glob("spike_recorder*.dat"))
    assert {p.parent for p in tmp_path.glob("**/spike_recorder*.dat")} == {data_path}
    assert str(nest.GetKernelStatus("data_path")) != str(data_path)


def test_kernel_metadata_is_stored(tmp_path):
    """kernel_params.json holds the kernel parameters as given, kernel_status.json the NEST status."""

    kernel_params = {"rng_seed": 7, "use_compressed_spikes": False, "tics_per_ms": 2000}
    params = tiny_params(tmp_path)

    with pytest.warns(UserWarning):
        model = Model(params, kernel_params, explicit_params=set())
    model.create_nodes()
    model.connect()
    model.simulate(params.t_sim)
    model.store_metadata()

    # as given, including the key that overlaps with a model parameter
    stored_kernel_params = json.loads((tmp_path / "kernel_params.json").read_text())
    assert stored_kernel_params == kernel_params

    kernel_status = json.loads((tmp_path / "kernel_status.json").read_text())
    assert kernel_status["rng_seed"] == 7
    assert kernel_status["use_compressed_spikes"] is False
    assert kernel_status["tics_per_ms"] == 2000.0
    assert kernel_status["resolution"] == params.sim_resolution
    assert "total_num_virtual_procs" in kernel_status  # NEST default entries are included

    # the snapshot is taken after the setup: simulating does not change it
    assert kernel_status["biological_time"] == 0.0

    # params.json holds the effective model parameters
    assert json.loads((tmp_path / "params.json").read_text())["rng_seed"] == 7


def test_kernel_metadata_without_kernel_params(tmp_path):
    params = tiny_params(tmp_path)
    model = Model(params)
    model.create_nodes()
    model.connect()
    model.store_metadata()

    assert json.loads((tmp_path / "kernel_params.json").read_text()) == {}
    assert (tmp_path / "kernel_status.json").is_file()


def test_data_path_conflict_raises(tmp_path):
    with pytest.raises(ValueError, match="data_path"):
        Model(tiny_params(tmp_path / "a"), {"data_path": str(tmp_path / "a")})


def test_run_with_kernel_params(tmp_path):
    """`microcircuit.run()` passes kernel_params on and uses the effective parameters."""

    timers = microcircuit.run(
        {"N_scaling": 0.05, "K_scaling": 0.05, "t_presim": 0.0, "t_sim": 100.0},
        {"data_path": str(tmp_path / "data"), "use_compressed_spikes": False},
        explicit_params=set(),
    )

    assert timers["total"] > 0.0
    assert (tmp_path / "data" / "params.json").is_file()


###############################################################################
## delay distributions of the recurrent connections

DELAY_DISTRIBUTIONS = ["truncated_normal", "lognormal", "exponential"]

# population indices (see Parameters.populations)
L4E, L4I = 2, 3


def delay_params(tmp_path, delay_distribution, **kwargs):
    """Small-scale parameters with thalamic input and the given delay distribution."""

    # the exponential with the default delay_cv warns; that is tested separately
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return Parameters(
            data_path=tmp_path,
            rec_dev=[],
            N_scaling=0.05,
            K_scaling=0.05,
            thalamic_input=True,
            print_time=False,
            rng_seed=1234,
            delay_distribution=delay_distribution,
            **kwargs,
        )


def connected_model(params):
    model = Model(params)
    model.create_nodes()
    model.connect()
    return model


def get_delays(source, target=None):
    if target is None:
        conns = nest.GetConnections(source=source)
    else:
        conns = nest.GetConnections(source=source, target=target)
    return np.array(conns.get("delay"))


def assert_delay_statistics(d, distribution, mean, cv):
    """
    Mean, standard deviation and histogram of the delays `d` match those of the given
    distribution, truncated at h/2 and rounded to the grid.
    """

    delays, pmf = expected_pmf(distribution, mean, cv)
    m, sd, m4 = expected_moments(delays, pmf)
    n = len(d)

    assert abs(d.mean() - m) < NUM_SE * sd / np.sqrt(n)
    assert abs(d.std() - sd) < NUM_SE * np.sqrt((m4 - sd**4) / n) / (2.0 * sd)
    assert chisquare_pvalue(d, delays, pmf) > 1e-3


@pytest.mark.parametrize("delay_distribution", DELAY_DISTRIBUTIONS)
def test_simulation_with_delay_distribution(tmp_path, delay_distribution):
    """The model can be built and simulated with each type of delay distribution."""

    if delay_distribution == "exponential":
        # the default delay_cv (0.5) is ignored for exponentially distributed delays
        with pytest.warns(UserWarning, match="delay_cv"):
            Parameters(delay_distribution=delay_distribution)

    params = delay_params(tmp_path, delay_distribution)
    model = connected_model(params)
    model.simulate(50.0)


@pytest.mark.parametrize("delay_distribution", DELAY_DISTRIBUTIONS)
def test_recurrent_delays_follow_distribution(tmp_path, delay_distribution):
    """
    Recurrent delays follow the chosen distribution with the population-specific
    mean delays (excitatory: L4E -> L4E, inhibitory: L4I -> L4E).
    """

    params = delay_params(tmp_path, delay_distribution)
    model = connected_model(params)

    d_exc = get_delays(model.pops[L4E], model.pops[L4E])
    d_inh = get_delays(model.pops[L4I], model.pops[L4E])

    assert d_exc.mean() > d_inh.mean()
    assert_delay_statistics(d_exc, delay_distribution, params.delay_exc_mean, params.delay_cv)
    assert_delay_statistics(d_inh, delay_distribution, params.delay_inh_mean, params.delay_cv)


@pytest.mark.parametrize("delay_distribution", ["lognormal", "exponential"])
def test_thalamic_delays_are_unaffected(tmp_path, delay_distribution):
    """
    Thalamocortical delays keep their truncated normal distribution with CV `delay_th_cv`,
    whatever the type of distribution and the CV of the recurrent delays. (Compared statistically: the recurrent draws advance
    the random number streams, so individual thalamic delays differ between types.)
    """

    # delay_cv and delay_th_cv differ, so the test also checks that the thalamic delays use
    # delay_th_cv
    params = delay_params(tmp_path, delay_distribution, delay_cv=1.0, delay_th_cv=0.3)
    model = connected_model(params)

    d_th = get_delays(model.thalamic_population)
    d_rec = get_delays(model.pops[L4E], model.pops[L4E])

    assert_delay_statistics(d_th, "truncated_normal", params.delay_th_mean, params.delay_th_cv)
    assert_delay_statistics(d_rec, delay_distribution, params.delay_exc_mean, params.delay_cv)


def test_delay_distribution_is_stored_in_metadata(tmp_path):
    params = delay_params(tmp_path, "lognormal")
    model = connected_model(params)
    model.store_metadata()

    with open(tmp_path / "params.json") as f:
        assert json.load(f)["delay_distribution"] == "lognormal"


if __name__ == "__main__":
    test_simulation()
