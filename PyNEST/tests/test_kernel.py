# -*- coding: utf-8 -*-
#
# test_kernel.py
#
# This file is part of https://github.com/INM-6/microcircuit-PD14-model
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tests of the NEST kernel setup (`Model.setup_nest()`): model parameters with a kernel counterpart
and user-supplied NEST kernel parameters (`kernel_params`).
"""

import json
import warnings
from pathlib import Path

import nest
import pytest

import microcircuit
from microcircuit.model import Model
from microcircuit.parameter_definitions import Parameters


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


###############################################################################
## model parameters and pure kernel parameters reach NEST


def test_model_parameters_reach_nest(tmp_path):
    """Without kernel_params, Model sets up NEST from the model parameters, as before."""

    params = tiny_params(tmp_path, sim_resolution=0.05, rng_seed=7, local_num_threads=2)

    model = Model(params)

    assert model.params is params  # nothing to change
    assert model.kernel_params == {}
    assert nest.resolution == 0.05
    assert nest.rng_seed == 7
    assert nest.local_num_threads == 2
    assert nest.print_time is False


def test_pure_kernel_params_reach_nest(tmp_path):
    params = tiny_params(tmp_path)

    model = Model(params, {"use_compressed_spikes": False, "adaptive_target_buffers": False})

    assert model.params is params
    assert nest.use_compressed_spikes is False
    assert nest.adaptive_target_buffers is False


def test_setup_nest_resets_the_kernel(tmp_path):
    nest.ResetKernel()
    nest.Create("iaf_psc_exp", 3)

    Model.setup_nest(tiny_params(tmp_path))

    assert nest.network_size == 0


@pytest.mark.parametrize("kernel_params", ["{use_compressed_spikes: false}", Path("k.yaml")])
def test_kernel_params_must_be_a_dict(tmp_path, kernel_params):
    """Files and inline strings are read by run() and the command line interface, not by Model."""

    with pytest.raises(TypeError, match="must be a dict"):
        Model(tiny_params(tmp_path), kernel_params)


###############################################################################
## kernel values replace model parameters that are not set explicitly


def test_kernel_values_override_model_defaults_with_warning(tmp_path):
    params = tiny_params(tmp_path)

    with pytest.warns(UserWarning) as record:
        model = Model(params, {"resolution": 0.2, "rng_seed": 7, "local_num_threads": 2})

    messages = sorted(str(w.message) for w in record)
    assert messages == [
        "kernel_params['local_num_threads'] = 2 overrides the model parameter local_num_threads = 4.",
        "kernel_params['resolution'] = 0.2 overrides the model parameter sim_resolution = 0.1.",
        "kernel_params['rng_seed'] = 7 overrides the model parameter rng_seed = 55.",
    ]

    # the effective parameters hold the values NEST uses ...
    effective = model.params
    assert (effective.sim_resolution, effective.rng_seed, effective.local_num_threads) == (
        0.2,
        7,
        2,
    )
    assert (nest.resolution, nest.rng_seed, nest.local_num_threads) == (0.2, 7, 2)
    assert {"sim_resolution", "rng_seed", "local_num_threads"} <= effective.model_fields_set

    # ... and keep all other fields; the parameters passed in are not modified
    assert effective.N_scaling == params.N_scaling == 0.05
    assert effective.data_path == params.data_path
    assert params.sim_resolution == 0.1


def test_no_warning_if_kernel_value_equals_model_value(tmp_path):
    params = tiny_params(tmp_path)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = Model(params, {"rng_seed": params.rng_seed})

    assert model.params is params


def test_override_warning_is_attributed_to_the_caller(tmp_path):
    with pytest.warns(UserWarning, match="overrides") as record:
        Model(tiny_params(tmp_path), {"rng_seed": 7})

    assert [w.filename for w in record] == [__file__]


def test_validation_warnings_are_not_repeated(tmp_path):
    """Only the override warning appears, not the delay_cv warning of the first validation."""

    with pytest.warns(UserWarning, match="delay_cv"):
        params = tiny_params(tmp_path, delay_distribution="exponential", delay_cv=0.5)

    with pytest.warns(UserWarning) as record:
        Model.setup_nest(params, {"rng_seed": 7})

    assert [str(w.message) for w in record] == [
        "kernel_params['rng_seed'] = 7 overrides the model parameter rng_seed = 55."
    ]


###############################################################################
## one call of nest.set()


def test_tics_per_ms_and_resolution_in_one_call(tmp_path):
    """NEST accepts tics_per_ms only together with resolution."""

    with pytest.warns(UserWarning, match="resolution"):
        model = Model(tiny_params(tmp_path), {"resolution": 0.001, "tics_per_ms": 2000})

    assert nest.tics_per_ms == 2000.0
    assert nest.resolution == model.params.sim_resolution == 0.001


def test_total_num_virtual_procs_must_agree_with_threads(tmp_path):
    """local_num_threads is always set, so total_num_virtual_procs cannot change it silently."""

    Model(tiny_params(tmp_path, local_num_threads=2), {"total_num_virtual_procs": 2})
    assert nest.total_num_virtual_procs == nest.local_num_threads == 2

    with pytest.raises(ValueError, match="total_num_virtual_procs"):
        Model(tiny_params(tmp_path, local_num_threads=2), {"total_num_virtual_procs": 4})


@pytest.mark.parametrize(
    "kernel_params",
    [{"unknown_kernel_param": 1}, {"biological_time": 3.0}, {"use_compressed_spikes": "maybe"}],
    ids=["unknown", "read-only", "wrong type"],
)
def test_nest_rejects_invalid_kernel_params_before_anything_is_created(tmp_path, kernel_params):
    (name,) = kernel_params
    data_path = tmp_path / "data"

    with pytest.raises(ValueError, match=name):
        Model(tiny_params(data_path), kernel_params)

    assert not data_path.exists()


###############################################################################
## parameters that can be set only once


@pytest.mark.parametrize("value", [0.1, 0.05])  # equal to the model parameter and different
def test_parameter_set_in_both_places_is_an_error(tmp_path, value):
    params = tiny_params(tmp_path / "data", sim_resolution=0.1, rng_seed=1)
    nest.ResetKernel()
    nest.set(rng_seed=99)

    with pytest.raises(ValueError, match="can only be set once") as e:
        Model(params, {"resolution": value, "rng_seed": 1, "local_num_threads": 2})

    # all conflicts in one message; local_num_threads is not set in params, so no conflict
    message = str(e.value)
    assert "'sim_resolution'" in message and "'rng_seed'" in message
    assert "local_num_threads" not in message

    # the error comes before the kernel is touched or anything is created
    assert nest.rng_seed == 99
    assert not (tmp_path / "data").exists()


def test_values_from_a_parameter_file_count_as_set(tmp_path):
    params_file = tmp_path / "params.yaml"
    params_file.write_text("N_scaling: 0.05\nrng_seed: 1\n")

    with pytest.raises(ValueError, match="'rng_seed'"):
        Model.setup_nest(Parameters.from_yaml(params_file), {"rng_seed": 2})


def test_assigned_fields_count_as_set(tmp_path):
    params = tiny_params(tmp_path)
    params.rng_seed = 3

    with pytest.raises(ValueError, match="'rng_seed'"):
        Model.setup_nest(params, {"rng_seed": 2})


def test_effective_parameters_count_the_kernel_values_as_set(tmp_path):
    """model.params already contain the kernel values: reuse them without those kernel_params."""

    with pytest.warns(UserWarning, match="rng_seed"):
        model = Model(tiny_params(tmp_path), {"rng_seed": 7})

    with pytest.raises(ValueError, match="'rng_seed'"):
        Model.setup_nest(model.params, {"rng_seed": 7})

    assert Model.setup_nest(model.params).rng_seed == 7


###############################################################################
## data_path and data_prefix


def test_data_path_sets_the_model_data_folder_and_does_not_go_to_nest(tmp_path):
    params = Parameters(N_scaling=0.05, K_scaling=0.05, print_time=False)

    with pytest.warns(UserWarning, match="data_path") as record:
        model = Model(params, {"data_path": str(tmp_path / "out")})

    assert model.params.data_path == tmp_path / "out"
    assert (tmp_path / "out").is_dir()  # the data folder is created there
    assert "data_path" in model.params.model_fields_set
    assert nest.data_path == ""  # NEST's default

    # the paths are shown as plain strings, not as PosixPath(...)
    message = str(record[0].message)
    assert f"= '{tmp_path / 'out'}' overrides the model parameter data_path = 'data'." in message


def test_data_path_set_in_both_places_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="'data_path'"):
        Model(tiny_params(tmp_path / "a"), {"data_path": str(tmp_path / "a")})


def test_data_prefix_is_rejected(tmp_path):
    """NEST would put data_prefix in front of the recorder labels, which hold the full path."""

    with pytest.raises(ValueError, match="data_prefix"):
        Model(tiny_params(tmp_path), {"data_prefix": "pre_"})


###############################################################################
## metadata and run()


def test_kernel_metadata_is_stored(tmp_path):
    """kernel_params.json holds the kernel parameters as given, kernel_status.json the NEST status."""

    kernel_params = {"rng_seed": 7, "use_compressed_spikes": False, "tics_per_ms": 2000}

    with pytest.warns(UserWarning, match="rng_seed"):
        model = Model(tiny_params(tmp_path), kernel_params)
    model.create_nodes()
    model.connect()
    model.simulate(model.params.t_sim)
    model.store_metadata()

    assert json.loads((tmp_path / "kernel_params.json").read_text()) == kernel_params

    kernel_status = json.loads((tmp_path / "kernel_status.json").read_text())
    assert kernel_status["rng_seed"] == 7
    assert kernel_status["use_compressed_spikes"] is False
    assert kernel_status["tics_per_ms"] == 2000.0
    assert "total_num_virtual_procs" in kernel_status  # NEST's defaults are included
    assert kernel_status["biological_time"] == 0.0  # the status of the setup

    # params.json holds the effective model parameters
    assert json.loads((tmp_path / "params.json").read_text())["rng_seed"] == 7


def test_kernel_metadata_without_kernel_params(tmp_path):
    model = Model(tiny_params(tmp_path))
    model.create_nodes()
    model.store_metadata()

    assert json.loads((tmp_path / "kernel_params.json").read_text()) == {}
    assert (tmp_path / "kernel_status.json").is_file()


def test_run_with_kernel_params_puts_all_output_in_one_folder(tmp_path):
    """data_path from kernel_params: recorder data and all metadata go to that folder."""

    data_path = tmp_path / "from_kernel_params"
    params = Parameters(N_scaling=0.05, K_scaling=0.05, t_presim=0.0, t_sim=100.0, print_time=False)

    with pytest.warns(UserWarning, match="data_path"):
        timers = microcircuit.run(
            params, {"data_path": str(data_path), "use_compressed_spikes": False}
        )

    assert timers["total"] > 0.0
    for name in ["params.json", "kernel_params.json", "kernel_status.json", "nodes.json"]:
        assert (data_path / name).is_file()
    assert {p.parent for p in tmp_path.glob("**/spike_recorder*.dat")} == {data_path}
    assert json.loads((data_path / "params.json").read_text())["data_path"] == str(data_path)
    assert (
        json.loads((data_path / "kernel_status.json").read_text())["use_compressed_spikes"] is False
    )
    assert params.data_path == Path("data")  # the parameters passed in are not modified


@pytest.mark.parametrize("as_str", [False, True])
def test_run_with_kernel_params_from_yaml_file(tmp_path, as_str):
    kernel_file = tmp_path / "kernel.yaml"
    kernel_file.write_text("use_compressed_spikes: false\n")

    microcircuit.run(tiny_params(tmp_path / "data"), str(kernel_file) if as_str else kernel_file)

    assert json.loads((tmp_path / "data" / "kernel_params.json").read_text()) == {
        "use_compressed_spikes": False
    }


def test_run_reads_a_kernel_params_string_as_file_name_only(tmp_path):
    """Inline mappings are for the command line interface only."""

    with pytest.raises(FileNotFoundError):
        microcircuit.run(tiny_params(tmp_path), "{use_compressed_spikes: false}")
