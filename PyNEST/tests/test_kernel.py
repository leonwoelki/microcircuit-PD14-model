# -*- coding: utf-8 -*-
#
# test_kernel.py
#
# This file is part of https://github.com/INM-6/microcircuit-PD14-model
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tests of the NEST kernel setup (kernel.py): model parameters with a kernel counterpart and
user-supplied NEST kernel parameters.
"""

import json
import warnings
from pathlib import Path

import nest
import pytest

import microcircuit
from microcircuit.kernel import setup_kernel, store_kernel_metadata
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
## setup_kernel(): model parameters and pure kernel parameters


def test_model_parameters_reach_nest(tmp_path):
    params = tiny_params(tmp_path, sim_resolution=0.05, rng_seed=7, local_num_threads=2)

    assert setup_kernel(params) is params  # nothing to change

    assert nest.resolution == 0.05
    assert nest.rng_seed == 7
    assert nest.local_num_threads == 2
    assert nest.print_time is False


def test_pure_kernel_params_reach_nest(tmp_path):
    params = tiny_params(tmp_path)

    effective = setup_kernel(
        params, {"use_compressed_spikes": False, "adaptive_target_buffers": False}
    )

    assert effective is params
    assert nest.use_compressed_spikes is False
    assert nest.adaptive_target_buffers is False


def test_setup_kernel_resets_the_kernel(tmp_path):
    nest.ResetKernel()
    nest.Create("iaf_psc_exp", 3)

    setup_kernel(tiny_params(tmp_path))

    assert nest.network_size == 0


def test_kernel_params_from_yaml_file(tmp_path):
    kernel_file = tmp_path / "kernel.yaml"
    kernel_file.write_text("use_compressed_spikes: false\n")

    setup_kernel(tiny_params(tmp_path), kernel_file)
    assert nest.use_compressed_spikes is False

    kernel_file.write_text("use_compressed_spikes: true\n")
    setup_kernel(tiny_params(tmp_path), str(kernel_file))
    assert nest.use_compressed_spikes is True


def test_kernel_params_string_is_a_file_name_not_an_inline_mapping(tmp_path):
    """Inline mappings are for the command line interface only."""

    with pytest.raises(FileNotFoundError):
        setup_kernel(tiny_params(tmp_path), "{use_compressed_spikes: false}")


###############################################################################
## setup_kernel(): kernel values replace model parameters that are not set explicitly


def test_kernel_values_override_model_defaults_with_warning(tmp_path):
    params = tiny_params(tmp_path)

    with pytest.warns(UserWarning) as record:
        effective = setup_kernel(params, {"resolution": 0.2, "rng_seed": 7, "local_num_threads": 2})

    messages = sorted(str(w.message) for w in record)
    assert messages == [
        "kernel_params['local_num_threads'] = 2 overrides the model parameter local_num_threads = 4.",
        "kernel_params['resolution'] = 0.2 overrides the model parameter sim_resolution = 0.1.",
        "kernel_params['rng_seed'] = 7 overrides the model parameter rng_seed = 55.",
    ]

    # the effective parameters hold the values NEST uses ...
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
        effective = setup_kernel(params, {"rng_seed": params.rng_seed})

    assert effective is params


def test_override_warning_is_attributed_to_the_caller(tmp_path):
    with pytest.warns(UserWarning, match="overrides") as record:
        setup_kernel(tiny_params(tmp_path), {"rng_seed": 7})

    assert [w.filename for w in record] == [__file__]


def test_validation_warnings_are_not_repeated(tmp_path):
    """Only the override warning appears, not the delay_cv warning of the first validation."""

    with pytest.warns(UserWarning, match="delay_cv"):
        params = tiny_params(tmp_path, delay_distribution="exponential", delay_cv=0.5)

    with pytest.warns(UserWarning) as record:
        setup_kernel(params, {"rng_seed": 7})

    assert [str(w.message) for w in record] == [
        "kernel_params['rng_seed'] = 7 overrides the model parameter rng_seed = 55."
    ]


###############################################################################
## setup_kernel(): one call of nest.set()


def test_tics_per_ms_and_resolution_in_one_call(tmp_path):
    """NEST accepts tics_per_ms only together with resolution."""

    with pytest.warns(UserWarning, match="resolution"):
        effective = setup_kernel(tiny_params(tmp_path), {"resolution": 0.001, "tics_per_ms": 2000})

    assert nest.tics_per_ms == 2000.0
    assert nest.resolution == effective.sim_resolution == 0.001


def test_total_num_virtual_procs_must_agree_with_threads(tmp_path):
    """local_num_threads is always set, so total_num_virtual_procs cannot change it silently."""

    setup_kernel(tiny_params(tmp_path, local_num_threads=2), {"total_num_virtual_procs": 2})
    assert nest.total_num_virtual_procs == nest.local_num_threads == 2

    with pytest.raises(ValueError, match="total_num_virtual_procs"):
        setup_kernel(tiny_params(tmp_path, local_num_threads=2), {"total_num_virtual_procs": 4})


@pytest.mark.parametrize(
    "kernel_params",
    [{"unknown_kernel_param": 1}, {"biological_time": 3.0}, {"use_compressed_spikes": "maybe"}],
    ids=["unknown", "read-only", "wrong type"],
)
def test_nest_rejects_invalid_kernel_params(tmp_path, kernel_params):
    (name,) = kernel_params

    with pytest.raises(ValueError, match=name):
        setup_kernel(tiny_params(tmp_path), kernel_params)


###############################################################################
## setup_kernel(): parameters that can be set only once


@pytest.mark.parametrize("value", [0.1, 0.05])  # equal to the model parameter and different
def test_parameter_set_in_both_places_is_an_error(tmp_path, value):
    params = tiny_params(tmp_path, sim_resolution=0.1, rng_seed=1)
    nest.ResetKernel()
    nest.set(rng_seed=99)

    with pytest.raises(ValueError, match="can only be set once") as e:
        setup_kernel(params, {"resolution": value, "rng_seed": 1, "local_num_threads": 2})

    # all conflicts in one message; local_num_threads is not set in params, so no conflict
    message = str(e.value)
    assert "'sim_resolution'" in message and "'rng_seed'" in message
    assert "local_num_threads" not in message

    # the error comes before the kernel is touched
    assert nest.rng_seed == 99


def test_values_from_a_parameter_file_count_as_set(tmp_path):
    params_file = tmp_path / "params.yaml"
    params_file.write_text("N_scaling: 0.05\nrng_seed: 1\n")

    with pytest.raises(ValueError, match="'rng_seed'"):
        setup_kernel(Parameters.from_yaml(params_file), {"rng_seed": 2})


def test_assigned_fields_count_as_set(tmp_path):
    params = tiny_params(tmp_path)
    params.rng_seed = 3

    with pytest.raises(ValueError, match="'rng_seed'"):
        setup_kernel(params, {"rng_seed": 2})


###############################################################################
## setup_kernel(): data_path and data_prefix


def test_data_path_sets_the_model_data_folder_and_does_not_go_to_nest(tmp_path):
    params = Parameters(N_scaling=0.05, K_scaling=0.05, print_time=False)

    with pytest.warns(UserWarning, match="data_path") as record:
        effective = setup_kernel(params, {"data_path": str(tmp_path / "out")})

    assert effective.data_path == tmp_path / "out"
    assert "data_path" in effective.model_fields_set
    assert nest.data_path == ""  # NEST's default

    # the paths are shown as plain strings, not as PosixPath(...)
    message = str(record[0].message)
    assert f"= '{tmp_path / 'out'}' overrides the model parameter data_path = 'data'." in message


def test_data_path_set_in_both_places_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="'data_path'"):
        setup_kernel(tiny_params(tmp_path / "a"), {"data_path": str(tmp_path / "a")})


def test_data_prefix_is_rejected(tmp_path):
    """NEST would put data_prefix in front of the recorder labels, which hold the full path."""

    with pytest.raises(ValueError, match="data_prefix"):
        setup_kernel(tiny_params(tmp_path), {"data_prefix": "pre_"})


def test_data_path_from_yaml_file_is_a_path(tmp_path):
    kernel_file = tmp_path / "kernel.yaml"
    kernel_file.write_text(f"data_path: {tmp_path / 'out'}\n")

    with pytest.warns(UserWarning, match="data_path"):
        effective = setup_kernel(Parameters(print_time=False), kernel_file)

    assert effective.data_path == Path(tmp_path / "out")


###############################################################################
## Model checks the kernel setup


def test_model_without_setup_kernel_is_an_error(tmp_path):
    """Without setup_kernel(), NEST would silently run with its defaults (e.g. 1 thread)."""

    nest.ResetKernel()

    with pytest.raises(RuntimeError, match="setup_kernel"):
        Model(tiny_params(tmp_path / "data"))

    assert not (tmp_path / "data").exists()


def test_model_with_parameters_changed_after_setup_is_an_error(tmp_path):
    params = setup_kernel(tiny_params(tmp_path))
    params.rng_seed = 1

    with pytest.raises(RuntimeError, match="rng_seed = 55 .model parameter rng_seed = 1."):
        Model(params)


def test_second_model_without_setup_kernel_is_an_error(tmp_path):
    """A second network must not be added to the first one in the same kernel."""

    params = setup_kernel(tiny_params(tmp_path))
    Model(params).create_nodes()

    with pytest.raises(RuntimeError, match="already contains"):
        Model(params)

    Model(setup_kernel(params))  # fine after a new setup


###############################################################################
## metadata and run()


def test_kernel_metadata_is_stored(tmp_path):
    """kernel_params.json holds the kernel parameters as given, kernel_status.json the NEST status."""

    kernel_params = {"rng_seed": 7, "use_compressed_spikes": False, "tics_per_ms": 2000}

    with pytest.warns(UserWarning, match="rng_seed"):
        params = setup_kernel(tiny_params(tmp_path), kernel_params)
    model = Model(params)
    store_kernel_metadata(params, kernel_params)
    model.create_nodes()
    model.connect()
    model.simulate(params.t_sim)

    assert json.loads((tmp_path / "kernel_params.json").read_text()) == kernel_params

    kernel_status = json.loads((tmp_path / "kernel_status.json").read_text())
    assert kernel_status["rng_seed"] == 7
    assert kernel_status["use_compressed_spikes"] is False
    assert kernel_status["tics_per_ms"] == 2000.0
    assert "total_num_virtual_procs" in kernel_status  # NEST's defaults are included
    assert kernel_status["biological_time"] == 0.0  # the status of the setup


def test_kernel_metadata_respects_store_metadata(tmp_path):
    params = setup_kernel(tiny_params(tmp_path, store_metadata=False))
    Model(params)
    store_kernel_metadata(params, {"use_compressed_spikes": False})

    assert not (tmp_path / "kernel_params.json").exists()
    assert not (tmp_path / "kernel_status.json").exists()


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


def test_run_with_kernel_params_from_yaml_file(tmp_path):
    kernel_file = tmp_path / "kernel.yaml"
    kernel_file.write_text("use_compressed_spikes: false\n")

    microcircuit.run(tiny_params(tmp_path / "data"), kernel_file)

    assert json.loads((tmp_path / "data" / "kernel_params.json").read_text()) == {
        "use_compressed_spikes": False
    }
