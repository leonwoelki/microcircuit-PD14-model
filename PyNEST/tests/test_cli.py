# -*- coding: utf-8 -*-
#
# test_cli.py
#
# This file is part of https://github.com/INM-6/microcircuit-PD14-model
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tests of the command line interface: --params and --kernel_params as file or inline string.
"""

import json
import sys

import nest
import pytest

from microcircuit.__main__ import main

TINY = {"N_scaling": 0.05, "K_scaling": 0.05, "t_presim": 0.0, "t_sim": 50.0}


def cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["microcircuit", *args])
    main()


def test_run_with_inline_params_and_kernel_params(tmp_path, monkeypatch):
    params = json.dumps({**TINY, "data_path": str(tmp_path / "data")})

    cli(monkeypatch, "-p", params, "-k", "{use_compressed_spikes: false}", "run")

    assert nest.GetKernelStatus("use_compressed_spikes") is False
    assert json.loads((tmp_path / "data" / "kernel_params.json").read_text()) == {
        "use_compressed_spikes": False
    }
    assert (tmp_path / "data" / "kernel_status.json").is_file()


def test_run_with_params_file_and_kernel_params_file(tmp_path, monkeypatch):
    params_file = tmp_path / "params.yaml"
    params_file.write_text(
        "".join(f"{k}: {v}\n" for k, v in {**TINY, "data_path": tmp_path / "data"}.items())
    )
    kernel_file = tmp_path / "kernel.yaml"
    kernel_file.write_text("use_compressed_spikes: false\nadaptive_target_buffers: false\n")

    cli(monkeypatch, "--params", str(params_file), "--kernel_params", str(kernel_file), "run")

    assert nest.GetKernelStatus("use_compressed_spikes") is False
    assert nest.GetKernelStatus("adaptive_target_buffers") is False
    assert (tmp_path / "data" / "params.json").is_file()


def test_without_params_the_packaged_values_do_not_conflict_with_kernel_params(
    tmp_path, monkeypatch, capsys
):
    """The packaged example file sets data_path and N_scaling, but they are not 'set by the user'."""

    kernel_params = json.dumps({"data_path": str(tmp_path / "data")})

    with pytest.warns(UserWarning, match="data_path"):
        cli(monkeypatch, "-k", kernel_params, "show_config")

    out = capsys.readouterr().out
    assert str(tmp_path / "data") in out  # the kernel value replaces the packaged data_path
    assert "'N_scaling': 0.2" in out  # the other packaged values are kept
    assert not (tmp_path / "data").exists()  # show_config builds nothing


def test_conflict_between_params_and_kernel_params(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="can only be set once"):
        cli(monkeypatch, "-p", "{rng_seed: 1}", "-k", "{rng_seed: 1}", "show_config")


def test_show_config_prints_effective_parameters(tmp_path, monkeypatch, capsys):
    with pytest.warns(UserWarning):
        cli(
            monkeypatch,
            "-p",
            "{N_scaling: 0.5}",
            "-k",
            "{resolution: 0.05, adaptive_target_buffers: false}",
            "show_config",
        )

    out = capsys.readouterr().out
    assert "'sim_resolution': 0.05" in out
    assert "'N_scaling': 0.5" in out
    assert "{'adaptive_target_buffers': False}" in out


def test_flow_style_without_space_is_not_a_mapping_of_parameters(monkeypatch):
    """ "{N_scaling:0.5}" is the single key "N_scaling:0.5", which is no parameter."""

    with pytest.raises(ValueError):
        cli(monkeypatch, "-p", "{N_scaling:0.5}", "show_config")


def test_inline_string_that_is_not_a_mapping_is_an_error(monkeypatch):
    with pytest.raises(TypeError, match="mapping"):
        cli(monkeypatch, "-k", "[1, 2]", "show_config")
