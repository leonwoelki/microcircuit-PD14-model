# -*- coding: utf-8 -*-
#
# kernel.py
#
# This file is part of NEST.
#
# Copyright (C) 2004 The NEST Initiative
#
# NEST is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# NEST is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with NEST.  If not, see <http://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Setup of the NEST kernel for the microcircuit.

The NEST kernel is set up here, not in `Model`. `setup_kernel()` resets the kernel and sets it
up for the model parameters, together with any other NEST kernel parameters given by the user
(`kernel_params`). `Model` only checks that this was done (`check_kernel()`):

    params = setup_kernel(params, kernel_params)
    model = Model(params)

`run()` does this itself.
"""

import math
import warnings
from pathlib import Path

import nest

from microcircuit import helpers
from microcircuit.parameter_definitions import Parameters, _user_stacklevel

# NEST kernel parameters that have a counterpart among the model parameters, mapped to the name of
# the `Parameters` field. `setup_kernel()` passes these fields to NEST and reads them back.
KERNEL_PARAM_TO_FIELD = {
    "resolution": "sim_resolution",
    "rng_seed": "rng_seed",
    "local_num_threads": "local_num_threads",
    "overwrite_files": "overwrite_files",
    "print_time": "print_time",
}

# The kernel parameters that can be set either in the model parameters or in `kernel_params`, but
# not in both. `data_path` is one of them, but it is not passed to NEST (see `setup_kernel()`).
OVERLAPPING_KERNEL_PARAMS = {**KERNEL_PARAM_TO_FIELD, "data_path": "data_path"}


def setup_kernel(
    params: Parameters, kernel_params: "dict | str | Path | None" = None
) -> Parameters:
    """
    Resets the NEST kernel and sets it up for the model parameters `params` and the NEST kernel
    parameters `kernel_params`. Call it before creating a `Model`.

    The kernel-related model parameters (`KERNEL_PARAM_TO_FIELD`) and all `kernel_params` are
    passed to NEST in one call of `nest.set()`, so they must be consistent with each other. NEST
    checks the kernel parameters: it rejects unknown and read-only ones and wrong types.

    Each parameter in `OVERLAPPING_KERNEL_PARAMS` can be set only once, either in `params` or in
    `kernel_params`:

    - If the model parameter was set explicitly (it is in `params.model_fields_set`), giving it in
      `kernel_params` as well is a `ValueError`, even with the same value. All conflicts are
      reported at once.
    - Otherwise the kernel value is used. It is read back from NEST into the returned model
      parameters, with a warning if it differs from the model value.

    `data_path` is the model's data folder, where the recorders write (through their labels) and
    the metadata is stored. It is taken from `kernel_params` into the returned model parameters
    and never passed to NEST, because NEST would put its `data_path` in front of the recorder
    labels, which already hold the full path. `data_prefix` is rejected for the same reason.

    Parameters:
    -----------

    params: Parameters
        Model parameters. Not modified.

    kernel_params: dict, str or path-like, optional
        NEST kernel parameters: a dict, or the path of a YAML file with a mapping.

    Returns:
    --------

    Parameters
        The effective model parameters, i.e., with the values NEST uses. `params` itself if
        `kernel_params` change none of them, otherwise a new, validated instance whose
        `model_fields_set` also contains the changed fields.
    """

    kernel_params = _read_kernel_params(kernel_params)
    _check_kernel_params(params, kernel_params)

    settings = {name: getattr(params, field) for name, field in KERNEL_PARAM_TO_FIELD.items()}
    settings.update({k: v for k, v in kernel_params.items() if k != "data_path"})

    nest.ResetKernel()
    try:
        nest.set(**settings)
    except (ValueError, TypeError, nest.NESTError) as err:
        raise ValueError(
            f"NEST rejected the kernel parameters {sorted(settings)} "
            f"(kernel_params: {sorted(kernel_params)}): {err}"
        ) from err

    helpers.message(f"RNG seed: {nest.rng_seed}")
    helpers.message(f"Total number of virtual processes: {nest.total_num_virtual_procs}")

    # the values NEST uses, and the data folder
    used = {field: nest.GetKernelStatus(name) for name, field in KERNEL_PARAM_TO_FIELD.items()}
    if "data_path" in kernel_params:
        used["data_path"] = Path(kernel_params["data_path"])
    changed = {field: value for field, value in used.items() if value != getattr(params, field)}

    if not changed:
        return params

    # Re-validate from the fields set so far (not from model_dump(), whose computed fields are
    # rejected as extra inputs). Warnings that validation already issued for these fields (e.g.
    # for delay_cv) are not repeated.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        effective = Parameters.model_validate(
            {**params.model_dump(include=params.model_fields_set), **changed}
        )

    field_to_kernel_param = {field: name for name, field in OVERLAPPING_KERNEL_PARAMS.items()}
    for field in changed:
        name = field_to_kernel_param[field]
        old, new = getattr(params, field), getattr(effective, field)
        if isinstance(new, Path):  # data_path: show 'run01', not PosixPath('run01')
            old, new = str(old), str(new)
        warnings.warn(
            f"kernel_params['{name}'] = {new!r} overrides the model parameter {field} = {old!r}.",
            UserWarning,
            stacklevel=_user_stacklevel(),
        )

    return effective


def check_kernel(params: Parameters) -> None:
    """
    Raises a `RuntimeError` unless the NEST kernel is set up for `params` (see `setup_kernel()`)
    and still empty. `Model` calls it, so that a forgotten `setup_kernel()` does not silently
    simulate with NEST's defaults (e.g. another seed or number of threads) or add a second
    network to an existing one.
    """

    if nest.network_size > 0:
        raise RuntimeError(
            f"The NEST kernel already contains {nest.network_size} nodes. Call "
            f"params = setup_kernel(params) before each Model(params)."
        )

    mismatches = []
    for name, field in KERNEL_PARAM_TO_FIELD.items():
        used, expected = nest.GetKernelStatus(name), getattr(params, field)
        same = math.isclose(used, expected) if isinstance(expected, float) else used == expected
        if not same:
            mismatches.append(f"{name} = {used!r} (model parameter {field} = {expected!r})")

    if mismatches:
        raise RuntimeError(
            "The NEST kernel is not set up for these model parameters: "
            + "; ".join(mismatches)
            + ". Call params = setup_kernel(params) before Model(params)."
        )


def store_kernel_metadata(
    params: Parameters, kernel_params: "dict | str | Path | None" = None
) -> None:
    """
    Stores two files in the data folder `params.data_path`: `kernel_params.json` with the kernel
    parameters as given, and `kernel_status.json` with `nest.GetKernelStatus()`, i.e., the
    effective kernel configuration including NEST's defaults. (Its `data_path` entry is NEST's
    default; the data folder in use is `params.data_path`.)

    Call it after `Model(params)`, which creates the data folder, and before building the network,
    so that the status is that of the setup. Like `Model.store_metadata()`, it writes only on rank
    0 and only if `params.store_metadata` is true.
    """

    if not params.store_metadata or nest.Rank() != 0:
        return

    helpers.dict2json(_read_kernel_params(kernel_params), params.data_path / "kernel_params.json")
    helpers.dict2json(nest.GetKernelStatus(), params.data_path / "kernel_status.json")


def _read_kernel_params(kernel_params: "dict | str | Path | None") -> dict:
    """Returns `kernel_params` as a dict: empty for None, a copy of a dict, or a YAML file's mapping."""

    if kernel_params is None:
        return {}
    if isinstance(kernel_params, dict):
        return dict(kernel_params)
    # Path(): in Python, a string is a file name, never an inline mapping (that is for the CLI)
    return helpers.load_mapping(Path(kernel_params))


def _check_kernel_params(params: Parameters, kernel_params: dict) -> None:
    """Raises a ValueError for `data_prefix` and for parameters set in both places."""

    if "data_prefix" in kernel_params:
        raise ValueError(
            "kernel_params['data_prefix'] is not supported: NEST would put it in front of the "
            "recorder labels, which already contain the full path of the data folder. Set the "
            "folder with data_path instead."
        )

    conflicts = [
        f"'{field}' is set in the model parameters ({getattr(params, field)!r}) and its kernel "
        f"counterpart '{name}' in the kernel parameters ({value!r})"
        for name, value in kernel_params.items()
        if (field := OVERLAPPING_KERNEL_PARAMS.get(name)) in params.model_fields_set
    ]
    if conflicts:
        raise ValueError(
            "Conflicting parameters: "
            + "; ".join(conflicts)
            + ". A parameter can only be set once, either in the model parameters (--params) or "
            "in the kernel parameters (--kernel_params). Remove it from one of the two."
        )
