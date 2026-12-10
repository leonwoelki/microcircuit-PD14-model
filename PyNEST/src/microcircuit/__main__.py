#!/usr/bin/env python
# encoding: utf8
# -*- coding: utf-8 -*-
#
# __main__.py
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
PyNEST implementation of the cortical microcircuit model of Potjans & Diesmann (2014).

Usage: microcircuit [options] run
       microcircuit [options] show_config

Options:
    -p ARG, --params ARG         Parameter overrides: a YAML file, or an inline mapping such as
                                 "{N_scaling: 0.5, K_scaling: 0.5}". Parameters not listed take
                                 their defaults from the Parameters class. Without this option
                                 the small override file shipped with the package is used,
                                 which scales the network down to 20 %.
    -k ARG, --kernel_params ARG  NEST kernel parameters: a YAML file, or an inline mapping such
                                 as "{use_compressed_spikes: false}". They are passed to NEST as
                                 they are, except data_path: it sets the model's data folder
                                 (where recorders and metadata write) and is not passed to NEST.
                                 data_prefix is not supported.
                                 resolution, rng_seed, local_num_threads, overwrite_files,
                                 print_time and data_path are the counterparts of the model
                                 parameters sim_resolution, rng_seed, ...: each of them can be
                                 set either here or in --params, not in both.
    -v, --verbose                increase output
    -h, --help                   print this text

Inline mappings are read as YAML (which includes JSON). In the flow style, a space is needed
after the colon: "{N_scaling:0.5}" is read as the single key "N_scaling:0.5".
"""

import logging

import pprint
from pprint import pformat
from docopt import docopt  # type: ignore

from microcircuit import helpers
from microcircuit.kernel import OVERLAPPING_KERNEL_PARAMS, setup_kernel
from microcircuit.parameter_definitions import Parameters, example_params_file
from microcircuit.simulation import run

log = logging.getLogger()
logging.basicConfig(level=logging.INFO)


def main():
    "Start main CLI entry point."

    args = docopt(__doc__)
    if args["--verbose"]:
        log.setLevel(logging.DEBUG)
    log.debug(pformat(args))

    kernel_params = {}
    if args["--kernel_params"]:
        kernel_params = helpers.load_mapping(args["--kernel_params"])
        log.info("Kernel parameters from --kernel_params: %s", kernel_params)

    if args["--params"]:
        overrides = helpers.load_mapping(args["--params"])
        log.info("Parameter overrides from --params: %s", overrides)
    else:
        params_file = example_params_file()
        log.info("Reading parameter overrides from %s", params_file)
        overrides = helpers.load_mapping(params_file)
        # The values of the packaged file are not set by the user, so kernel parameters may set
        # them too: drop those, so that the kernel values take their place without a conflict.
        set_by_kernel = {
            OVERLAPPING_KERNEL_PARAMS[k] for k in kernel_params if k in OVERLAPPING_KERNEL_PARAMS
        }
        overrides = {k: v for k, v in overrides.items() if k not in set_by_kernel}
    params = Parameters.model_validate(overrides)

    if args["run"]:
        run(params, kernel_params)

    if args["show_config"]:
        # sets up the NEST kernel (which checks the kernel parameters), but builds nothing
        params = setup_kernel(params, kernel_params)
        # the overlapping ones are part of the model parameters printed above
        nest_kernel_params = {
            k: v for k, v in kernel_params.items() if k not in OVERLAPPING_KERNEL_PARAMS
        }
        print()
        print("Model parameters:")
        print("-----------------")
        pprint.pprint(params.model_dump())
        print()
        print("Kernel parameters passed to NEST in addition to the model parameters:")
        print("---------------------------------------------------------------------")
        pprint.pprint(nest_kernel_params)
        print()


if __name__ == "__main__":
    main()
