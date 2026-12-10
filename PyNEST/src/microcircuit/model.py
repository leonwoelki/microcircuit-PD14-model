# -*- coding: utf-8 -*-
#
# model.py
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

"""PyNEST implementation of microcircuit-PD14-model
-------------------------------------------------------

Main file of the microcircuit defining the ``Model`` class with functions to build and simulate the network.
"""

import os
import warnings
from pathlib import Path

import nest
import numpy as np

from microcircuit import helpers
from microcircuit.parameter_definitions import Parameters, _user_stacklevel

# NEST kernel parameters that have a counterpart among the model parameters, mapped to the name of
# the `Parameters` field. `Model.setup_nest()` passes these fields to NEST and reads them back.
KERNEL_PARAM_TO_FIELD = {
    "resolution": "sim_resolution",
    "rng_seed": "rng_seed",
    "local_num_threads": "local_num_threads",
    "overwrite_files": "overwrite_files",
    "print_time": "print_time",
}

# The kernel parameters that can be set either in the model parameters or in `kernel_params`, but
# not in both. `data_path` is one of them, but it is not passed to NEST (see `Model.setup_nest()`).
OVERLAPPING_KERNEL_PARAMS = {**KERNEL_PARAM_TO_FIELD, "data_path": "data_path"}


def _normal(mean, std):
    """
    Returns a NEST parameter drawing from a normal distribution with the given mean
    and standard deviation, or a constant parameter with value `mean` if std is 0.

    The case distinction is needed because `nest.random.normal()` requires std > 0
    up to NEST 3.10. Returning a NEST parameter in both cases allows wrapping the
    result in `nest.math.redraw()` for truncated distributions.
    """

    if std == 0:
        return nest.CreateParameter("constant", {"value": mean})
    return nest.random.normal(mean=mean, std=std)


def _delay_distribution_params(distribution, mean, cv):
    """
    Maps the mean and the coefficient of variation of a delay distribution to the native
    parameters of the respective NEST distribution.

    Mean and coefficient of variation refer to the untruncated distribution. This is the only
    place where this mapping is defined.

    Parameters
    ----------
    distribution: str
        Type of delay distribution ('truncated_normal', 'lognormal' or 'exponential').
    mean: float
        Mean delay (in ms) of the untruncated distribution.
    cv: float
        Coefficient of variation of the untruncated distribution. Ignored for 'exponential',
        which has a fixed coefficient of variation of 1.

    Returns
    -------
    dict
        'truncated_normal': {'mean', 'std'} of the normal distribution.
        'lognormal': {'mean', 'std'} of the underlying normal distribution, as expected by
        `nest.random.lognormal()`.
        'exponential': {'beta'}, the scale (= mean) of the exponential distribution.
    """

    if distribution == "truncated_normal":
        return {"mean": mean, "std": mean * cv}
    if distribution == "lognormal":
        sigma2 = np.log1p(cv**2)
        return {"mean": np.log(mean) - sigma2 / 2, "std": np.sqrt(sigma2)}
    if distribution == "exponential":
        return {"beta": mean}
    raise ValueError(
        f"Unknown delay distribution '{distribution}'. "
        "Choose 'truncated_normal', 'lognormal' or 'exponential'."
    )


def _delay_distribution(distribution, mean, cv):
    """
    Returns a NEST parameter drawing delays from the given type of distribution with the given
    mean and coefficient of variation (both referring to the untruncated distribution).

    For 'truncated_normal' and 'lognormal' with cv == 0, a constant parameter with value
    `mean` is returned. 'exponential' always draws and ignores `cv`. Truncation is left to
    the caller (`nest.math.redraw()`).
    """

    params = _delay_distribution_params(distribution, mean, cv)

    if distribution == "truncated_normal":
        return _normal(**params)
    if distribution == "lognormal":
        if params["std"] == 0:
            return nest.CreateParameter("constant", {"value": mean})
        return nest.random.lognormal(**params)
    return nest.random.exponential(**params)


def _check_kernel_params(params, kernel_params):
    """
    Returns `kernel_params` as a new dict. Raises a TypeError if it is no dict, and a ValueError
    for `data_prefix` and for parameters set both in `params` and in `kernel_params`.
    """

    if kernel_params is None:
        return {}
    if not isinstance(kernel_params, dict):
        raise TypeError(
            f"kernel_params must be a dict, not {type(kernel_params).__name__}. To read them from "
            "a YAML file, use run() or helpers.load_mapping()."
        )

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

    return dict(kernel_params)


class Model:
    """
    Model class for the microcircuit.

    Model instances are equipped with model parameters given by an instance of the `Parameters` class
    (see: `parameter_definitions.py`), as well as with functions to create and connect the network, to simulate the model,
    and to evaluate the resulting spike data.

    Instantiating a Model object initializes the NEST kernel (see `setup_nest()`);
    all derived parameters are available as computed fields on `params`.

    Parameters
    ----------
    params: Parameters
        Object containing all model parameters. Not modified: if `kernel_params` replace some of
        them, the effective parameters are in `Model.params`.
    kernel_params: dict, optional
        NEST kernel parameters (see `setup_nest()`). To read them from a YAML file, use `run()`
        or `helpers.load_mapping()`.
    """

    def __init__(self, params, kernel_params=None):

        # initialize the NEST kernel first, so that invalid kernel parameters fail before the
        # data directory is created; data_path may come from kernel_params
        self.params = self.setup_nest(params, kernel_params)

        # kernel parameters as given by the user (stored with the metadata)
        self.kernel_params = dict(kernel_params or {})

        # snapshot of the effective kernel configuration, including NEST's defaults
        self.kernel_status = nest.GetKernelStatus()

        self._create_data_directory()

    def create_nodes(self):
        """Creates all network nodes.

        Neuronal populations and recording and stimulation devices are created.
        """

        self._create_neuronal_populations()
        self._create_recording_devices()
        self._create_poisson_bg_input()
        self._create_dc_stim_input()
        self._create_thalamic_stim_input()

    def connect(self):
        """Connects the network.

        Recurrent connections among neurons of the neuronal populations are established,
        and recording and stimulation devices are connected.
        This also triggers the construction of the presynaptic connection infrastructure.
        """

        self._connect_neuronal_populations()

        self._connect_recording_devices()
        self._connect_poisson_bg_input()
        self._connect_dc_stim_input()
        self._connect_thalamic_stim_input()

        # trigger construction of the presynaptic connection infrastructure here,
        # so that it counts as part of connecting rather than of the first nest.Simulate() call
        nest.Prepare()
        nest.Cleanup()

    def store_metadata(self):
        """Stores parameters, kernel parameters, node ids and package versions in the data directory."""

        if not self.params.store_metadata or nest.Rank() != 0:
            return

        print()
        print("####################################################################")
        print()
        print(f"Storing simulation metadata to {self.params.data_path}")
        print()
        print("####################################################################")
        print()

        # parameters (primary + derived, in one snapshot)
        helpers.dict2json(self.params.model_dump(), self.params.data_path / "params.json")

        # kernel parameters as given by the user, and the effective kernel configuration (its
        # data_path entry is NEST's default; the data folder in use is params.data_path)
        helpers.dict2json(self.kernel_params, self.params.data_path / "kernel_params.json")
        helpers.dict2json(self.kernel_status, self.params.data_path / "kernel_status.json")

        # nodes (populations, readout neurons, recording/stimulus devices)
        nodes = {}
        for i, pop in enumerate(self.pops):
            pop_name = self.params.populations[i]
            nodes[str(pop_name)] = pop.tolist()

        if "spike_recorder" in self.params.rec_dev:
            for i, spike_recorder in enumerate(self.spike_recorders):
                pop_name = self.params.populations[i]
                nodes[f"spike_recorder_{pop_name}"] = spike_recorder.tolist()

        helpers.dict2json(nodes, self.params.data_path / "nodes.json")

        # python packages and versions
        os.system(f"pip freeze > {self.params.data_path / 'requirements.txt'}")

        # store system metadata
        # os.system('cd %s; gathermetadata system_metadata' % self.params.data_path)

    def simulate(self, t_sim):
        """Simulates the microcircuit.

        Parameters
        ----------
        t_sim
            Simulation time (in ms).
        """

        helpers.message(f"Simulating {t_sim} ms.")

        nest.Simulate(t_sim)

    def evaluate(self, raster_plot_interval, firing_rates_interval):
        """Displays simulation results.
        Creates a spike raster plot.
        Calculates the firing rate of each population and displays them as a box plot.
        Does nothing if ``spike_recorder`` is not in ``params.rec_dev``.

        Parameters
        ----------
        raster_plot_interval
            Times (in ms) to start and stop loading spike times for raster plot (included).
        firing_rates_interval
            Times (in ms) to start and stop loading spike
            times for computing firing rates (included).

        Returns
        -------
            None
        """

        if nest.Rank() != 0:
            return

        if "spike_recorder" not in self.params.rec_dev:
            print("No spike recorder in rec_dev, skipping evaluation.")
            return

        print(f"Interval to plot spikes: {raster_plot_interval} ms")
        helpers.plot_raster(
            self.params.data_path,
            "spike_recorder",
            raster_plot_interval[0],
            raster_plot_interval[1],
            self.params.N_scaling,
        )

        print(f"Interval to compute firing rates: {firing_rates_interval} ms")
        helpers.firing_rates(
            self.params.data_path,
            "spike_recorder",
            firing_rates_interval[0],
            firing_rates_interval[1],
        )
        helpers.boxplot_firing_rates(self.params.data_path, self.params.populations)

    def _create_data_directory(self):
        """
        Creates the directory for the simulation data, including missing parent directories,
        if it does not exist.

        All MPI ranks create the directory, so that none of them writes to it before it exists.
        """

        data_path = self.params.data_path
        existed = data_path.is_dir()
        data_path.mkdir(parents=True, exist_ok=True)

        if nest.Rank() != 0:
            return

        if existed:
            parts = [f"Data directory {data_path} already existed."]
            if self.params.overwrite_files:
                parts.append("Old data will be overwritten.")
        else:
            parts = [f"Data directory {data_path} has been created."]

        print(" ".join(parts))
        print()

    @staticmethod
    def setup_nest(params: Parameters, kernel_params: "dict | None" = None) -> Parameters:
        """Initializes the NEST kernel.

        Resets the NEST kernel and passes the kernel-related model parameters
        (`KERNEL_PARAM_TO_FIELD`) and the NEST kernel parameters `kernel_params` to it, in one call
        of `nest.set()`: NEST needs some of them together (`tics_per_ms` with `resolution`), and
        `total_num_virtual_procs` set in a later call would silently change the number of threads.
        So the values must be consistent with each other. NEST checks the kernel parameters: it
        rejects unknown and read-only ones and wrong types.

        Each parameter in `OVERLAPPING_KERNEL_PARAMS` can be set only once, either in `params` or
        in `kernel_params`:

        - If the model parameter was set explicitly (it is in `params.model_fields_set`), giving it
          in `kernel_params` as well is a `ValueError`, even with the same value. All conflicts
          are reported at once, before the kernel is touched.
        - Otherwise the kernel value is used. It is read back from NEST into the returned model
          parameters, with a warning if it differs from the model value.

        `data_path` is the model's data folder, where the recorders write (through their labels)
        and the metadata is stored. It is taken from `kernel_params` into the returned model
        parameters and never passed to NEST, because NEST would put its `data_path` in front of
        the recorder labels, which already hold the full path. `data_prefix` is rejected for the
        same reason.

        `Model()` calls this method. Call it directly only to get the effective parameters
        without building a model (e.g. `microcircuit show_config`).

        Parameters
        ----------
        params: Parameters
            Model parameters. Not modified.
        kernel_params: dict, optional
            NEST kernel parameters.

        Returns
        -------
        Parameters
            The effective model parameters, i.e., with the values NEST uses. `params` itself if
            `kernel_params` change none of them, otherwise a new, validated instance whose
            `model_fields_set` also contains the changed fields.
        """

        kernel_params = _check_kernel_params(params, kernel_params)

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

    def _create_neuronal_populations(self):
        """Creates the neuronal populations.

        The neuronal populations are created and the parameters are assigned to them.
        The initial membrane potential of the neurons is drawn from normal distributions
        dependent on the parameter ``V0_type``.

        The first and last neuron id of each population is written to file.
        """

        helpers.message("Creating neuronal populations.")

        self.pops = []
        for i in np.arange(self.params.num_pops):
            pop_params = {
                "C_m": self.params.C_m,
                "tau_m": self.params.tau_m,
                "tau_syn_ex": self.params.tau_syn,
                "tau_syn_in": self.params.tau_syn,
                # NEST's iaf_psc_exp kwarg is fixed as `E_L`, unlike renamed field
                "E_L": self.params.V_rest,
                "V_th": self.params.V_th,
                "V_reset": self.params.V_reset,
                # NEST's iaf_psc_exp kwarg is fixed as `t_ref`, unlike renamed field
                "t_ref": self.params.tau_ref,
                "I_e": self.params.DC_amp[i],
            }

            if self.params.V0_type == "optimized":
                pop_params["V_m"] = _normal(
                    mean=self.params.V0_mean_optimized[i],
                    std=self.params.V0_std_optimized[i],
                )
            else:
                pop_params["V_m"] = _normal(
                    mean=self.params.V0_mean_original,
                    std=self.params.V0_std_original,
                )

            population = nest.Create(
                self.params.neuron_model,
                n=self.params.num_neurons[i],
                params=pop_params,
            )

            self.pops.append(population)

        if nest.Rank() != 0:
            return

        if self.params.subthreshold_populations:
            warnings.warn(
                "DC-compensated populations below rheobase (may go silent): "
                f"{self.params.subthreshold_populations}"
            )

        # write node ids to file
        with open(self.params.data_path / "population_nodeids.dat", "w+") as f:
            for pop in self.pops:
                f.write(f"{pop[0].global_id} {pop[-1].global_id}\n")

    def _create_recording_devices(self):
        """Creates one recording device of each kind per population.

        Only devices which are given in ``params.rec_dev`` are created.
        """

        if len(self.params.rec_dev) == 0:
            return

        helpers.message("Creating recording devices.")

        if "spike_recorder" in self.params.rec_dev:
            helpers.message("  Creating spike recorders.")
            sd_params = {
                "record_to": "ascii",
                "label": str(self.params.data_path / "spike_recorder"),
            }
            self.spike_recorders = nest.Create(
                "spike_recorder", n=self.params.num_pops, params=sd_params
            )

        if "voltmeter" in self.params.rec_dev:
            helpers.message("  Creating voltmeters.")
            vm_params = {
                "interval": self.params.rec_V_int,
                "record_to": "ascii",
                "record_from": ["V_m"],
                "label": str(self.params.data_path / "voltmeter"),
            }
            self.voltmeters = nest.Create("voltmeter", n=self.params.num_pops, params=vm_params)

    def _create_poisson_bg_input(self):
        """Creates the Poisson generators for ongoing background input.

        Does nothing unless ``params.CC_type`` is ``"poisson"``. If ``CC_type`` is ``"dc"`` instead,
        DC input is applied for compensation in ``_create_neuronal_populations()``.
        """

        if self.params.CC_type != "poisson":
            return

        helpers.message("Creating Poisson generators for background input.")

        self.poisson_bg_input = nest.Create(
            "poisson_generator",
            n=self.params.num_pops,
            params={"rate": (np.array(self.params.K_CC) * self.params.rate_CC).tolist()},
        )

    def _create_thalamic_stim_input(self):
        """Creates the thalamic neuronal population if specified in ``params``.

        Each neuron of the thalamic population is supposed to transmit the same Poisson spike train
        to all of its targets in the cortical neuronal population, and spike trains elicited by
        different thalamic neurons should be statistically independent. In NEST, this is achieved
        with a single Poisson generator connected to all thalamic neurons which are of type
        ``parrot_neuron``; Poisson generators send independent spike trains to each of their targets
        and parrot neurons just repeat incoming spikes.

        Note that the number of thalamic neurons is not scaled with ``N_scaling``.
        """

        if not self.params.thalamic_input:
            return

        helpers.message("Creating thalamic input for external stimulation.")

        self.thalamic_population = nest.Create("parrot_neuron", n=self.params.num_th_neurons)

        self.poisson_th = nest.Create(
            "poisson_generator",
            n=1,
            params={
                "rate": self.params.th_rate,
                "start": self.params.th_start,
                "stop": self.params.th_start + self.params.th_duration,
            },
        )

    def _create_dc_stim_input(self):
        """Creates DC generators for external stimulation if specified in ``params``.

        The final amplitude is ``params.dc_transient_amp * params.K_CC_full``.
        """

        if not self.params.dc_transient:
            return

        dc_amp_stim = self.params.dc_transient_amp_populations

        helpers.message("Creating DC generators for external stimulation.")

        dc_params = {
            "amplitude": dc_amp_stim,
            "start": self.params.dc_transient_start,
            "stop": self.params.dc_transient_start + self.params.dc_transient_dur,
        }
        self.dc_stim_input = nest.Create("dc_generator", n=self.params.num_pops, params=dc_params)

    def _connect_neuronal_populations(self):
        """Creates the recurrent connections between neuronal populations."""

        helpers.message("Connecting neuronal populations recurrently.")

        delay_matrix_mean = self.params.delay_matrix_mean
        num_synapses = self.params.num_synapses
        PSC_matrix_mean = self.params.PSC_matrix_mean

        for i, target_pop in enumerate(self.pops):
            for j, source_pop in enumerate(self.pops):
                delay = nest.math.redraw(
                    _delay_distribution(
                        self.params.delay_distribution,
                        mean=delay_matrix_mean[i][j],
                        cv=self.params.delay_cv,
                    ),
                    # resulting minimum delay is equal to resolution, see:
                    # https://nest-simulator.readthedocs.io/en/latest/nest_behavior
                    # /random_numbers.html#rounding-effects-when-randomizing-delays
                    min=nest.resolution - 0.5 * nest.resolution,
                    max=np.inf,
                )

                if num_synapses[i][j] >= 0.0:
                    conn_dict_rec = {
                        "rule": "fixed_total_number",
                        "N": num_synapses[i][j],
                    }

                    if PSC_matrix_mean[i][j] < 0:
                        w_min = -np.inf
                        w_max = 0.0
                    else:
                        w_min = 0.0
                        w_max = np.inf

                    syn_dict = {
                        "synapse_model": "static_synapse",
                        "weight": nest.math.redraw(
                            _normal(
                                mean=PSC_matrix_mean[i][j],
                                std=abs(PSC_matrix_mean[i][j] * self.params.weight_cv),
                            ),
                            min=w_min,
                            max=w_max,
                        ),
                        "delay": delay,
                    }
                    nest.Connect(
                        source_pop,
                        target_pop,
                        conn_spec=conn_dict_rec,
                        syn_spec=syn_dict,
                    )

    def _connect_recording_devices(self):
        """Connects the recording devices to the microcircuit."""

        if len(self.params.rec_dev) == 0:
            return

        helpers.message("Connecting recording devices.")

        for i, target_pop in enumerate(self.pops):
            if "spike_recorder" in self.params.rec_dev:
                nest.Connect(target_pop, self.spike_recorders[i])
            if "voltmeter" in self.params.rec_dev:
                nest.Connect(self.voltmeters[i], target_pop)

    def _connect_poisson_bg_input(self):
        """Connects the Poisson generators to the microcircuit."""

        if self.params.CC_type != "poisson":
            return

        helpers.message("Connecting Poisson generators for background input.")

        for i, target_pop in enumerate(self.pops):
            conn_dict_poisson = {"rule": "all_to_all"}

            syn_dict_poisson = {
                "synapse_model": "static_synapse",
                "weight": self.params.PSC_ext,
                "delay": self.params.delay_CC,
            }

            nest.Connect(
                self.poisson_bg_input[i],
                target_pop,
                conn_spec=conn_dict_poisson,
                syn_spec=syn_dict_poisson,
            )

    def _connect_thalamic_stim_input(self):
        """Connects the thalamic input to the neuronal populations."""

        if not self.params.thalamic_input:
            return

        helpers.message("Connecting thalamic input.")

        # connect Poisson input to thalamic population
        nest.Connect(self.poisson_th, self.thalamic_population)

        # connect thalamic population to neuronal populations
        for i, target_pop in enumerate(self.pops):
            conn_dict_th = {
                "rule": "fixed_total_number",
                "N": self.params.num_th_synapses[i],
            }

            syn_dict_th = {
                "weight": nest.math.redraw(
                    _normal(
                        mean=self.params.weight_th,
                        std=self.params.weight_th * self.params.weight_cv,
                    ),
                    min=0.0,
                    max=np.inf,
                ),
                "delay": nest.math.redraw(
                    _normal(
                        mean=self.params.delay_th_mean,
                        std=self.params.delay_th_mean * self.params.delay_th_cv,
                    ),
                    # resulting minimum delay is equal to resolution, see:
                    # https://nest-simulator.readthedocs.io/en/latest/nest_behavior
                    # /random_numbers.html#rounding-effects-when-randomizing-delays
                    min=nest.resolution - 0.5 * nest.resolution,
                    max=np.inf,
                ),
            }

            nest.Connect(
                self.thalamic_population,
                target_pop,
                conn_spec=conn_dict_th,
                syn_spec=syn_dict_th,
            )

    def _connect_dc_stim_input(self):
        """Connects the DC generators to the neuronal populations."""

        if not self.params.dc_transient:
            return

        helpers.message("Connecting DC generators.")

        for i, target_pop in enumerate(self.pops):
            nest.Connect(self.dc_stim_input[i], target_pop)
