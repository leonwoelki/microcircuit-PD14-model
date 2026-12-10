# PyNEST implementation

[![www.python.org](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org) 
<a href="http://www.nest-simulator.org"> <img src="https://github.com/nest/nest-simulator/blob/master/doc/logos/nest-simulated.png" alt="NEST simulated" width="50"/></a> 

## Installing the python package `microcircuit`

The PyNEST implementation of the model is provided in the form of a python package `microcircuit`.

We recommend installing the python package inside a python environment:
- Create a python environment
  ```bash
  python -m venv venv
  ```
- Activate the python environment:
  ```
  source venv/bin/activate
  ```
- Update pip: 
  ```
  pip install -U pip
  ```

The `microcircuit` python package can be installed by one of the following methods:

1) Install the package directly from PyPI:
    ```bash
    pip install microcircuit
    ```
    
    Optionally, you may want to install additional dependencies by using extra flags:
    | Option | Flag |
    |--|--|
    | runtime testing | `test` |
    | development tools | `dev` |
    | documentation build tools | `doc` |
   
    Example: 
  
    ```bash
    pip install microcircuit[dev,doc] 
    ```

1) Clone the repository and install the python package from the local sources:
   ```bash
    git clone https://github.com/inm-6/microcircuit-PD14-model
    pip install microcircuit-PD14-model/PyNEST
    ```
  
1) Install the package from the repository without cloning the entire repository:
    ```
    pip install "git+https://github.com/INM-6/microcircuit-PD14-model.git/#egg=microcircuit&subdirectory=PyNEST"
    ```

## Software requirements

- [NEST](https://github.com/nest/nest-simulator) (see [NEST installation](https://nest-simulator.readthedocs.io/en/stable/installation))

  We recommend installing NEST locally within the virtual environment created above, so make sure it is activated:
  ```
  source venv/bin/activate
  ```

  To run NEST with a basic configuration on a laptop, NEST >= 3.10 can be installed directly from PyPI:
  ```bash
  pip install nest-simulator
  ```
  
  If you require an older NEST version (< 3.10), you can build it from source:
  ```bash
  git clone https://github.com/nest/nest-simulator
  ## for a specific <VERSION> (e.g. <VERSION>=v3.9), use
  ## git clone --depth 1 --branch <VERSION> https://github.com/nest/nest-simulator
  cd nest-simulator
  mkdir build
  cd build
  pip install -r ../requirements_pynest.txt
  cmake ..
  make
  make install
  ```

  For a customized NEST configuration (e.g., for HPC users), see [CMake Options for NEST](https://nest-simulator.readthedocs.io/en/stable/installation/cmake_options.html).
  
- Python 3.x
- docopt-ng, matplotlib, numpy, psutil, ruamel.yaml, scipy (handled by python package dependencies)

## Testing

To enable testing, make sure that the microcircuit package is installed with testing dependencies:
```bash
pip install microcircuit[test]
```

Executing
```bash
pytest
```
in the root directory of the repository `microcircuit-PD14-model` runs the test(s) in `microcircuit-PD14-model/PyNEST/tests`.

## Usage

After installation, the `microcircuit` python package can be imported in a python application using

```python
import microcircuit
```

See [this example](https://microcircuit-pd14-model.readthedocs.io/en/latest/microcircuit_example.html) for a more detailed illustration of how the package can be used.

### Configuring via YAML

Model, simulation, and stimulus parameters can be set from a YAML file instead of in Python. The YAML file is a *sparse override file*: it only needs to contain the parameters that should differ from the defaults defined in the `Parameters` class. Everything else takes its default from the class, which remains the single source of truth.

Construct the parameters from a file, optionally with per-job overrides on top:

```python
from microcircuit.model import Model
from microcircuit.parameter_definitions import Parameters

params = Parameters.from_yaml("params.yaml")               # defaults + file
params = Parameters.from_yaml("params.yaml", rng_seed=7)   # defaults + file + job-specific values
model = Model(params)
```

`from_yaml()` validates the whole result against the same schema as `Parameters()` itself, so an unknown key, wrong type, or out-of-range value fails immediately at load time rather than surfacing later as a wrong simulation result. If anything is invalid, no instance is created. Derived parameters (e.g. `num_neurons`, `PSC_matrix_mean`) are always recomputed from the primary parameters and cannot be set from a file.

To get a template listing every parameter, commented out, with its default value, description, and unit:

```python
from microcircuit.parameter_definitions import generate_example_config

generate_example_config("params.yaml")
```

Uncomment and edit the lines you want to change. A ready-made example is [examples/params.yaml](examples/params.yaml), which scales the network down to 20 %.

### Bundled entry points

All bundled entry points read their parameters from a YAML file and hardcode nothing else. They all run the same function, `microcircuit.run()`:

| Entry point | Parameter file |
|--|--|
| `microcircuit run [--params ARG] [--kernel_params ARG]` | the small override file shipped with the package (`example_params.yaml`, 20 % scale), or `ARG` if given (a file or an inline mapping) |
| `microcircuit show_config [--params ARG] [--kernel_params ARG]` | same as `run`; prints the full resolved parameter set including derived values, and the kernel parameters passed to NEST |
| `microcircuit.run(FILE)` (Python) | `FILE`; also accepts a `Parameters` instance and returns the timers |

None of them runs the full-scale model unless a file says so. The package also ships `benchmark_params.yaml` with the performance setting of the benchmarking recipe (full scale, no spike recording); `parameter_definitions.benchmark_params_file()` returns its path. For setting parameters directly in Python instead, e.g. `params = Parameters(); params.N_scaling = 0.2`, see [this example](https://microcircuit-pd14-model.readthedocs.io/en/latest/microcircuit_example.html).

### Setting NEST kernel parameters

NEST kernel parameters that are not part of the model, e.g. `use_compressed_spikes` or `adaptive_target_buffers`, are set with `--kernel_params`, outside the `Parameters` model:

```bash
microcircuit run --params benchmark_params.yaml --kernel_params examples/kernel_params.yaml
```

On the command line, both `--params` and `--kernel_params` accept either a YAML file or an inline mapping. A string is read as a file if such a file exists, otherwise as YAML (which includes JSON); it must be a mapping. Nothing is evaluated.

```bash
microcircuit run --params "{N_scaling: 0.1, K_scaling: 0.1}" --kernel_params '{"use_compressed_spikes": false}'
```

In the flow style, a space is needed after the colon: `{N_scaling:0.5}` is read as the single key `N_scaling:0.5` and rejected as an unknown parameter.

**How the kernel is set up.** As before, `Model` sets up the NEST kernel when it is created (in `Model.setup_nest()`). It resets the kernel and passes the kernel-related model parameters (see the table below) together with all kernel parameters to NEST in a single call of `nest.set()`. The kernel parameters are not validated by the model: NEST raises an error for unknown or read-only parameters and for wrong types, before anything is built or the data folder is created. Because everything is set in one call, the values must be consistent with each other: `total_num_virtual_procs` is accepted only if it equals `local_num_threads` times the number of MPI processes, and `tics_per_ms` (an integer) goes together with `resolution`.

**Parameters that can be set only once.** Some kernel parameters have a model counterpart of the same meaning:

| `Parameters` field  | NEST kernel parameter |
|---------------------|-----------------------|
| `sim_resolution`    | `resolution`          |
| `rng_seed`          | `rng_seed`            |
| `local_num_threads` | `local_num_threads`   |
| `overwrite_files`   | `overwrite_files`     |
| `print_time`        | `print_time`          |
| `data_path`         | `data_path` (not passed to NEST, see below) |

Each of these can be set either in `--params` or in `--kernel_params`, not in both:

- If the model parameter was set explicitly, i.e., it is a key of the `--params` mapping (in Python: it is in `Parameters.model_fields_set`, which includes fields assigned after construction), giving the kernel counterpart as well is a `ValueError`, even if the values are equal. All conflicts are reported at once, before the kernel is touched. Without `--params`, no model parameter counts as set, although the packaged example file is used.
- Otherwise the kernel value is used. The model reads the values NEST uses back into its effective parameters `model.params`, so that these, the derived quantities and the stored `params.json` agree with the kernel. A warning names the parameter and the old and new values if they differ.

`data_path` is not passed to NEST: it sets the model's data folder `Parameters.data_path`, where the recorders write their data (through their labels) and the metadata is stored. If NEST's `data_path` were set as well, NEST would put it in front of the recorder labels and the output could end up in an unexpected folder. For the same reason, NEST's `data_prefix` is not supported and is rejected with an error.

`show_config` prints the effective model parameters and the other kernel parameters. It sets up the NEST kernel, which also checks the kernel parameters, but builds nothing and creates no folder.

**In Python**, `run()` takes the kernel parameters as a dict or as the path of a YAML file:

```python
import microcircuit

timers = microcircuit.run(
    "benchmark_params.yaml",                         # Parameters instance or YAML file
    kernel_params={"use_compressed_spikes": False},  # dict or YAML file
)
```

Inline mappings are for the command line only; in Python, a string is a file name. `Model` takes the kernel parameters as a dict:

```python
model = Model(params, {"use_compressed_spikes": False})
params = model.params  # effective parameters
```

The `Parameters` instance passed in is not modified; the effective parameters are in `model.params`. They count the values taken over from the kernel parameters as set, so to reuse them, e.g. for a second model, pass them without those kernel parameters; otherwise they conflict. `Model.setup_nest(params, kernel_params)` returns the effective parameters without building a model.

Two metadata files are stored in the data folder next to `params.json` (the effective model parameters): `kernel_params.json` with the kernel parameters exactly as given, and `kernel_status.json` with `nest.GetKernelStatus()` after the kernel setup, i.e., including NEST's defaults. (Its `data_path` entry is NEST's default; the folder in use is `data_path` in `params.json`.)

### Number of threads and reproducibility

`local_num_threads` is the number of threads per MPI process. NEST results are reproducible only for a fixed *total* number of virtual processes (`local_num_threads` times the number of MPI processes): with a different number the network is a different realization, so the rates differ from a run with another number even for the same `rng_seed`. The reference rates `full_mean_rates` were obtained with 4 threads and no MPI. This is no error, and the model runs with any number of threads.

## Memory requirements

| scaling factor (`= N_scaling = K_scaling`)  | Memory    |
|---------------------------------------------|-----------|
| 0.1 (default)                               |  490 MB   |
| 0.2                                         | 1200 MB   |
| 0.5                                         | 4400 MB   |
| 1                                           |   14 GB   |

## Performance benchmarking
Recent performance benchmarking results for the microcircuit model can be found [here](https://nest-simulator.org/documentation/benchmark_results.html).

## Implementation details

This implementation uses the [`iaf_psc_exp`](https://nest-simulator.org/documentation/models/iaf_psc_exp.html) neuron and the [`static_synapse`](https://nest-simulator.org/documentation/models/static_synapse.html) synapse models provided in [NEST](https://www.nest-simulator.org/). 
The network is connected according to the [`fixed_total_number`](https://nest-simulator.org/documentation/synapses/connectivity_concepts.html#random-fixed-total-number) connection rule in NEST. 
The neuron dynamics is integrated in a time-driven manner using exact integration with a simulation step size `sim_resolution` [(Rotter & Diesmann, 1999)][1].

The PyNEST implementation runs with [NEST 3.9](https://github.com/nest/nest-simulator.git) [(Terhorst et al., 2025)][2].

### Simulation parameters (defaults)

| Name             | Value            | Description                                                  |
|------------------|------------------|--------------------------------------------------------------|
| `sim_resolution` | 0.1 ms           | simulation time resolution (duration of one simulation step) |
| `t_presim`       | 500 ms           | duration of pre-simulation phase (warm-up)                   |
| `t_sim`          | 1000 ms          | duration of simulation phase                                 |
| `rec_dev`        | `spike_recorder` | recording device                                             |

## References

[1]: <https://doi.org/10.1007/s004220050570> "Rotter & Diesmann (1999). Exact digital simulation of time-invariant linear systems with applications to neuronal modeling. Biological Cybernetics 81(5-6):381-402. doi:10.1007/s004220050570"
[Rotter & Diesmann (1999), Exact digital simulation of time-invariant linear systems with applications to neuronal modeling. Biological Cybernetics 81(5-6):381-402. doi:10.1007/s004220050570](https://doi.org/10.1007/s004220050570)

[2]: <https://doi.org/10.5281/zenodo.17036827> "Terhorst et al. (2025). NEST 3.9. Zenodo. doi:10.5281/zenodo.17036827"
[Terhorst et al. (2025). NEST 3.9. Zenodo. doi:10.5281/zenodo.17036827](https://doi.org/10.5281/zenodo.17036827)

License
-------

[![License: GPL v2](https://img.shields.io/badge/License-GPL%20v2-blue.svg)](https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html)

This project is licensed under GNU General Public License v2.0 or later.  For details, see [here](https://github.com/INM-6/microcircuit-PD14-model/blob/main/LICENSES/GPL-2.0-or-later.txt).
