Every device is built by [transport-validation-datasets](https://github.com/MIT-PSFC/transport-validation-datasets)
(TVD, the `submodules/transport-validation-datasets` submodule):
the source pulls, the filtering, the profile fits and the GEQDSK equilibrium all live there,
and its README documents each device's sources, filter thresholds and known limitations.

| Device | TVD store the study reads | Profiles |
| --- | --- | --- |
| C-Mod | `<ds>_published.zarr` | GP fit (zk) of the core and edge Thomson channels |
| MAST | `<ds>_published.zarr` | GP fit (zk) of the AYC Thomson channels |
| TCV | `<ds>_internal.zarr` | GP fit (zk) of the raw DEFUSE Thomson channels |
| DIII-D | `<ds>_internal.zarr` | IDA's own GP fits, carried onto rho_tor_norm (ida) |

TCV and DIII-D data has no release permission, so TVD stops them at the internal store.

Every TVD store shares one schema (TVD `store_schema.STORE_SIGNAL_ATTRS`):
IMAS names in SI units on `(shot, time_idx[, rho_tor_norm])`, with `time` on `(shot, time_idx)`,
one contiguous 1 kHz segment per shot padded with NaN to the longest shot,
and ip and b0 with their source sign (the per-shot `cocos` records the convention).
The build here (`workflow.StoreWorkflow`) is a lazy xarray pass over that store:
it keeps only the shared schema's signals (TVD `store_schema.STORE_SIGNALS`),
trims each shot from its first fresh equilibrium through its last fresh profile
(left-aligned on `time_idx`, dropping shots shorter than `SEGMENT_LENGTH_TRAIN` steps or without a usable window),
applies any study-side shot exclusions (`shot_exclusions.DEVICE_SHOT_EXCLUSIONS`),
cuts the time axis back to the longest shot, rechunks into `ds.zarr` with TVD's chunked writer,
and checks the written shot count against the source.
It refuses a store whose `fit_mode` is not `sample`, since the windowed fit modes are not contiguous in time.
General shot quality is the TVD store's responsibility, while study-specific exclusions live in `shot_exclusions.py`.
The studies convert to their working units and take |ip| and |b0| on load (`signals.convert_to_working_units`).

```bash
python -m transport_study.datasets.cli build --device cmod --store <cmod_published.zarr> --data_assembly_dir <dir>
python -m transport_study.datasets.cli build --device mast --store <mast_published.zarr> --data_assembly_dir <dir>
python -m transport_study.datasets.cli build --device tcv --store <tcv_internal.zarr> --data_assembly_dir <dir>
python -m transport_study.datasets.cli build --device d3d --store <d3d_internal.zarr> --data_assembly_dir <dir>
```

`--ds_name` renames the output directory (the device name by default), `--max_num_shots N` builds only the first N shots
into `dataset_N`, and `--clean` deletes an earlier build first.
The build needs neither popsim nor JAX.
It writes `<data_assembly_dir>/<ds_name>/dataset_full/ds.zarr` (through `ds.partial.zarr` while incomplete, so a crashed run leaves no half store)
and diagnostic plots next to it: per-shot profile heatmaps, and a summary PDF of the time traces.

## Test samples

The tests that need real data read three samples per device, `<device>-low1.nc`, `<device>-low2.nc` and `<device>-high.nc`
(`datasets/samples.py`): the first, second and last `SAMPLE_N_SHOTS` (80) shots of a study store in ascending hazard,
written as netCDF in the store schema so `organize_data.get_ds` reads each as a device of its own.
They live outside the repo in the directory `PTPS_TEST_SAMPLE_DIR` names (`tests/sample_data.py`), rebuilt from the current stores with

```bash
python -m transport_study.datasets.cli sample --device cmod --store <data_assembly_dir>/cmod/dataset_full/ds.zarr --sample_dir $PTPS_TEST_SAMPLE_DIR
python -m transport_study.datasets.cli sample --device mast --store <data_assembly_dir>/mast/dataset_full/ds.zarr --sample_dir $PTPS_TEST_SAMPLE_DIR
```
