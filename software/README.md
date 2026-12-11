# Software & Cluster Infrastructure

Container definitions, Snakemake cluster profiles, and batch-submission helpers used by [`../run_container`](../run_container) and [`../bin/roast`](../bin/roast).

For user guides and site-specific instructions, see:
- [Environments & Containers](../docs/software/environments.md)
- [Compute Sites & Profiles](../docs/software/compute-sites.md)
- [CMU ORCHARD](../docs/software/orchard.md)
- [NCSA Delta](../docs/software/delta.md)

## Directory index

| Directory | Contents |
|---|---|
| [`bin/`](bin/) | Host-side wrappers, including `apptainer` (`cvmfsexec` wrapper for NCSA Delta) |
| [`combine/`](combine/) | `apptainer_env.sh` sourced inside the CMS Combine container |
| [`conda/`](conda/) | Legacy `environment.yml` (not recommended; prefer Apptainer via `../run_container`) |
| [`condor/`](condor/) | `submit_classifier_lxplus.sh` for HTCondor GPU jobs on CERN `lxplus` |
| [`delta/`](delta/) | NCSA Delta EOS-spool pull agent (`agent.py`, `agent.sh`), `env.sh`, `remote.py`, `spool.py`, and `train.sbatch` |
| [`dockerfiles/`](dockerfiles/) | Container recipes (`Dockerfile_analysis`, `Dockerfile_analysis_dev`, `ml/Dockerfile.ml`, `ml/env_ml.yml`) |
| [`kubernetes/`](kubernetes/) | NRP Nautilus and GKE Kubernetes Job submitter (`nautilus_submit.py`, `nautilus_status.py`, `nautilus_cancel.py`) and PVC/pod YAML manifests |
| [`orchard/`](orchard/) | CMU ORCHARD remote driver (`remote_train.py`), Slurm submission (`submit.sh`, `train.sbatch`), MPS packer (`batch_runner.py`), XRootD/GCS staging (`stage_data.py`), image setup (`setup_image.sh`, `build_image.sh`), and `summarize.sh` |
| [`slurm/`](slurm/) | CMU Falcon Slurm client wrappers (`sbatch`, `squeue`, `scancel`), `dask-worker-python`, `open-dask-tunnel.sh`, and `slurm.conf` |
| [`snakemake/`](snakemake/) | Cluster `profiles/` (`lpc`, `lpc_combine`, `lpc_gpu`, `lxplus`, `lxplus_gpu`, `falcon`, `bridges2`, `delta`, `nautilus`, `gcp`, `rogue`, `ci`, `default`) and `scripts/` (`submit_wrapper.py`, `status_wrapper.py`, `lxplus_condor_submit.py`) |
