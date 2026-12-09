# utils/ has moved

js-contrib's tools are GLACIER's now, in the [glacier repository](https://github.com/glacier-hic/glacier):

- `tools/`: environments (`conda_install/`), productions (`prodwizard.py`, `launch_2gpu.sh`,
  the Slurm scripts, `zjet/`), monitoring (`jobmon.py`, `check_deposition.py`), files
  (`h5_inspect.py`, `h5_compare.py`, `remote_transfer/`, `upload_follow.py`).
- `packaging/container/`: the Dockerfiles, the container guide and the image's helpers.
- `packaging/macos/`: the Mac wheel and its guide.

The last copy in this repository is js-contrib's release
[v1.9](https://github.com/glacier-hic/glacier-contrib/tree/v1.9/utils).
