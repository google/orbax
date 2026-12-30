# Checkpoint benchmark matrix

`generate` writes small, seeded fixtures and independent YAML files for the
existing benchmark runner. No job is launched. Choose a **new**, disk-backed,
absolute directory visible to every host. Keep it fixed for both revisions;
put each arm's results in its own directory. A changed fixture path changes the
benchmark identity.

## CPU smoke

Set `M` to the new matrix directory and `OUT` to a different output directory.
With the `matrix:generate` and `:run_benchmarks` binaries on `PATH`:

```sh
generate --matrix_dir="$M" --cold
run_benchmarks --config_file="$M/ocdbt.yaml" --output_directory="$OUT/formats"
run_benchmarks --config_file="$M/ocdbt.yaml" --generate_fixture --output_directory="$M/source"
run_benchmarks --config_file="$M/reshard_tp.yaml" --output_directory="$OUT/load"
run_benchmarks --config_file="$M/safetensors_fsdp.yaml" --output_directory="$OUT/st"
```

The first benchmark compares synchronous save/load with OCDBT on and off.
`--generate_fixture` instead uses the runner's default Orbax format to produce
**one** persistent checkpoint. It overwrites the destination; never point it at
an existing model. The two consumer jobs read without regenerating the data.
One CPU device tests plumbing, not distributed performance.

`--cold` requests `POSIX_FADV_DONTNEED` for local SafeTensors files before
metadata reads. It does not guarantee cold I/O. Use a disk rather than tmpfs,
flush freshly written data before measuring, and check the advised-file count
and independent storage telemetry. Do not use this option for remote storage.
The synthetic smoke checks every addressable shard against file bytes outside
the timing window. This extra read is disabled for staged models and SimDevice.
For timing sweeps on synthetic data, run validation separately and set
`verify_against_source: false` for both arms. Never use simulated values for
correctness or compare their timings with hardware runs.

## Topology changes

For a two-process SimDevice rehearsal, use a fresh directory and replace the
first command with:

```sh
generate --matrix_dir="$M" --source_side=2 --target_side=4 --sim_hosts=2
```

Run the producer once on the 2×2 mesh, then run the separate 4×4 consumers.
`reshard_{fsdp,tp,hsdp}.yaml` and `safetensors_{fsdp,tp,hsdp}.yaml` target
leading-axis partitioning, last-axis partitioning, and one replica per
physical row of a leading-axis sharded model, respectively. Vectors and
indivisible dimensions are replicated. HSDP requires an even number of target
devices, at least four.
Each simulated job has a 120-second timeout. To reverse the topology sizes,
exchange the side lengths and generate a new matrix.

For real hardware omit `--sim_hosts`. Use the same commands as separate jobs
in the existing launcher, matching the runtime device counts to the square
meshes (one logical device per chip). Schedule consumers only after the
producer succeeds. Use a shared storage root and a distinct output per job.
For a staged open-weight model, supply `--st_path` and/or both `--orbax_path`
and `--orbax_spec` (flat JSON mapping tensor names to `shape` and `dtype`).
Skip fixture generation when using a staged Orbax checkpoint. Existing
`orbax_load/configs/llama3-8b.yaml` illustrates the checkpoint/spec pair.

Use `--sweep` to expand the OCDBT cases to Zarr 2/3 and two chunk sizes, and
SafeTensors to two read sizes and over-read limits. Use the tiny fixture only
for dispatch checks: it is smaller than the read sizes. Check device/process
counts, layout and fixture identity before comparing revisions. To validate
Orbax values across revisions, set `capture_digests_path` on one consumer and
`reference_digests_path` on its matching consumer in a separate validation run.
Only compare host digests with identical restore shardings and host layouts.
