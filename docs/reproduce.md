# Reproduce Spiral Refine

Work from the [v0.1.3 source checkout](https://github.com/ahs19/spiral-refine/releases/tag/v0.1.3) for the current note, demo, Villa hook and extra checks. Use the [v0.1.1 assets](https://github.com/ahs19/spiral-refine/releases/tag/v0.1.1) for the unchanged coefficient files, atlas, strip and viewer. An exact rebuild of a historical package requires its own tagged checkout. Use a new Python environment and fresh output paths. The examples below use a POSIX shell unless marked PowerShell.

| Goal | Requirements | What to check |
|---|---|---|
| Replay the published counts | Python 3.10+ | Four archived comparisons, offline |
| Move the example mesh | Four packages, no compiler | 20,453 vertices against the expected TIFXYZ |
| Move a full mesh | One matching coefficient file, about 180 MB, and the package | [Seed, scale, mask and export](villa.md) |
| Rescore both fits | Native C++17 build, two fields and score inputs | [Paired effects and regressions](results.md) |
| Rebuild the corrected atlas from the original ZIP | Installed package and the [first release](https://github.com/ahs19/spiral-refine/releases/tag/v0.1.0) | [Mask, geometry, checksums and seams](contacts.md) |
| Refit from public inputs | Native build, PyAMG, larger input cache | Settings, residuals and rescored output |
| Regenerate CT or use upstream implementations | Additional downloads detailed below | [Matched views](inspect.md) and alternative checks |

All released model operations run on the CPU. The tested configurations used 64-bit Python 3.12. For the larger jobs plan for a machine with at least 16 GB RAM and room for inputs, temporary arrays and outputs. Allow 25 GB of free disk space for a working installation and additional space for CT, external environments and multiple runs. These are planning estimates. Keep large jobs sequential. Check [the Linux reference environment](tested-versions.txt) and [supplementary Windows versions](windows-versions.txt). These record runs with different builds. They are not universal dependency locks.

## 1. Check the evidence without fetching inputs

```sh
python scripts/replay.py
python -m pip install -r requirements-demo.txt
python scripts/intervals.py
python -m spiral_refine.demo --out runs/example
```

The first script uses only the standard library. It recalculates the effects from the per-unit counts in [results](../results/). The second script uses NumPy and the saved patch heights to reproduce 16 intervals and 12 leave-one-group-out ranges per experiment. The archived results include a separate Windows CPU repeat. For new runs the interval script also checks this repeat when the results root contains a directory named `windows`. Neither script loads the FR20 model or executes the original decision code. The [small demo](https://github.com/ahs19/spiral-refine/releases/download/v0.1.3/spiral-refine-demo.zip) runs separately with the same four dependencies. See [the example](../examples/region-04/README.md) for coordinate tolerances.

### Supplemental height and patch checks

Run `python -m scripts.check_strength` from the same source root for the paired half-versus-full comparison, exact block draws and the [new trace and fibre diagnostics](strength.md). It uses the demo dependencies. The [mesh instructions](contacts.md) cover the 119 local contacts and current strip archive.

From this checkout, `python scripts/check_transfer.py` uses NumPy and the archived counts to replay [two stricter line selections and an equal-patch analysis](results.md#how-much-was-unseen). After installing the package and fetching score inputs in steps 2 and 3, run `python scripts/check_transfer.py --data data` to verify the table against the original point lists. Neither step changes the frozen comparison.

## 2. Install the package

For Linux with GCC, a C++17 compiler, OpenMP and Python development headers, activate a virtual environment and run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SPIRAL_NATIVE=1 CC=gcc CXX=g++ python -m pip install -e '.[dev,figures,report]'
```

Omit `SPIRAL_NATIVE=1` to avoid CPU-specific code generation. Set `SPIRAL_OPENMP=0` at build time to omit OpenMP. The commands below keep BLAS and OpenMP to one worker to limit memory and numerical variability.

For Windows x64 CPython with its development headers and import library, use PowerShell in an activated virtual environment. The opt-in Zig build uses C++17 without OpenMP.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m pip install 'setuptools>=77.0.3' wheel 'pybind11>=2.12' ziglang==0.13.0
$env:SPIRAL_ZIG = '1'
python -m pip install --no-build-isolation -e '.[dev,figures,report]'
```

For the portable mesh tools alone, set `SPIRAL_PORTABLE=1` before installation. Windows defaults to these tools unless Zig is requested. Use a fresh directory when switching builds. A stale local extension can shadow the installed one. The editable installation above makes both the package and the repository scripts available. With a regular wheel, import it outside any source checkout.

Check the native installation with

```sh
python -c "from spiral_refine import _native"
spiral-refine --version
python -m pytest -q
ruff check .
ruff format --check .
```

## 3. Fetch only what you need

The [public catalogue](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md) and [FR20 instructions](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/README.md) describe the baseline. The package stores a compact input manifest with relative paths, lengths and SHA-256 digests. Cache files under `data/`. Use `--data PATH` on each data-dependent command to reuse another cache. The fetcher skips matching files. `verify` performs an offline check.

```sh
spiral-refine catalogue
spiral-refine fetch --for all --seeds 1 2 --dry-run
spiral-refine fetch --for score --seeds 1 2
spiral-refine fetch --for compare
spiral-refine verify --for score --seeds 1 2
for i in 1 2
do
  spiral-refine coefficients --seed "$i" --out runs
done
```

The dry run lists 2,457 files totalling 7,802,385,963 bytes for both seeds including fitting, scoring, comparisons and export. It excludes the correction downloads, CT, decision scripts, Villa source and development-only subset. The score and compare fetches above avoid the full training download. The release fields are checked against the digests in [the downloader](../spiral_refine/data.py). Manually downloaded files may also be placed at `runs/seed1.npz` and `runs/seed2.npz` after checking [SHA256SUMS](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/SHA256SUMS).

For moving a matching mesh, only the field and mesh are needed. See [integration](villa.md). For generating a new surface, add the export inputs.

```sh
spiral-refine fetch --for export --seeds 1
spiral-refine export --seed 1 --level 0 --turns 51.745 --z 3180 --out runs/reference
spiral-refine export --seed 1 --level 0 --turns 51.745 --z 3180 --correction runs/seed1.npz --out runs/refined
```

## 4. Score the frozen fields

```sh
for i in 1 2
do
  spiral-refine score --seed "$i" --correction "runs/seed$i.npz" --out runs/scores
  python -m spiral_refine.audit --seed "$i" --correction "runs/seed$i.npz" --out "runs/scores/audit$i.json"
done
spiral-refine compare --scores runs/scores --out runs/scores/compared.json
python scripts/replay.py runs/scores
```

In this checkout, `compare` checks the expected FR20 checkpoint for each seed, correction digest format, count bounds and the frozen IDs, sizes and line split before resampling. This also rejects the same accidental omission across both seeds and arms. It checks the records supplied. It cannot establish that the recorded correction digest belongs to the field you intended to test. Compare it with the actual file and use a fresh output folder for each experiment. This checkout refuses a baseline-only run if it would leave a previous refined score for the same seed alongside it.

Each `score` invocation measures the checkpoint and its correction with the same code. It writes detailed files plus compact inputs in `protocol/`. Check `minus_published` for baseline discrepancies and the SHA-256 fields for input identity. Expect about +3.34 pp on the quarter-turn test, +7.14 pp on patches and −0.67 pp on absolute fibre error. Use both seeds. Floating-point changes can move individual samples across thresholds. Compare counts and paired effects before drawing conclusions. See [the observed differences](results.md).

The upstream promotion programs are downloaded separately. Read the two files in `data/eval/` before executing third-party code. The [launcher](../scripts/check_protocol.py) substitutes the correct line loader for a fixed upstream data path and checks agreement to 1e−8 pp on shared statistics.

```sh
spiral-refine fetch --for protocol
# After reviewing the upstream scripts
python scripts/check_protocol.py --scores runs/scores
```

For the [strength check](sensitivity.md), halve the encoded grid with ties rounded to even. Keep the output separate.

```sh
for i in 1 2
do
  python -m spiral_refine.strength "runs/seed$i.npz" "runs/half$i.npz"
  python scripts/check_fields.py --seed "$i" --full "runs/seed$i.npz" --half "runs/half$i.npz"
  spiral-refine score --seed "$i" --correction "runs/half$i.npz" --out runs/half
done
python scripts/check_protocol.py --scores runs/half
```

The [field checker](../scripts/check_fields.py) verifies the downloaded archive, full shape, origin, spacing, transform convention, seed and [signed-byte array digests](../results/strength/fields.json). For a locally generated half field it distinguishes identical coefficients from identical NPZ files. Previous Windows writes changed two platform bytes in the ZIP directory. The current writer uses the original Linux header convention. Here both new half files reproduced their archived SHA-256 checksums exactly. Different compression libraries can still produce different archives. Always verify a download against the published file checksum.

For additional diagnostics, keep the first two full-strength files in `runs/` and use

```sh
python scripts/trace_checks.py
for i in 1 2
do
  python scripts/trace_checks.py --seed "$i" --correction "runs/seed$i.npz"
  python scripts/physical.py --seed "$i"
done
python scripts/physical.py
python scripts/absolute.py
```

These produce `runs/diagnostics/`. The first command checks proximity of training and held points. The other scripts examine stride offsets, sustained deviations and scan-space distances to fixed winding labels.

## 5. Refit without using test annotations

Skip this step to evaluate the published fields directly. To fit from scratch, use a fresh cache you control. Reuse it only with the same sources and settings. The two jobs share derived track arrays. Do not run them concurrently or interchange seed-specific files. Use an empty output directory.

```sh
spiral-refine fetch --for fit --seeds 1 2
spiral-refine verify --for fit --seeds 1 2
for i in 1 2
do
  spiral-refine fit --seed "$i" --work runs/refit-cache --out "runs/refit/seed$i.npz"
  spiral-refine score --seed "$i" --correction "runs/refit/seed$i.npz" --out runs/refit/scores
done
spiral-refine compare --scores runs/refit/scores --out runs/refit/scores/compared.json
```

The [seed 1](../results/fit/seed1.fit.json) and [seed 2](../results/fit/seed2.fit.json) logs record settings, ten slab solves each and elapsed times of 1,298 and 742 seconds. These include different possible cache states and are not hardware benchmarks. All reported slab residuals were below the 0.00018 target. Changes to BLAS, sparse solvers, compilation and ordering can affect rounded coefficients. Use the released files for identical inputs. Keep the primary [settings](../spiral_refine/fit.py) unchanged when checking the result.

## 6. Regenerate the images and meshes

The [report](../scripts/report.py) can be rendered directly from the checked-in measurements and figures. Its text and layout document the published run. The viewer can be built immediately with the ten local windows.

```sh
python scripts/contacts/plot.py --out runs/contacts.png
python scripts/plot_strength.py --out runs/strength.png
python scripts/report.py --out runs/Spiral-Refine-rev3.pdf
python scripts/build_viewer.py --out runs/ten-windows.html
python scripts/pack_demo.py --out runs/spiral-refine-demo.zip
```

The atlas also uses a separate C++17 contact checker. [Compile and test it](contacts.md) before running the final four atlas commands. A short alternative in that guide rebuilds the corrected atlas directly from v0.1.0 using only Python and the installed package.

To sample CT again, first finish the score and export fetches and the seed 1 audit above. CT chunks are additional public data in `data/ct/`. The strip touches 1,265 uncompressed 128-cubes, with additional chunks for the fixed XY plane and other views. Each full chunk is 2 MiB. Refer to the [strip](../results/strip/ct-chunks.json) and [plane](../results/plane/ct-chunks.json) inventories. Add `--offline` to CT commands if the cache is complete. On a transient download failure retry with the same verified cache. Use fresh destinations for completed exports.

```sh
python -m spiral_refine.gallery --correction runs/seed1.npz --out runs/figures --raw
python -m spiral_refine.cases --correction runs/seed1.npz --out runs/figures
python -m spiral_refine.strip --correction runs/seed1.npz
python -m spiral_refine.plane
python scripts/check_strip.py
python scripts/plates.py --results runs/scores --strip runs/strip --plane runs/plane --out runs/figures
python scripts/build_viewer.py --figures runs/figures --strip runs/strip --plane runs/plane --out runs/PHerc0332-compare.html
python scripts/pack_assets.py strip --out runs/PHerc0332-strip.zip
python -m spiral_refine.atlas --seed 1 --correction runs/seed1.npz --out runs/atlas-raw
python scripts/contacts/screen.py --source runs/atlas-raw --report runs/input-contacts.json --out runs/atlas
python scripts/pack_assets.py atlas --out runs/PHerc0332-atlas.zip
python scripts/contacts/verify.py --source runs/atlas-raw --report runs/input-contacts.json --screened runs/PHerc0332-atlas.zip --out runs/final-contacts.json
```

The atlas needs the checkpoint, axis and shell but no CT. The first export applies local masks only. Test each fresh export on its own coordinates. The checker above expects the standard seed 1 atlas with its default grid. Different resolutions or extents require a new geometric test. The paired strip includes a separate mesh transfer check. Allow for fresh mesh UUIDs, software-dependent rasterisation and compression differences. The [viewer test](../scripts/test_viewer.cjs) exercises the local template and embedded pictures with a minimal DOM and real Canvas. An optional Node.js 24 check from the root is

```sh
npm install --no-save --package-lock=false @napi-rs/canvas@0.1.100
node scripts/test_viewer.cjs runs/PHerc0332-compare.html
```

## 7. Optional upstream cross-checks

Use an environment with the native package, CPU PyTorch, Pyro, einops, tqdm, Pillow and nanobind. Install PyTorch for your platform. The supplementary run used torch 2.16.0+cpu. The scripts read the numerical tensors of verified checkpoints. They do not require GPU training. The [pinned source list](../scripts/villa-files.json) contains the required [Villa files](https://github.com/ScrollPrize/villa/tree/0bddf2757ea1e97572e86d06d448d8e4a7e207b3/spiral-fitting) at commit `0bddf2757ea1e97572e86d06d448d8e4a7e207b3`.

```sh
python -m pip install pyro-ppl einops tqdm Pillow nanobind==2.15.0
python scripts/prepare_villa.py --download
python scripts/check_frozen.py --prepare
```

Read the downloaded sources in `runs/villa-src/` and `data/eval/frozen_s1_scorer/`. The first script permits a matching local checkout with `--root PATH` instead of downloading. Build the checked C++ patch module once. Use GCC on Linux or the above Zig installation on Windows. Put the directory containing `tifxyz.py` on the import path.

```sh
python scripts/prepare_villa.py --build
export PYTHONPATH="$PWD/runs/villa-src${PYTHONPATH:+:$PYTHONPATH}"
for i in 1 2
do
  python scripts/check_villa.py --seed "$i" --correction "runs/seed$i.npz"
  python scripts/check_frozen.py --seed "$i" --correction "runs/seed$i.npz"
  python scripts/check_patches.py --seed "$i" --correction "runs/seed$i.npz" --archive runs/villa
done
python scripts/check_protocol.py --scores runs/villa
python scripts/intervals.py --results runs --prepare-from data --heights runs/patch-z.json
python scripts/check_meshes.py --atlas runs/atlas --crossing examples/crossing
python scripts/check_strip.py --villa
```

On Windows set `$env:PYTHONPATH = (Resolve-Path runs/villa-src).Path` in PowerShell. The interval script here expects all three score directories from sections 4 and 7. The final two checks require the meshes from section 6. They verify the original Villa reader, the 18 atlas seams, mesh counts and coordinates. The [integration guide](villa.md) gives an optional matched export test using the original Villa exporter on winding 51. The [results](results.md) separate the transformation, frozen line and anchor, and compiled patch comparisons.

## Source and reuse

Keep the [v0.1.3 checksums](https://github.com/ahs19/spiral-refine/releases/download/v0.1.3/SHA256SUMS) with the update, and the [v0.1.1 checksums](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/SHA256SUMS) in a separate directory with the retained assets. Use `sha256sum -c SHA256SUMS` for the full set, or compare an individual file with `Get-FileHash -Algorithm SHA256` in PowerShell. The example and mesh archives also contain internal manifests. Read the [licences and credits](../DATA-LICENSE.md) before reusing the data products.
