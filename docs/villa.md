# Use the correction with Villa

## Move a fitted mesh without running a model

Use a TIFXYZ exported from the **same** FR20 seed and scan. Arbitrary hand-traced meshes are already in physical coordinates and should not be moved. There is no model identifier in a generic TIFXYZ file. Verify the source and scale first.

```sh
spiral-refine move --source my-fr20-mesh --level 0 --seed 1 \
  --correction runs/seed1.npz --out runs/moved-mesh
```

The optional `--seed` confirms a known source when the mesh has no seed metadata. A conflict with the recorded source, level or checkpoint is an error. An unknown source needs independent provenance checks before use. The command refuses this package's already-refined meshes and the cropped example field.

Level 0 means full scan coordinates. Level 2 means the fitting grid, downsampled fourfold in every axis. Both use floating point x.tif, y.tif and z.tif with the same units as meta.json. The command keeps isotropic scale and grid orientation. A zero in mask.tif or an invalid vertex gives a hole, written as (-1, -1, -1). The result gets a new UUID. Ancillary textures, winding labels, overlap lists and annotations are not copied. Render again from the CT at the moved coordinates.

**Coarse triangles can cross after transfer.** A pointwise correction does not preserve the straight lines between sample points. [Test the saved mesh for self-intersections](contacts.md) before using it. The optional checker can leave an explicit gap on both sides of each contact and retest the export. Use a merged grid for tiled inputs.

## Use the original transform

### Try one winding without editing Villa

Use [the optional environment in the reproduction guide](reproduce.md), the verified score inputs, both correction files and the pinned Villa source on PYTHONPATH. From this checkout run

```sh
for seed in 1 2
do
  python scripts/check_villa_export.py --seed "$seed" \
    --correction "runs/seed$seed.npz" --out "runs/export-check$seed"
done
```

[The checker](../scripts/check_villa_export.py) supplies the original Villa exporter with a model built from verified tensors and substitutes its transform in memory. It compares applying the correction before export with moving the exported mesh afterwards. The exporter receives winding 51 at step 20 in L2, 9.596 µm per voxel. Each run writes three TIFXYZ folders and a comparison report. No Lasagna service is started.

| FR20 seed | Direct export | Moved mesh | Valid in both | Different masks | Maximum absolute coordinate difference on shared vertices |
|---|---:|---:|---:|---:|---:|
| [1](../results/transfer/villa-export1.json) | 115,501 | 115,502 | 115,500 | 3 | 0 L2 |
| [2](../results/transfer/villa-export2.json) | 115,209 | 115,209 | 115,209 | 0 | 0 L2 |

Masks need separate attention. Villa clips the corrected coordinates to its height range before applying three erosion steps and keeping the largest connected component. Moving a saved grid preserves its existing holes. The pre-cleanup height masks differed at 10 and 1 vertices respectively. After cleanup the seed 1 discrepancies were at zero-based row and column pairs (388, 190), (388, 192) and (389, 185). Compare on common support and check boundaries before use. Exact coordinate agreement in this example establishes consistency between implementations. It provides no guarantee of correct physical winding or a collision-free surface.

### Insert the wrapper into a trusted Villa checkout

At [Villa revision 0bddf2757](https://github.com/ScrollPrize/villa/blob/0bddf2757ea1e97572e86d06d448d8e4a7e207b3/spiral-fitting/flatten_spiral_checkpoint.py), `checkpoint_path` is local to `main`. The exporter receives a loaded dictionary and needs an explicit path to verify the field. Use only trusted, digest-verified inputs. The upstream command loads a training checkpoint with pickle support before the adapter runs. For the numerical-tensors-only route, use the checker above.

1. In the call to `_export_source_surface` in `main`, after `work / "source",` add these keyword arguments. This example assumes a seed 1 checkpoint and a correction path relative to the process working directory.

```text
            checkpoint_path=checkpoint_path,
            correction_path=Path("runs/seed1.npz").resolve(strict=True),
```

2. In the definition of `_export_source_surface`, just after the existing `*,` add

```text
    checkpoint_path: Path,
    correction_path: Path,
```

3. Keep the existing `transform = model.get_slice_to_spiral_transform()` line. Immediately below it insert

```python
    from spiral_refine.correction import Correction
    from spiral_refine.villa import VillaTransform

    field = Correction.load(correction_path)
    transform = VillaTransform(transform, field, checkpoint_path)
```

4. In that function's `save_combined_tifxyz` call, replace the source argument with `source="Refined PHerc0332 20251211183505 FR20 L2 via Villa",` so a later mesh command recognises the correction. Use the scan's L2 umbilicus and `--voxel-size-um 9.596` for these checkpoints. This integration check covers source surface export only. The downstream Lasagna flattening stage has not been tested here.

The normal forward call takes scan-space **ZYX**. The `.inv(spiral_zyx)` call used for surface export returns scan-space **ZYX**. Both take float32 PyTorch tensors with final dimension 3. The correction itself runs on the CPU, so accelerator tensors incur a host transfer. Use this wrapper for inference. It does not propagate a training gradient. Keep the original winding order, pitch, coordinate scaling and subsequent flattening steps. Apply either this wrapper or the mesh command once per surface.

## Recheck the numerical result

Use a trusted checkout of the above revision in a separate Python environment with its dependencies and this package. Place its `spiral-fitting` folder on PYTHONPATH. From this repository run

```sh
export PYTHONPATH="/path/to/villa/spiral-fitting${PYTHONPATH:+:$PYTHONPATH}"
for seed in 1 2
do
  python scripts/check_villa.py --seed "$seed" --correction "runs/seed$seed.npz"
done
spiral-refine compare --scores runs/villa --out runs/villa/comparison.json
```

This loads only the ten numerical model tensors of each digest-checked checkpoint and constructs the original PyTorch transform. The model geometry settings are listed in the script. The tested PyTorch 2.16 CPU build lacked `jit.script`. When it is absent the checker imports the decorated functions in eager mode. The check changes the reference transform implementation while keeping the scorer fixed. Small differences in floating-point operations can flip individual threshold decisions.

To check decisions separately, download the two small upstream scripts with `spiral-refine fetch --for protocol`. Inspect the verified files in data/eval before running `python scripts/check_protocol.py --scores runs/scores`. The original promotion script expects lines at an absolute workstation path. The launcher supplies the same scan's lines in ZYX through its loader interface. It compares decisions and the reported differences and interval endpoints against this package to within 0.00000001 percentage point. The earlier S1 test is run independently. Keep different score directories for different experiments.

## Limits

This is an integration with the fitter's transform and the TIFXYZ format. It does not add a VC3D menu or change a Villa installation. The fixed coefficient files only apply to the two published PHerc0332 checkpoints. Do not attach the field to NTW, another seed, another scroll or another volume level.
