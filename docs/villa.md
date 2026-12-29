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

At [Villa revision 0bddf2757](https://github.com/ScrollPrize/villa/tree/0bddf2757ea1e97572e86d06d448d8e4a7e207b3/spiral-fitting), `flatten_spiral_checkpoint.py` gets its transform in `_export_source_surface`. After the original line that obtains it, wrap the transform before the first call to `transform.inv`. Pass the path to the checkpoint that produced that model. This check reads the checkpoint once.

```python
from spiral_refine.correction import Correction
from spiral_refine.villa import VillaTransform

transform = model.get_slice_to_spiral_transform()
field = Correction.load("runs/seed1.npz")
transform = VillaTransform(transform, field, checkpoint_path)
```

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
