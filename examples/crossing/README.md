# A crossing in a weakly supported region

This example follows up a defect in the [original atlas](../../docs/contacts.md). Its two cells are 801 columns apart. Their flat triangles intersect. Sampling the model more densely removes that particular contact. **The CT still provides weak support for either proposed path through the middle of the image.** Treat this as a failure case for automatic unwrapping.

![The raw oblique CT is followed by the two original fitted contours in the coarse atlas and by direct dense samples of FR20 and Spiral Refine. The white circle marks a crossing in the coarse export.](../../figures/crossing.png)

Read across the top row. A shows the CT without contours. In B the circle marks an intersection on the original corrected mesh at step 8. Below, C and D compare the published FR20 mapping and the corrected mapping at step 1. The two colours represent different nominal windings within each model. The scans have the same orientation and intensity window throughout.

The four displayed samples nearest the old intersection are 39, 39, 39 and 40 on the 0 to 255 input scale. All panels use a fixed display window from 35 to 182. No intensity threshold was used to declare a correct layer. The oblique section is normal to the original intersection segment, at L2 XYZ (2243.558, 1108.149, 6061.346). See [plane geometry and chunk hashes](oblique.json) and [unwindowed pixels](oblique.png). Trilinear interpolation produces four display pixels per input voxel along each axis. This does not increase the scan resolution.

## Open the four TIFXYZ meshes

Use a TIFXYZ reader on one subdirectory at a time. The coordinates are full resolution XYZ. Each grid is 201 by 201 vertices, sampled directly from seed 1 at each L2 step over 25 by 25 nominal atlas cells. The outer patch is centred on row 640, column 3164 of the old grid. The inner patch is centred on row 640, column 3965. Both rows and columns are zero-based cell indices.

| Surface | Nominal turn at centre | Cells with all four corners, out of 40,000 |
|---|---:|---:|
| [FR20 outer](reference-outer/) | 53.720 | 34,157 |
| [FR20 inner](reference-inner/) | 52.721 | 35,964 |
| [Corrected outer](refined-outer/) | 53.720 | 38,459 |
| [Corrected inner](refined-inner/) | 52.721 | 39,505 |

The same inset-shell rule is applied to each model’s scan coordinates. It gives different masks. Keep only cells with four valid corners. Gaps include samples rejected near the scan boundary. Greater coverage by itself does not establish better accuracy. These are **standalone examples**. Do not paste these grids into the atlas or fill its holes.

We checked the paired windows together within each arm, including contacts between windows. Neither pair required further masking at this resolution. The [sample record](windows.json) gives the hashes, support and checks. Test indices use an auxiliary 403-column grid, with the outer patch on the left, a single missing column, then the inner patch. The intervening column prevents any face from connecting the windows. The [original Villa readback](../../results/contacts/windows-villa.json) verifies all four TIFXYZs.

## Recreate the comparison

Install the package with figure support and run from the source root. The bundled files give an offline rendering, with no need for the native extension, checkpoint or CT downloads.

```sh
python scripts/contacts/overlay.py --out runs/crossing.png
```

For a fresh export use the native CPU extension. Also [build the C++ checker](../../docs/contacts.md), fetch the public inputs and use fresh output paths. The oblique section is fixed from the original release to allow comparison between runs.

```sh
spiral-refine fetch --for export --seeds 1
spiral-refine coefficients --seed 1 --out runs
python scripts/contacts/windows.py --correction runs/seed1.npz --out runs/windows
python scripts/contacts/plane.py --out runs/oblique
python scripts/contacts/overlay.py --windows runs/windows --ct runs/oblique --out runs/crossing-new.png
```

The CT command requests three public chunks. Use `--offline` when the cache is ready. To check the generated meshes with the original Villa code, set up the [pinned Villa environment](../../docs/reproduce.md), then use `python scripts/check_meshes.py --crossing runs/windows --out runs/windows-villa.json`.

This location was selected for a large original intersection. It is a stress test on a single part of PHerc0332. The [resolution study](../../docs/contacts.md) separately examines all 66 pairs of distant cells with contacts, without applying new shell masks. Data derived from the Vesuvius Challenge, Scroll Prize, Inc. and contributors, scan 20251211183505, CC BY-NC 4.0. See the [licence and modifications](../../DATA-LICENSE.md).
