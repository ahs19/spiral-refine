# Reading the CT comparisons

[Download the offline viewer](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/PHerc0332-compare.html) and open it locally. The images, measurements and code are embedded. The [strip archive](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/PHerc0332-strip.zip) provides the underlying intensity rasters, meshes and scan-plane coordinates.

Start with the whole XY view. Turn off the overlays to locate a layer in the CT, zoom in, then toggle FR20 (gold) and refined (teal). Where the two paths separate, follow the layer in both directions. A brighter rendering may come from sampling a **different** layer. The section underneath is useful for judging that risk. Some regions have no unambiguous path.

All views use the first FR20 checkpoint of [PHerc0332](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md), volume 20251211183505. One L2 voxel is 9.596 µm, or four full-resolution voxels along each axis. The comparison uses fixed contrast, mapping intensities 35 to 182 to the display range. There is no ink model, inpainting or independent layer tracing in these images.

## Ten local windows

Each link opens one paired view. The top row samples identical ideal coordinates before and after refinement. Each pixel averages intensities at offsets −1, 0 and +1 L2 voxels along that surface’s local normal on a 721 × 449 grid. The bottom row shows the intersections with a shared, rotated 721 × 289 XY section. Its scan height is fixed from the reference and can differ from the spiral height. The [metadata](../figures/regions.json) give centres, directions, profiles and grid checks.

| Window | Turn | Spiral z | Scan z | Mean CT, FR20 → refined | Motion in L2, median / 95th / max | Quads with opposing normals |
|---|---:|---:|---:|---:|---:|---:|
| [01](../figures/region-01.webp) | 13.12 | 1510 | 1532 | 86.35 → 87.93 | 0.76 / 3.35 / 4.24 | 0 → 0 |
| [02](../figures/region-02.webp) | 30.37 | 2270 | 2248 | 87.87 → 88.50 | 0.57 / 2.25 / 3.95 | 0 → 0 |
| [03](../figures/region-03.webp) | 47.62 | 3030 | 3033 | 71.04 → 68.88 | 1.35 / 3.58 / 4.33 | 0 → 0 |
| [04](../figures/region-04.webp) | 51.745 | 3180 | 3178 | 101.63 → 103.88 | 0.77 / 2.03 / 3.63 | 0 → 0 |
| [05](../figures/region-05.webp) | 19.87 | 3790 | 3795 | 85.98 → 88.64 | 0.77 / 2.18 / 4.21 | 0 → 0 |
| [06](../figures/region-06.webp) | 36.12 | 4550 | 4545 | 88.17 → 96.17 | 1.18 / 2.88 / 4.27 | 0 → 0 |
| [07](../figures/region-07.webp) | 53.37 | 5310 | 5281 | 91.66 → 94.19 | 1.05 / 3.33 / 4.62 | 0 → 0 |
| [08](../figures/region-08.webp) | 25.62 | 6070 | 6034 | 76.67 → 80.57 | 2.19 / 3.90 / 4.33 | 0 → 0 |
| [09](../figures/region-09.webp) | 42.87 | 6830 | 6826 | 80.45 → 84.64 | 0.98 / 3.80 / 4.66 | 0 → 0 |
| [10](../figures/region-10.webp) | 12.37 | 7590 | 7583 | 91.13 → 77.73 | 2.87 / 4.01 / 4.62 | 22 → 86 |

The [ten locations](../spiral_refine/gallery.py) were fixed before full scoring. Window 04 was the development pilot. Window 06 is highlighted for the largest intensity increase. Window 10 illustrates unresolved geometry. There, the number of quads whose two triangles have opposing normals almost quadruples. A zero count in this check still allows a wrong winding, self-intersection or a crossing between neighbouring surfaces.

![Window 04, the pilot location, with matched surfaces and XY sections](../figures/region-04.webp)

## One continuous turn

The additional [strip](../results/strip/strip.json) covers spiral z 2412 through 3948 and turn 52.00024 through 50.99975. The dense spacing is nominally one L2 voxel. The rendered surfaces have 6,209 columns and 1,537 rows. All 9,543,233 positions fell inside the shell for both arms. No region was dropped according to appearance.

![Both surfaces sampled on the same continuous grid, with twelve stations](../figures/turn.webp)

The median shift was 0.83 voxels, the 95th percentile 2.50 and the maximum 4.54. Mean intensity rose from 93.005 to 96.042. The three individual normal samples changed from 90.64, 93.67, 94.71 to 92.50, 97.13, 98.50. In both arms the positive sample is brightest. This asymmetry and the varying local material limit any interpretation of intensity as centring accuracy.

All twelve [equal-width sectors](../results/diagnostics/strip-check.json) increased in mean intensity. The stations show local sections at their own scan heights. Open [01 to 06](../figures/stations-01-06.webp) or [07 to 12](../figures/stations-07-12.webp) to inspect the two curves separately. These adjacent views are correlated.

The L0 TIFXYZ pair in the archive samples every fourth grid point, giving 1,553 × 385 vertices. Moving the reference mesh with the released field reproduced all 597,905 directly exported vertices exactly in the native test. Both surfaces have 595,968 usable quads with no opposing normals at this stride. The original Villa reader verified all four export paths in the [mesh check](../scripts/check_strip.py).

## One fixed XY plane

![An unrotated CT slice and the two complete intersection paths at z 3180](../figures/xy-turn.webp)

The [plane test](../spiral_refine/plane.py) instead fixes scan z at 3180, with x in [512, 3328) and y in [1024, 3200). For each column, it finds and linearly interpolates the crossing between adjacent rows of the dense fitted grid. Both arms cross once per column. The [path coordinates](../results/plane/plane.json) retain their common order. The paths are open because their endpoints lie one turn apart.

The two polylines measure 64.12 and 64.01 mm. The median distance between corresponding locations is 1.05 L2 voxels (about 10.1 µm), with a maximum of 4.11. The largest winding residual after mapping the intersections back into spiral coordinates was below 0.00411 turn. This tests numerical consistency. It cannot establish a correct assignment through a difficult fold.

## A wider surface for inspection

The [atlas](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/PHerc0332-atlas.zip) covers turns 57.499 to 11.501 and z 920 to 8136 at an eight-voxel L2 stride. It supplies 19 corrected L0 TIFXYZ tiles with 23,901 distinct columns and 903 rows. Consecutive tiles share one column. All 18 seams matched in the [Villa readback](../results/atlas/mesh-check.json).

After clipping against the inset shell, the exporter masks vertices of suspect quads, including nonpositive triangle-normal dot products and sides longer than three grid steps. This removes a further 262,661 cells including neighbours. The v0.1.0 export retained 20,595,313 of 21,557,800 cells at this stage. A later [intersection check](contacts.md) implicated 139 cells in 14 tiles. Masking all their corners removed 600 cells including neighbours. The [v0.1.1 index](../results/atlas/index.json) reports 20,594,713 retained cells. Keep only quads with four valid corners. A renderer that fills holes or interpolates a new mesh changes the geometry being checked. Gaps are intentional. None of these counts represents readable area.

The [screened index](../results/atlas/index.json) lists **1,213.71 cm²** of nominal area from the valid cell count and parameter spacing. Summing the areas of the corresponding 3D triangles gives **1,489.51 cm²**, 22.72% more. The difference reflects local stretching and the triangulation. Neither number measures distinct physical papyrus or legible text. Most of this grid lies outside the narrow range of the hand-traced test.

[Inspect the weakly supported crossing on an oblique CT section](../examples/crossing/) · [Reproduce the figures](reproduce.md) · [Interpret the numerical evidence](results.md) · [Data credit and licence](../DATA-LICENSE.md)
