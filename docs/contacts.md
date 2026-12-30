# Checking the PHerc0332 atlas for crossings

Use the [v0.1.1 atlas](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/PHerc0332-atlas.zip) for inspection. Both [full-turn surfaces](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/PHerc0332-strip.zip) are unchanged. The [original atlas](https://github.com/ahs19/spiral-refine/releases/download/v0.1.0/PHerc0332-atlas.zip) is retained for reproduction. Its local shape checks missed real intersections. This follow-up targets discrete mesh geometry. It does not measure ink, absolute winding or whether a winding follows the same physical sheet.

## What the screen changed

We tested all 19 seed 1 tiles as a single mesh, merging their 18 shared columns. Keep only cells with four valid corners. The original atlas had 20,595,313 such cells after applying the inset shell, local orientation and edge-length checks. A cell is a quadrilateral sampled at a nominal stride of eight level 2 voxels. Its two triangles depend on the choice of diagonal.

| Input | Valid cells | Contacts between triangles with no shared vertex | Overlaps beyond a shared vertex or edge | Cells implicated |
|---|---:|---:|---:|---:|
| [FR20 strip](../results/contacts/reference-combined.json) | 595,968 | 0 | 0 | 0 |
| [Corrected strip](../results/contacts/refined-combined.json) | 595,968 | 0 | 0 | 0 |
| [Atlas before masking](../results/contacts/atlas-combined.json) | 20,595,313 | 363 | 62 | 139 |
| [Atlas after masking](../results/contacts/final-contacts.json) | 20,594,713 | 0 | 0 | 0 |

We counted pairs of possible triangles, allowing either diagonal in every cell. Pairs can describe the same point or overlap, so **425 pairs do not mean 425 distinct faults**. The two strip meshes were tested separately. The check did not compare a triangle in one model to a triangle in another.

The exporter masks all four corners of **both** cells in each confirmed pair. It neither chooses the correct winding nor moves a vertex. This masks 355 distinct vertices and removes 600 cells, including neighbours, about 0.0029% of the original support. All 20,709,162 surviving distinct vertices retain their original coordinates. All 18 seams match after masking. The [tile index](../results/atlas/index.json) records the cost per tile and the [Villa readback](../results/atlas/mesh-check.json) checks the files in the original reader.

**Keep the gaps.** A consumer that makes a triangle from three valid corners, bridges gaps, smooths, reprojects or resamples the grid creates a different mesh. The counts apply only to the supplied coordinates and the triangulations defined here. The fitted fields, score inputs and measured effects are unchanged.

## What a crossing looks like

![A local section through two nominal windings before and after masking. The inset magnifies the original intersection. A bar chart counts implicated cells in each of the 19 tiles.](../figures/contacts.png)

The originating cells are **801 columns apart**, yet their sampled triangles intersect. The global change in coverage is small, but the local gap can be large. The colours distinguish nominal turns 53.720 and 52.721 of a single corrected mesh. Both axes in each section are in level 2 voxels at equal scale. These curves show the mesh geometry. They carry no independent CT boundary labels.

For visibility, choose the longest transverse intersection among split 0 pairs more than 64 columns apart. There were 106 candidates. The [selected pair](../results/contacts/section.json) starts at zero-based row 640, columns 3164 and 3965. Its intersection segment measures 6.764 L2 voxels. Cut a plane perpendicular to this segment at its midpoint, (2243.558, 1108.149, 6061.346) in L2 scan XYZ. Draw only the faces within 12 rows and columns of each cell. A and B use identical axes. C enlarges the rectangle in A. D counts all affected cells, including overlaps between adjacent faces. This is a deliberately conspicuous example, not a random region.

## Did refinement introduce crossings?

Yes, on this **coarse** seed 1 export. We sampled uncorrected FR20 on the same nominal coordinates as v0.1.0 and applied the same shell and local shape rules. Neither arm had the new contact mask for this test. Shapes change under the warp, so the same local rules can select different cells.

| Support before contact masking | FR20 cells | Corrected cells | FR20 contact pairs | Corrected contact pairs |
|---|---:|---:|---:|---:|
| Each model’s own valid cells | 20,582,450 | 20,595,313 | 27 | 425 |
| Only cells valid in both | 20,572,781 | 20,572,781 | 0 | 344 |

There are 9,669 cells only in FR20 and 22,532 cells only in the corrected grid. The common comparison keeps a contact only when **both** constituent cells are valid in both fits. It removes all 27 reference pairs but leaves 344 corrected pairs involving 120 cells. This restriction selects on both outcomes. It measures contacts at the same nominal locations and does not estimate an unbiased rate for other scrolls or grids.

The [reference run](../results/contacts/control.reference.json) was generated on Windows. The [common-support control](../results/contacts/control.json) compares it to the exact original released atlas. Reapplying the field on this machine matched 33,602 of 94,039 systematically sampled common vertices bit for bit. The maximum absolute coordinate difference was 0.009766 L2 voxel. Small floating-point differences can matter near contact.

To isolate the effect of the correction, we [reapplied it on Windows](../results/contacts/transfer.json) to every valid FR20 vertex, keeping all 20,582,450 original cells. Contact pairs increased from 27 to 388 on that fixed grid. Restricting both meshes to the common cells above again gave **0 versus 344**. The 344 pairs and 120 implicated cells matched the archived result exactly, even though individual coordinates differed by up to 0.030762 L2 voxel across the 20,689,605 matched vertices. This test holds the mesh support and software build fixed. It does not establish the cause of errors at other sampling densities.

## Does a finer grid help?

A smooth warp can alter the curvature within a cell. A flat triangle then connects the right sampled vertices by a different path from the underlying surface. To examine this effect we returned to the models and evaluated finer grids inside the same nominal cells.

Include every reported pair separated by more than 64 atlas columns, irrespective of its triangulation. This gives 306 triangle pairs but only **66 distinct pairs of cells**. At each density, count an original pair once if any compatible subcell triangles on opposite sides meet. Use linear subdivision in z and squared turn number. Sample the transformations directly without interpolating the original XYZ triangles. Apply no new mask in this test.

| Subdivisions per edge | Nominal L2 step | Selected pairs in contact, FR20 | Selected pairs in contact, refined |
|---:|---:|---:|---:|
| 1 | 8 | 4 | 66 |
| 2 | 4 | 0 | 1 |
| 4 | 2 | 0 | 0 |
| 8 | 1 | 0 | 0 |
| 16 | 0.5 | 0 | 0 |

The [resolution results](../results/contacts/subdivision.json) support a sampling effect at these locations. All 66 contacts recurred at the original step even though only 95 of 308 corner occurrences were bit-identical across builds. The largest coordinate difference was 0.001953125 L2 voxel. The last coarse contact, at step four, involved cells (640, 3164) and (641, 3966).

We selected these locations because the original corrected mesh failed. The two columns cannot rank the fits over the whole scan. Only the two selected patches per pair were compared. A crossing could move outside their boundaries. No guarantee extends to all finer grids or the continuous transformations.

Each witness in the JSON records an index into `cell_pairs` followed by two local triangle indices. At subdivision count `n`, each local index is `4 * (n * subrow + subcolumn) + 2 * split + half`. The [subdivision script](../scripts/contacts/subdivide.py) checks all compatible pairs using closed bounding boxes and a Python segment test on exact integers.

### What about neighbouring cells?

The other **119 triangle pairs** in the original atlas involved columns at most one apart. Of these, 62 overlapped beyond a shared corner or edge and 57 had no shared vertex. They involved 62 individual cells in 37 distinct pairs. FR20 had no such local contacts. These are genuine contacts of the coarse triangulation. They do not by themselves establish a fold in the underlying continuous transform.

The [local test](../scripts/contacts/local_resolution.py) first checks all compatible triangle choices across the two archived cells using independent Python integer predicates. It then resamples the smallest rectangular grid spanning each pair by evaluating the models, including any intervening cells. For speed the test stacks rectangles with a missing row between them and translates their integer x coordinates into disjoint ranges. It still counts contacts beyond a shared boundary, allowing simple incidence. Overlapping rectangles are separate tests and may share a contact.

| Nominal L2 step | Original cell pairs touching, full | Rectangles with any contact, full | Rectangles with any contact, half / FR20 |
|---:|---:|---:|---:|
| 8 | 37 | 37 | 0 / 0 |
| 4 | 4 | 5 | 0 / 0 |
| 2 | 0 | 0 | 0 / 0 |
| 1 | 0 | 0 | 0 / 0 |
| 0.5 | 0 | 0 | 0 / 0 |

The [results](../results/contacts/local-resolution.json) reproduce 119 pairs at step eight and give 14 contacts between subdivisions of the selected cell pairs at step four. Only 111 of 296 repeated coarse corner occurrences were bit-identical to the archived export. Maximum component drift was 0.00208 L2. The absence of a detected contact at finer steps applies only to these selected rectangles. It cannot rule out a contact elsewhere.

### What if the field is halved?

Move each valid vertex of the **same** FR20 grid, leaving its mask fixed. On 20,582,450 cells the [paired comparison](../results/contacts/half-transfer.json) gives the following results before any contact mask. The support differs from the two independently exported atlases above.

| Seed 1 | Local triangle pairs | Other triangle pairs | Total | Implicated cells |
|---|---:|---:|---:|---:|
| FR20 | 0 | 27 | 27 | 9 |
| Half | 0 | 28 | 28 | 8 |
| Full | 130 | 258 | 388 | 135 |

The half-strength field retains 18 FR20 pairs, removes nine and introduces ten. Screen every new surface. See the [strength comparison](strength.md) for the trade-off between line scores and local errors.

### Check the actual scan

[Open the dense example](../examples/crossing/) for four small L0 TIFXYZs and the fixed oblique section through the original crossing. The two step 1 windows were checked together in each fit. Both pairs passed the geometric screen. The section remains dark around the original crossing and neither surface establishes continuity.

![An oblique CT section without contours, with the original coarse corrected atlas and with the two freshly sampled dense fits.](../figures/crossing.png)

The bottom row uses the same sampling grid, shell inset and CT display window in both arms. Clipping depends on the reconstructed scan coordinates, which leaves different gaps. Do not interpret restored coverage as confirmed papyrus.

## Which contacts count?

For top-left, top-right, bottom-left and bottom-right corners `a, b, c, d`, split 0 uses `abc` and `dcb`. Split 1 uses `bda` and `cad`. The first [uniform tests](../results/contacts/atlas.json) used one diagonal everywhere. They found 124 and 59 contacts respectively between triangles without a shared vertex. Both strips had zero in both uniform tests.

The expanded run evaluated **four candidate triangles per cell**. Each actual diagonal choice uses two. This covers any pattern of diagonal choices because a pair of triangles can coexist exactly when the two choices agree inside a shared cell. The four inconsistent cross-diagonal pairs inside each cell are excluded. Ordinary incidence at a common edge or vertex is allowed. Contact at any other point counts, including coplanar touch.

| Possible choices in a pair | No vertex shared | Beyond shared boundary |
|---|---:|---:|
| Split 0 in both | 124 | 24 |
| Split 1 in both | 59 | 24 |
| Different splits in different cells | 180 | 14 |

The original atlas contributes 82,381,252 candidate triangles. Their closed axis-aligned boxes overlap in 1,209,745,779 pairs. Of these, 82,381,252 are incompatible, 985,213,071 share at least one vertex and 142,151,456 share none. The [combined test](../scripts/contacts/combined.py) independently derives the number of incident pairs from vertex degrees and shared cell edges. It checks the complete lists of pairs against the two uniform runs. In the combined JSON, triangle ID `4 * (row * width + column) + 2 * split + half` uses the **vertex** width 23,901 for the atlas or 1,553 for a strip. Uniform runs use `2 * (row * width + column) + half`. All indices start at zero.

## Numerical checks

1. The [reader](../scripts/contacts/run.py) verifies the original ZIP hashes, dimensions and shared columns. It represents valid float32 coordinates exactly as integers in units of 1/4096 of an L0 voxel. A failed exact round trip stops the test. The absent-vertex marker is (−1, −1, −1).
2. The [C++ checker](../scripts/contacts/contacts.cpp) groups triangle boxes into z slabs, then partitions boxes into a binary tree. A pair belongs to its first common slab. The test uses whole triangles, with no clipping. A box pair can be discarded only if its closed intervals separate on an axis. The input check used 256 L0 voxels per slab and the final check used 384.
3. Coordinates in the grid are in [0, 2³⁰) integer units. Cross-product components fit in signed 64 bits and triple products in signed 128 bits. A zero-area triangle stops the run. For nonincident pairs, test both face normals and all edge cross products. For coplanar faces, project along a nonzero normal component and use the in-plane edge normals. Only strict separation rules out a touch.
4. With one common vertex, a further intersection reaches an opposite edge of at least one face. With a common edge, overlap beyond it requires coplanarity and both remaining corners on the same side. A second implementation in Python checks each reported pair using unbounded integer arithmetic. Only the illustration uses floating point intersection coordinates.
5. The [first validation](../results/contacts/validation.json) compared 4,120 triangle pairs to an independent predicate and 78 tree runs to exhaustive small tests. The [expanded validation](../results/contacts/validation-combined.json) compared 53 runs on 18 grids to exhaustive enumeration including folds and shared vertices. These checks can detect implementation errors. They cannot certify the underlying physical geometry.

## Rebuild and verify

Work from the v0.1.2 source root after [installing the package](reproduce.md). For a replay of the exact mask, save the [v0.1.0 atlas](https://github.com/ahs19/spiral-refine/releases/download/v0.1.0/PHerc0332-atlas.zip) in `original/`. The first command requires the original ZIP and the archived list of confirmed pairs. It verifies both digests, rechecks each pair and writes a new atlas. No new fit or CT input is needed. Use unused output paths.

```sh
python scripts/contacts/screen.py --original original/PHerc0332-atlas.zip --out runs/atlas
python scripts/pack_assets.py atlas --out runs/PHerc0332-atlas.zip
python scripts/contacts/section.py --original original/PHerc0332-atlas.zip --out runs/section.json
python scripts/contacts/plot.py --out runs/contacts.png
```

The plot command reads the committed section and paired results by default. To render a regenerated section, place it beside `atlas-combined.json` in a fresh directory and pass that directory with `--results`. Byte-identical ZIPs can depend on compression and TIFF versions. Compare geometry and support as well as digests.

### Recalculate all pairs

The standalone checker requires a C++17 compiler supporting signed `__int128`. It does not use a geometry library. On Linux with GCC run

```sh
g++ -std=c++17 -O3 -DNDEBUG scripts/contacts/contacts.cpp -o scripts/contacts/contacts
```

On 64-bit Windows we used the Zig 0.13.0 C++ driver. Install it in the active environment if needed and build the executable alongside the scripts.

```powershell
python -m pip install ziglang==0.13.0
python -m ziglang c++ -std=c++17 -O3 -DNDEBUG scripts/contacts/contacts.cpp -o scripts/contacts/contacts.exe
```

Put the [original strip ZIP](https://github.com/ahs19/spiral-refine/releases/download/v0.1.0/PHerc0332-strip.zip) next to the original atlas in `original/`. Put the downloaded or rebuilt **v0.1.1** atlas in `runs/`. These commands use the same original archive paths as the test. The scripts check the expected input digests. Run large tests sequentially.

```sh
python scripts/contacts/validate.py
python scripts/contacts/validate_combined.py
python scripts/contacts/run.py --assets original --out runs/contacts
python scripts/contacts/check_counts.py --assets original --results runs/contacts
python scripts/contacts/combined.py --assets original --out runs/contacts
python scripts/contacts/verify.py --original original/PHerc0332-atlas.zip --screened runs/PHerc0332-atlas.zip --out runs/final-contacts.json
```

The last command reloads the delivered archive. It checks every member against the internal manifest, reconstructs the expected mask, compares surviving coordinates and runs the full combined test again. Verify the downloaded ZIP itself against the [published SHA256SUMS](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/SHA256SUMS) before use.

For a **new** export, [section 6 of the reproduction guide](reproduce.md) shows `--source` and `--report`. Never apply the recorded pair list to a new grid, even if the number of vertices is unchanged.

### Verify the v0.1.1 strip alone

The v0.1.1 strip ZIP has SHA-256 `63551ef3dd5f4c98a449a92d810c119a38c951f619ec5837d95a3fb0f2ed250d`. All 46 members other than the README, licence and checksum file are byte-identical to the original, including the six TIFF planes. The reader accepts both pinned strip archives, recording the digest and URL of the one used. The original atlas test still requires the original unscreened ZIP.

Save the [v0.1.1 strip](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/PHerc0332-strip.zip) in `current/`. With the compiled checker above run

```sh
python scripts/contacts/run.py --assets current --out runs/strip011 --mesh reference refined
python scripts/contacts/check_counts.py --assets current --results runs/strip011 --mesh reference refined
python scripts/contacts/combined.py --assets current --out runs/strip011 --mesh reference refined
```

Both grids had 595,968 complete cells and no contacts on either fixed or mixed diagonal choices. The [separate results](../results/contacts/strip-011/) retain the new ZIP digest alongside the historical evidence.

### Inspect or screen one corrected mesh

For a new PHerc0332 TIFXYZ, use the [single-mesh tool](../scripts/contacts/mesh.py) after compiling the checker. Replace `examples/region-04/expected` with the directory created by the [move command](villa.md). This check runs locally and requires no network access.

```sh
python scripts/contacts/mesh.py --source examples/region-04/expected --level 0 --report runs/mesh.json --screened runs/checked
```

Omit `--screened runs/checked` to inspect without exporting a mesh. The JSON gives the affected cells, the support that masking would remove and, for a new export, the results of an independent pass over the saved TIFFs. The program rejects an empty export. It leaves the source alone and keeps the coordinate level, grid orientation and isotropic scale of the new geometry. The new surface needs fresh textures. Only files stored outside the original mesh directory are allowed as outputs.

Use `--level 0` for full-resolution XYZ and `--level 2` for fitting units. The checker expects matching float32 TIFF planes, complete (−1, −1, −1) sentinels or an optional `mask.tif`, and nonnegative valid points inside this scan. The single-grid reader starts with 4,096 integer units per L0 voxel and doubles the units separately along each axis until every coordinate is exact. For example, x = 1600.0001220703125 L0 requires 8,192 units. This invertible scaling preserves incidence and intersections. The report records all three factors and readback uses the same factors. The checker stops for degenerate triangles or when exact encoding would exceed its 30-bit coordinate bound. Never round a point to force a pass. The pinned ZIP reader retains its verified common factor of 4,096. Check a tiled atlas as a single merged grid. A single-tile test cannot detect contacts with another tile.

### Reproduce the local resolution check

With the native CPU extension, public [seed 1 checkpoint and axis](reproduce.md), matching `runs/seed1.npz` and the original atlas, run

```sh
python scripts/contacts/subdivide.py --original original/PHerc0332-atlas.zip --correction runs/seed1.npz --out runs/subdivision.json
python scripts/contacts/local_resolution.py --original original/PHerc0332-atlas.zip --correction runs/seed1.npz --out runs/local-resolution.json
```

### Run the paired control

Use the native extension, [public export inputs and seed 1 field](reproduce.md). Use a new name for the local grid cache. The control command samples the entire reference grid and writes `control.json`, `control.reference.json`, `fr20.npy` and `fr20.json`. The transfer command takes that exact grid and moves its valid vertices with the same inverse field as `spiral-refine move`. It does not reapply shell or local cell masks. Keep these large runs sequential.

```sh
spiral-refine fetch --for export --seeds 1
python scripts/contacts/control.py --grid runs/fr20.npy --original original/PHerc0332-atlas.zip --correction runs/seed1.npz --out runs/control.json
python scripts/contacts/transfer.py --grid runs/fr20.npy --control runs/control.json --original original/PHerc0332-atlas.zip --correction runs/seed1.npz --out runs/transfer.json
python scripts/contacts/half_transfer.py --grid runs/fr20.npy --reference runs/control.reference.json --transfer runs/transfer.json --correction runs/seed1.npz --out runs/half-transfer.json
```
