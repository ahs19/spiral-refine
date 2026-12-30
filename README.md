# Spiral Refine

**A CPU correction for virtual unrolling of PHerc0332 in the [Vesuvius Challenge](https://scrollprize.org/2026_open_problems).** A small shift between adjacent layers can mix unrelated fibres in a flattened image. Spiral Refine uses existing tracks and local sheet orientation to move a fitted surface closer to the traced papyrus. It works in both directions, keeps the original [FR20 weights](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/README.md) unchanged and exports standard TIFXYZ meshes.

[**Technical note, revision 3**](docs/Spiral-Refine-rev3.pdf) · [**Offline CT viewer**](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/PHerc0332-compare.html) · [**Small working demo**](https://github.com/ahs19/spiral-refine/releases/download/v0.1.3/spiral-refine-demo.zip) · [**v0.1.3 release**](https://github.com/ahs19/spiral-refine/releases/tag/v0.1.3) · [**Fields and meshes**](https://github.com/ahs19/spiral-refine/releases/tag/v0.1.1)

## How well does the correction follow hand tracings?

On 51 hand-traced lines, the fraction of sampled points within a quarter turn of their line’s median winding rose by **3.34 percentage points**. Abrupt steps larger than half a turn fell by **58% and 64%** in the two fits. The gain was 2.95 points on 28 reserved lines. In a [post hoc check](docs/results.md#how-much-was-unseen) it was 3.02 points on the 23 whose full height ranges were disjoint from those of the development traces. All 51 traces cluster in one winding band. The absolute fibre test was inconclusive.

| Test on the same scan | FR20 → refined, seed 1 | FR20 → refined, seed 2 | Mean change in pp unless indicated, paired 90% interval |
|---|---:|---:|---:|
| Within ¼ turn, all 51 lines | 59.99% → 63.35% | 60.03% → 63.35% | **+3.34** [+2.60, +4.06] |
| Within ¼ turn, 28 reserved lines | 60.03% → 63.03% | 60.25% → 63.14% | **+2.95** [+1.75, +4.03] |
| Satisfied area, 597 held graph patches | 74.94% → 82.24% | 75.35% → 82.32% | **+7.14** [+5.99, +8.46] |
| Absolute winding error, 22 held fibres | 18.01% → 17.04% | 17.34% → 16.97% | **−0.67** [−1.45, +0.16] |
| Jumps above ½ turn, counts | 160 → 67 | 170 → 62 | −0.66 per 1,000 [−0.79, −0.52] |
| Off-model points, counts | 42 → 44 | 36 → 42 | +2 and +6 points excluded |

The [published decision scripts](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/eval/promote.py) applied locally to paired counts returned [PROMOTE through the geometry route](results/scores/promotion.txt) and [adopt R1](results/scores/s1-decision.txt). These software verdicts concern this experiment only. Organiser review is separate. There is no claim of recovered text, absolute sheet identity or performance on a second scroll.

## See the same region before and after

Both columns use the same spiral grid, CT contrast and XY slice. Region 06 had the largest increase in mean sampled intensity among ten fixed windows. Brightness depends on local material and sampling. Check the actual layers in the lower panels.

![Region 06. Matched surface renderings above gold FR20 and teal refined contours on the same XY slice at scan z 4545.](figures/region-06.webp)

The full-turn example spans 6,209 columns by 1,537 rows. Its surface images and continuous scan-plane intersections use **9,543,233 common samples** and one crossing per column. Zoom into the [offline viewer](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/PHerc0332-compare.html) and toggle either contour to expose the CT underneath. Download the HTML file and open it locally.

![The published and corrected surfaces along one turn. Twelve stations are marked.](figures/turn.webp)

![The two meshes intersect the same unrotated CT section at scan z 3180. The endpoints belong to neighbouring turns.](figures/xy-turn.webp)

[All 10 local comparisons and coordinates](docs/inspect.md) · [Stations 01 to 06](figures/stations-01-06.webp) · [Stations 07 to 12](figures/stations-07-12.webp) · [Rasters, meshes and intersection coordinates](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/PHerc0332-strip.zip)

## Try it without the scan

Use Python 3.10+ from the checkout root. The first command needs only the standard library and reconstructs the effects from counts. The next checks reproduce intervals and move a real mesh, offline after dependency installation.

```sh
python scripts/replay.py
python -m pip install -r requirements-demo.txt
python scripts/intervals.py
python -m scripts.check_strength
python -m spiral_refine.demo --out runs/example
```

The [demo](examples/region-04/) tests both directions on all 20,453 vertices against an independently exported surface. The [standalone ZIP](https://github.com/ahs19/spiral-refine/releases/download/v0.1.3/spiral-refine-demo.zip) contains the example and comparison image. Its local field is cropped for that mesh.

## Use the result

**Check new meshes for crossings.** The correction acts on vertices. A coarse triangle can cut across an adjacent winding even when its vertices move only slightly. The [screening tool](docs/contacts.md) flags both sides and can export a new mesh with gaps.

With the package [installed](docs/reproduce.md), download the coefficient field for your original FR20 seed. The following example uses the L0 mesh in the [strip download](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/PHerc0332-strip.zip), extracted into the current directory. The correction alone needs no checkpoint download.

```sh
spiral-refine coefficients --seed 1 --out runs
spiral-refine move --level 0 --seed 1 --correction runs/seed1.npz \
  --source PHerc0332-strip/strip/reference.tifxyz --out runs/moved
```

This reproduced the 597,905 directly exported vertices exactly in our native test. Apply it once to a matching FR20 export. Do not apply it to hand tracings, NTW, already-refined meshes or another scan. For new surfaces, use the [Villa transform adapter](docs/villa.md). For visual inspection without a model, download the [19-tile seed 1 atlas](https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/PHerc0332-atlas.zip). It retains 20,594,713 quads after the checks below.

## What changed in the atlas?

**Use the v0.1.1 atlas for inspection.** The correction introduced crossings on a coarse grid. On 20,572,781 cells shared by both fits, we found 344 triangle-pair contacts in the original corrected atlas and none in FR20. Across its whole support, 139 corrected cells were involved. The revised atlas masks both sides of every contact, leaves gaps and passes a second test. [Screen fresh exports](docs/contacts.md) before use. The model fields, the two full-turn examples and all benchmark scores are unchanged.

![Two nominal windings cross in the original mesh. The revised mesh leaves a gap at this location. An inset enlarges the intersection and bars count affected cells in each tile.](figures/contacts.png)

This example uses a plane through a long crossing. The colours identify nominal windings of one fitted mesh. [See the selection rule, before and after counts and executable checks](docs/contacts.md). Preserve holes when rendering. A mesh can avoid self-intersection and still follow the wrong physical layer. The [dense example with four downloadable meshes](examples/crossing/) shows this risk against the CT.

## Check the limits

The development band is shaded below. Both reference scores were known throughout. The lines come from one scan and concentrate near turns 49 to 53. A line can be consistently displaced by a whole winding and pass the centred test.

![Paired effects with 90% intervals and the per-line gains at each height, including the decline on trace 001022.](figures/effects.png)

**Does a smaller correction help?** [Half strength](docs/strength.md) retains a 2.16-point gain on the 51 lines. On 20,582,450 fixed FR20 cells, the number of triangle pairs in contact is 27 for FR20, 28 at half strength and 388 at full strength. Half still introduces ten new contacts. A direct comparison on 22 held fibres does not establish which strength has lower absolute error.

The correction introduces some new jumps. Long runs of large errors can grow even as abrupt jumps fall. In the example below the largest decrease and increase are shown under the same selection rule.

![Largest decrease and largest increase among edges over half a turn in either fit, with local residuals and CT.](figures/cases.png)

**Region 10 is unreliable.** Cells with opposing triangle normals rose from 22 to 86. Neither fitted curve can be trusted across the gap.

![Region 10. Both fits cross an ambiguous area at scan z 7583.](figures/region-10.webp)

## Method and evidence

- [Inspect a 5 mm regression on trace 001051 and compare correction strengths](docs/strength.md)
- [Check the atlas, verify its coordinates and reproduce the mask](docs/contacts.md)
- [How the graph, spatial solver and reversible warp work](docs/method.md)
- [Evaluation plan](docs/protocol.md) and [prespecified sensitivity checks](docs/sensitivity.md)
- [Full results, adverse cases and independent Villa implementations](docs/results.md)
- [Reproduce the fit, scoring, figures and optional upstream checks](docs/reproduce.md)
- [Mesh and transform integration](docs/villa.md) and [visual inspection guide](docs/inspect.md)

The [PHerc0332 catalogue](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md) describes NTW as the later baseline. Its checkpoints were not published there. We compare the two available FR20 checkpoints directly. The [open problem](https://scrollprize.org/2026_open_problems) is to improve the global spiral fit under uncertain local evidence.

## Report a problem

If a surface leaves the papyrus, please [open an issue](https://github.com/ahs19/spiral-refine/issues) with the scan, seed, region or XYZ coordinates and what you see in the CT. A marked screenshot helps. For example, would you keep either contour across the gap in [Region 10](figures/region-10.webp), or leave the area untraced? For software problems, include the version, operating system and steps to reproduce the error.

## What changed since v0.1.1?

[v0.1.3](https://github.com/ahs19/spiral-refine/releases/tag/v0.1.3) updates the technical note, demo instructions and feedback guidance. It includes the [tested Villa example](docs/villa.md), a corrected Region 04 recipe, [portable field verification](scripts/check_fields.py), more precise single-mesh contact checks, protection against stale score files and [new tests of local folds and correction strength](docs/strength.md). It leaves the fitting method, primary scores and existing fields unchanged. Use the [v0.1.1 downloads](https://github.com/ahs19/spiral-refine/releases/tag/v0.1.1) for those fields, the screened atlas, strip and viewer. Check each release against its own checksum list.

## Prior work and software

This correction builds on Paul Henderson’s [Virtually Unrolling the Herculaneum Papyri by Diffeomorphic Spiral Fitting](https://arxiv.org/abs/2512.04927) (2025), the [Villa implementation](https://github.com/ScrollPrize/villa/tree/0bddf2757ea1e97572e86d06d448d8e4a7e207b3/spiral-fitting) and the [PHerc0332 catalogue](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md), including M7 tracks, Lasagna orientation fields and human annotations. The solver uses [PyAMG](https://doi.org/10.21105/joss.05495) (Bell, Olson, Schroder and Southworth, 2023) and [SciPy](https://doi.org/10.1038/s41592-019-0686-2) (Virtanen et al., 2020).

## Credit and licence

Original software is [MIT](LICENSE). Adaptations retain the [Villa notice](LICENSE-VILLA). Data, models and figures derive from **Vesuvius Challenge, Scroll Prize, Inc. and contributors**, scan 20251211183505, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [source attribution and modifications](DATA-LICENSE.md).
