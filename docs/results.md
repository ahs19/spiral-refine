# Evidence and failure cases

Spiral Refine improves **local consistency** on two released FR20 fits. The evidence for better **absolute winding assignment** is uncertain. Both models map the same piece of papyrus, so the two seeds are paired computational repeats. All comparisons concern scan 20251211183505 of PHerc0332.

[Evaluation plan](protocol.md) · [Primary comparison](../results/scores/compared.json) · [Counts and protocol inputs](../results/scores/) · [Reproduction guide](reproduce.md)

## Paired effects

Each entry is refined minus reference. The statistics average the two within-seed differences. Brackets are paired 90% percentile intervals from 4,000 draws. Positive changes favour refinement for the first five rows. Negative changes favour refinement in the last two.

| Outcome | Seed 1 | Seed 2 | Mean [90% interval] |
|---|---:|---:|---:|
| Within ¼ turn, all 51 lines, pp | +3.363 | +3.311 | **+3.337** [2.598, 4.064] |
| Within ¼ turn, 23 development lines, pp | +3.806 | +3.822 | +3.814 [2.801, 4.514] |
| Within ¼ turn, 28 reserved lines, pp | +3.001 | +2.895 | **+2.948** [1.749, 4.033] |
| Within ½ turn, all lines, pp | +0.968 | +0.992 | +0.980 [0.440, 1.498] |
| Satisfied held patch quads, pp | +7.301 | +6.970 | **+7.135** [5.990, 8.461] |
| Wrong winding, equal fibre weights, pp | −0.966 | −0.365 | **−0.666** [−1.450, +0.159] |
| Jumps per 1,000 scored points | −0.611 | −0.710 | −0.661 [−0.793, −0.523] |

Here pp means percentage points. The line fractions pool point counts. The patch measure pools quads, so large patches contribute more. The absolute error averages the 22 individual fibre fractions equally. The [comparison code](../spiral_refine/compare.py) resamples whole fibres and spatially ordered groups of lines or patches. It reuses a draw across both arms and both seeds. The number of spatial groups is small. Intervals describe sensitivity to the sampled groups on this scan and have no multiplicity adjustment.

The quarter-turn gain is +3.334 pp counting off-model points as misses. Using five line blocks instead of ten gives a scored-point interval of [2.542, 4.119] pp. Omitting any one of ten blocks gives gains from 3.055 to 3.575 pp. Both [promotion](../results/scores/promotion.txt) and the [earlier S1 test](../results/scores/s1-decision.txt) were run locally with the upstream scripts and the paired counts. The outputs are `PROMOTE (geometry route)` and `adopt R1`. They do not establish acceptance by the project.

![Paired effects and individual lines by height. The shaded interval identifies development lines.](../figures/effects.png)

## How much was unseen?

The development subset comprised 23 lines with mean L2 z in [2900, 3540] plus 104 other graph patches. Settings were fixed for the full comparison. The correction solver uses training anchors, M7 tracks and Lasagna fields. It does not consume the 51 test lines, the 597 evaluation patch files or the held winding labels. Their source scan is common. Local normals and traces can follow the same structures as evaluation patches. Both published baseline scores were already known during method development.

The [catalogue](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md) distinguishes the historical `graph_patches/v1` evaluation pool from the unused `tta_regrown` replacement grown from the 0.3 tracks. The correction reads the M7 TTA 0.3 track database. The catalogue does not establish that the evaluated patches grew from that exact database. Shared CT evidence and automated target selection still make this weaker evidence than new manually assigned windings.

Each of the 51 traces has rounded FR20 median winding 51 in both seeds. The [seed 1](../results/diagnostics/physical1.json) and [seed 2](../results/diagnostics/physical2.json) records give mean trace heights of 1918.45 to 4378.37 L2. A rounded model label is a convention for measuring these traces. It cannot establish their physical identity or validate the other turns in the atlas.

Per-line quarter-turn fractions improved on 49 and 48 of all 51 lines, including 27 and 26 of the 28 reserved lines. Line 001022 declined by 3.43 and 2.71 pp. Lines cluster around turns 49 to 53. The split tests transfer away from a development band, with no guarantee of spatial or statistical independence. There is no evidence here for accuracy on a new scan or across the full [atlas](inspect.md).

### Do the gains depend on overlapping heights or large patches?

The split used the **mean** height of the sampled points on each line. This left 1,853 of the 83,767 reserved samples inside the nominal development band. The two lines that enter it are 001001 and 001032. Development lines also extend beyond the band. Across *all* original points on the 23 development lines, the height range is 2857.703 to 3515.128 L2 voxels.

We therefore checked two stricter subsets after the main analysis. For each, exclude an entire line if its full height range touches the indicated interval. Keep both seeds paired and retain the primary scoring rule.

| Reserved lines | Lines | Sampled points | Quarter-turn gain, pp [90% interval] | Improved lines, seeds 1 and 2 |
|---|---:|---:|---:|---:|
| Original split by mean height | 28 | 83,767 | +2.948 [1.749, 4.033] | 27, 26 |
| Entirely outside 2900 to 3540 | 26 | 77,772 | +2.892 [1.869, 3.804] | 25, 24 |
| Entirely outside the full development trace range | 23 | 68,861 | +3.024 [2.023, 3.837] | 22, 21 |

The last row excludes 001001, 001010, 001032, 001048 and 001049. Steps over half a turn fell from 70 to 23 and 72 to 21. These are post hoc checks of the correction on one scan. The line sets share fitted models, images and training inputs. Height separation alone cannot demonstrate generalisation to a new volume.

Giving each of the 597 held patches equal weight yields +6.676 pp [5.357, 8.110], compared with +7.135 pp when pooling quads. For seeds 1 and 2 respectively, 456 and 454 patches improved, 118 and 112 worsened, and 23 and 31 tied. The aggregate gain includes local losses.

[Replay the checks](../scripts/check_transfer.py) with `python scripts/check_transfer.py` from this checkout. Use `--data data` after fetching score inputs to compare the saved [height ranges](../results/transfer/line-extents.json) to every original point. [Detailed output](../results/transfer/summary.json) uses 4,000 paired draws from five height blocks for lines and ten for patches. Each analysis starts with random seed 0. These additional checks do not enter the published decision.

A block of the original five-block resampling spans the gap between the two reserved height ranges. [Enumerating](../scripts/check_strength.py) all 3,125 ordered draws from blocks of 5, 5, 5, 5 and 8 lines gives a 90% interval of [1.750, 4.033] pp. Splitting at the gap into 5, 5, 6 below and 6, 6 above yields [1.909, 3.977] pp. These alternative groups use the same 28 lines. Each resampled block retains paired counts and both seeds.

## Sudden jumps and sustained errors

[Compare the strengths and examine trace 001051](strength.md). Full strength increases the **samples** in long half-turn runs when each fit is centred on itself. The **number of runs** actually falls from 149 to 148 and from 148 to 144. Holding the centre fixed at the FR20 median changes the direction of the aggregate sample effect. An adverse 5.01 mm interval remains visible in the spatial projection.

The primary test keeps every eighth trace point, unwraps winding and centres each line at its own median. A constant one-turn error can pass. It excludes points more than three turns from the median. Of 152,139 points, exclusions rose from 42 to 44 and from 36 to 42. Between consecutive scored points, steps larger than half a turn fell from 160 to 67 (−58.1%) and from 170 to 62 (−63.5%). No edge spans an exclusion.

The [preselected cuts](sensitivity.md) below use only edges eligible for both arms, 152,041 for [seed 1](../results/scores/audit1.json) and 152,043 for [seed 2](../results/scores/audit2.json). Each pair counts disappeared / newly introduced steps. Steps present in both arms cancel.

| Absolute step strictly above | Seed 1 | Seed 2 |
|---|---:|---:|
| 0.30 | 966 / 436 | 957 / 435 |
| 0.40 | 339 / 85 | 309 / 82 |
| 0.50 | 104 / 11 | 115 / 7 |
| 0.60 | 23 / 2 | 26 / 4 |
| 0.75 | 8 / 1 | 5 / 0 |
| 1.00 | 0 / 0 | 0 / 0 |

In seed 1, among common edges exceeding half a turn in either arm, the largest decrease was on 001024 at edge 754 (0.727 to 0.167 turn). The largest increase was on 001021 at edge 2615 (0.319 to 0.564). The [case generator](../spiral_refine/cases.py) shows the same CT and local trace for each arm.

![Two selected cases with CT. One step was removed, another introduced.](../figures/cases.png)

An **exploratory** [sampling check](../scripts/trace_checks.py) tried each of the eight possible starting offsets without changing either model. The gain stayed above 3.28 pp at all offsets in both seeds. Floating-point differences across builds produce small count changes even at offset zero.

Long, coherent deviations deserve separate attention. Count every point in a same-sign run whose absolute centred error stays at least ½ turn. At minimum length eight, affected points fell from 7,431 to 7,051 and from 7,316 to 7,110. At minimum length sixteen the counts **rose** from 3,576 to 3,786 and from 3,554 to 3,762. At a full turn and minimum length sixteen the two changes were 148 to 136 and 138 to 151. Fewer abrupt steps can coexist with a sustained drift. See [seed 1](../results/diagnostics/trace1.json) and [seed 2](../results/diagnostics/trace2.json).

## Held labels and patches

Among the 22 fibres, the seed-averaged miss rate improved for 13, tied for 3 and rose for 6. The worst increase was about 5 pp on fibre ending 000046. Pooled over all 3,522 points the correct fraction increased by 0.568 pp [−0.276, +1.385]. Neither weighting establishes an improvement. The [proximity check](../results/diagnostics/proximity.json) found no shared fibre identifiers or coincident points, even after rounding, between the 20,930 training and 3,522 held points. The counts within 8, 16 and 32 L2 voxels of a training point were 12, 76 and 458. Median nearest distance was 77.39 L2 voxels. In the [post hoc subset analysis](strength.md), pooled error on 2,960 held points outside labels 49 to 53 and over 32 L2 voxels from a training anchor changed by −0.68 pp [−1.63, +0.22].

The 597 machine patches supply 418,437 scored quads after erosion. A hit must satisfy the winding tolerance of 0.45 turn and the inverse distance tolerance of 6 L2 voxels. Satisfied counts rose from 313,579 to 344,131 and from 315,296 to 344,459. Individual counts decreased on 118 and 112 patches. Patch targets can change when the model changes. The separate check below penalises that explicitly.

The [prespecified half-strength field](../results/half/compared.json) gained 2.162 pp [1.734, 2.570] on the line metric and 4.463 pp [3.769, 5.237] on patches. Fibre error changed by −0.892 pp [−1.418, −0.370]. It also passed the local decision scripts. This secondary comparison suggests a possible trade-off between geometry and absolute labels. We retained the fixed primary field. Selecting strength on these outcomes would compromise the held assessment.

## Do other implementations agree?

A separate [Windows native CPU repeat](../results/windows/compared.json), using an installed wheel and the same frozen inputs, gave +3.336 pp on the 51 lines, +2.946 pp on the 28 reserved lines, +7.135 pp on patches and −0.666 pp on absolute fibre error. Both the [promotion](../results/windows/promotion.txt) and [S1](../results/windows/s1-decision.txt) decisions matched. These are repeated measurements of the same data. We keep the original Linux totals as the primary result.

1. **Published reference.** The native CPU reference differs from the original published totals by −1 and −3 quarter-turn hits, −1 and +1 jumps, −1 and −1 satisfied quads, and zero fibre misses. Small net counts can conceal offsetting differences. See `minus_published` in the reference files for [seed 1](../results/scores/seed1_reference.json) and [seed 2](../results/scores/seed2_reference.json).
2. **Original transform.** With the [Villa PyTorch transform](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/README.md) and this package’s metric code, the [paired result](../results/villa/compared.json) is +3.335 pp on lines and +7.137 pp on patches. The same local verdict follows.
3. **Original line and anchor functions.** An [adapter](../scripts/check_frozen.py) supplies the verified transform and remaps the input locations to the [frozen S1 code](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/eval/frozen_s1_scorer/s1_score.py). This gives 59.988% to 63.349% with 161 to 66 jumps for [seed 1](../results/diagnostics/frozen1.json), and 60.036% to 63.344% with 169 to 62 for [seed 2](../results/diagnostics/frozen2.json). The patch test is separate.
4. **Original packed patch scorer.** The [checker](../scripts/check_patches.py) uses Villa’s TIFXYZ loader, erosion, PyTorch transform and compiled C++ scorer. It supplies placeholders for unused dependencies, without editing the metric. Relative to item 2, only one baseline quad in seed 1 changes classification. The four arm totals and stricter patch thresholds are below.

| Packed metric | [Seed 1](../results/diagnostics/patches1.json) | [Seed 2](../results/diagnostics/patches2.json) |
|---|---:|---:|
| Satisfied quads | 313,578 → 344,140 | 315,295 → 344,462 |
| Patches passing 95% | 98 → 208 | 106 → 208 |
| Boundary test passing 90% | 146 → 241 | 140 → 246 |
| Changed target among 416,752 jointly defined quads | 22,673 | 21,790 |
| Refined hits retained on same target | 335,986 | 336,696 |
| Gain after discarding other refined hits | +5.355 pp | +5.115 pp |

For that last stress test, align angular branches at the seam, give no credit to a refined hit if either target is undefined or the assigned integer changes, and keep all reference hits and the full denominator. This deliberately favours FR20. The differences still favour refinement. These tests vary implementation and interpretation. All use the same observations.

## Distances and numerical checks

Two additional exploratory checks keep the target fixed and project radially in ideal coordinates at the model’s own azimuth and height. After inversion, measure Euclidean distance to the input point. This is a model-dependent projection distance. It need not be the shortest physical distance to the actual sheet.

- On the lines, the rounded FR20 median fixes the integer. The [change in mean distance](../results/diagnostics/physical.json) was −0.559 L2 voxel, or −5.36 µm [−6.26, −4.45]. The reserved subset averaged −0.482 voxel. Both fits improved on 50 lines and worsened on 001022. A wrong reference integer is still possible.
- For [absolute fibre labels](../results/diagnostics/absolute.json), the equal-fibre change was −0.139 L2 voxel, or −1.33 µm [−3.37, +1.14]. Pooling the 3,522 points instead gives −0.41 µm [−2.22, +1.88]. Thirteen fibres improved and nine worsened. Both maxima rose. The combined 0.45-turn and 6-voxel hit rate changed by +1.054 pp [−1.699, +3.615] with equal fibre weights. Pooled hits changed from [2,504 to 2,510](../results/diagnostics/absolute1.json) and [2,513 to 2,513](../results/diagnostics/absolute2.json). No point was rejected by the phase check and the aligned integers agreed. These data leave absolute accuracy unresolved.

The added warp was probed at 46,349 locations per fit. The minimum finite-difference Jacobian determinants were 0.486 and 0.484. Maximum per-axis round-trip error was 0.000489 L2 voxel or less. These numbers concern the additional warp alone. See the [method](method.md) for its mathematical limit and the [visual comparisons](inspect.md) for a local breakdown in window 10. No claim of recovered writing follows from these measurements.

## Geometry of the delivered meshes

The uniform-grid atlas can have crossings even when the additional warp is locally well behaved. On the 20,572,781 valid cells shared by the seed 1 control and the original corrected atlas, we found no triangle contacts in FR20 and 344 in the corrected export, implicating 120 cells. This is an adverse result for coarse, unscreened meshes. The [mesh checks](contacts.md) address this separate issue, including every compatible choice of the two cell diagonals. They led to a small mask change in v0.1.1 after the benchmark was frozen. The full-turn example, coefficients and scored observations have not changed.

## Baseline scope

The [dataset catalogue](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md) lists NTW as the later baseline, with track inputs switched off and no separately published checkpoints there. Its reported line scores are 59.86% and 59.78%, patch scores 75.64% and 75.89%, and absolute miss rates 17.51% and 17.15%. These are context only. The paired results apply to [FR20](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/README.md). Running a comparison against the actual NTW models and collecting independent labels outside the evaluation band would test the main outstanding uncertainties.
