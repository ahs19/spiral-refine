# What changes at half strength?

Full strength is the original primary result. Half strength is the [planned sensitivity test](sensitivity.md). It halves each signed velocity coefficient, rounding ties to even, before integrating the field. Vertex displacements need not halve exactly. The comparisons of sustained deviations, alternative centres, spatial subsets and mesh contacts below were added **after** the initial results. Neither field has been refitted.

## Which comparison matters?

| Change relative to FR20 | Half | Full |
|---|---:|---:|
| Within a quarter turn, 51 lines | +2.16 pp | +3.34 pp |
| Within a quarter turn, 28 reserved lines | +1.99 pp | +2.95 pp |
| Satisfied area on 597 machine patches | +4.46 pp | +7.14 pp |
| Absolute error, 22 fibres weighted equally | −0.89 pp [−1.42, −0.37] | −0.67 pp [−1.45, +0.16] |
| Jumps above half a turn, per 1,000 samples | −0.43 | −0.66 |

Sources include the [half](../results/half/compared.json) and [full](../results/scores/compared.json) comparisons. A positive change is favourable for the first three rows. Lower error and fewer jumps are favourable for the last two. Intervals are paired 90% percentiles. These correlated tests share the same scan and the same evaluation units.

**Does half beat full on held fibres?** The direct half-minus-full error difference is −0.292 and −0.161 percentage points (pp) by seed, averaging **−0.226 pp [−0.830, +0.352]**. This interval includes zero. A difference between the two intervals against FR20 cannot answer this question. The [direct comparison](../scripts/check_strength.py) resamples 22 whole fibre IDs with replacement 4,000 times, NumPy seed 0. Each draw retains the two fits and both strengths for each sampled fibre.

## What the jump count misses

For each line, sample every eighth raw point from index zero, unwrap azimuth and subtract the line's median winding. Flag a run of at least 16 consecutive samples with residuals of one sign and magnitude at least the cutoff. A sign change breaks the run. Include off-model samples. Count both **samples** in qualifying runs and **distinct runs**.

| All 51 lines, seed 1 / seed 2 | FR20 | Half | Full |
|---|---:|---:|---:|
| Samples at ≥0.5 turn | 3,576 / 3,554 | 3,131 / 3,184 | 3,786 / 3,762 |
| Runs at ≥0.5 turn | 149 / 148 | 128 / 126 | 148 / 144 |
| Samples at ≥1 turn | 148 / 138 | 134 / 141 | 136 / 151 |
| Runs at ≥1 turn | 5 / 5 | 4 / 6 | 5 / 6 |
| Samples at ≥0.5 turn, 28 reserved lines only | 1,946 / 1,929 | 1,736 / 1,769 | 2,131 / 2,008 |

Full strength reduces the number of half-turn runs yet increases the number of samples they contain. Half strength reduces both totals at this threshold. It still raises the full-turn sample count in seed 2. See the [complete summaries](../results/strength/paired.json).

### A local regression on trace 001051

This reserved trace had the largest increase in samples in long half-turn runs in both seeds. Its quarter-turn score improved and its one jump disappeared in both. We selected it for inspection **because it regressed**. It does not estimate the prevalence of failures.

![Two portions of trace 001051. Residuals exceed half a turn over two full-strength intervals. On the longer interval, radial projection error grows with strength.](../figures/strength.png)

These are both qualifying full-strength intervals for seed 1, with 25 extra samples on either side. Shading extends between the first and last flagged sample. Length sums the original 3D trace segments between those endpoints at 2.399 µm per L0 voxel. The lower panels use the [fixed-winding radial projection](../scripts/physical.py) at the same points. Each model projects to the same integer label at its own azimuth and height. The target is derived from FR20. This is neither a nearest-surface distance nor a human verdict on the correct layer.

| Seed | Interval length | FR20 mean distance | Half | Full |
|---|---:|---:|---:|---:|
| 1 | 1.945 mm | 157.9 µm | 155.5 µm | 153.2 µm |
| 1 | 5.006 mm | 105.8 µm | 116.2 µm | 126.3 µm |
| 2 | 1.875 mm | 158.7 µm | 158.9 µm | 159.2 µm |
| 2 | 4.937 mm | 107.9 µm | 117.8 µm | 127.4 µm |

With each fit centred separately, FR20 has zero flagged samples on this line. Half has 38 / 49 and full has 102 / 100, in two runs per seed for each corrected arm. The longest half-strength runs span 1.25 / 2.02 mm. Another reserved trace, 001016, goes from 39 / 41 samples to 43 / 44 at half and 104 / 106 at full strength. The underlying results include every line for [seed 1](../results/strength/diagnostics1.json) and [seed 2](../results/strength/diagnostics2.json).

### How much depends on the centre?

Repeat the half-turn test with a shared reference. Align each angular sample to the nearest branch of the unwrapped reference azimuth. Subtract either the original FR20 median or its nearest integer from every arm. The latter integer is 51 on every line in both seeds. The common-centre tests use float64 azimuth and radius after the transform. They leave the reference sample counts unchanged for the unrounded median.

| Samples across all lines, seed 1 / seed 2 | FR20 | Half | Full |
|---|---:|---:|---:|
| Shared FR20 median | 3,576 / 3,554 | 3,195 / 3,119 | 3,414 / 3,431 |
| Shared rounded FR20 median | 6,453 / 6,318 | 5,725 / 5,772 | 5,639 / 5,514 |

The aggregate full-strength change reverses sign compared with centring each fit separately. On 001051 the full-strength median itself shifts by +0.056 / +0.049 turns. With the shared unrounded median the flag count still rises from zero to 56 / 99. With the rounded centre it falls from 163 / 163 to 148 / 147. A centred deviation alerts a reader to inspect the CT. None of these thresholds establishes a switch to a particular adjacent layer.

## Is the absolute result confined to points near the fit?

The held fibre records span 39 distinct supplied `wind_a` labels from 6 to 62. They answer a different question from the 51 traces. We stratified the held points by the supplied label and 3D distance to the nearest of 20,930 training anchors. The 32 L2 cutoff is descriptive. Neither the local nor the coarse fit is isolated by that distance.

| Held subset | Points / fibres | FR20 errors by seed | Half | Full | Full minus FR20, pooled pp [90%] |
|---|---:|---:|---:|---:|---:|
| All | 3,522 / 22 | 498 / 488 | 463 / 466 | 472 / 474 | −0.57 [−1.38, +0.28] |
| Labels outside 49 to 53 | 3,414 / 21 | 491 / 480 | 459 / 460 | 467 / 467 | −0.54 [−1.37, +0.29] |
| More than 32 L2 from training | 3,064 / 22 | 419 / 408 | 386 / 386 | 391 / 393 | −0.70 [−1.63, +0.21] |
| Both conditions | 2,960 / 21 | 412 / 400 | 382 / 380 | 386 / 386 | −0.68 [−1.63, +0.22] |

Compute a pooled rate in each resample, drawing whole eligible fibres and keeping both seeds paired. These subsets overlap. The 108 points with labels 49 to 53 come from a single held fibre. We cannot infer a population effect from that stratum. Across all points the combined 0.45-turn and 6 L2 hit counts were 2,504 / 2,513 for FR20, 2,529 / 2,554 for half and 2,510 / 2,513 for full. The primary absolute measure remains the equal-fibre error.

## What to try on a mesh

If a coarse export develops contacts, inspect the CT, resample more finely where practical and [screen the exported mesh](contacts.md). On the same 20,582,450 FR20 cells, the counts of possible touching triangle pairs were 27, 28 and 388 at zero, half and full strength. Half introduces ten pairs while removing nine. A lower total does not make a mesh safe.

For an optional comparison with the full field, from an installed checkout run

```sh
python -m spiral_refine.strength runs/seed1.npz runs/half1.npz
python scripts/check_fields.py --seed 1 --full runs/seed1.npz --half runs/half1.npz
spiral-refine move --source fr20-mesh --level 0 --seed 1 --correction runs/half1.npz --out runs/moved-half
python scripts/contacts/mesh.py --source runs/moved-half --level 0 --report runs/half-check.json --screened runs/checked-half
```

Use the original matching FR20 mesh each time. Build the [checker](contacts.md#rebuild-and-verify) before the last command. The half field is derived from the full field once. The numerical check compares the field to the archived half-strength coefficient digest. This catches an accidental second halving even when the source checkpoint is correct.

## Reproduce the numbers

From the source root after installing the [demo dependencies](../requirements-demo.txt), run `python -m scripts.check_strength`. This checks the two stored diagnostic files against the archived score populations, replays the comparisons and verifies the summary. It uses no model or network. Rebuild the diagnostics with the native package, [score inputs](reproduce.md) and both unmodified full fields as follows.

```sh
for i in 1 2; do
  python scripts/strength_diagnostics.py --data data --seed "$i" --correction "runs/seed$i.npz" --out runs/strength
done
python -m scripts.check_strength --diagnostics runs/strength --out runs/strength/paired.json
python scripts/plot_strength.py --diagnostics runs/strength --out runs/strength/strength.png
```

Use the figures extra for the plot. The fresh diagnostic files record both input digests. The direct half-versus-full comparison and exact block resampling use the original score files. The trace and fibre subset analyses use the new projections. For an independent count check compare each line with [trace_checks.py](../scripts/trace_checks.py) for the same seed and strength. Cross-build floating-point differences near cutoffs can change individual classifications. No result here is an independent scroll or a blind test.
