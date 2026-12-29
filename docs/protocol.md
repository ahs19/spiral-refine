# Evaluation plan

**Frozen privately on 29 December 2026, before scoring the full correction.** We recorded the protocol internally. Both published FR20 reference scores were available throughout development. Nothing here limits the organisers’ discretion.

## Question

Can we refine a released PHerc0332 spiral fit without running its GPU training again, improve how closely traced lines follow one winding and reduce large jumps, while retaining absolute winding accuracy?

## Inputs and independence

Use the two released [FR20 checkpoints](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/) from scan 20251211183505. Apply the same fixed CPU method to each independently. The common inputs are the hand-placed axis, the M7 TTA skeleton database, sparse Lasagna normal and magnitude fields, and published **training** anchors. The solve does not load scored lines, held anchors or marked evaluation patches. The shell is for clipping exports. The figures use the public CT.

The reference fits themselves used other training data and their recipes were developed on public scores. This test measures *incremental* improvement over FR20. Coordinates in the analysis use L2 voxels, each 9.596 µm. TIFXYZ exports use full-resolution L0 coordinates unless stated otherwise.

## Selection and transfer check

1. Development used the 23 lines with mean L2 z from 2900 through 3540 and 104 non-evaluation graph patches. We considered sampling, graph losses, point weights, element sizes, gradient terms and motion settings. The remaining 28 lines were reserved for checking transfer of this correction. The project’s prior methods have seen scores on all 51.
2. The primary recipe is Settings() in spiral_refine/fit.py with 8-voxel grid spacing and the horizontal graph in tracks.py. The committed implementation was fixed before measuring the correction on the 28 lines or on the 597 frozen patches and 22 held fibres. Exploratory alternatives and ablations on the development subset are separate from the primary analysis. No per-seed or per-region parameter tuning.
3. Report all 51 lines and both subsets, by seed. The pre-existing test uses 51 traces concentrated on approximately turns 49 to 53. The subset split is by line. It does not separate every voxel or guarantee spatial independence.
4. For the CT comparison show all ten predetermined windows in gallery.PLAN. One pilot window was inspected during development. The plan covers central spiral z from 1510 to 7590 and turn coordinates from 12.37 to 53.37. It deliberately includes difficult regions. Image contrast, grid spacing and section location are held constant across arms. Image appearance is supporting evidence only.

## Metrics

- On each hand-traced line, keep every eighth point, unwrap the angle and subtract one median. Report the fractions of scored points with absolute winding error below 0.25 and 0.5. Points more than three turns out are off-model. Also give unconditional fractions with every off-model point counted as a miss. Measure jumps larger than half a turn between consecutive scored points, without crossing a gap. These are indicators of poor geometry. A trace with a constant whole-turn error can score perfectly.
- For the absolute test use the published held fibre records. An incorrect winding or a rejected point counts as a miss. Report the mean of the individual fibre rates and the pooled count. This test is sensitive to whole-turn errors that the centred line metric hides.
- For held patches keep the original 597 identities and frozen areas. Erode the masks one cell as in the scorer. A quad centre must be within 0.45 winding and within six L2 voxels after inverse mapping. Pool over the 418,437 scored quads. The patches are machine-generated and can share signals with the fit.
- Compare the CPU reference with the original published counts and report numerical differences. Compare refined and unrefined results using the same CPU code. Leave the model weights, labels, thresholds and denominators fixed.
- Apply the project’s [promotion test](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/eval/promote.py) to both paired seeds with 4,000 bootstrap draws. Draw the same ordered spatial blocks for both arms and seeds. Use 10 blocks of lines, a five-block sensitivity check, whole fibres and 10 blocks of patches sorted by bounding-box z. Include the earlier [S1 decision test](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/eval/frozen_s1_scorer/s1_decide.py) as a secondary check. A positive software verdict does not constitute adoption by the project or a prize decision.
- Report numerical reversibility and finite-difference Jacobians of the **additional warp**. A positive Jacobian does not certify sheet identity. Aggregate mesh area describes the fitted grid only. It cannot be interpreted as a quantity of recovered writing.
