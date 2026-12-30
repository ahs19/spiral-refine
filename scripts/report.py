"""Recreate the technical note from the versioned results and comparison plates.

Use "python scripts/report.py --out runs/Spiral-Refine.pdf" in a checkout.
Tables reference the two frozen fits. This script is a publication layout,
not a general report generator for a different experiment.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from textwrap import dedent

import matplotlib
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

REPO = "https://github.com/ahs19/spiral-refine"
TAG = REPO + "/releases/tag/v0.1.2"
ROOT = "https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/"
PRIOR = "https://scrollprize.org/2026_open_problems"
VILLA = "https://github.com/ScrollPrize/villa/tree/0bddf2757ea1e97572e86d06d448d8e4a7e207b3/spiral-fitting"
CC = "https://creativecommons.org/licenses/by-nc/4.0/"
INK = "#142f35"
SUB = "#40575b"
GREEN = "#076756"
GOLD = "#884008"
PALE = "#e9f3ef"
RULE = "#c7d5d0"
W, H = A4
L = 39
R = W - L
D = R - L


def read(path):
    return json.loads((Path("results") / path).read_text(encoding="utf8"))


class Note:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        for name, f in (
            ("Body", "DejaVuSans"),
            ("Strong", "DejaVuSans-Bold"),
            ("Feature", "DejaVuSerif"),
            ("Code", "DejaVuSansMono"),
        ):
            pdfmetrics.registerFont(
                TTFont(
                    name, str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / (f + ".ttf"))
                )
            )
        self.pdf = Canvas(str(path), pagesize=A4, pageCompression=1, invariant=True)
        self.pdf.setTitle("Spiral Refine | A CPU correction for PHerc0332")
        self.pdf.setAuthor("Spiral Refine contributors")
        self.pdf.setSubject(
            "Paired measurements on two released FR20 fits of Herculaneum papyrus PHerc0332"
        )
        self.n = 0
        self.y = 0

    def line(self, x, y, s, size=10, font="Body", c=INK, align="left", href=None):
        length = pdfmetrics.stringWidth(s, font, size)
        left = x - length if align == "right" else x
        if left < L - 1 or left + length > R + 1:
            raise ValueError(f"Outside page {self.n} at {x}/{y} {s}")
        self.pdf.setFillColor(HexColor(c))
        self.pdf.setFont(font, size)
        self.pdf.drawString(left, H - y - size, s)
        if href:
            self.pdf.linkURL(
                href, (left, H - y - size - 3, left + length, H - y + 1), relative=0, thickness=0
            )

    def rule(self, y, x1=L, x2=R, colour=RULE):
        self.pdf.setStrokeColor(HexColor(colour))
        self.pdf.setLineWidth(0.65)
        self.pdf.line(x1, H - y, x2, H - y)

    def fill(self, x, y, w, h, c):
        self.pdf.setFillColor(HexColor(c))
        self.pdf.rect(x, H - y - h, w, h, fill=1, stroke=0)

    def start(self, section, heading, subtitle=None):
        self.n += 1
        p = f"p{self.n}"
        self.pdf.bookmarkPage(p)
        self.pdf.addOutlineEntry(heading, p)
        self.line(L, 22, "SPIRAL REFINE    /    PHerc0332", 8, "Strong", GREEN, href=REPO)
        self.line(R, 22, section.upper(), 8, "Strong", SUB, "right")
        self.rule(40)
        self.line(L, 53, heading, 25 if self.n == 1 else 21.5, "Feature")
        self.y = 91 if self.n == 1 else 88
        if subtitle:
            self.para(subtitle, size=11.2, leading=15.7, c=SUB, space=12)

    def finish(self):
        print(f"Page {self.n} body ends at {self.y:.1f}")
        if self.y > 797:
            print("CHECK HEIGHT", self.n)
        self.rule(802)
        self.line(
            L,
            810,
            "Technical note   /   v0.1.2, revision 2   /   29 December 2026",
            8,
            "Body",
            SUB,
        )
        self.line(R - 48, 810, "Code and data", 8, "Strong", GREEN, "right", TAG)
        self.line(R, 810, f"{self.n:02d} / 10", 8, "Strong", INK, "right")
        self.pdf.showPage()

    def para(self, s, size=10, leading=14.25, c=INK, space=10, x=L, w=D, font="Body"):
        for ln in simpleSplit(" ".join(s.split()), font, size, w):
            self.line(x, self.y, ln, size, font, c)
            self.y += leading
        self.y += space

    def head(self, s):
        self.y += 3
        self.line(L, self.y, s, 13, "Strong")
        self.y += 22

    def caption(self, s):
        self.para(s, size=8.75, leading=12.25, c=SUB, space=11)

    def box(self, s, warn=False):
        lines = simpleSplit(s, "Body", 10, D - 26)
        h = len(lines) * 14 + 17
        self.fill(L, self.y, D, h, "#fbefe5" if warn else PALE)
        self.fill(L, self.y, 3, h, GOLD if warn else GREEN)
        self.y += 7
        self.para(s, size=10, leading=14, x=L + 13, w=D - 26, space=10, c=GOLD if warn else INK)
        self.y += 11

    def links(self, rows):
        x = L
        for title, url in rows:
            self.line(x, self.y, title, 9.25, "Strong", GREEN, href=url)
            x += pdfmetrics.stringWidth(title, "Strong", 9.25) + 21
        self.y += 22

    def table(self, headers, rows, widths, *, size=9.05, step=22):
        widths = tuple(D * n / sum(widths) for n in widths)
        self.fill(L, self.y, D, step, PALE)
        for i, row in enumerate((headers, *rows)):
            x = L
            for j, (cell, w) in enumerate(zip(row, widths, strict=True)):
                font = "Strong" if not i else "Body"
                if pdfmetrics.stringWidth(cell, font, size) > w - 10:
                    print("CHECK CELL", self.n, cell)
                self.line(
                    x + 5 if j == 0 else x + w - 5,
                    self.y + (step - size) / 2 - 1,
                    cell,
                    size,
                    font,
                    GREEN if not i else INK,
                    "left" if j == 0 else "right",
                )
                x += w
            self.y += step
            self.rule(self.y)
        self.y += 9

    def plot(self, name, w=D):
        with Image.open(Path("figures") / name) as img:
            h = w * img.height / img.width
            f = io.BytesIO()
            img.convert("RGB").save(f, "PNG")
            self.pdf.drawImage(
                ImageReader(f), L + (D - w) * 0.5, H - self.y - h, width=w, height=h
            )
        self.y += h + 8

    def crop(self, num, *, surface=True, slice_=True):
        with Image.open(f"figures/region-{num:02d}.webp") as im:
            w = (D - 10) / 2
            for j, (txt, col) in enumerate((("Published FR20", GOLD), ("Spiral Refine", GREEN))):
                self.line(L + j * (w + 10), self.y, txt, 9.6, "Strong", col)
            self.y += 17
            for enabled, y, h in ((surface, 273, 516), (slice_, 852, 332)):
                if not enabled:
                    continue
                for j, x in enumerate((61, 911)):
                    pic = im.crop((x, y, x + 828, y + h)).convert("RGB")
                    f = io.BytesIO()
                    pic.save(f, "PNG")
                    self.pdf.drawImage(
                        ImageReader(f),
                        L + j * (w + 10),
                        H - self.y - w * h / 828,
                        width=w,
                        height=w * h / 828,
                    )
                self.y += w * h / 828 + 5
        self.y += 1

    def commands(self, s):
        lines = dedent(s).strip().splitlines()
        self.fill(L, self.y, D, len(lines) * 13 + 17, "#edf1f1")
        self.y += 7
        for ln in lines:
            self.line(L + 10, self.y, ln, 8.55, "Code", INK)
            self.y += 13
        self.y += 19


def report(path):
    n = Note(path)
    c = read("scores/compared.json")
    models = [
        read(f"scores/seed{i}_{arm}.json") for i in (1, 2) for arm in ("reference", "refined")
    ]
    a, b, u, v = models
    if not (3.3369 < c["f025"]["mean"] < 3.3371 and len(a["lines"]["per_line"]) == 51):
        raise ValueError("Use the versioned results for this note")

    def pair(m, o, f):
        return f(m) + " → " + f(o)

    def pc(x):
        return f"{100 * x:.2f}%"

    def interval(item):
        return f"{item['mean']:+.2f}  [{item['ci90'][0]:+.2f}, {item['ci90'][1]:+.2f}]"

    n.start(
        "01   /   Overview",
        "Spiral Refine",
        "A CPU correction for the virtual unrolling of Herculaneum papyrus PHerc0332",
    )
    n.para(
        "A fitted surface can slip from one layer of papyrus to the next. Spiral Refine uses existing fibre tracks and local sheet orientation to move two published FR20 fits closer to traced lines. It preserves the fitted weights and supports both scan-to-spiral mapping and surface export."
    )
    n.crop(6)
    n.caption(
        "Figure 1. Region 06, turn 36.120, spiral z 4550, scan z 4545. Each column shows the sampled surface above its intersection with the same rotated XY slice. This window had the largest increase in mean sampled intensity among ten fixed regions. Brightness alone cannot verify a winding. See page 6 for a failure."
    )

    def mrow(label, f, item):
        return [label, pair(a, b, f), pair(u, v, f), interval(item)]

    n.table(
        ["Test", "Seed 1", "Seed 2", "Change in points [90%]"],
        [
            mrow("Within ¼ turn", lambda m: pc(m["lines"]["all"]["f025"]), c["f025"]),
            mrow("Held patch area", lambda m: pc(m["patches"]["fraction"]), c["held_patches"]),
            mrow("Held fibre error", lambda m: pc(m["fibres"]["equal_fibre_off"]), c["held_off"]),
        ],
        [106, 123, 123, 165],
        size=9.1,
    )
    n.para(
        "The gain on the 28 lines reserved during development was 2.95 percentage points. The number of abrupt steps above half a turn fell from 160 to 67 and from 170 to 62. Applying the published decision scripts locally returned PROMOTE through the geometry route. These local results do not imply adoption by the organisers."
    )
    n.box(
        "The evidence supports improved local geometry. The 22 held fibres do not establish better absolute winding accuracy. No text was recovered or evaluated."
    )
    n.links(
        [
            ("Source and results", REPO),
            ("Download the release", TAG),
            ("Inspection guide", REPO + "/blob/v0.1.2/docs/inspect.md"),
        ]
    )
    n.finish()

    n.start(
        "02   /   Method",
        "From fibre tracks to a movable mesh",
        "The correction estimates a spatial displacement that is compatible with a fixed spiral fit. It needs no additional manual annotation or GPU retraining.",
    )
    n.head("1   Lift the tracks to winding coordinates")
    n.para(
        "The FR20 map F sends a measured point to ideal spiral coordinates. Write t for azimuth in turns, r for radius and d for pitch. An ideal sheet obeys r/d − t = k. The integer k changes across the angular cut. Align each local phase to the measured angle around the hand-placed axis before comparing neighbouring samples."
    )
    n.para(
        "Split horizontal M7 skeletons into sections of up to 180 vertices. Connect continuations, plausible same-sheet neighbours and nearby layers. Edges vote for relative winding offsets. Five reweighted graph solves reduce the influence of inconsistent edges, with a soft preference for integer levels. The published input yields 527,561 nodes, 2,883,667 links and 16,527,407 sampled marks."
    )
    n.head("2   Fit a smooth scalar field")
    n.para(
        "Fit a trilinear field H on an eight-voxel grid. Track votes constrain its values. Local Lasagna normals constrain the tangent gradient, and the spacing field constrains the normal gradient. A screened smoothness penalty keeps H near the reference height B where evidence is weak. Absolute training anchors help fix the winding origin. The solve never reads the scored lines, held fibres or frozen evaluation patches."
    )
    n.para(
        "Ten overlapping slabs use a 27-point stencil and a multigrid-preconditioned conjugate gradient solve. The runs needed four or five iterations per slab. The largest recorded relative residual was 0.000171, below the target of 0.00018. Slabs blend over 24 cells."
    )
    n.head("3   Apply the field in the correct direction")
    n.para(
        "Convert H − B to motion along a blend of their gradients. Taper the boundary, prefilter and quantise cubic B-spline coefficients to 1/16 of an L2 voxel. An implicit midpoint integrator takes six steps to give a forward warp W. For a measured point apply W before F. For an existing fitted mesh apply the inverse warp once."
    )
    n.box(
        "For a measured point p, use F(W(p)). For an original FR20 mesh vertex v, use W⁻¹(v). For a new ideal location s, use W⁻¹(F⁻¹(s))."
    )
    n.para(
        "The bounded spline gives a midpoint contraction factor at most ½ per step. Reversing the sign inverts the step in exact arithmetic. At 46,349 numerical probes per seed the smallest estimated warp Jacobian determinant was 0.484. The largest warp round-trip component error was below 0.0005 L2 voxel. These guarantees concern the added warp alone."
    )
    n.caption(
        "L2 is the fitting grid at 9.596 µm per voxel. Full-resolution L0 meshes have four times the coordinates. Axis order is XYZ for the correction and ZYX for the Villa transform."
    )
    n.links(
        [
            ("Equations and weights", REPO + "/blob/v0.1.2/docs/method.md"),
            ("Solver", REPO + "/blob/v0.1.2/spiral_refine/fit.py"),
            ("Warp", REPO + "/blob/v0.1.2/native/warp.h"),
        ]
    )
    n.finish()

    n.start(
        "03   /   Evaluation",
        "How closely do the fits follow the traces?",
        "Two FR20 checkpoints and one fixed correction recipe on a single public scan.",
    )
    n.plot("effects.png")
    n.caption(
        "Figure 2. A positive change favours the correction except for fibre error. The shaded band selects lines by mean height. Trace 001022 lost 3.43 and 2.71 points. The two seeds share evidence and evaluation units."
    )
    n.head("What the paired scores measure")
    n.para(
        "For each of 51 hand-traced lines, keep every eighth point, unwrap the mapped azimuth and subtract one line median. Of 152,139 points, count those with absolute centred error below a quarter turn. The main score excludes errors above three turns. Counting those as misses instead gives a gain of 3.33 percentage points."
    )
    n.para(
        "The patch test snaps each connected region to a winding. A quad passes if its centre is within 0.45 turn and projects back within six L2 voxels. We pool 418,437 equal-area quads from 597 machine-grown patches. They may share image evidence with the fit. On 22 held human fibres, use the labelled winding directly and weight fibres equally."
    )
    n.head("How much independence is there?")
    n.para(
        "We selected settings on 23 lines with mean z from 2900 to 3540 and 104 other patches. Both reference scores were known. Of the 28 reserved lines, 27 improved for seed 1 and 26 for seed 2. Five enter the full height range of the development traces. Excluding all five in a post hoc check left a gain of 3.02 points [2.02, 3.84] on 23 lines."
    )
    n.para(
        "Paired 90% intervals resample ten height blocks for lines or patches, five for reserved subsets and whole fibres for the absolute test. Keeping the two reserved height ranges separate gave [1.91, 3.98] points over all 3,125 five-block draws. These checks concern one scan."
    )
    n.links(
        [
            ("Frozen evaluation plan", REPO + "/blob/v0.1.2/docs/protocol.md"),
            ("Paired counts", REPO + "/tree/v0.1.2/results/scores"),
            ("Offline replay", REPO + "/blob/v0.1.2/scripts/replay.py"),
            ("Height checks", REPO + "/blob/v0.1.2/docs/results.md"),
        ]
    )
    n.finish()

    n.start("04   /   CT comparison", "A full turn and its XY cross-section")
    n.plot("turn.webp", w=487)
    n.plot("xy-turn.webp", w=486)
    n.caption(
        "Figure 3. The upper pair samples an identical 6,209 × 1,537 ideal grid. The lower pair intersects those surfaces with the plane at scan z 3180. All columns crossed exactly once. The refined path is 64.01 mm long. The median separation at matched columns is 10.1 µm. These are model intersections, without manual layer assignments."
    )
    n.links(
        [
            ("Inspect the 12 local sections", REPO + "/blob/v0.1.2/docs/inspect.md"),
            (
                "Download the interactive viewer",
                REPO + "/releases/download/v0.1.1/PHerc0332-compare.html",
            ),
        ]
    )
    n.finish()

    n.start(
        "05   /   Robustness checks",
        "Does the gain survive a different test?",
        "The primary scores use the same native CPU code for both fits. These additional checks keep both corrections fixed. They use the same observations.",
    )
    n.head("Rerun with Villa")
    n.para(
        "We rebuilt the original PyTorch transforms from ten verified checkpoint arrays, supplied the original and corrected transforms to the frozen line and anchor functions, and ran Villa’s packed C++ patch evaluator with its strict defaults. Individual threshold decisions differ slightly by implementation. The frozen functions reproduced the same direction and scale of the effect."
    )
    checks = []
    diagnostics = [read(f"diagnostics/patches{i}.json") for i in [1, 2]]
    for i, patch in enumerate(diagnostics, 1):
        freeze = read(f"diagnostics/frozen{i}.json")
        for key, tag in [("reference", "FR20"), ("refined", "Refined")]:
            t = freeze[key]["lines"]
            checks.append(
                [
                    f"{i}   /   {tag}",
                    pc(t["f025"]),
                    str(sum(row["jumps"] for row in t["per_line"])),
                    pc(patch[key]["fraction"]),
                    str(patch[key]["passed_95pct"]),
                    pc(freeze[key]["fibres"]["equal_fiber_off_rate"]),
                ]
            )
    n.table(
        ["Seed and fit", "¼ turn", "Jumps", "Area", "≥95%", "Fibre error"],
        checks,
        [110, 75, 68, 83, 72, 104],
        size=9.25,
    )
    n.caption(
        "The ≥95% column counts patches whose passing area reaches Villa’s strict threshold. The other area column pools all quads. The official decision scripts were executed locally on the packaged counts, separately from these checks."
    )
    n.head("Penalise a change of target")
    d1, d2 = [d["sensitivity"] for d in diagnostics]
    n.para(
        f"The patch evaluator can select a different target after refinement. Allowing for the angular seam, the target changed on {d1['changed_after_seam_alignment']:,} and {d2['changed_after_seam_alignment']:,} quads. Scoring every refined hit with an undefined or changed target as a miss leaves gains of {d1['penalised_change_pp']:.2f} and {d2['penalised_change_pp']:.2f} points. This conservative check cannot certify the original target."
    )
    n.head("Measure distance in scan coordinates")
    n.para(
        "Fix each line’s integer label at its rounded FR20 median. Preserve each model’s own azimuth and z, set the ideal radius to that winding and invert. The distance from the trace to this projection decreased on 50 of 51 lines per seed. The mean change was −5.36 µm, with a paired 90% interval of −6.26 to −4.45 µm. The point moves along an ideal radius, so the distance depends on the model. It need not be the shortest distance to a physical sheet."
    )
    n.para(
        "On held fibres the distance change was −1.33 µm [−3.37, +1.14] with equal fibre weights and −0.41 µm [−2.22, +1.88] pooling all 3,522 points. Both maxima rose. Hits within 0.45 turn and 6 L2 voxels gained 1.05 points [−1.70, +3.61] with equal weights. Pooled counts were 2,504 → 2,510 and 2,513 → 2,513. Absolute accuracy remains unresolved."
    )
    n.box(
        "All eight sampling offsets at full strength gave at least +3.28 points on the quarter-turn test. At the standard offset, half strength gave +2.16 points on lines and +4.46 on patches. These checks are correlated."
    )
    n.finish()

    n.start("06   /   Limitations", "Where the method fails")
    n.plot("cases.png", w=421)
    n.caption(
        "Figure 4. Seed 1 extremes selected by the largest drop and rise among steps above half a turn in either arm. Across common scored edges the correction removed 104 such jumps but introduced 11. Seed 2 removed 115 and introduced seven. Off-model points rose from 42 to 44 and from 36 to 42."
    )
    n.crop(10)
    n.caption(
        "Figure 5. Region 10, turn 12.370, spiral z 7590. Both curves enter an ambiguous gap. Cells with opposing triangle normals rose from 22 to 86. Mean three-sample CT intensity fell from 91.1 to 77.7. This window is unsafe for drawing conclusions about sheet continuity."
    )
    n.finish()

    n.start(
        "07   /   Risks and scope",
        "Fewer jumps can hide longer errors",
        "A model can leave the right sheet gradually. An edge count alone cannot distinguish long drift from a correct continuation.",
    )
    n.head("How often do large residuals persist?")
    n.para(
        "On the published sampling phase, count points in uninterrupted runs of at least the indicated length. The median-centred residual must have the same sign and magnitude at least the cutoff. Off-model points count as large deviations. Each cell counts points out of 152,139, before and after refinement."
    )
    t = [read(f"diagnostics/trace{i}.json") for i in (1, 2)]
    rows = []
    for cut in ["0.5", "1.0"]:
        for length in ["4", "8", "16"]:
            data = [s["sustained"][cut][length]["points"] for s in t]
            rows.append([f"{cut} turn", f"≥ {length}", *[f"{x:,} → {y:,}" for x, y in data]])
    n.table(
        ["Cutoff", "Length", "Seed 1   /   points", "Seed 2   /   points"],
        rows,
        [100, 80, 168, 168],
        step=21,
    )
    n.box(
        "At eight points both cutoffs favour the correction. At sixteen points the half-turn tail grows in both seeds. More points also fall in long full-turn runs for seed 2. Long, coherent errors remain a practical risk.",
        warn=True,
    )
    n.head("Where the evidence stops")
    n.para(
        "All 51 traces have rounded FR20 median label 51 in both seeds. A whole-turn offset disappears on centring. The 597 machine patches may share CT evidence with the tracks. The catalogue distinguishes the evaluation patches from a separate set grown from the 0.3 tracks. Held fibres share no IDs or exact coordinates with training anchors, but 12, 76 and 458 held points fall within 8, 16 and 32 L2 voxels of a training point."
    )
    n.para(
        "The ten CT windows were fixed before scoring the full corrections. Region 04 was a development pilot. The continuous strip was added later around the same height. Its intensity rose from 93.0 to 96.0 on average. Contrast and brightness depend on density and sampling. The figures are evidence for inspection only."
    )
    n.head("Which baseline?")
    n.para(
        "The public catalogue lists NTW as the current baseline. We compare with FR20, the newest fit there with downloadable checkpoints. We did not run NTW, test another scroll or evaluate ink recognition. On 2,960 held points with labels outside 49 to 53 and over 32 L2 voxels from training anchors, pooled error changed by −0.68 points [−1.63, +0.22]. This exploratory subset does not establish transfer."
    )
    n.links(
        [
            ("FR20 release notes", ROOT + "fr20/README.md"),
            ("All diagnostics", REPO + "/tree/v0.1.2/results/diagnostics"),
        ]
    )
    n.finish()

    n.start(
        "08   /   Correction strength",
        "A local error despite a better score",
        "We divided the velocity coefficients by two before integration, rounding ties to even. Full strength remains the primary test. These comparisons are exploratory.",
    )
    n.plot("strength.png", w=499)
    n.caption(
        "Figure 6. Trace 001051 had the largest increase in flagged samples in both seeds. Shading shows both full-strength runs in seed 1. Each spans at least 16 consecutive samples at or below −0.5 turn. The lower panels measure distance to the fixed model winding from page 5. The columns show separate stretches of the trace."
    )
    n.para(
        "The quarter-turn score improved and one jump disappeared in each seed. In seed 1, mean projection error fell from 158 to 153 µm over the shorter interval but rose from 106 to 126 µm over the longer one. Half strength gave 116 µm there. Neither model identifies the physical sheet with certainty."
    )
    n.head("How much depends on centring?")
    summary = read("strength/paired.json")
    tests = summary["sustained"]["all"]

    def row(label, key, measure="points"):
        def pair_for(arm):
            return " / ".join(f"{i:,}" for i in tests[key][arm][measure])

        return [label, *[pair_for(arm) for arm in ("reference", "half", "full")]]

    n.table(
        ["All 51 lines    /    seed 1 / seed 2", "FR20", "Half", "Full"],
        [
            row("Own median, samples", "0.5"),
            row("Own median, runs", "0.5", "runs"),
            row("Fixed FR20 median, samples", "common_median"),
            row("Rounded FR20 median, samples", "common_integer"),
        ],
        (39, 21, 20, 20),
        step=19.7,
    )
    n.para(
        "Changing the centre reverses the aggregate comparison. With a shared FR20 median, the flagged count on 001051 still rose from zero to 56 and 99. Treat runs as a warning for inspection. A long deviation alone cannot establish a sheet switch.",
    )
    n.box(
        "Equal-weight held fibre error changed by −0.89 points at half strength and −0.67 at full strength. Their direct paired difference was −0.23 [−0.83, +0.35] points. The 22 fibres do not settle which strength is better.",
    )
    n.links(
        [
            ("Definitions and failure cases", REPO + "/blob/v0.1.2/docs/strength.md"),
            ("Per-line data", REPO + "/tree/v0.1.2/results/strength"),
            ("Paired replay", REPO + "/blob/v0.1.2/scripts/check_strength.py"),
        ]
    )
    n.finish()

    n.start(
        "09   /   Mesh integrity",
        "Where adjacent windings cross",
        "Before masking, the correction introduced crossings on a coarse grid. On 20,572,781 shared cells we found 344 triangle-pair contacts in the corrected mesh and none in FR20.",
    )
    n.plot("contacts.png")
    n.caption(
        "Figure 7. A and B show the same plane and scale. C enlarges the crossing between nominal windings 801 columns apart. We selected the longest intersection among 106 transverse pairs on the standard diagonal over 64 columns apart. D counts implicated cells across both diagonals."
    )
    n.head("Test the whole surface")
    n.para(
        "Test the 19 tiles as one grid with both diagonals allowed. Each row uses its own valid cells. The test allows normal shared edges and corners."
    )
    n.table(
        ("Mesh", "Valid cells", "Separate¹", "Shared²", "Affected cells"),
        [
            ("Full turn, each fit", "595,968", "0", "0", "0"),
            ("FR20 control", "20,582,450", "27", "0", "9"),
            ("Atlas v0.1.0", "20,595,313", "363", "62", "139"),
            ("Atlas v0.1.1", "20,594,713", "0", "0", "0"),
        ],
        (30, 19, 15, 14, 22),
    )
    n.caption(
        "¹ Contact between triangles without a common vertex. ² Overlap beyond a shared corner or edge. These count possible triangle pairs. Multiple pairs can occupy one location."
    )
    n.para(
        "Masking both sides removed 355 vertices and 600 cells (0.003%) without moving any vertex. Keep the gaps. A mesh with no crossings can still follow the wrong sheet."
    )
    n.para(
        "Of the 425 pairs, 306 were distant and 119 local. At step four, 1 of 66 distant and 4 of 37 local cell pairs still touched. None did at steps 2, 1 or 0.5. We retested selected sites only. On a fixed coarse FR20 grid of 20,582,450 cells, contacts numbered 27 before motion, 28 at half strength and 388 at full strength.",
        size=9.5,
        leading=13.5,
        space=9,
    )
    n.links(
        [
            ("Local CT example", REPO + "/tree/v0.1.2/examples/crossing"),
            ("Method and control", REPO + "/blob/v0.1.2/docs/contacts.md"),
            ("Archived pair lists", REPO + "/tree/v0.1.2/results/contacts"),
            ("Screened atlas", REPO + "/releases/download/v0.1.1/PHerc0332-atlas.zip"),
        ]
    )
    n.finish()

    n.start(
        "10   /   Reproduction",
        "Try the correction on a real mesh",
        "The bundled TIFXYZ example runs on CPU without a scan download or compiler. The second example uses the full package and a C++17 mesh checker.",
    )
    n.head("Verify the numerical evidence")
    n.para(
        "From v0.1.2, use a fresh Python 3.10+ environment. Only installation needs the network for this example."
    )
    n.commands("""
       python scripts/replay.py
       python -m pip install -r requirements-demo.txt
       python scripts/intervals.py
       python -m scripts.check_strength
       python -m spiral_refine.demo --out runs/example
    """)
    n.para(
        "The demo checks the round trip and direct export at all 20,453 vertices. Use this crop only here."
    )
    n.head("Apply a complete field")
    n.para(
        "Use the installation guide. The POSIX example moves an original FR20 seed 1 mesh once. Use L0 coordinates and re-render textures. Keep manual CT tracings fixed."
    )
    n.commands("""
       spiral-refine coefficients --seed 1 --out runs
       spiral-refine move --source fr20-mesh --level 0 --seed 1 \\
         --correction runs/seed1.npz --out runs/moved
       g++ -std=c++17 -O3 -DNDEBUG scripts/contacts/contacts.cpp -o runs/contacts
       python scripts/contacts/mesh.py --source runs/moved --level 0 --exe runs/contacts \\
         --report runs/contacts.json --screened runs/checked
    """)
    n.box(
        "Move and export leave crossings unchecked. The final command tests one grid, masks both sides of each contact and checks the saved copy. Preserve holes. Check tiled atlases together. Inspect the matching CT even after a clean mesh test.",
        warn=True,
    )
    n.head("Sources and reuse")
    n.para(
        "G. Angelotti, S. Parsons, S. Johnson, E. R. Dal Prà, J. Rudolph, P. Tafforeau, A. Mirone, P. Henderson, H. Schilling, F. McDonald, D. Josey, Y. Nader, C. S. Parker and W. B. Seales. Vesuvius Challenge - CT Scans of Herculaneum Papyri. Vesuvius Challenge. PHerc0332, scan 20251211183505.",
        size=9.2,
        leading=12.5,
        space=8,
    )
    n.para(
        "The CT, annotations and derivatives credit Vesuvius Challenge, Scroll Prize, Inc. and contributors (CC BY-NC 4.0). We corrected, sampled and annotated surfaces. Software is MIT with Villa attribution. OpenAI Codex assisted development, analysis and writing. Antigravity Neon reviewed v0.1.1.",
        size=9.2,
        leading=12.5,
        space=8,
    )
    n.para(
        "P. Henderson (2025), Virtually Unrolling the Herculaneum Papyri by Diffeomorphic Spiral Fitting, arXiv 2512.04927. N. Bell et al. (2023), PyAMG, JOSS 8, 5495. P. Virtanen et al. (2020), SciPy 1.0, Nature Methods 17, 261–272.",
        size=9.2,
        leading=12.5,
        space=8,
    )
    n.links(
        [
            ("Spiral fitting", "https://arxiv.org/abs/2512.04927"),
            ("PyAMG", "https://doi.org/10.21105/joss.05495"),
            ("SciPy", "https://doi.org/10.1038/s41592-019-0686-2"),
            ("Mesh checks", REPO + "/blob/v0.1.2/docs/contacts.md"),
        ]
    )
    n.links(
        [
            ("Open problem", PRIOR),
            ("Data catalogue", ROOT + "README.md"),
            ("Villa source", VILLA),
            ("Data licence", CC),
        ]
    )
    n.links(
        [
            ("Full reproduction guide", REPO + "/blob/v0.1.2/docs/reproduce.md"),
            ("Attribution", REPO + "/blob/v0.1.2/DATA-LICENSE.md"),
            ("Dataset citation", "https://scrollprize.org/data#how-to-cite"),
            ("Versioned release", TAG),
        ]
    )
    n.finish()
    n.pdf.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/Spiral-Refine.pdf"))
    report(p.parse_args().out)
