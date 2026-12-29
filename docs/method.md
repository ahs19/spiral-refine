# How the correction works

A spiral fit gives a continuous map from a scan to an ideal rolled sheet. Near a fold the estimated position can drift across the gap to the next winding. Local tracks contain information about that drift, but individual tracks can also end, split, jump or pass through an angular seam.

This method takes two steps. It estimates compatible winding numbers on the track graph. It then asks how far measured positions would have to move for the existing fit to agree better with those numbers and the local sheet orientation. The result is a reversible change of scan coordinates. No FR20 weight is edited.

## What is new here?

The underlying spiral representation and smooth deformation follow Paul Henderson, [*Virtually Unrolling the Herculaneum Papyri by Diffeomorphic Spiral Fitting*](https://arxiv.org/abs/2512.04927) and the [Villa implementation](https://github.com/ScrollPrize/villa/tree/0bddf2757ea1e97572e86d06d448d8e4a7e207b3/spiral-fitting). The [FR20 team](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/README.md) supplied the two fits, and the [published benchmark](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md) defines the principal tests.

Our contribution is a separate CPU solve on top of a fixed checkpoint. We combine winding constraints along and between track segments, interpolate the residual with local orientation and spacing constraints, and convert it into a compact correction usable directly on a fitted mesh. This targets the [open problem of exploiting additional priors in the global spiral fit](https://scrollprize.org/2026_open_problems). The method consumes existing inputs. It produces a corrected mapping and surface, with no new fibre or winding-annotation model.

## Frames

Let $F$ be the frozen FR20 map from measured XYZ to ideal spiral ZYX, $r$ the radius in the ideal XY plane and $d$ the fitted radial pitch. All spatial units in the solve are L2 voxels. Let $t$ be the ideal azimuth in turns, reduced to $[0,1)$. An ideal winding satisfies $r/d-t=k$ for an integer $k$. The integer changes by one across the angular cut.

For a scan point with angle $\phi$ around the interpolated umbilicus, use $a=1/2-\phi/(2\pi)$, following the ACW convention of PHerc0332. Let

$$q=r/d-t+\operatorname{round}(t-a),\qquad H_0=q+a.$$

Adding a whole turn to the local branch of $a$ subtracts it from $q$. This leaves $H_0$ unchanged. The nearest-branch choice assumes that the mapped and physical azimuths stay within half a turn of the chosen branch. This can break down near the axis or severe crushes. The spatial field is auxiliary. The final model uses $F$ in both directions.

## From tracks to constraints

[tracks.py](../spiral_refine/tracks.py) and [links.cpp](../native/links.cpp) use the horizontal traces in the M7 TTA database. The reader extracts integer coordinate buffers from the verified SQLite file without unpickling objects. Split each trace into roughly equal sections of at most 180 vertices. Each section becomes a node. Sample about every fourth vertex at the voxel centre, smoothing along the trace with weights 1/4, 1/2, 1/4. Lift each sample angle relative to its node midpoint.

An edge $i\rightarrow j$ requests $u_j-u_i=b_{ij}$. Along a trace or the same local sheet, $b$ accounts for crossing the angular cut. For near-normal neighbours within a slice, the nearest candidate on each side may also add or subtract an estimated number of gaps. Edge confidence uses agreement between tangent planes, normal separation, along-plane distance and local winding density. The code sign-aligns each unoriented normal before interpolation.

| Source | Relative weight |
|---|---:|
| Continuation along the same skeleton | 40 |
| Tangential match in one XY section | 6 |
| Tangential match in the next section | 2 |
| Nearby winding, estimated one gap | 0.33 |
| Nearby winding, more than one gap | 0.03 |

The PHerc0332 graph has 253,150 input tracks, 16,527,407 sampled marks, 527,561 nodes and 2,883,667 links after combining repeated votes of the same kind.

Each reference seed gets its own solution. Initialise each $u_i$ from the mean $q+0.06$ on that section. At each of five passes solve a weighted graph Laplacian with a robust fidelity term and, after the first pass, a soft pull to nearby integers. For edge error $e=u_j-u_i-b$, multiply the edge weight by $s^2/(s^2+e^2)$ with $s$ decreasing through 0.70, 0.37, 0.21, 0.155, 0.115 turns. Use PyAMG with conjugate-gradient acceleration. Subtract 0.06 from the final node estimates to give $\mu$. This is an approximate robust estimator. It does not solve a global integer optimisation problem.

## Fit a spatial field

[fit.py](../spiral_refine/fit.py) and [spatial.cpp](../native/spatial.cpp) fit a scalar field $H$ with trilinear elements. The grid has 1,009 by 353 by 417 sites in ZYX order, spacing $h=8$ and XYZ origin (382, 638, 510). Let $B$ be the trilinear interpolant of the reference heights $H_0$ at grid nodes. At a track sample $p$ with density $m$, use

$$
\begin{aligned}
\Delta &= \operatorname{round}(\mu_i+0.04)-0.04-q(p),\\
y &= B(p)+\Delta+0.85\big[H_0(p)-B(p)\big],\\
w &= 2\exp\big(-\tfrac12(\Delta/0.33)^2\big)
       \operatorname{clip}\big(0.082/\max(m,0.02),0.4,1.45\big)^{0.7}.
\end{aligned}
$$

The fractional offsets are empirical settings from development. The expression for $y$ retains 15% of the error from interpolating the reference grid. We want a residual to apply to the original continuous model. Large disagreements have reduced weight.

Training anchors use their recorded continuous winding and the reference azimuth to determine an absolute integer. A phase disagreement above 0.4 is excluded. The target is the interpolated base plus the difference from the reference intercept. The weight is 25 times a Gaussian with width 0.36 turns. Neither the held fibres nor their labels are used by the fit.

The objective combines weighted point errors $w(H(p)-y)^2$ with these terms.

* At eight taps per element, compare $g=h(\nabla H-\nabla a)$ with a signed unit normal $n$ and a target density $m'=\min(0.15,0.82m)$. Use $0.38\lVert g-(n\cdot g)n\rVert^2+0.15(n\cdot g-hm')^2$. Multiply by $\min(1,70m')$, with missing taps contributing zero. The angle gradient is evaluated at the cell centre with a small radius floor. The reference gradient helps orient normals at folds.
* Penalise differences of $H-B$ along cell edges with coefficient $0.09/4$ for each incident cell. A ridge of 0.06 per node tethers the residual to zero.

A 27-entry stencil stores the normal equations. Solve with conjugate gradients preconditioned by symmetric geometric multigrid. Use a target relative residual of 0.00018 with at most 18 iterations. The operator couples all three axes. Adjacent slabs overlap by 24 cells and blend with a half cosine. The method avoids constructing a full-scroll sparse matrix in memory.

## Move surfaces in either direction

Let $g=0.4\nabla B+0.6\nabla H$ at a grid node, computed by finite differences. Form the signed magnitude

$$s=0.83\operatorname{clip}\left(\frac{(H-B)\lVert g\rVert}{\lVert g\rVert^2+0.015^2},-4.8,4.8\right).$$

The velocity is $s$ times the unit vector of $g$, with a small numerical guard at zero. Taper the field at the box boundaries and prefilter to cubic B-spline coefficients. Clip and round the coefficients to signed bytes in units of 1/16 voxel. Interpolated velocities can exceed the cap on the original samples.

[warp.h](../native/warp.h) integrates with implicit midpoint. Let $W$ be the positive-time map. Then

$$F_{\mathrm{new}}(p)=F(W(p)), \qquad F_{\mathrm{new}}^{-1}(s)=W^{-1}(F^{-1}(s)).$$

The inverse direction is essential when moving an existing mesh. Divide L0 coordinates by four first, apply $W^{-1}$, then multiply by four. A correction belongs to one exact checkpoint. Using it on a different fit can move vertices in the wrong direction.

### What reversibility guarantees

A component of the coefficient grid is bounded in absolute value by 8. Each partial derivative of a tensor-product cubic spline is a weighted sum of adjacent coefficient differences divided by $h$. The weights are nonnegative and sum to one, including the implicit zero extension. The induced infinity norm of the velocity Jacobian is therefore at most $48/h$.

Use $N=\lceil 48/h\rceil$ substeps. The fixed point for one step of sign $\sigma$ is

$$x'=x+(\sigma/N)v((x+x')/2).$$

It is a contraction in $x'$ with factor at most $1/2$. There is a unique solution. Exchanging the two endpoints and reversing the sign gives the inverse. The two factors $I\pm Dv/(2N)$ are nonsingular and continuously connected to the identity. The step is orientation preserving in exact arithmetic. The implementation iterates on the half displacement in double precision, then returns float32 coordinates.

This argument concerns the extra warp. It cannot repair a wrong global sheet label by itself, guarantee accurate FR20 inversion, or prove that a piecewise planar mesh never intersects another sheet. The numerical audit and visual checks address different failure modes.
