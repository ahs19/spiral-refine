# Offline example on a real patch

**PHerc0332, scan 20251211183505.** The two TIFXYZ directories cover the same 181 by 113 ideal grid at turn 51.745 and spiral z 3180. The point spacing is four L2 voxels, equivalent to 16 L0 voxels. The files use the L0 scan frame. This is the development pilot, selected before the full evaluation.

From the repository root, install the four Python dependencies if you have not installed the package, then run

```sh
python -m pip install -r requirements-demo.txt
python -m spiral_refine.demo --out runs/example
```

The demo uses SciPy when the compiled extension is absent. It runs offline once its dependencies are installed.

The command takes the published FR20 seed 1 geometry from `reference/`, applies the inverse correction to its 20,453 vertices and writes a **new** TIFXYZ directory. It checks every coordinate to 0.001 L2 voxel against `expected/`, then checks the return mapping. File UUIDs change on each write. The expected surface comes from sampling the entire corrected model, before cropping the field.

`region-only.npz` contains only the spline knots needed for this example, including the interpolation and motion margin. It cannot correct other meshes reliably. Use the full correction for any other region. `demo.json` records the SHA-256 of both fields.

To recreate the example in a different directory with the full inputs, run

```sh
python -m spiral_refine.demo --prepare runs/seed1.npz \
  --example runs/new-example --out runs/check-example
```

The meshes and coefficients derive from [Vesuvius Challenge open data](https://scrollprize.org/data), Scroll Prize, Inc. and contributors. They are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The geometry was resampled and spatially adjusted. See [data attribution](../../DATA-LICENSE.md).
