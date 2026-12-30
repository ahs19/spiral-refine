# Software, data and attribution

## Software

The original code and instructions are available under the [MIT licence](LICENSE). This includes the correction solver, integration, command line, viewer code and reproduction scripts. The code adapts parts of [ScrollPrize/villa at 0bddf2757](https://github.com/ScrollPrize/villa/tree/0bddf2757ea1e97572e86d06d448d8e4a7e207b3/spiral-fitting), copyright 2024 Vesuvius Challenge. Retain [LICENSE-VILLA](LICENSE-VILLA) with the software. These licences cover software, including the implementations of the fit geometry, patch metric and TIFXYZ conventions. They grant no rights to third-party datasets.

## Data products

Credit **Vesuvius Challenge, Scroll Prize, Inc. and contributors**. The public [Vesuvius Challenge data](https://scrollprize.org/data) carry [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). See the [bucket licence](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt). The original material remains subject to its source terms.

The distributed data and their derivatives are offered under **CC BY-NC 4.0**. These include the numerical corrections, the cropped example, meshes, image and measurement assets, the input catalogue, tables, and the data in the viewer and technical report. Keep the attribution and licence with these materials. Indicate modifications, provide a link to the licence and use the materials only for noncommercial purposes. A separate licence or permission may be required for other uses.

## Dataset citation

G. Angelotti, S. Parsons, S. Johnson, E. R. Dal Prà, J. Rudolph, P. Tafforeau, A. Mirone, P. Henderson, H. Schilling, F. McDonald, D. Josey, Y. Nader, C. S. Parker and W. B. Seales. [*Vesuvius Challenge - CT Scans of Herculaneum Papyri*](https://scrollprize.org/data#how-to-cite). Vesuvius Challenge. This work uses PHerc0332, scan 20251211183505.

## Origin and changes

- The [scan of PHerc0332, ID 20251211183505](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2/.zarray) is used at level 2. The figures resample and window the X-ray data, place fitted curves over XY images and compare model surfaces. No ink labels have been added.
- The [PHerc0332 spiral dataset](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md) supplies human traces and winding annotations, the umbilicus, M7 skeletons, Lasagna fields, graph patches, shell and reference evaluation. The catalogue reorganises file identities and checksums from its inventory.
- The [FR20 fits](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/README.md) supply the frozen transforms. Spiral Refine estimates additional spatial velocity fields, samples those transformed surfaces and reports paired measurements. The v0.1.2 diagnostics add derived trace lengths, sampled winding residuals, held-fibre summaries and contact tests to the unchanged fields. The v0.1.1 atlas masks the four corners of each cell implicated in a triangle contact, including both sides of a contact. Its surviving coordinates are unchanged. Original checkpoints, raw training archives and the external decision scripts are retrieved separately from the publisher.

Suggested credit for reused images and meshes is “Spiral Refine contributors, PHerc0332 20251211183505, derived from Vesuvius Challenge data, Scroll Prize, Inc. and contributors, CC BY-NC 4.0”. Link to [this release](https://github.com/ahs19/spiral-refine/releases/tag/v0.1.3), the source and the licence. No endorsement by the data providers or organisers is implied.
