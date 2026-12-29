// SPDX-License-Identifier: MIT
#include "fr20.h"
#include "warp.h"
#include <pybind11/stl.h>

void bind_spatial(pybind11::module_ &m);
void bind_links(pybind11::module_ &m);
PYBIND11_MODULE(_native, module) {
    module.doc() = "Spiral fitting and spatial correction routines";
    bind_links(module);
    bind_spatial(module);
    module.def("warp", &flow::warp, "Apply a bounded cubic displacement by implicit midpoint.");
    module.def("fr20", &fr20::evaluate,
               "Apply the fixed-layout FR20 transformation to ZYX points.");
}
