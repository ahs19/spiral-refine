// SPDX-License-Identifier: MIT
// Invertible scan-space deformation by a quantised cubic vector field.
// The interpolation has global infinity-norm Lipschitz bound 6*A/h, where
// A bounds each coefficient. This includes the implicit zeros at the edges.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace flow {
namespace py = pybind11;
using vec = std::array<double, 3>;
using w4 = std::array<double, 4>;

inline w4 weights(double f) {
    const double c = 1. - f;
    return {c * c * c / 6., (4. - 6. * f * f + 3. * f * f * f) / 6.,
            (4. - 6. * c * c + 3. * c * c * c) / 6., f * f * f / 6.};
}

struct Grid {
    const int8_t *data;
    int x, y, z;
    vec origin;
    double step;
    inline vec sample(const vec &p, const vec &half_displacement) const {
        const auto rx = (p[0] - origin[0] + half_displacement[0]) / step;
        const auto ry = (p[1] - origin[1] + half_displacement[1]) / step;
        const auto rz = (p[2] - origin[2] + half_displacement[2]) / step;
        if (rx <= -2 || ry <= -2 || rz <= -2 || rx >= x + 1 || ry >= y + 1 || rz >= z + 1)
            return {};
        const int i = int(std::floor(rx)), j = int(std::floor(ry)), k = int(std::floor(rz));
        const auto u = weights(rx - i), v = weights(ry - j), w = weights(rz - k);
        vec result = {};
        for (int a = 0; a < 4; ++a) {
            const int iz = k + a - 1;
            if (iz < 0 || iz >= z)
                continue;
            for (int b = 0; b < 4; ++b) {
                const int iy = j + b - 1;
                if (iy < 0 || iy >= y)
                    continue;
                const int64_t row = (int64_t(iz) * y + iy) * x;
                const double yz = w[a] * v[b];
                vec line = {};
                for (int c = 0; c < 4; ++c) {
                    const int ix = i + c - 1;
                    if (ix < 0 || ix >= x)
                        continue;
                    const int8_t *tap = data + 3 * (row + ix);
                    for (int d = 0; d < 3; d++)
                        line[d] += u[c] * tap[d];
                }
                for (int d = 0; d < 3; d++)
                    result[d] += yz * line[d];
            }
        }
        return result;
    }
    inline vec integrate(vec point, int steps, double direction) const {
        // Int8 coefficients are measured in sixteenths of a voxel.
        const double factor = direction / (16. * steps);
        for (int s = 0; s < steps; s++) {
            vec half = {};
            // x' = x + dt v((x+x')/2). Reversing the sign exchanges x and x'.
            // The contraction factor is <= 1/2. Iterate on the displacement to
            // retain precision even for large scan coordinates.
            for (int t = 0; t < 32; t++) {
                auto delta = sample(point, half);
                double diff = 0;
                for (int d = 0; d < 3; d++) {
                    double next = delta[d] * (factor * .5);
                    diff = std::max(diff, std::abs(next - half[d]));
                    half[d] = next;
                }
                if (diff < 1.e-7)
                    break;
            }
            for (int d = 0; d < 3; d++)
                point[d] += 2. * half[d];
        }
        return point;
    }
};

inline py::array_t<float> warp(py::array_t<float, py::array::c_style> points,
                               py::array_t<int8_t, py::array::c_style> coefficients, vec origin,
                               double spacing, bool inverse) {
    if (points.ndim() != 2 || points.shape(1) != 3 ||
        reinterpret_cast<uintptr_t>(points.data()) % alignof(float))
        throw std::invalid_argument("expected aligned XYZ points");
    if (coefficients.ndim() != 4 || coefficients.shape(3) != 3)
        throw std::invalid_argument("expected coefficients in ZYXC order");
    for (int d = 0; d < 3; d++)
        if (coefficients.shape(d) < 1 || coefficients.shape(d) > 100000 ||
            !std::isfinite(origin[d]))
            throw std::invalid_argument("invalid correction grid");
    if (!(spacing >= 1 && spacing <= 10000))
        throw std::invalid_argument("invalid knot spacing");
    Grid g{coefficients.data(),
           int(coefficients.shape(2)),
           int(coefficients.shape(1)),
           int(coefficients.shape(0)),
           origin,
           spacing};
    const int steps = std::max(1, int(std::ceil(48. / spacing)));
    auto n = points.shape(0);
    py::array_t<float> out({n, py::ssize_t(3)});
    auto *src = points.data();
    auto *dst = out.mutable_data();
    {
        py::gil_scoped_release release;
        for (py::ssize_t k = 0; k < n * 3; k++)
            if (!std::isfinite(src[k]))
                throw std::invalid_argument("invalid input coordinate");
#pragma omp parallel for schedule(static) if (n > 1000)
        for (py::ssize_t i = 0; i < n; ++i) {
            vec p{src[i * 3], src[i * 3 + 1], src[i * 3 + 2]};
            auto q = g.integrate(p, steps, inverse ? -1. : 1.);
            for (int d = 0; d < 3; d++)
                dst[i * 3 + d] = float(q[d]);
        }
    }
    return out;
}
} // namespace flow
