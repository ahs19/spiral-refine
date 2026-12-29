// SPDX-License-Identifier: MIT
// Independent CPU implementation of the FR20 transform described by
// ScrollPrize/villa at 0bddf2757, spiral-fitting/{transforms,flow_fields,
// gap_parameterization}.py. See LICENSE-VILLA for the upstream notice.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <string>
namespace fr20 {
namespace py = pybind11;
using std::clamp;
using std::max;
using std::min;
constexpr float cyc = 6.2831853071795864769f;
using v4 = float __attribute__((vector_size(16), aligned(4), may_alias));
static inline v4 cubic(float f) {
    float c = 1 - f, u = f * f * f, v = c * c * c;
    return v4{v, 4 - 6 * f * f + 3 * u, 4 - 6 * c * c + 3 * v, u} * (1.f / 6.f);
}
static inline float lerp(float a, float b, float t) { return a + t * (b - a); }
// The lattice has a different periodic angular grid at each radius.
// A cubic sample combines 4 rings, 4 axial slices and 4 per-ring knots.
// The axes of a stored vector are local (z, radial, tangential, padding).
struct Lattice {
    const v4 *p;
    const int *offsets;
    int nz, nr;
    inline v4 eval(float z, float r, float phi, int slab) const {
        float zz = z * (nz - 1), rr = r * (nr - 1);
        int iz = int(zz), ir = int(rr);
        v4 wz = cubic(zz - iz), wr = cubic(rr - ir);
        const int stride = offsets[nr];
        const v4 *base = p + slab * (nz * stride);
        v4 sum = {};
        for (int a = 0; a != 4; a++) {
            int b = clamp(ir + a - 1, 0, nr - 1), first = offsets[b];
            int n = offsets[b + 1] - first;
            if (b == 0)
                continue;
            float pp = phi * n;
            int j = int(pp);
            v4 w = cubic(pp - j);
            int i0 = j > 0 ? j - 1 : n - 1, i1 = j < n ? j : 0, i2 = i1 + 1 == n ? 0 : i1 + 1,
                i3 = i2 + 1 == n ? 0 : i2 + 1;
            v4 acc = {};
            for (int k = 0; k != 4; k++) {
                auto row = base + clamp(iz + k - 1, 0, nz - 1) * stride + first;
                v4 q = (row[i0] * w[0] + row[i1] * w[1]) + (row[i2] * w[2] + row[i3] * w[3]);
                acc += q * wz[k];
            }
            sum += acc * wr[a];
        }
        return sum;
    }
};
// All dimensions and scalings are validated in evaluate. Flow integration and
// cylindrical gap expansion work in opposite order in the two directions.
struct Model {
    const int *i;
    const float *s, *axes, *M, *gaps, *idx;
    Lattice lo, hi;
    inline v4 rhs(v4 q, int slab) const {
        if (!(std::abs(q[0]) < 1.e9f && std::abs(q[1]) < 1.e9f && std::abs(q[2]) < 1.e9f))
            return v4{};
        float x = q[2] * 2 - 1, y = q[1] * 2 - 1;
        float r = std::sqrt(x * x + y * y), phi = std::atan2(y, x) / cyc;
        if (phi < 0)
            phi += 1;
        if (r < 1.e-7f)
            return v4{0, 0, 0, 0};
        float z = clamp(q[0], 0.f, 1.f);
        float rr = min(1.f, r);
        v4 v = lo.eval(z, rr, phi, slab) + hi.eval(z, rr, phi, slab);
        return v4{v[0], (v[1] * y + v[2] * x) / r, (v[1] * x - v[2] * y) / r, 0};
    }
    // One stationary RK4 solve per slab, with reversed slab order for inversion.
    inline v4 flow(v4 q, bool inv) const {
        float zmin = s[0], dz = s[1], rad = s[2];
        v4 a = {zmin, -rad, -rad, 0}, b = {dz, 2 * rad, 2 * rad, 1};
        q = (q - a) / b;
        const int steps = i[3], slabs = i[4];
        float h = (inv ? -1.f : 1.f) / steps;
        for (int j = 0; j < slabs; j++) {
            int m = inv ? slabs - 1 - j : j;
            for (int k = 0; k < steps; k++) {
                auto v1 = rhs(q, m), v2 = rhs(q + v1 * (.5f * h), m),
                     v3 = rhs(q + v2 * (.5f * h), m), v4_ = rhs(q + v3 * h, m);
                q += ((v1 + 2.f * v2) + (2.f * v3 + v4_)) * (h / 6.f);
            }
        }
        return q * b + a;
    }
    // Translate by the axial centreline and exponentiate the varying 2x2 logits.
    inline v4 shift(v4 q, bool inv) const {
        if (!(std::abs(q[0]) < 1.e8f))
            return q;
        const float z = q[0] - s[3];
        int k = clamp((int)z, 0, i[0] - 2);
        float f = z - k;
        float cy = lerp(axes[2 * k], axes[2 * k + 2], f),
              cx = lerp(axes[2 * k + 1], axes[2 * k + 3], f);
        float l = clamp((q[0] - s[0]) / s[1], 0.f, 1.f) * (i[1] - 1);
        int j = min((int)l, i[1] - 2);
        v4 H = (((const v4 *)M)[j] * (1 - (l - j)) + ((const v4 *)M)[j + 1] * (l - j)) *
               (inv ? -1.f : 1.f);
        float x = q[2], y = q[1];
        if (inv) {
            x -= cx;
            y -= cy;
        }
        float h = (H[0] - H[3]) * .5f, t = h * h + H[1] * H[2], a = std::sqrt(std::abs(t));
        float u = t < 0 ? std::cos(a) : std::cosh(a);
        float b = a < 1.e-4f ? 1 + t / 6.f : (t < 0 ? std::sin(a) : std::sinh(a)) / a;
        float e = std::exp((H[0] + H[3]) * .5f);
        q[1] = ((u + b * h) * y + b * H[1] * x) * e + (inv ? 0 : cy);
        q[2] = ((u - b * h) * x + b * H[2] * y) * e + (inv ? 0 : cx);
        return q;
    }
    // Each gap is strictly positive. Accumulate only up to the bracketing pair.
    inline v4 gap(v4 q, bool inv) const {
        if (!(std::abs(q[0]) < 1.e8f && std::abs(q[1]) < 1.e8f && std::abs(q[2]) < 1.e8f))
            return q;
        float r = std::sqrt(q[1] * q[1] + q[2] * q[2]);
        if (r < 1.e-8f)
            return q;
        float ph = std::atan2(q[1], q[2]) / cyc;
        if (ph < 0)
            ph += 1;
        float z = clamp((q[0] - s[0]) / s[1], 0.f, 1.f) * (i[2] - 1);
        int zi = min((int)z, i[2] - 2), nw = i[5], stride = i[6];
        const float *p0 = gaps + zi * stride, *p1 = p0 + stride;
        float f = z - zi, dr = s[4], nom = r / dr - ph;
        int target = min(int(nom), nw - 2);
        double a = dr * ph;
        float newr = r;
        for (int l = 0; l < nw - 1; l++) {
            float loc = lerp(idx[l], idx[l + 1], ph);
            int j = min((int)loc, stride - 2);
            float w = loc - j;
            float u = lerp(lerp(p0[j], p0[j + 1], w), lerp(p1[j], p1[j + 1], w), f);
            float d = s[5] + s[6] * (u > 18 ? u : std::log1p(std::exp(u)));
            const bool bracket = inv ? r <= a + d : l >= target;
            if (bracket || l == nw - 2) {
                newr = inv ? dr * (ph + l + (r - a) / d) : a + (nom - l) * d;
                break;
            }
            a += d;
        }
        q[1] *= newr / r;
        q[2] *= newr / r;
        return q;
    }
    inline v4 run(v4 q, bool to_ideal) const {
        if (to_ideal) {
            q = flow(shift(q, true), true);
            q[2] *= s[7];
            return gap(q, true);
        }
        q = gap(q, false);
        q[2] *= s[7];
        return shift(flow(q, false), false);
    }
};

template <class T> using A = py::array_t<T, py::array::c_style>;
template <class T> void require(A<T> const &a, std::initializer_list<py::ssize_t> shape) {
    if (a.ndim() != py::ssize_t(shape.size()) ||
        !std::equal(shape.begin(), shape.end(), a.shape()) ||
        reinterpret_cast<uintptr_t>(a.data()) % alignof(T) != 0)
        throw std::invalid_argument("FR20 array shape or alignment mismatch");
}
inline void validate_offsets(const int *o, int n, int end) {
    if (o[0] != 0 || o[n] != end)
        throw std::invalid_argument("invalid ring storage length");
    for (int j = 0; j < n; j++)
        if (o[j] < 0 || o[j + 1] <= o[j])
            throw std::invalid_argument("invalid ring offset");
}
inline py::array_t<float> evaluate(A<float> pos, bool to_ideal, A<float> pars, A<float> axes,
                                   A<float> M, A<float> gaps, A<float> idx, A<float> lo,
                                   A<int> loff, A<float> hi, A<int> hoff) {
    // The public FR20 pair uses identical geometry. Refuse any other layout.
    static constexpr int i[] = {7705, 167, 334, 3, 2, 69, 12826, 66, 16, 401, 100};
    require(pars, {8});
    require(axes, {7705, 2});
    require(M, {167, 2, 2});
    require(gaps, {334, 12826});
    require(idx, {70});
    require(lo, {2, 66, 755, 4});
    require(loff, {17});
    require(hi, {2, 401, 31103, 4});
    require(hoff, {101});
    validate_offsets(loff.data(), 16, 755);
    validate_offsets(hoff.data(), 100, 31103);
    const float *s = pars.data();
    if (!(s[0] == 530 && s[1] == 8025 && s[2] == 2000 && s[3] == 690 && s[4] > 1 && s[4] < 100 &&
          s[5] == 1 && s[6] > 0 && s[6] < 100 && s[7] == -1))
        throw std::invalid_argument("invalid FR20 transform metadata");
    for (int k = 0; k < 70; ++k)
        if (!(idx.data()[k] >= 0 && idx.data()[k] <= 12825))
            throw std::invalid_argument("invalid gap offset");
    if (pos.ndim() != 2 || pos.shape(1) != 3 || pos.shape(0) > 500000000)
        throw std::invalid_argument("expected an N by 3 array");
    const auto n = pos.shape(0);
    require(pos, {n, 3});
    py::array_t<float> result({n, py::ssize_t(3)});
    Model model = {i,
                   s,
                   axes.data(),
                   M.data(),
                   gaps.data(),
                   idx.data(),
                   {reinterpret_cast<const v4 *>(lo.data()), loff.data(), i[7], i[8]},
                   {reinterpret_cast<const v4 *>(hi.data()), hoff.data(), i[9], i[10]}};
    const float *q = pos.data();
    float *out = result.mutable_data();
    {
        py::gil_scoped_release unlock;
        for (py::ssize_t a = 0; a < 3 * n; ++a)
            if (!(std::abs(q[a]) <= 1.e5f))
                throw std::invalid_argument(
                    "expected finite scan or spiral coordinates within 100000 voxels");
#pragma omp parallel for schedule(static) if (n > 1000)
        for (py::ssize_t a = 0; a < n; ++a) {
            v4 p = {q[a * 3], q[a * 3 + 1], q[a * 3 + 2], 0};
            auto v = model.run(p, to_ideal);
            for (int k = 0; k < 3; k++)
                out[3 * a + k] = v[k];
        }
    }
    return result;
}
} // namespace fr20
