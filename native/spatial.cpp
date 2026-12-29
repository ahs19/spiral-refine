// SPDX-License-Identifier: MIT
// Local trilinear fitting with a 27-entry stencil, binding a single slab.
// XYZ scan positions, ZYX dense array order. Z is the slowest varying.
#include <algorithm>
#include <cmath>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
namespace spatial {
namespace py = pybind11;
template <class T> using Arr = py::array_t<T, py::array::c_style | py::array::forcecast>;
#include <array>
#include <cstdint>
#include <memory>
using std::max;
using std::min;
using std::vector;
constexpr float tau = 6.2831853071795864769f;
struct V {
    float x, y, z;
    V operator*(float b) const { return {b * x, b * y, b * z}; }
    V operator+(V b) const { return {b.x + x, b.y + y, b.z + z}; }
    V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
    float dot(V b) const { return x * b.x + y * b.y + z * b.z; }
    V unit() const { return *this * (1.f / std::sqrt(max(dot(*this), 1.e-16f))); }
};
struct Las {
    const unsigned char *nx, *ny, *d;
    const int *table;
    int X, Y, Z, B;
    size_t at(int z, int y, int x) const {
        if (x < 0 || y < 0 || z < 0 || x >= X * B || y >= Y * B || z >= Z * B)
            return 0;
        int i = table[(z / B * Y + y / B) * X + x / B];
        if (i == 0)
            return 0;
        return ((size_t(i) * B + z % B) * B + y % B) * B + x % B;
    }
};
struct Row {
    float v[27] = {};
};
inline float sumi(const float *v, const float *x, int sy, int sz) {
    float a = 0, b = 0, c = 0;
#pragma GCC unroll 3
    for (int k = -1; k <= 1; k++) {
        const float *r = x + sz * k;
#pragma GCC unroll 3
        for (int j = -1; j <= 1; j++) {
            const float *p = r + j * sy;
            a += v[0] * p[-1];
            b += v[1] * p[0];
            c += v[2] * p[1];
            v += 3;
        }
    }
    return a + b + c;
}
struct System {
    int X, Y, Z, H, X0, Y0, Z0, n, off, xy;
    vector<Row> mat;
    vector<float> diag, rhs, sol, res;
    std::unique_ptr<System> sub;
    int loc(int z, int y, int x) const { return (z * Y + y) * X + x; }
    int shift[27];
    int corner[8];
    int map[8][8];
    System(int x, int y, int z, int h = 1, int ox = 0, int oy = 0, int oz = 0)
        : X(x), Y(y), Z(z), H(h), X0(ox), Y0(oy), Z0(oz) {
        xy = X * Y;
        n = xy * Z;
        off = xy + X + 1;
        mat.resize(n);
        diag.resize(n);
        rhs.resize(n);
        res.resize(n);
        sol.resize(n + 2 * off);
        for (int j = 0; j < 27; j++)
            shift[j] = loc(j / 9 - 1, j / 3 % 3 - 1, j % 3 - 1);
        for (int i = 0; i < 8; i++) {
            corner[i] = loc(i >> 2, i >> 1 & 1, i & 1);
            for (int j = 0; j < 8; j++)
                map[i][j] = 13 + (j & 1) - (i & 1) + 3 * ((j >> 1 & 1) - (i >> 1 & 1)) +
                            9 * ((j >> 2) - (i >> 2));
        }
    }

    // Galerkin coarse operator P^T A P, using nodal trilinear prolongation.
    // At a coarse site the fine stencil touches the 5^3 sites in m.
    void build_mg(int levels) {
#pragma omp parallel for if (n > 60000)
        for (int i = 0; i < n; i++)
            diag[i] = 1 / max(1.e-14f, mat[i].v[13]);
        if (levels <= 1 || X % 2 == 0 || Y % 2 == 0 || Z % 2 == 0 || min(min(X, Y), Z) < 5)
            return;
        sub.reset(new System((X + 1) / 2, (Y + 1) / 2, (Z + 1) / 2));
        const int sx = sub->X, sy = sub->Y, sz = sub->Z;
        int cell[27], neigh[27];
        float ww[27];
        for (int i = 0; i < 27; i++) {
            int x = i % 3 - 1, y = i / 3 % 3 - 1, z = i / 9 - 1;
            cell[i] = ((z + 2) * 5 + y + 2) * 5 + x + 2;
            neigh[i] = z * 25 + y * 5 + x;
            ww[i] = (x ? .5f : 1) * (y ? .5f : 1) * (z ? .5f : 1);
        }
#pragma omp parallel for if (n > 60000) schedule(static)
        for (int z = 0; z < sz; z++)
            for (int y = 0; y < sy; y++)
                for (int x = 0; x < sx; x++) {
                    int g = loc(z * 2, y * 2, x * 2);
                    double m[125] = {};
                    for (int j = 0; j < 27; j++) {
                        int a = g + shift[j];
                        if (a < 0 || a >= n || (x == 0 && j % 3 == 0) ||
                            (x == sx - 1 && j % 3 == 2) || (y == 0 && j / 3 % 3 == 0) ||
                            (y == sy - 1 && j / 3 % 3 == 2))
                            continue;
                        auto *r = mat[a].v;
                        for (int k = 0; k < 27; k++)
                            m[cell[j] + neigh[k]] += ww[j] * r[k];
                    }
                    auto *out = sub->mat[sub->loc(z, y, x)].v;
                    for (int i = 0; i < 27; i++) {
                        if ((x == 0 && i % 3 == 0) || (y == 0 && i / 3 % 3 == 0) ||
                            (z == 0 && i / 9 == 0) || (x == sx - 1 && i % 3 == 2) ||
                            (y == sy - 1 && i / 3 % 3 == 2) || (z == sz - 1 && i / 9 == 2))
                            continue;
                        int xx = i % 3 * 2, yy = i / 3 % 3 * 2, zz = i / 9 * 2;
                        double v = 0;
                        for (int c = max(0, zz - 1); c <= min(4, zz + 1); c++)
                            for (int b = max(0, yy - 1); b <= min(4, yy + 1); b++)
                                for (int a = max(0, xx - 1); a <= min(4, xx + 1); a++) {
                                    v += m[(c * 5 + b) * 5 + a] * (c == zz ? 1 : .5) *
                                         (b == yy ? 1 : .5) * (a == xx ? 1 : .5);
                                }
                        out[i] = float(v);
                    }
                }
        sub->build_mg(levels - 1);
    }
    // Red-black in each of three axes. Do not read zero-weight entries
    // across row boundaries: a wrapped read could race a same-colour update.
    float border_product(const float *x, int i, int ix, int iy) const {
        float a = 0, b = 0, c = 0;
        const auto *v = mat[i].v;
        for (int k = -1; k <= 1; k++)
            for (int j = -1; j <= 1; j++, v += 3) {
                if (j + iy < 0 || j + iy >= Y)
                    continue;
                const float *p = x + i + k * xy + j * X;
                if (ix > 0)
                    a += v[0] * p[-1];
                b += v[1] * p[0];
                if (ix + 1 < X)
                    c += v[2] * p[1];
            }
        return a + b + c;
    }
    void smooth(int reverse) {
        float *x = sol.data() + off;
#pragma omp parallel if (n > 60000)
        for (int j = 0; j < 8; j++) {
            int mask = reverse ? (7 - j) : j;
#pragma omp for schedule(static)
            for (int iz = mask >> 2; iz < Z; iz += 2)
                for (int iy = (mask >> 1) & 1; iy < Y; iy += 2) {
                    int r = loc(iz, iy, 0);
                    int ix = mask & 1;
                    if (!iy || iy == Y - 1) {
                        for (; ix < X; ix += 2) {
                            int i = r + ix;
                            x[i] += diag[i] * (rhs[i] - border_product(x, i, ix, iy));
                        }
                    } else {
                        if (!ix) {
                            x[r] += diag[r] * (rhs[r] - border_product(x, r, 0, iy));
                            ix = 2;
                        }
                        for (; ix < X - 1; ix += 2) {
                            int i = r + ix;
                            x[i] += diag[i] * (rhs[i] - sumi(mat[i].v, x + i, X, xy));
                        }
                        if (ix < X) {
                            int i = r + ix;
                            x[i] += diag[i] * (rhs[i] - border_product(x, i, ix, iy));
                        }
                    }
                }
        }
    }
    void restr() {
        auto *x = sol.data() + off;
#pragma omp parallel for if (n > 60000)
        for (int i = 0; i < n; i++)
            res[i] = rhs[i] - sumi(mat[i].v, x + i, X, xy);
#pragma omp parallel for if (n > 60000)
        for (int z = 0; z < sub->Z; z++)
            for (int y = 0; y < sub->Y; y++)
                for (int a = 0; a < sub->X; a++) {
                    int i = loc(2 * z, 2 * y, 2 * a);
                    float s = 0;
                    for (int k = (z == 0 ? 0 : -1); k <= (z == sub->Z - 1 ? 0 : 1); k++)
                        for (int j = (y == 0 ? 0 : -1); j <= (y == sub->Y - 1 ? 0 : 1); j++) {
                            int t = i + k * xy + j * X;
                            s += ((a ? res[t - 1] * .5f : 0) + res[t] +
                                  (a < sub->X - 1 ? res[t + 1] * .5f : 0)) *
                                 (j ? .5f : 1) * (k ? .5f : 1);
                        }
                    sub->rhs[sub->loc(z, y, a)] = s;
                }
    }
    void prol() {
        float *x = sol.data() + off, *u = sub->sol.data() + sub->off;
#pragma omp parallel for if (n > 60000)
        for (int z = 0; z < Z; z++)
            for (int y = 0; y < Y; y++) {
                int a = loc(z, y, 0), b = sub->loc(z / 2, y / 2, 0);
                int dy = (y & 1) * sub->X, dz = (z & 1) * sub->xy;
                float prev = 0;
                for (int i = 0; i <= X / 2; i++) {
                    int j = b + i;
                    float v = (u[j] + u[j + dy] + u[j + dz] + u[j + dy + dz]) * .25f;
                    if (i)
                        x[a + 2 * i - 1] += (v + prev) * .5f;
                    x[a + 2 * i] += v;
                    prev = v;
                }
            }
    }
    void mg(int passes = 1) {
        std::fill(sol.begin(), sol.end(), 0.f);
        if (!sub) {
            for (int j = 0; j < 12; j++)
                smooth(j & 1);
            return;
        }
        for (int j = 0; j < passes; j++)
            smooth(0);
        restr();
        sub->mg(passes);
        prol();
        for (int j = 0; j < passes; j++)
            smooth(1);
    }
    void mul(const float *p, float *y) const {
#pragma omp parallel for if (n > 60000)
        for (int i = 0; i < n; i++)
            y[i] = sumi(mat[i].v, p + i, X, xy);
    }
    double dot(const float *a, const float *b) {
        double sum = 0;
#pragma omp parallel for reduction(+ : sum) if (n > 60000)
        for (int i = 0; i < n; i++)
            sum += double(a[i]) * b[i];
        return sum;
    }
    // Symmetric multigrid V-cycle as preconditioner for conjugate gradients.
    std::pair<int, double> solve(float *value, int rounds, float tol) {
        vector<float> buf(n + 2 * off), ap(n);
        float *p = buf.data() + off;
        std::copy(value, value + n, p);
        mul(p, ap.data());
        for (int i = 0; i < n; i++)
            rhs[i] -= ap[i];
        double last = 0, norm = std::sqrt(dot(rhs.data(), rhs.data()));
        if (!norm)
            return {0, 0.};
        double rel = 1.;
        int done = 0;
        for (int k = 0; k < rounds; k++) {
            mg();
            const float *xx = sol.data() + off;
            double rho = dot(xx, rhs.data());
            if (!(rho > 0))
                throw std::runtime_error("Invalid residual product");
            float beta = k == 0 ? 0.f : float(rho / last);
#pragma omp parallel for
            for (int i = 0; i < n; i++)
                p[i] = p[i] * beta + xx[i];
            mul(p, ap.data());
            double den = dot(p, ap.data());
            if (!(den > 0))
                throw std::runtime_error("Nonpositive conjugate direction");
            float alpha = rho / den;
#pragma omp parallel for
            for (int i = 0; i < n; i++) {
                value[i] += alpha * p[i];
                rhs[i] -= alpha * ap[i];
            }
            last = rho;
            rel = std::sqrt(dot(rhs.data(), rhs.data())) / norm;
            done = k + 1;
            if (rel < tol)
                break;
        }
        return {done, rel};
    }
    void anchor(V pos, float target, float w) {
        V l = (pos - V{float(X0), float(Y0), float(Z0)}) * (1.f / H);
        int x = int(l.x), y = int(l.y), z = int(l.z);
        if (l.x < 0 || l.y < 0 || l.z < 0 || x >= X - 1 || y >= Y - 1 || z >= Z - 1)
            return;
        float wt[8];
        int ii = loc(z, y, x);
        for (int j = 0; j < 8; j++)
            wt[j] = ((j & 1) ? l.x - x : 1 - (l.x - x)) * ((j & 2) ? l.y - y : 1 - (l.y - y)) *
                    ((j & 4) ? l.z - z : 1 - (l.z - z));
        for (int j = 0; j < 8; j++) {
            int f = ii + corner[j];
            rhs[f] += w * wt[j] * target;
            for (int k = 0; k < 8; k++)
                mat[f].v[map[j][k]] += w * wt[j] * wt[k];
        }
    }
    void populate(Las l, const float *axis, float tangency, float factor, float stab, float nw,
                  const float *prev) {
        constexpr int sense = -1, quad = 2;
        // Normal equations per cell in the local trilinear basis
        int step = H / 4;
        float xi[8], eta[8], zeta[8];
        for (int i = 0; i < 8; i++) {
            xi[i] = (i & 1) ? 1 : -1;
            eta[i] = (i & 2) ? 1 : -1;
            zeta[i] = (i & 4) ? 1 : -1;
        }
#pragma omp parallel if (n > 60000)
        for (int odd = 0; odd < 2; odd++) {
#pragma omp for schedule(static)
            for (int iz = odd; iz < Z - 1; iz += 2)
                for (int iy = 0; iy < Y - 1; iy++)
                    for (int ix = 0; ix < X - 1; ix++) {
                        int idx = loc(iz, iy, ix);
                        float z = Z0 + H * (iz + .5f), y = Y0 + H * (iy + .5f),
                              x = X0 + H * (ix + .5f);
                        float cx = axis[int(z) * 2], cy = axis[int(z) * 2 + 1];
                        float dcx = (axis[(int(z) + H / 2) * 2] - axis[(int(z) - H / 2) * 2]) / H;
                        float dcy =
                            (axis[(int(z) + H / 2) * 2 + 1] - axis[(int(z) - H / 2) * 2 + 1]) / H;
                        // The scan angle contributes a known curl-free term away from the axis.
                        V radial = V{x - cx, y - cy, 0}, seed = radial.unit();
                        V swirl = V{-radial.y, radial.x, dcx * radial.y - dcy * radial.x} *
                                  (sense * H / (tau * max(16.f, radial.dot(radial))));
                        {
                            V g = {};
                            for (int i = 0; i < 8; i++)
                                g = g + V{xi[i], eta[i], zeta[i]} * (prev[idx + corner[i]] * .25f);
                            g = g - swirl;
                            if (g.dot(g) > .00008f * H * H)
                                seed = (g.unit() + seed * .08f).unit();
                        }
                        // Eight oriented dyads per cell. The gradient basis here is H times
                        // the physical gradient, so the target normal derivative also includes H.
                        float gram[8][8] = {};
                        float rv[8] = {};
                        int s0 = max(1, step / quad);
                        int taps = 0;

                        for (int dz = 0; dz < step; dz += s0)
                            for (int dy = 0; dy < step; dy += s0)
                                for (int dx = 0; dx < step; dx += s0) {
                                    int xx = (X0 + ix * H) / 4 + dx + s0 / 2,
                                        yy = (Y0 + iy * H) / 4 + dy + s0 / 2,
                                        zz = (Z0 + iz * H) / 4 + dz + s0 / 2;
                                    auto f = l.at(zz, yy, xx);
                                    taps++;
                                    if (!f || !l.d[f])
                                        continue;
                                    float a = (l.nx[f] - 128) * (1.f / 127),
                                          b = (l.ny[f] - 128) * (1.f / 127);
                                    V nr = V{a, b, std::sqrt(std::max(0.f, 1.f - a * a - b * b))}
                                               .unit();
                                    if (nr.dot(seed) < 0)
                                        nr = nr * (-1);
                                    float mag = std::min(.15f, l.d[f] * .001f * factor);
                                    float conf = std::min(1.f, mag * 70.f);
                                    float xx0 = ((dx + s0 / 2.f) / step * 2 - 1),
                                          yy0 = ((dy + s0 / 2.f) / step * 2 - 1),
                                          zz0 = ((dz + s0 / 2.f) / step * 2 - 1);
                                    V v[8], mv[8];
                                    for (int j = 0; j < 8; j++) {
                                        float Xw = 1 + xi[j] * xx0, Yw = 1 + eta[j] * yy0,
                                              Zw = 1 + zeta[j] * zz0;
                                        v[j] = V{xi[j] * Yw * Zw, eta[j] * Xw * Zw,
                                                 zeta[j] * Xw * Yw} *
                                               .25f;
                                        mv[j] = (v[j] * tangency +
                                                 nr * ((nw - tangency) * nr.dot(v[j]))) *
                                                conf;
                                        rv[j] += mv[j].dot(swirl + nr * (mag * H));
                                        for (int k = 0; k <= j; k++)
                                            gram[j][k] += v[k].dot(mv[j]);
                                    }
                                }
                        float a = 1.f / taps;
                        float smooth = stab;
                        for (int j = 0; j < 8; j++) {
                            int f = idx + corner[j];
                            rhs[f] += rv[j] * a;
                            for (int k = 0; k <= j; k++) {
                                // Membrane regularisation of the residual, not of absolute height.
                                int mask = j ^ k;
                                float smoothTerm =
                                    mask == 0
                                        ? 3.f
                                        : ((mask == 1 || mask == 2 || mask == 4) ? -1.f : 0.f);
                                float elastic = smooth * smoothTerm * .25f;
                                float wt = gram[j][k] * a + elastic;
                                rhs[f] += elastic * prev[idx + corner[k]];
                                if (j != k)
                                    rhs[idx + corner[k]] += elastic * prev[f];
                                mat[f].v[map[j][k]] += wt;
                                if (j != k)
                                    mat[idx + corner[k]].v[map[k][j]] += wt;
                            }
                        }
                    }
        }
    }
};

py::tuple fit(Arr<float> base, std::array<int, 3> origin, int step, Arr<float> axis,
              Arr<uint8_t> nx, Arr<uint8_t> ny, Arr<uint8_t> density, Arr<int> table,
              Arr<float> obs, float tangency, float factor, float membrane, float normal_weight,
              float ridge, int iterations, float tolerance) {
    if (base.ndim() != 3 || base.size() > 38000000 || base.shape(0) < 3 || base.shape(1) < 3 ||
        base.shape(2) < 3 || (step != 8 && step != 16) || axis.ndim() != 2 || axis.shape(1) != 2 ||
        axis.size() > 1000000 || obs.ndim() != 2 || obs.shape(1) != 5 || obs.shape(0) > 30000000 ||
        table.ndim() != 3 || !table.size() || table.size() > 1000000 || nx.ndim() != 4 ||
        nx.shape(1) != 32 || nx.shape(2) != 32 || nx.shape(3) != 32 || nx.size() != ny.size() ||
        nx.size() != density.size())
        throw std::invalid_argument("Wrong field, observation or slab dimensions");
    for (int i : origin)
        if (i < 0 || i > 100000 || i % 4)
            throw std::invalid_argument("Invalid lattice origin");
    if (origin[2] + (base.shape(0) - 1) * step >= axis.shape(0))
        throw std::invalid_argument("Insufficient axis coverage");
    for (float v : {tangency, factor, membrane, normal_weight, ridge, tolerance})
        if (!std::isfinite(v) || v < 0 || v > 100)
            throw std::invalid_argument("Invalid fit weight");
    if (ridge < 1e-6 || iterations < 1 || iterations > 200 || tolerance <= 0)
        throw std::invalid_argument("Invalid solver settings");
    for (int j = 0; j < table.size(); j++)
        if (table.data()[j] < 0 || table.data()[j] >= nx.shape(0))
            throw std::invalid_argument("Bad field brick index");
    for (auto xs : {&axis, &base, &obs})
        for (int i = 0; i < xs->size(); i++)
            if (!(std::abs(xs->data()[i]) <= 1000000.f))
                throw std::invalid_argument("Invalid position, value or weight");
    for (int j = 0; j < obs.shape(0); j++)
        if (obs.data()[j * 5 + 4] < 0)
            throw std::invalid_argument("Negative observation weight");
    Arr<float> values({base.shape(0), base.shape(1), base.shape(2)});
    auto *vals = values.mutable_data();
    std::copy_n(base.data(), base.size(), vals);
    System sys(base.shape(2), base.shape(1), base.shape(0), step, origin[0], origin[1], origin[2]);
    Las las{nx.data(),           ny.data(),           density.data(),      table.data(),
            int(table.shape(2)), int(table.shape(1)), int(table.shape(0)), 32};
    sys.populate(las, axis.data(), tangency, factor, membrane, normal_weight, vals);
    for (int j = 0; j < obs.shape(0); j++) {
        const auto *p = obs.data() + 5 * j;
        sys.anchor({p[0], p[1], p[2]}, p[3], p[4]);
    }
    for (int i = 0; i < sys.n; i++) {
        sys.mat[i].v[13] += ridge;
        sys.rhs[i] += ridge * vals[i];
    }
    sys.build_mg(7);
    auto result = sys.solve(vals, iterations, tolerance);
    if (!std::isfinite(result.second))
        throw std::runtime_error("Diverged in spatial solve");
    return py::make_tuple(values, result.first, result.second);
}
} // namespace spatial
void bind_spatial(pybind11::module_ &m) {
    m.def("fit_slab", &spatial::fit, "Fit a trilinear winding-height field on one slab.");
}
