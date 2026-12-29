// SPDX-License-Identifier: MIT
// Turn-difference constraints from skeletons in parallel XY sections.
// Two nearby observations can meet across a seam. Edge offsets therefore
// combine a whole-turn lift with the estimated number of intervening gaps.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>
namespace links {
namespace py = pybind11;
template <typename T> using Arr = py::array_t<T, py::array::c_style | py::array::forcecast>;
using std::vector;

struct V {
    float x = 0, y = 0, z = 0;
    V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
    V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
    V operator*(float b) const { return {x * b, y * b, z * b}; }
    float dot(V b) const { return x * b.x + y * b.y + z * b.z; }
    float norm2() const { return dot(*this); }
    float norm() const { return std::sqrt(norm2()); }
    V unit() const { return *this * (1.f / std::max(1.e-10f, norm())); }
};
// Decode an unoriented normal and sign-align every trilinear tap separately
// before interpolation. Averaging unsigned directions can cancel real folds.
struct Las {
    const uint8_t *nx, *ny, *mag;
    const int32_t *table;
    int Z, Y, X;
    float grid;
    int brick;
    void at(V p, V seed, V &n, float &d) const {
        p = p * (1 / grid);
        int x = p.x, y = p.y, z = p.z;
        float Xf = p.x - x, Yf = p.y - y, Zf = p.z - z;
        V s;
        float w = 0;
        d = 0;
        if (x >= 0 && y >= 0 && z >= 0 && x + 1 < X * brick && y + 1 < Y * brick &&
            z + 1 < Z * brick) {
            for (int k = 0; k < 2; k++)
                for (int j = 0; j < 2; j++)
                    for (int i = 0; i < 2; i++) {
                        int iz = z + k, iy = y + j, ix = x + i;
                        auto b = table[((iz / brick) * Y + iy / brick) * X + ix / brick];
                        if (!b)
                            continue;
                        size_t h =
                            (((size_t(b) * brick + iz % brick) * brick + iy % brick) * brick +
                             ix % brick);
                        if (nx[h] == 0 && ny[h] == 0)
                            continue;
                        float a = (int(nx[h]) - 128) * (1.f / 127),
                              c = (int(ny[h]) - 128) * (1.f / 127);
                        V v{a, c, std::sqrt(std::max(0.f, 1 - a * a - c * c))};
                        float q = (k ? Zf : 1 - Zf) * (j ? Yf : 1 - Yf) * (i ? Xf : 1 - Xf);
                        if (v.dot(seed) < 0)
                            v = v * (-1);
                        s = s + v * q;
                        d += mag[h] * q;
                        w += q;
                    }
        }
        if (w > .05f && s.norm2() > .04 * w * w) {
            n = s.unit();
            d = d / w * .001f;
        } else {
            n = seed;
            d = 0;
        }
    }
};
struct Mark {
    V p, n;
    float d, a; // a is continuously lifted angular correction, relative to node
    int idx;
};
// label[j] - label[i] should equal k. kind identifies the source:
// 0 continuation, 1 tangent within a slice, 2 tangent across slices,
// 3 one nearby winding, 4 more than one winding.
struct E {
    int i, j, k, kind;
    float w;
};
struct ESum {
    vector<E> v;
    void add(int i, int j, int k, int kind, float w) {
        if (w < .001 || i == j)
            return;
        if (i > j) {
            std::swap(i, j);
            k = -k;
        }
        v.push_back(E{i, j, k, kind, w});
    }
    void reduce() {
        std::sort(v.begin(), v.end(), [](auto a, auto b) {
            if (a.i != b.i)
                return a.i < b.i;
            if (a.j != b.j)
                return a.j < b.j;
            if (a.k != b.k)
                return a.k < b.k;
            return a.kind < b.kind;
        });
        int h = 0;
        for (auto e : v) {
            if (h && v[h - 1].i == e.i && v[h - 1].j == e.j && v[h - 1].k == e.k &&
                v[h - 1].kind == e.kind)
                v[h - 1].w += e.w;
            else
                v[h++] = e;
        }
        v.resize(h);
        v.shrink_to_fit();
    }
};
constexpr float tau = 6.283185307179586f;
inline float sq(float a) { return a * a; }
struct Plane {
    int z;
    vector<int> ids;
    vector<Mark> m;
    ESum e;
    int start;
    int X, Y;
    static constexpr int step = 28;
    vector<int> head, prev;
    void build() {
        head.assign(X * Y, -1);
        prev.resize(m.size());
        for (int j = 0; j < (int)m.size(); j++) {
            auto p = m[j].p;
            int k = int(p.y / step) * X + int(p.x / step);
            prev[j] = head[k];
            head[k] = j;
        }
    }
    // Bucket matching costs O(points times local occupancy). Restrict links
    // between adjacent z slices to tangential, same-sheet constraints.
    void connect(const Plane &b, float scale) {
        bool self = &b == this;
        float dz = std::abs(z - b.z);
        if (dz > 22)
            return;
        const float zscale = std::min(1.f, 8 / std::max(dz, 1.f));
        for (auto &u : m) {
            int c = int(u.p.y / step) * b.X + int(u.p.x / step);
            int nearest[2] = {-1, -1};
            float best[2] = {1e6, 1e6};
            float masses[2] = {};
            float reliab[2] = {};
            for (int h = -1; h <= 1; h++)
                for (int k = -1; k <= 1; k++) {
                    int cell = c + h * b.X + k;
                    if (cell < 0 || cell >= b.X * b.Y)
                        continue;
                    for (int vi = b.head[cell]; vi != -1; vi = b.prev[vi]) {
                        const Mark &v = b.m[vi];
                        if (u.idx == v.idx)
                            continue;
                        V del = v.p - u.p;
                        float len2 = del.norm2();
                        if (len2 - (dz * dz) > step * step)
                            continue;
                        float ndot = u.n.dot(v.n);
                        if (ndot < .45f)
                            continue;
                        float sn = std::sqrt(2 / (1 + ndot));
                        float h0 = u.n.dot(del), h1 = v.n.dot(del);
                        float dn = (h0 + h1) * .5f * sn;
                        float err = std::abs(h0 - h1);
                        float p = std::abs(dn);
                        float density = scale * std::max(.018f, (u.d + v.d) * .5f);
                        float mass = p * density;
                        int lift = -std::lround(v.a - u.a);
                        if (!self || u.idx < v.idx) {
                            if (p < 6 && mass < .47f && len2 < sq(self ? 22.f : 1.25f * dz + 11)) {
                                float sigma = 1.55f + dz * .045f;
                                float conf =
                                    std::exp(-.5f * sq(p / sigma) - .5f * sq(mass / .18f) -
                                             .5f * sq(err / (3 + dz * .18f)) - (1 - ndot) * 5.f -
                                             (len2 - dz * dz) / (self ? 260 : 165));
                                e.add(u.idx, v.idx, lift, self ? 1 : 2, conf * zscale);
                            }
                        }
                        if (!self || p < 5.5f || ndot < .61f)
                            continue;
                        float off = std::max(0.f, len2 - p * p);
                        if (off > 120.f)
                            continue;
                        float dist = p + off * .14f;
                        int d = dn > 0;
                        if (dist < best[d]) {
                            best[d] = dist;
                            nearest[d] = vi;
                            masses[d] = mass;
                            reliab[d] = std::exp(-off / 94.f - (1 - ndot) * 4 - sq(err / 6));
                        }
                    }
                }
            // A near-normal ray gets at most one candidate in each direction.
            for (int d = 0; d < 2; d++)
                if (nearest[d] >= 0) {
                    auto &v = b.m[nearest[d]];
                    int lift = -std::lround(v.a - u.a);
                    float mass = masses[d];
                    int jump = std::max(1, int(std::lround(mass)));
                    float w = reliab[d] * std::exp(-.5f * sq((mass - jump) / .285f));
                    if (jump > 1)
                        w *= .36f;
                    e.add(u.idx, v.idx, lift + (d ? jump : -jump), jump == 1 ? 3 : 4, w);
                }
        }
    }
};
py::tuple graph(Arr<int> points, Arr<int64_t> offsets, Arr<int> ids, Arr<float> umbs,
                Arr<uint8_t> nx, Arr<uint8_t> ny, Arr<uint8_t> mag, Arr<int> table, int sample,
                int split) {
    constexpr int sense = -1, jumps = 1;
    constexpr float grid = 4.f, scale = .79f;
    if (points.ndim() != 2 || points.shape(1) != 3 || points.shape(0) > 150000000 ||
        offsets.ndim() != 1 || ids.ndim() != 1 || ids.size() > 1000000 || umbs.ndim() != 2 ||
        umbs.shape(1) != 2 || nx.ndim() != 4 || nx.shape(1) != 32 || nx.shape(2) != 32 ||
        nx.shape(3) != 32 || nx.size() != mag.size() || nx.size() != ny.size() ||
        table.ndim() != 3 || table.size() > 1000000)
        throw std::invalid_argument("Bad track or field dimensions");
    if (sample < 1 || sample > 32 || split < 8 || split > 8192)
        throw std::invalid_argument("Invalid track sampling parameters");
    for (int j = 0; j < table.size(); j++)
        if (table.data()[j] < 0 || table.data()[j] >= nx.shape(0))
            throw std::invalid_argument("Field brick index out of range");

    const int *pts = points.data();
    const int64_t *o = offsets.data();
    auto c = umbs.unchecked<2>();
    Las las{nx.data(),           ny.data(),           mag.data(),          table.data(),
            int(table.shape(0)), int(table.shape(1)), int(table.shape(2)), grid,
            int(nx.shape(1))};
    vector<Plane> planes;
    int count = 0;
    int X = 0, Y = 0;
    for (int a = 0; a < ids.size(); a++) {
        int t = ids.data()[a];
        if (t < 0 || int64_t(t) + 1 >= offsets.size() || o[t] < 0 || o[t + 1] <= o[t] ||
            o[t + 1] > points.shape(0) || o[t + 1] - o[t] > 1000000 ||
            (a > 0 && o[t] < o[ids.data()[a - 1] + 1]))
            throw std::invalid_argument(
                "Track offsets must identify increasing, disjoint nonempty runs");
        int z = pts[o[t] * 3];
        if (z < 0 || z >= umbs.shape(0) || !std::isfinite(c(z, 0)) || !std::isfinite(c(z, 1)))
            throw std::invalid_argument("No axis value on this section");
        for (auto j = o[t]; j < o[t + 1]; j++) {
            auto p = pts + 3 * j;
            if (p[0] != z || p[1] < 0 || p[2] < 0 || p[1] >= 4096 || p[2] >= 4096)
                throw std::invalid_argument("Invalid horizontal trace coordinate");
        }
        if (planes.empty() || z != planes.back().z) {
            if (!planes.empty() && z < planes.back().z)
                throw std::runtime_error("non-ascending z");
            planes.emplace_back();
            planes.back().z = z;
            planes.back().start = count;
        }
        planes.back().ids.push_back(t);
        int len = o[t + 1] - o[t];
        count += (len + split - 1) / split;
    }
    if (count > 16000000)
        throw std::invalid_argument("Too many graph nodes for float32 sample ids");
    int H = planes.size();
    Arr<float> node({count, 5});
    auto nd = node.mutable_unchecked<2>();
#pragma omp parallel for schedule(dynamic, 5) reduction(max : X, Y)
    for (int l = 0; l < H; l++) {
        Plane &q = planes[l];
        int idx = q.start;
        V center{c(q.z, 0), c(q.z, 1), 0};
        for (int t : q.ids) {
            int len = o[t + 1] - o[t];
            int parts = (len + split - 1) / split;
            auto at = [&](int i) {
                const int *p = pts + 3 * (o[t] + i);
                return V{p[2] + .5f, p[1] + .5f, p[0] + .5f};
            };
            // Use the voxel centre. Smooth the staircase along the skeleton only,
            // avoiding displacement across a track endpoint or a section boundary.
            float a_prev = 0;
            for (int m = 0; m < parts; m++, idx++) {
                int lo = int64_t(len) * m / parts, hi = int64_t(len) * (m + 1) / parts;
                V middle = at((lo + hi) / 2);
                V r = middle - center;
                float a = sense * std::atan2(r.y, r.x) / tau;
                if (m == 0)
                    a_prev = a;
                else {
                    q.e.add(idx - 1, idx, -std::lround(a - a_prev), 0, 1.f);
                    a_prev = a;
                }
                nd(idx, 0) = middle.x;
                nd(idx, 1) = middle.y;
                nd(idx, 2) = middle.z;
                nd(idx, 3) = a;
                nd(idx, 4) = hi - lo;
                int n = std::max(1, (hi - lo + sample - 1) / sample);
                for (int i = 0; i < n; i++) {
                    int j = lo + int64_t(hi - lo) * (2 * i + 1) / (2 * n);
                    V p = at(j);
                    if (j > 0 && j + 1 < len)
                        p = p * .5f + (at(j - 1) + at(j + 1)) * .25f;
                    V dir = at(std::min(j + 4, len - 1)) - at(std::max(0, j - 4));
                    V guess = V{-dir.y, dir.x, 0}.unit();
                    V radial = p - center;
                    radial.z = 0;
                    if (guess.dot(radial) < 0)
                        guess = guess * (-1.f);
                    V nr;
                    float den = 0;
                    las.at(p, guess, nr, den);
                    if (den <= .006f)
                        den = .068f;
                    float ang = sense * std::atan2(radial.y, radial.x) / tau;
                    ang -= std::round(ang - a);
                    q.m.push_back({p, nr, den, ang, idx});
                    X = std::max(X, (int)p.x + 1);
                    Y = std::max(Y, (int)p.y + 1);
                }
            }
        }
    }
#pragma omp parallel for schedule(dynamic, 6)
    for (int l = 0; l < H; l++) {
        Plane &q = planes[l];
        q.X = X / q.step + 2;
        q.Y = Y / q.step + 2;
        q.build();
    }
#pragma omp parallel for schedule(dynamic, 2)
    for (int l = 0; l < H; l++) {
        for (int j = l; j < std::min(H, l + jumps + 1); j++)
            planes[l].connect(planes[j], scale);
        planes[l].e.reduce();
    }
    int total = 0, nmark = 0;
    for (auto &p : planes) {
        total += p.e.v.size();
        nmark += p.m.size();
    }
    Arr<int> edges({total, 4});
    Arr<float> wt(total);
    Arr<float> marks({nmark, 9});
    int i = 0, j = 0;
    for (auto &q : planes) {
        for (auto &e : q.e.v) {
            int *dst = edges.mutable_data() + 4 * i;
            dst[0] = e.i;
            dst[1] = e.j;
            dst[2] = e.k;
            dst[3] = e.kind;
            wt.mutable_data()[i++] = e.w;
        }
        for (auto &v : q.m) {
            float *out = marks.mutable_data() + 9 * j++;
            out[0] = v.p.x;
            out[1] = v.p.y;
            out[2] = v.p.z;
            out[3] = v.n.x;
            out[4] = v.n.y;
            out[5] = v.n.z;
            out[6] = v.d;
            out[7] = v.a;
            out[8] = float(v.idx);
        }
    }
    return py::make_tuple(node, edges, wt, marks);
}

} // namespace links
void bind_links(pybind11::module_ &m) {
    m.def("links", &links::graph, "Match signed turns between skeleton samples.");
}
