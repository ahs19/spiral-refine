// SPDX-License-Identifier: MIT
// Non-incident contacts of a fixed triangulation. C++17 with signed 128-bit integers.
// Point coordinates are exact integer multiples of a caller-specified common unit.
// The accompanying runner verifies representability before passing a grid.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using I = int32_t;
using L = int64_t;
using Wide = __int128;
using Point = std::array<I, 3>;
using Vec = std::array<L, 3>;
using Tri = std::array<Point, 3>;
using Indices = std::array<int, 3>;

static_assert(sizeof(Point) == 12);
static_assert(std::numeric_limits<int>::digits >= 31);

static Vec diff(const Point &a, const Point &b) {
    return {L(a[0]) - b[0], L(a[1]) - b[1], L(a[2]) - b[2]};
}

static Vec cross(const Vec &a, const Vec &b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

static Wide dot(const Vec &a, const Vec &b) {
    return Wide(a[0]) * b[0] + Wide(a[1]) * b[1] + Wide(a[2]) * b[2];
}

static Vec normal(const Tri &t) { return cross(diff(t[1], t[0]), diff(t[2], t[0])); }

static bool zero(const Vec &v) { return v[0] == 0 && v[1] == 0 && v[2] == 0; }

// The caller rejects coordinates outside [0,2^30) on a grid, or outside
// [-2^29,2^29) for pair tests. Differences are < 2^30 in absolute value.
// Edge cross products are < 2^61 per component, triple products < 2^93.
static L orient(const Point &a, const Point &b, const Point &c, int i, int j) {
    return (L(b[i]) - a[i]) * (L(c[j]) - a[j]) - (L(b[j]) - a[j]) * (L(c[i]) - a[i]);
}

// A strict outside test leaves point and edge contact included.
static bool outside_2d(const Tri &a, const Tri &b, int i, int j) {
    L side = orient(a[0], a[1], a[2], i, j);
    for (int k = 0; k < 3; ++k) {
        bool outside = true;
        for (const Point &p : b) {
            L v = orient(a[k], a[(k + 1) % 3], p, i, j);
            if (side > 0 ? v >= 0 : v <= 0) {
                outside = false;
                break;
            }
        }
        if (outside) return true;
    }
    return false;
}

static bool separated(const Tri &a, const Tri &b, const Vec &n, bool &coplanar) {
    Wide s = dot(n, diff(b[0], a[0]));
    Wide t = dot(n, diff(b[1], a[0]));
    Wide u = dot(n, diff(b[2], a[0]));
    coplanar = s == 0 && t == 0 && u == 0;
    return (s < 0 && t < 0 && u < 0) || (s > 0 && t > 0 && u > 0);
}

// Separating axes of two non-degenerate triangles. In the coplanar
// case the face normals and edge crosses alone are insufficient.
static bool contact(const Tri &a, const Tri &b) {
    const Vec na = normal(a);
    bool coplanar = false;
    if (separated(a, b, na, coplanar)) return false;
    if (coplanar) {
        int d = na[0] ? 0 : na[1] ? 1 : 2;
        int i = (d + 1) % 3, j = (d + 2) % 3;
        return !outside_2d(a, b, i, j) && !outside_2d(b, a, i, j);
    }
    if (separated(b, a, normal(b), coplanar)) return false;
    for (int i = 0; i < 3; ++i) {
        const Vec u = diff(a[(i + 1) % 3], a[i]);
        for (int j = 0; j < 3; ++j) {
            Vec axis = cross(u, diff(b[(j + 1) % 3], b[j]));
            // On this axis the vertices of each selected edge coincide.
            Wide a2 = dot(axis, diff(a[(i + 2) % 3], a[i]));
            Wide b0 = dot(axis, diff(b[j], a[i]));
            Wide b2 = dot(axis, diff(b[(j + 2) % 3], a[i]));
            if (std::min(b0, b2) > std::max(Wide(0), a2) ||
                std::max(b0, b2) < std::min(Wide(0), a2)) return false;
        }
    }
    return true;
}

// Intersect a closed segment with a non-degenerate triangle. A contact
// beyond a shared corner must meet the opposite edge of one of the two
// faces. The outside test uses side planes of the line, and in the
// coplanar case uses the 2D normals of all edges and the segment.
static bool edge_hits_face(const Point &p, const Point &q, const Tri &t) {
    Vec n = normal(t);
    Wide s = dot(n, diff(p, t[0])), u = dot(n, diff(q, t[0]));
    if ((s < 0 && u < 0) || (s > 0 && u > 0)) return false;
    if (s == 0 && u == 0) {
        int d = n[0] ? 0 : n[1] ? 1 : 2;
        int i = (d + 1) % 3, j = (d + 2) % 3;
        if (outside_2d(t, Tri{p, q, q}, i, j)) return false;
        L a = orient(p, q, t[0], i, j);
        L b = orient(p, q, t[1], i, j);
        L c = orient(p, q, t[2], i, j);
        return !(std::min({a, b, c}) > 0 || std::max({a, b, c}) < 0);
    }
    Vec v = diff(q, p);
    Vec a = diff(t[0], p), b = diff(t[1], p), c = diff(t[2], p);
    Wide r0 = dot(v, cross(a, b)), r1 = dot(v, cross(b, c)), r2 = dot(v, cross(c, a));
    return std::min({r0, r1, r2}) >= 0 || std::max({r0, r1, r2}) <= 0;
}

// Distinct faces on a common edge can overlap beyond that edge only
// when they are coplanar and both remaining vertices are on one side.
static bool beyond_incidence(const Indices &f, const Indices &g, const Tri &a, const Tri &b,
                             int i, int j) {
    int x = (i + 1) % 3, y = (i + 2) % 3;
    int z = (j + 1) % 3, w = (j + 2) % 3;
    if (f[x] == g[z] || f[x] == g[w] || f[y] == g[z] || f[y] == g[w]) {
        if (f[x] != g[z] && f[x] != g[w]) std::swap(x, y);
        if (f[x] != g[z]) std::swap(z, w);
        Vec n = normal(a);
        if (dot(n, diff(b[w], a[i])) != 0) return false;
        int d = n[0] ? 0 : n[1] ? 1 : 2;
        int r = (d + 1) % 3, s = (d + 2) % 3;
        return (orient(a[i], a[x], a[y], r, s) > 0) == (orient(a[i], a[x], b[w], r, s) > 0);
    }
    return edge_hits_face(a[x], a[y], b) || edge_hits_face(b[z], b[w], a);
}

struct Box {
    Point lo, hi;
    void add(const Point &p) {
        for (int i = 0; i < 3; ++i) {
            lo[i] = std::min(lo[i], p[i]);
            hi[i] = std::max(hi[i], p[i]);
        }
    }
    bool overlaps(const Box &b) const {
        for (int i = 0; i < 3; ++i)
            if (lo[i] > b.hi[i] || hi[i] < b.lo[i]) return false;
        return true;
    }
};

struct Item {
    Box box;
    int id;
};

struct Node {
    Box box;
    int begin, end;
    int left = -1, right = -1;
    int size() const { return end - begin; }
    bool leaf() const { return left < 0; }
};

struct Grid {
    int rows;
    int cols;
    int alternate;
    int span;
    std::vector<Point> xyz;
    std::ofstream out;
    L quads = 0, degenerate = 0, boxes = 0, incident = 0, tested = 0, hits = 0;
    L extended = 0, incompatible = 0;
    int factor() const { return alternate == 2 ? 4 : 2; }

    Grid(int h, int w, int alt, int span_, const char *file, const char *dest)
        : rows(h), cols(w), alternate(alt), span(span_), out(dest) {
        if (h < 2 || w < 2 || L(h) * w > 50000000 || (alt < 0 || alt > 2) || span <= 0)
            throw std::invalid_argument("Invalid grid or options");
        if (!out) throw std::runtime_error("Cannot open output");
        std::ifstream in(file, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open grid");
        xyz.resize(h * w);
        if (!in.read(reinterpret_cast<char *>(xyz.data()), xyz.size() * sizeof(Point)) ||
            in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("Grid size mismatch");
        for (const Point &p : xyz) {
            if (p == Point{-1, -1, -1}) continue;
            for (auto x : p)
                if (x < 0 || x >= (1 << 30)) throw std::runtime_error("Invalid coordinate");
        }
    }

    Indices indices(int id) const {
        int a = id / factor(), b = a + 1, c = a + cols, d = c + 1;
        if (alternate == 1 || (alternate == 2 && id % 4 >= 2))
            return id % 2 ? Indices{c, a, d} : Indices{b, d, a};
        return id % 2 ? Indices{d, c, b} : Indices{a, b, c};
    }

    Tri points(Indices f) const { return {xyz[f[0]], xyz[f[1]], xyz[f[2]]}; }

    Box bounds(int id) const {
        auto f = indices(id);
        Box b{xyz[f[0]], xyz[f[0]]};
        b.add(xyz[f[1]]);
        b.add(xyz[f[2]]);
        return b;
    }

    // The first common z slab owns a pair even when the contact itself
    // is in a later slab. Test the complete triangles, without clipping.
    void pair(const Item &a, const Item &b, int slab) {
        if (!a.box.overlaps(b.box) || std::max(a.box.lo[2], b.box.lo[2]) / span != slab) return;
        ++boxes;
        // In combined mode the two diagonal choices inside one cell
        // cannot coexist. The two halves of each choice still can.
        if (alternate == 2 && a.id / 4 == b.id / 4 && a.id / 2 != b.id / 2) {
            ++incompatible;
            return;
        }
        auto f = indices(a.id), g = indices(b.id);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                if (f[i] != g[j]) continue;
                ++incident;
                if (alternate == 2 && beyond_incidence(f, g, points(f), points(g), i, j)) {
                    ++extended;
                    out << std::min(a.id, b.id) << '\t' << std::max(a.id, b.id) << '\n';
                }
                return;
            }
        }
        ++tested;
        if (contact(points(f), points(g))) {
            ++hits;
            out << std::min(a.id, b.id) << '\t' << std::max(a.id, b.id) << '\n';
        }
    }
};

// A binary tree over closed boxes. Each split partitions the item array,
// including ties at the median. Equal-subtree traversal visits (left,right)
// once. Between different subtrees, split only one side at each step.
struct Tree {
    Grid &grid;
    int slab;
    std::vector<Item> items;
    std::vector<Node> nodes;

    Tree(Grid &g, int i, const std::vector<int> &ids) : grid(g), slab(i) {
        items.reserve(ids.size());
        for (int id : ids) items.push_back({grid.bounds(id), id});
        nodes.reserve(items.size() / 2 + 8);
        build(0, static_cast<int>(items.size()));
    }

    int build(int lo, int hi) {
        Box bounds = items[lo].box;
        for (int i = lo + 1; i < hi; ++i) {
            bounds.add(items[i].box.lo);
            bounds.add(items[i].box.hi);
        }
        int n = static_cast<int>(nodes.size());
        nodes.push_back({bounds, lo, hi});
        if (hi - lo <= 8) return n;
        int axis = 0;
        for (int i = 1; i < 3; ++i)
            if (bounds.hi[i] - bounds.lo[i] > bounds.hi[axis] - bounds.lo[axis]) axis = i;
        int mid = lo + (hi - lo) / 2;
        std::nth_element(items.begin() + lo, items.begin() + mid, items.begin() + hi,
                         [axis](const Item &a, const Item &b) {
                             auto s = a.box.lo[axis] + a.box.hi[axis];
                             auto t = b.box.lo[axis] + b.box.hi[axis];
                             return s != t ? s < t : a.id < b.id;
                         });
        int l = build(lo, mid);
        int r = build(mid, hi);
        nodes[n].left = l;
        nodes[n].right = r;
        return n;
    }

    void visit(int i, int j) {
        const auto &a = nodes[i];
        const auto &b = nodes[j];
        if (i != j && !a.box.overlaps(b.box)) return;
        if (a.leaf() && b.leaf()) {
            for (int x = a.begin; x < a.end; ++x)
                for (int y = (i == j ? x + 1 : b.begin); y < b.end; ++y)
                    grid.pair(items[x], items[y], slab);
        } else if (i == j) {
            visit(a.left, a.left);
            visit(a.left, a.right);
            visit(a.right, a.right);
        } else if (!a.leaf() && (b.leaf() || a.size() >= b.size())) {
            visit(a.left, j);
            visit(a.right, j);
        } else {
            visit(i, b.left);
            visit(i, b.right);
        }
    }
};

static void run(Grid &g) {
    std::vector<std::vector<int>> slabs;
    for (int row = 0; row + 1 < g.rows; ++row) {
        for (int col = 0; col + 1 < g.cols; ++col) {
            int i = row * g.cols + col;
            if (g.xyz[i][0] < 0 || g.xyz[i + 1][0] < 0 || g.xyz[i + g.cols][0] < 0 ||
                g.xyz[i + g.cols + 1][0] < 0) continue;
            ++g.quads;
            for (int id = g.factor() * i; id < g.factor() * (i + 1); ++id) {
                Tri t = g.points(g.indices(id));
                if (zero(normal(t))) {
                    ++g.degenerate;
                    continue;
                }
                int first = std::min({t[0][2], t[1][2], t[2][2]}) / g.span;
                int last = std::max({t[0][2], t[1][2], t[2][2]}) / g.span;
                if (last > 100000 || last - first > 128)
                    throw std::runtime_error("Increase slab size");
                if (static_cast<int>(slabs.size()) <= last) slabs.resize(last + 1);
                for (int s = first; s <= last; ++s) slabs[s].push_back(id);
            }
        }
    }
    if (g.degenerate) throw std::runtime_error("Zero-area triangles: " + std::to_string(g.degenerate));
    for (int k = 0; k < static_cast<int>(slabs.size()); ++k) {
        if (slabs[k].empty()) continue;
        Tree(g, k, slabs[k]).visit(0, 0);
        std::vector<int>().swap(slabs[k]);
    }
    g.out.close();
    if (!g.out || g.boxes != g.incident + g.tested + g.incompatible) throw std::runtime_error("Invalid output");
    std::cout << "{\"quads\":" << g.quads << ",\"triangles\":" << g.factor() * g.quads
              << ",\"zero_area\":" << g.degenerate << ",\"overlapping_boxes\":" << g.boxes
              << ",\"incident_pairs\":" << g.incident << ",\"tested_pairs\":" << g.tested
              << ",\"nonincident_contacts\":" << g.hits;
    if (g.alternate == 2)
        std::cout << ",\"incompatible_pairs\":" << g.incompatible
                  << ",\"beyond_incidence\":" << g.extended;
    std::cout << "}\n";
}

static void pairs() {
    while (std::cin >> std::ws && std::cin.peek() != std::char_traits<char>::eof()) {
        Tri a, b;
        for (Tri *t : {&a, &b})
            for (Point &p : *t)
                for (auto &x : p)
                    if (!(std::cin >> x) || x < -(1 << 29) || x >= (1 << 29))
                        throw std::invalid_argument("Expected bounded integer triples");
        if (zero(normal(a)) || zero(normal(b))) throw std::invalid_argument("Zero area in pair");
        std::cout << int(contact(a, b)) << '\n';
    }
}

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--pairs") {
            pairs();
        } else if (argc == 7) {
            Grid g(std::stoi(argv[1]), std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]),
                   argv[5], argv[6]);
            run(g);
        } else {
            throw std::invalid_argument("Expected rows cols diagonal z-span input.bin hits.tsv");
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
