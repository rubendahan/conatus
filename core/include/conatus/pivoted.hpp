// Row-pivoted elimination of a WHOLE bordered banded system, border rows included, and the scaling
// that makes its decisions independent of units. Used by BorderedBanded (banded.hpp) for the
// systems whose interior block is much worse conditioned than the system itself.
//
// Storage. Rows: the r border rows first (dense), then the bulk rows, whose nonzeros lie in a band
// [i - kl, i + ku] of the leading nb = n - q columns; the last q columns are dense (q = 0, or the r
// columns of a column border). A window of w = max(kl + 1, r) rows is active; at column j the
// largest entry of the window is the pivot, wherever it is: a border row too. Every combination of
// rows met in the elimination is, beyond the bw = w + ku columns of the window, a combination of
// the r border rows, because a bulk row has no entry of its own there. Each row therefore
// carries bw explicit entries, r coefficients of the border rows and q dense entries: factors in
// O(n (kl + r)(kl + ku + r)) operations and O(n (kl + ku + r)) memory, although the triangular factor is
// full. This is Gaussian elimination with partial pivoting, entry by entry; the tails are not
// formed. (Independent derivation; the idea of carrying the fill of dense boundary rows in
// low-rank form is classical for spectral methods.)
//
// Solves. The multipliers of step j act on the slots of the window, no row index is stored. The
// transposed solve runs the same factors backwards.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <vector>

#include "conatus/lapack.hpp"

namespace conatus {

// Conjugate-gradient sweeps of the first stage of unit_scaling at most, and the mean square error of its
// exponents (in units of log2) at which it stops.
inline constexpr int LOG_SCALING_SWEEPS = 200;
inline constexpr double LOG_SCALING_TOL = 1e-10;
// Sweeps of its second stage at most, and the spread of the changes of one sweep, as a ratio of the
// squared factors, at which it stops.
inline constexpr int BALANCE_SWEEPS = 50;
inline constexpr double BALANCE_RATIO = 1.15;

// Row and column factors d, c that give every row and column of D A C a 2-norm near 1. D A C is the
// same whatever the unit of each unknown and the factor of each equation, which is not true of the
// usual scaling by largest entries: that one stops at one of many matrices with rows and columns of size 1,
// and which one depends on the matrix it starts from. Two stages:
// 1. the least squares of log2 |A_ij| + log2 d_i + log2 c_j over the nonzero entries, whose scaled matrix
//    is the same for all units, but where an entry of 1e-17 (the end of a coefficient's expansion) counts
//    as much as one of size 1;
// 2. from there, rows and columns divided by their 2-norms in turn, where such entries count for
//    nothing. Its number of sweeps depends on the first stage only, hence not on the units either.
template <class CsrT>
void unit_scaling(const CsrT& A, std::vector<double>& d, std::vector<double>& c) {
    const int n = A.n;
    std::vector<double> f(A.data.size(), 0.0);
    std::vector<double> cnt(2 * static_cast<std::size_t>(n), 0.0), b(cnt), x(cnt), s(cnt), p(cnt), q(cnt);
    for (int i = 0; i < n; ++i)
        for (int k = A.indptr[i]; k < A.indptr[i + 1]; ++k) {
            const double a = std::abs(A.data[k]);
            if (a == 0.0) continue;
            f[k] = std::log2(a);
            cnt[i] += 1.0;
            cnt[n + A.indices[k]] += 1.0;
            b[i] -= f[k];
            b[n + A.indices[k]] -= f[k];
        }
    auto apply = [&](const std::vector<double>& v, std::vector<double>& out) {
        for (int i = 0; i < 2 * n; ++i) out[i] = cnt[i] * v[i];
        for (int i = 0; i < n; ++i)
            for (int k = A.indptr[i]; k < A.indptr[i + 1]; ++k) {
                if (std::abs(A.data[k]) == 0.0) continue;
                out[i] += v[n + A.indices[k]];
                out[n + A.indices[k]] += v[i];
            }
    };
    auto precond = [&](const std::vector<double>& v, std::vector<double>& out) {
        double g = 0.0;
        for (int i = 0; i < 2 * n; ++i) {
            out[i] = cnt[i] > 0.0 ? v[i] / cnt[i] : 0.0;
            g += v[i] * out[i];
        }
        return g;
    };
    double g = precond(b, s);
    p = s;
    for (int it = 0; it < LOG_SCALING_SWEEPS && g > LOG_SCALING_TOL * n; ++it) {
        apply(p, q);
        double pq = 0.0;
        for (int i = 0; i < 2 * n; ++i) pq += p[i] * q[i];
        if (!(pq > 0.0)) break;
        const double al = g / pq;
        for (int i = 0; i < 2 * n; ++i) {
            x[i] += al * p[i];
            b[i] -= al * q[i];
        }
        const double g1 = precond(b, s);
        for (int i = 0; i < 2 * n; ++i) p[i] = s[i] + g1 / g * p[i];
        g = g1;
    }
    // squares of the entries; rows first divided by their largest entry, so that no square overflows
    std::vector<double>& sq = f;
    for (int i = 0; i < n; ++i) {
        double top = 0.0;
        for (int k = A.indptr[i]; k < A.indptr[i + 1]; ++k) {
            sq[k] = std::abs(A.data[k]) == 0.0 ? 0.0 : std::exp2(sq[k] + x[i] + x[n + A.indices[k]]);
            top = std::max(top, sq[k]);
        }
        if (!(top > 0.0)) continue;
        x[i] -= std::log2(top);
        for (int k = A.indptr[i]; k < A.indptr[i + 1]; ++k) sq[k] = (sq[k] / top) * (sq[k] / top);
    }
    std::vector<double> dd(n, 1.0), cc(n, 1.0), sum(n);      // squares of the factors
    // v[i] = 1 / s[i]; true when the ratios of new to old factors lie within BALANCE_RATIO of each other
    auto update = [n](std::vector<double>& v, const std::vector<double>& s) {
        double lo = std::numeric_limits<double>::infinity(), hi = 0.0;
        for (int i = 0; i < n; ++i) {
            if (!(s[i] > 0.0) || !std::isfinite(1.0 / s[i])) continue;       // an empty row or column
            const double ratio = 1.0 / (s[i] * v[i]);
            lo = std::min(lo, ratio);
            hi = std::max(hi, ratio);
            v[i] = 1.0 / s[i];
        }
        return hi <= BALANCE_RATIO * lo;
    };
    for (int it = 0; it < BALANCE_SWEEPS; ++it) {
        for (int i = 0; i < n; ++i) {
            double t = 0.0;
            for (int k = A.indptr[i]; k < A.indptr[i + 1]; ++k) t += sq[k] * cc[A.indices[k]];
            sum[i] = t;
        }
        const bool rows = update(dd, sum);
        std::fill(sum.begin(), sum.end(), 0.0);
        for (int i = 0; i < n; ++i)
            for (int k = A.indptr[i]; k < A.indptr[i + 1]; ++k) sum[A.indices[k]] += sq[k] * dd[i];
        const bool cols = update(cc, sum);
        if (rows && cols) break;
    }
    d.resize(n);
    c.resize(n);
    for (int i = 0; i < n; ++i) {
        d[i] = std::exp2(x[i]) * std::sqrt(dd[i]);
        c[i] = std::exp2(x[n + i]) * std::sqrt(cc[i]);
    }
}

// Do the factors d, c, computed for a neighbour of A (the same operators at a time step up to a factor
// sqrt(2) away), still give every row and column of D A C the size they were computed for? Its 2-norms lie in
// [1 / SCALING_BAND, SCALING_BAND]. One pass over the entries, where unit_scaling takes about 70. False when
// entries cancel in A and not in its neighbour, or the reverse.
inline constexpr double SCALING_BAND = 4.0;
template <class CsrT>
bool scaling_holds(const CsrT& A, const double* d, const double* c) {
    std::vector<double> col(A.n, 0.0);
    const double hi = SCALING_BAND * SCALING_BAND, lo = 1.0 / hi;
    auto outside = [&](double s) { return !(s >= lo && s <= hi); };          // true for a NaN too
    for (int i = 0; i < A.n; ++i) {
        double row = 0.0;
        for (int k = A.indptr[i]; k < A.indptr[i + 1]; ++k) {
            const double s = std::norm(A.data[k] * (d[i] * c[A.indices[k]]));
            row += s;
            col[A.indices[k]] += s;
        }
        if (outside(row)) return false;
    }
    return std::none_of(col.begin(), col.end(), outside);
}

// Ruiz's iteration in the max norm on an n x m matrix of absolute values v (changed here): each sweep divides every row
// and column by the power of two nearest the square root of its largest entry, until all of these lie in
// [1 / band, band]. The loop of python/conatus/discretize/equation_scale.py, equilibration_factors.
inline void max_scaling(int n, int m, const int* indptr, const int* indices, std::vector<double>& v, int sweeps,
                        double band, double* r, double* c) {
    std::fill_n(r, n, 1.0);
    std::fill_n(c, m, 1.0);
    std::vector<double> row(n), col(m);
    auto within = [band](const std::vector<double>& x) {
        return std::all_of(x.begin(), x.end(), [band](double t) { return !(t > 0.0) || (t >= 1.0 / band && t <= band); });
    };
    auto factor = [](double t) { return t > 0.0 ? std::exp2(-std::rint(0.5 * std::log2(t))) : 1.0; };
    for (int it = 0; it < sweeps; ++it) {
        std::fill(row.begin(), row.end(), 0.0);
        std::fill(col.begin(), col.end(), 0.0);
        for (int i = 0; i < n; ++i)
            for (int k = indptr[i]; k < indptr[i + 1]; ++k) {
                row[i] = std::max(row[i], v[k]);
                col[indices[k]] = std::max(col[indices[k]], v[k]);
            }
        if (within(row) && within(col)) return;
        std::transform(row.begin(), row.end(), row.begin(), factor);
        std::transform(col.begin(), col.end(), col.begin(), factor);
        for (int i = 0; i < n; ++i)
            for (int k = indptr[i]; k < indptr[i + 1]; ++k) v[k] = row[i] * v[k] * col[indices[k]];
        for (int i = 0; i < n; ++i) r[i] *= row[i];
        for (int j = 0; j < m; ++j) c[j] *= col[j];
    }
}

// Does the largest entry of every row and column of D (a M + b L) C lie in [1 / band, band]? The sum is not
// assembled. False when a row or a column is empty.
template <class CsrT>
bool maxima_within(const CsrT& M, const CsrT& L, double a, double b, const double* d, const double* c, double band) {
    using T = typename decltype(CsrT::data)::value_type;
    const int n = M.n;
    std::vector<double> col(n, 0.0);
    std::vector<T> sum(n, T(0));                              // the row in hand, 0 elsewhere
    const double hi = band * band, lo = 1.0 / hi;
    auto outside = [&](double s) { return !(s >= lo && s <= hi); };          // true for a NaN too
    for (int i = 0; i < n; ++i) {
        for (int k = M.indptr[i]; k < M.indptr[i + 1]; ++k) sum[M.indices[k]] += a * M.data[k];
        for (int k = L.indptr[i]; k < L.indptr[i + 1]; ++k) sum[L.indices[k]] += b * L.data[k];
        double row = 0.0;
        for (const CsrT* X : {&M, &L})
            for (int k = X->indptr[i]; k < X->indptr[i + 1]; ++k) {
                const int j = X->indices[k];
                const double s = std::norm(sum[j] * (d[i] * c[j]));
                if (!(s <= hi)) return false;
                sum[j] = T(0);
                row = std::max(row, s);
                col[j] = std::max(col[j], s);
            }
        if (outside(row)) return false;
    }
    return std::none_of(col.begin(), col.end(), outside);
}

namespace detail {
inline double abs1(double v) { return std::fabs(v); }
inline double abs1(const std::complex<double>& v) { return std::fabs(v.real()) + std::fabs(v.imag()); }
inline double mul(double a, double b) { return a * b; }
// the textbook product: std::complex's operator* tests every product for NaN
inline std::complex<double> mul(const std::complex<double>& a, const std::complex<double>& b) {
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}
template <class T>
inline T dot(const T* a, const T* b, int m) {
    T s = T(0);
    for (int k = 0; k < m; ++k) s += mul(a[k], b[k]);
    return s;
}
}  // namespace detail

template <class T>
class PivotedBordered {
public:
    PivotedBordered() = default;

    // A: the matrix; perm[i]: its row at position i (the r border rows first); col_border: its first r
    // columns are dense; d, c: row and column factors (rounded to powers of two here, so that the
    // scaling changes no digit). Returns false when a pivot is exactly zero.
    template <class CsrT>
    bool factor(const CsrT& A, const std::vector<int>& perm, int r, bool col_border,
                const std::vector<double>& d, const std::vector<double>& c) {
        using detail::mul;
        n_ = A.n;
        r_ = r;
        q_ = col_border ? r : 0;
        nb_ = n_ - q_;
        perm_ = perm;
        auto power = [](double v) { return std::exp2(std::rint(std::log2(v))); };
        dr_.resize(n_);
        dc_.resize(n_);
        for (int i = 0; i < n_; ++i) dr_[i] = power(d[i]);
        for (int j = 0; j < n_; ++j) dc_[j] = power(c[j]);
        int kl = 0, ku = 0;
        for (int i = r_; i < n_; ++i)
            for (int k = A.indptr[perm_[i]]; k < A.indptr[perm_[i] + 1]; ++k) {
                const int j = A.indices[k] - q_;
                if (j < 0 || A.data[k] == T(0)) continue;
                kl = std::max(kl, i - j);
                ku = std::max(ku, j - i);
            }
        w_ = std::min(n_, std::max(kl + 1, r_));
        bw_ = std::max(1, std::min(nb_, w_ + ku));
        if (w_ + bw_ > n_) return factor_dense(A);          // a wide band: LAPACK's dense LU costs less
        const std::size_t w = w_, bw = bw_, rr = r_, qq = q_;
        G_.assign(rr * nb_, T(0));                          // by column: G_[j * r + k]
        std::vector<T> E(w * bw, T(0)), C(w * rr, T(0)), Q(w * qq, T(0));   // the window, by slot
        // row i of the permuted matrix into slot s, whose explicit entries start at column first
        auto load = [&](int i, std::size_t s, int first) {
            std::fill_n(E.data() + s * bw, bw, T(0));
            std::fill_n(C.data() + s * rr, rr, T(0));
            std::fill_n(Q.data() + s * qq, qq, T(0));
            const int o = perm_[i];
            if (i < r_) C[s * rr + i] = T(1);
            for (int k = A.indptr[o]; k < A.indptr[o + 1]; ++k) {
                const int j = A.indices[k] - q_;
                const T v = A.data[k] * (dr_[o] * dc_[A.indices[k]]);
                if (j < 0) { Q[s * qq + (j + q_)] += v; continue; }
                if (i < r_) G_[static_cast<std::size_t>(j) * rr + i] += v;
                if (j - first < bw_ && v != T(0)) E[s * bw + (j - first)] += v;
            }
        };
        for (int s = 0; s < w_; ++s) load(s, s, 0);
        std::vector<char> live(w, 1);
        piv_.resize(nb_);
        L_.assign(static_cast<std::size_t>(nb_) * w, T(0));
        U_.assign(static_cast<std::size_t>(nb_) * bw, T(0));
        UC_.assign(static_cast<std::size_t>(nb_) * rr, T(0));
        UQ_.assign(static_cast<std::size_t>(nb_) * qq, T(0));
        smallest_ = std::numeric_limits<double>::infinity();
        for (int j = 0; j < nb_; ++j) {
            int p = -1;
            double best = 0.0;
            for (int s = 0; s < w_; ++s)
                if (live[s]) {
                    const double a = detail::abs1(E[static_cast<std::size_t>(s) * bw]);
                    if (a > best) { best = a; p = s; }
                }
            if (p < 0 || !std::isfinite(best)) return false;
            piv_[j] = p;
            smallest_ = std::min(smallest_, best);
            T* u = U_.data() + static_cast<std::size_t>(j) * bw;
            T* uc = UC_.data() + static_cast<std::size_t>(j) * rr;
            T* uq = UQ_.data() + static_cast<std::size_t>(j) * qq;
            std::copy_n(E.data() + p * bw, bw, u);
            std::copy_n(C.data() + p * rr, rr, uc);
            std::copy_n(Q.data() + p * qq, qq, uq);
            const T inv = T(1) / u[0];
            const T* g = j + bw_ < nb_ ? G_.data() + static_cast<std::size_t>(j + bw_) * rr : nullptr;
            for (int s = 0; s < w_; ++s) {
                if (!live[s] || s == p) continue;
                T* e = E.data() + static_cast<std::size_t>(s) * bw;
                T* cs = C.data() + static_cast<std::size_t>(s) * rr;
                if (e[0] == T(0)) {
                    std::copy(e + 1, e + bw_, e);
                } else {
                    const T l = mul(e[0], inv);
                    L_[static_cast<std::size_t>(j) * w + s] = l;
                    for (int k = 1; k < bw_; ++k) e[k - 1] = e[k] - mul(l, u[k]);
                    for (int k = 0; k < r_; ++k) cs[k] -= mul(l, uc[k]);
                    T* qs = Q.data() + static_cast<std::size_t>(s) * qq;
                    for (int k = 0; k < q_; ++k) qs[k] -= mul(l, uq[k]);
                }
                e[bw_ - 1] = g ? detail::dot(cs, g, r_) : T(0);
            }
            if (j + w_ < n_) load(j + w_, p, j + 1);
            else live[p] = 0;
        }
        if (q_ > 0) {                                        // the q rows left, on the dense columns
            last_.clear();
            for (int s = 0; s < w_; ++s) if (live[s]) last_.push_back(s);
            S_.assign(qq * qq, T(0));
            spiv_.assign(qq, 0);
            for (int a = 0; a < q_; ++a)
                for (int b = 0; b < q_; ++b)
                    S_[static_cast<std::size_t>(b) * qq + a] = Q[static_cast<std::size_t>(last_[a]) * qq + b];
            if (lapack::getrf(q_, S_.data(), spiv_.data()) != 0) return false;
            for (int a = 0; a < q_; ++a)
                smallest_ = std::min(smallest_, detail::abs1(S_[static_cast<std::size_t>(a) * qq + a]));
        }
        return true;
    }

    // A x = b in place (one right-hand side, the caller's numbering of rows and columns).
    void solve(T* b) const {
        using detail::mul;
        if (!D_.empty()) return solve_dense(b, 'N', dr_, dc_);
        const std::size_t w = w_, bw = bw_, rr = r_, qq = q_;
        std::vector<T> in(n_), t(n_), slot(w), acc(rr, T(0));
        for (int i = 0; i < n_; ++i) in[i] = b[perm_[i]] * dr_[perm_[i]];
        std::copy_n(in.data(), w, slot.data());
        for (int j = 0; j < nb_; ++j) {
            const int p = piv_[j];
            const T z = slot[p];
            const T* l = L_.data() + static_cast<std::size_t>(j) * w;
            for (int s = 0; s < w_; ++s) slot[s] -= mul(l[s], z);     // l[p] = 0
            t[j] = z;
            slot[p] = j + w_ < n_ ? in[j + w_] : T(0);
        }
        T* xq = t.data() + nb_;
        for (int a = 0; a < q_; ++a) xq[a] = slot[last_[a]];
        if (q_ > 0) lapack::getrs('N', q_, 1, S_.data(), spiv_.data(), xq);
        for (int j = nb_ - 1; j >= 0; --j) {
            const int col = j + bw_;
            if (col < nb_) {
                const T* g = G_.data() + static_cast<std::size_t>(col) * rr;
                for (int k = 0; k < r_; ++k) acc[k] += mul(g[k], t[col]);
            }
            const T* u = U_.data() + static_cast<std::size_t>(j) * bw;
            const T v = t[j] - detail::dot(u + 1, t.data() + j + 1, std::min(bw_, nb_ - j) - 1)
                        - detail::dot(UC_.data() + static_cast<std::size_t>(j) * rr, acc.data(), r_)
                        - detail::dot(UQ_.data() + static_cast<std::size_t>(j) * qq, xq, q_);
            t[j] = v / u[0];
        }
        for (int j = 0; j < nb_; ++j) b[j + q_] = t[j] * dc_[j + q_];
        for (int j = 0; j < q_; ++j) b[j] = xq[j] * dc_[j];
    }

    // A^T x = b in place (plain transpose): U^T, then the elimination steps backwards.
    void solve_transpose(T* b) const {
        using detail::mul;
        if (!D_.empty()) return solve_dense(b, 'T', dc_, dr_);
        const std::size_t w = w_, bw = bw_, rr = r_, qq = q_;
        std::vector<T> t(nb_), xq(qq), slot(w, T(0)), acc(rr, T(0)), out(n_);
        for (int j = 0; j < nb_; ++j) t[j] = b[j + q_] * dc_[j + q_];
        for (int j = 0; j < q_; ++j) xq[j] = b[j] * dc_[j];
        for (int j = 0; j < nb_; ++j) {
            const int from = j - bw_;                        // its tail starts at column j
            if (from >= 0) {
                const T* uc = UC_.data() + static_cast<std::size_t>(from) * rr;
                for (int k = 0; k < r_; ++k) acc[k] += mul(uc[k], t[from]);
                t[j] -= detail::dot(G_.data() + static_cast<std::size_t>(j) * rr, acc.data(), r_);
            }
            const T* u = U_.data() + static_cast<std::size_t>(j) * bw;
            const T v = t[j] / u[0];
            t[j] = v;
            const int m = std::min(bw_, nb_ - j);
            for (int k = 1; k < m; ++k) t[j + k] -= mul(u[k], v);
            const T* uq = UQ_.data() + static_cast<std::size_t>(j) * qq;
            for (int k = 0; k < q_; ++k) xq[k] -= mul(uq[k], v);
        }
        if (q_ > 0) lapack::getrs('T', q_, 1, S_.data(), spiv_.data(), xq.data());
        for (int a = 0; a < q_; ++a) slot[last_[a]] = xq[a];
        for (int j = nb_ - 1; j >= 0; --j) {
            const int p = piv_[j];
            if (j + w_ < n_) out[j + w_] = slot[p];
            slot[p] = T(0);
            slot[p] = t[j] - detail::dot(L_.data() + static_cast<std::size_t>(j) * w, slot.data(), w_);
        }
        std::copy_n(slot.data(), w, out.data());
        for (int i = 0; i < n_; ++i) b[perm_[i]] = out[i] * dr_[perm_[i]];
    }

    // The smallest pivot of the scaled matrix (whose entries are near 1): below n eps the system is
    // singular to rounding.
    double smallest_pivot() const { return smallest_; }

    std::size_t bytes() const {
        return sizeof(T) * (L_.size() + U_.size() + UC_.size() + UQ_.size() + G_.size() + S_.size() + D_.size());
    }

private:
    // The scaled matrix in its own numbering of rows and columns, by LAPACK.
    template <class CsrT>
    bool factor_dense(const CsrT& A) {
        const std::size_t n = n_;
        D_.assign(n * n, T(0));
        for (int i = 0; i < n_; ++i)
            for (int k = A.indptr[i]; k < A.indptr[i + 1]; ++k)
                D_[A.indices[k] * n + i] += A.data[k] * (dr_[i] * dc_[A.indices[k]]);
        piv_.assign(n, 0);
        if (lapack::getrf(n_, D_.data(), piv_.data()) != 0) return false;
        smallest_ = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < n; ++i) smallest_ = std::min(smallest_, detail::abs1(D_[i * n + i]));
        return true;
    }
    void solve_dense(T* b, char trans, const std::vector<double>& before, const std::vector<double>& after) const {
        for (int i = 0; i < n_; ++i) b[i] *= before[i];
        lapack::getrs(trans, n_, 1, D_.data(), piv_.data(), b);
        for (int i = 0; i < n_; ++i) b[i] *= after[i];
    }

    int n_ = 0, r_ = 0, q_ = 0, nb_ = 0, w_ = 1, bw_ = 1;
    double smallest_ = 0.0;
    std::vector<int> perm_, piv_, last_, spiv_;
    std::vector<double> dr_, dc_;
    std::vector<T> L_, U_, UC_, UQ_, G_, S_, D_;
};

}  // namespace conatus
