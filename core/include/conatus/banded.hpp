// Bordered banded solves.
//
// A tau/BC system is "almost banded": after moving the r boundary rows to the top, every other
// row has its nonzeros inside a band [i-kl, i+ku]. We write P A = B + U V^T with
//   B     = P A with its r first rows replaced by s_i e_i^T (banded, kl/ku from the other rows),
//   U     = [e_0 ... e_{r-1}],   V^T = (first r rows of P A) - diag(s),
// factor B once with LAPACK gbtrf and solve with the r x r capacitance (Schur) matrix
//   S = I + V^T B^{-1} U  (Woodbury). Factor once, solve many times; batch over modes.
//
// Column border (opt-in, ``col_border``). In the first-order spherical shell the
// tau of the gradient, lifted and multiplied by r, fills whole columns: kept in B they make the
// band as wide as the system (kl ~ n/2). The caller then moves those columns among the first r
// ("pinned") columns, with as many extra bulk rows among the border rows, and asks for the column
// border. With the partition P A = [[A00, A01], [A10, A11]] (A00 r x r), every entry of a bulk row
// in a column < r (A10, sparse, stored as X by column) leaves the band: B = diag(s) (+) A11 is
// block diagonal and its band is the band of the core A11. The solve is the Schur complement
//   S = A00 - A01 W1,  W1 = A11^{-1} A10            (factor time: r band solves)
//   x0 = S^{-1} (b0 - A01 A11^{-1} b1),  x1 = A11^{-1} b1 - W1 x0   (one band solve)
//   transpose: x0 = S^{-T} (b0 - A10^T A11^{-T} b1),  x1 = A11^{-T} b1 - Wt1 x0,
//              Wt1 = A11^{-T} A01^T.
// It is written in the storage of the row border (one code path): V^T = [diag(s), -A01] (so
// V^T B^{-1} b = b0 - A01 A11^{-1} b1), W = [-I; W1], S as above, and the final x = y - W z
// starts from 0 instead of y on the first r entries; transposed: B^{-T} b, then the top entries
// y_k -= (A10^T y)_k / s_k, St = diag(1/s) S^T, Wt = [-I; Wt1]. Not the shifted Woodbury form
// S = I + V^T B^{-1} U of the row border: with a bulk row in the border, A00 << s and that form
// loses digits in I + (A00/s - I) (measured 1e-11 .. 1e-8 relative on the shell, against 1e-15
// for the Schur form). Exact (no approximation); X stores the raw entries A_ik.
//
// Verdict (CPU class, once per factorisation). The interior block (the band without the border rows
// and the first r columns) can be nearly singular although the whole system is well conditioned: at
// small diffusivity times dt, or where a coefficient is small. B is then singular too, the solve
// returns with few or no right digits, and refinement does not contract. With W1 = A11^{-1} A10
// (rows and columns scaled), |A11^{-1}| <= (1 + r max|W1|) |A^{-1}|: W1, which the factorisation
// holds, tells how much worse the interior is. Each elimination is judged by check solves whose solution
// is known: b = A x0, one x0 of mixed signs, one smooth, both of size 1 in the unknowns' balanced units
// (unit_scaling). Error against x0, and the backward error row by row, |b - A x| / (|A||x| + |b|), which no
// scaling can change. This elimination is kept, bit for bit, when max|W1| <= BORDER_GROWTH_MAX and the
// check solves are right to CHECK_ERROR_SMALL. Otherwise the whole system is also factored, with row pivoting
// (pivoted.hpp), and the better one is kept, unknown by unknown (keep_border). W1 is needed because two right
// solves do not bound the error of a third.
// unit_scaling costs more than the elimination. A caller that changes its time step often may give the
// factors of the same operators at a neighbouring step (Scaling): the same checks are then made with
// them, and they can only accept, by a margin (GROWTH_MARGIN, ERROR_MARGIN), an elimination whose matrix they still
// balance (scaling_holds). In every other case the factors of the matrix itself are computed and decide.
// The two check solves can both be right when another one loses all its digits, the transposed ones first: it happens
// when an unknown is in an extreme unit. A caller that has measured it (python/conatus/timestep/spread_probe.py) asks for the
// pivoted elimination (whole_first), which is then kept unless it gives no solution.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "conatus/lapack.hpp"
#include "conatus/pivoted.hpp"

namespace conatus {

// Every LAPACK call goes through this check: an info code < 0 is an
// illegal argument (a layout bug: the right-hand side would come back untouched and be taken for
// the solution); > 0 from a solve routine cannot happen, from a factorization it is handled by the
// caller before this check (singular pivot, with its own message).
inline void lapack_check(int info, const char* routine, const char* where) {
    if (info < 0)
        throw std::logic_error(std::string(where) + ": LAPACK " + routine + " rejected argument " +
                               std::to_string(-info) + " (internal layout error, please report)");
    if (info > 0)
        throw std::runtime_error(std::string(where) + ": LAPACK " + routine + " returned info = " +
                                 std::to_string(info));
}

// Largest entry of the scaled A11^{-1} A10, and largest error of its check solves, for which a system keeps the
// bordered elimination without a comparison.
inline constexpr double BORDER_GROWTH_MAX = 100.0;
inline constexpr double CHECK_ERROR_SMALL = 1e-12;
// Margins below these two limits within which factors taken from a neighbouring time step do not decide.
inline constexpr double GROWTH_MARGIN = 2.0;
inline constexpr double ERROR_MARGIN = 2.0;
// The comparison is made unknown by unknown: a pressure that no elimination can give to more than 1e-7
// must not hide a temperature that one of them loses. The bordered elimination is kept unless the error of some
// unknown is more than BORDER_KEEP times the other one (rounding alone moves both by such a factor), errors
// below CHECK_ERROR_FLOOR counting as equal. If each elimination is the worse one somewhere, the larger
// ratio decides. On an ill-conditioned system both errors are large and say nothing of the elimination; the
// residual does: a bordered one with a backward error above REFUSED_BACKWARD is left when the pivoted one is below.
inline constexpr double BORDER_KEEP = 2.0;
inline constexpr double CHECK_ERROR_FLOOR = 1e-15;
// Lost by the bordered elimination, and not by the system's own conditioning: an unknown whose error is
// more than BORDER_LOST times the one of the pivoted elimination.
inline constexpr double BORDER_LOST = 10.0;
// Refused: the better of the two has an error above REFUSED_ERROR although its residual shows
// (backward error above REFUSED_BACKWARD) that the system's conditioning is not the reason.
inline constexpr double REFUSED_ERROR = 1e-6;
inline constexpr double REFUSED_BACKWARD = 1e-12;

// Neither elimination solves the system to rounding: NumericalError on the Python side.
struct InaccurateSolve : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <class T>
inline bool finite_entry(const T& v) {
    return std::isfinite(std::real(v)) && std::isfinite(std::imag(v));
}

template <class T>
struct Csr {
    int n = 0;
    std::vector<int> indptr, indices;
    std::vector<T> data;

    // y = alpha * A x (+ y if accumulate)
    void matvec(const T* x, T* y, T alpha = T(1), bool accumulate = false) const {
        for (int i = 0; i < n; ++i) {
            T s = T(0);
            for (int p = indptr[i]; p < indptr[i + 1]; ++p) s += data[p] * x[indices[p]];
            y[i] = accumulate ? y[i] + alpha * s : alpha * s;
        }
    }
};

// alpha * A + beta * B on the union sparsity pattern (same n).
template <class T>
Csr<T> csr_axpby(T alpha, const Csr<T>& A, T beta, const Csr<T>& B) {
    if (A.n != B.n) throw std::invalid_argument("csr_axpby: size mismatch");
    Csr<T> C;
    C.n = A.n;
    C.indptr.assign(A.n + 1, 0);
    std::vector<T> row(A.n, T(0));
    std::vector<char> seen(A.n, 0);
    std::vector<int> cols;
    for (int i = 0; i < A.n; ++i) {
        cols.clear();
        auto add = [&](const Csr<T>& M, T a) {
            for (int p = M.indptr[i]; p < M.indptr[i + 1]; ++p) {
                int j = M.indices[p];
                if (!seen[j]) { seen[j] = 1; cols.push_back(j); }
                row[j] += a * M.data[p];
            }
        };
        add(A, alpha);
        add(B, beta);
        std::sort(cols.begin(), cols.end());
        for (int j : cols) {
            C.indices.push_back(j);
            C.data.push_back(row[j]);
            row[j] = T(0);
            seen[j] = 0;
        }
        C.indptr[i + 1] = static_cast<int>(C.indices.size());
    }
    return C;
}

// Unfactored bordered-banded layout of a square CSR matrix: shared by the CPU solver and the
// batched GPU solver (single source of truth for the permutation, band and border).
// kl_min / ku_min widen the band (common band over a batch of modes).
template <class T>
struct BorderedLayout {
    int n = 0, r = 0, kl = 0, ku = 0, ldab = 1;
    std::vector<int> perm;   // perm[i] = original row placed at position i (border rows first)
    std::vector<T> ab;       // LAPACK band storage (ldab x n, column-major), unfactored B
    std::vector<T> Vt;       // r x n (row-major): border rows of P A minus diag(s)
                             // (column border: [diag(s), -A01], see the top of this file)
    // column border (empty unless col_border): A10 by column, column k < r has the entries
    // xptr[k]..xptr[k+1]-1, row (position in P A, >= r) xrow[q], value xval[q] = (P A)_{xrow[q], k};
    // A00 (r x r, row-major) and s (the diagonal of the border block of B)
    bool col_border = false;
    std::vector<int> xptr, xrow;
    std::vector<T> xval, A00, s;
};

// Column border, transposed solves: y_k -= (A10^T y)_k / s_k for k < r (rows >= r untouched).
template <class T>
void colborder_transpose(const std::vector<int>& xptr, const std::vector<int>& xrow,
                         const std::vector<T>& xval, const std::vector<T>& sd, T* y) {
    const int r = static_cast<int>(xptr.size()) - 1;
    for (int k = 0; k < r; ++k) {
        T acc = T(0);
        for (int q = xptr[k]; q < xptr[k + 1]; ++q) acc += xval[q] * y[xrow[q]];
        y[k] -= acc / sd[k];
    }
}

// Band of the bulk rows; with col_border, entries in the first r columns are not counted (they
// go to the column border X, see make_bordered_layout).
template <class T>
void measure_band(const Csr<T>& A, const std::vector<int>& border_rows, int& kl, int& ku,
                  bool col_border = false) {
    const int n = A.n, r = static_cast<int>(border_rows.size());
    std::vector<char> is_border(n, 0);
    for (int i : border_rows) {
        if (i < 0 || i >= n) throw std::invalid_argument("border row out of range");
        if (is_border[i]) throw std::invalid_argument("duplicate border row");
        is_border[i] = 1;
    }
    std::vector<int> perm = border_rows;
    for (int i = 0; i < n; ++i)
        if (!is_border[i]) perm.push_back(i);
    kl = ku = 0;
    for (int i = r; i < n; ++i) {
        int o = perm[i];
        for (int p = A.indptr[o]; p < A.indptr[o + 1]; ++p) {
            if (A.data[p] == T(0)) continue;
            int j = A.indices[p];
            if (col_border && j < r) continue;
            kl = std::max(kl, i - j);
            ku = std::max(ku, j - i);
        }
    }
}

template <class T>
BorderedLayout<T> make_bordered_layout(const Csr<T>& A, const std::vector<int>& border_rows,
                                       int kl_min = 0, int ku_min = 0, bool col_border = false) {
    // A NaN/Inf entry used to factor "fine" with cond_1 = 0: refused before any use,
    // here because this layout is the single entry of the CPU and the GPU solvers.
    for (int i = 0; i < A.n; ++i)
        for (int p = A.indptr[i]; p < A.indptr[i + 1]; ++p)
            if (!finite_entry(A.data[p]))
                throw std::invalid_argument("BorderedBanded: non-finite matrix entry at (" +
                                            std::to_string(i) + ", " + std::to_string(A.indices[p]) +
                                            "): the operator must be finite");
    // n = 0 reached LAPACK gbtrs with an illegal ldb, and xerbla printed to stdout (N4)
    if (A.n < 1) throw std::invalid_argument("BorderedBanded: the system size n must be >= 1");
    BorderedLayout<T> Lo;
    Lo.n = A.n;
    Lo.r = static_cast<int>(border_rows.size());
    Lo.col_border = col_border;
    int kl, ku;
    measure_band(A, border_rows, kl, ku, col_border);   // validates border rows
    Lo.kl = std::max(kl, kl_min);
    Lo.ku = std::max(ku, ku_min);
    const int n = Lo.n, r = Lo.r;
    std::vector<char> is_border(n, 0);
    for (int i : border_rows) is_border[i] = 1;
    Lo.perm = border_rows;
    for (int i = 0; i < n; ++i)
        if (!is_border[i]) Lo.perm.push_back(i);
    const std::int64_t ldab64 = std::int64_t{2} * Lo.kl + Lo.ku + 1;   // the sum can overflow int
    if (ldab64 > std::numeric_limits<int>::max())
        throw std::invalid_argument("banded layout: LAPACK's ldab exceeds the range of int");
    Lo.ldab = static_cast<int>(ldab64);
    Lo.ab.assign(static_cast<std::size_t>(Lo.ldab) * n, T(0));
    Lo.Vt.assign(static_cast<std::size_t>(r) * n, T(0));
    auto AB = [&](int i, int j) -> T& {
        return Lo.ab[static_cast<std::size_t>(j) * Lo.ldab + (Lo.kl + Lo.ku + i - j)];
    };
    std::vector<T> sdiag(r, T(1));                         // s_k of the border rows
    std::vector<std::vector<std::pair<int, T>>> xcol(col_border ? r : 0);
    if (col_border) Lo.A00.assign(static_cast<std::size_t>(r) * r, T(0));
    for (int i = 0; i < n; ++i) {
        int o = Lo.perm[i];
        if (i < r) {
            double s = 0.0;
            for (int p = A.indptr[o]; p < A.indptr[o + 1]; ++p) {
                s = std::max(s, static_cast<double>(std::abs(A.data[p])));
                Lo.Vt[static_cast<std::size_t>(i) * n + A.indices[p]] += A.data[p];
            }
            if (s == 0.0) s = 1.0;
            AB(i, i) = T(s);
            sdiag[i] = T(s);
            if (col_border) {
                // V^T row = [s e_i, -A01 row]; A00 kept exact for the Schur complement
                T* v = Lo.Vt.data() + static_cast<std::size_t>(i) * n;
                for (int j = 0; j < n; ++j) {
                    if (j < r) Lo.A00[static_cast<std::size_t>(i) * r + j] = v[j];
                    v[j] = (j < r) ? T(0) : -v[j];
                }
                v[i] = T(s);
            } else {
                Lo.Vt[static_cast<std::size_t>(i) * n + i] -= T(s);
            }
        } else {
            for (int p = A.indptr[o]; p < A.indptr[o + 1]; ++p) {
                if (A.data[p] == T(0)) continue;
                const int j = A.indices[p];
                if (col_border && j < r) xcol[j].push_back({i, A.data[p]});
                else AB(i, j) += A.data[p];
            }
        }
    }
    if (col_border) {
        Lo.xptr.assign(r + 1, 0);
        for (int k = 0; k < r; ++k) {
            // rows ascending (filled in row order; one entry per (row, column) of a CSR matrix)
            for (const auto& [i, v] : xcol[k]) {
                Lo.xrow.push_back(i);
                Lo.xval.push_back(v);
            }
            Lo.xptr[k + 1] = static_cast<int>(Lo.xrow.size());
        }
        Lo.s = sdiag;
    }
    return Lo;
}

// Row and column factors as unit_scaling gives them, of size n; empty: none.
struct Scaling {
    std::vector<double> d, c;
};

template <class T>
class BorderedBanded {
public:
    // col_border: see "Column border" at the top of this file (the first r columns leave the band).
    // unknown: per column, the number of its unknown, -1 for one whose error does not count (a tau);
    // empty: one unknown. pivot = false: the bordered elimination does no row exchange in the band, as the GPU
    // kernels when asked so; it is then judged as such. refuse = false: the caller has checks of its own to make
    // before check_accuracy(). near: the factors of a neighbour of A; whole_first: the pivoted elimination without
    // a comparison (see "Verdict" for both).
    BorderedBanded(const Csr<T>& A, const std::vector<int>& border_rows, bool col_border = false,
                   std::vector<int> unknown = {}, bool pivot = true, bool refuse = true,
                   const Scaling& near = {}, bool whole_first = false)
        : n_(A.n) {
        if (!unknown.empty() && static_cast<int>(unknown.size()) != n_)
            throw std::invalid_argument("BorderedBanded: one unknown number per column expected");
        if (near.d.size() != near.c.size() || (!near.d.empty() && static_cast<int>(near.d.size()) != n_))
            throw std::invalid_argument("BorderedBanded: one factor per row and per column expected");
        const int last = unknown.empty() ? -1 : *std::max_element(unknown.begin(), unknown.end());
        if (last >= 0) {
            unknown_ = std::move(unknown);
            n_unknowns_ = last + 1;
        }
        BorderedLayout<T> Lo = make_bordered_layout(A, border_rows, 0, 0, col_border);
        col_border_ = col_border;
        xptr_ = std::move(Lo.xptr);
        xrow_ = std::move(Lo.xrow);
        xval_ = std::move(Lo.xval);
        A00_ = std::move(Lo.A00);
        sd_ = std::move(Lo.s);
        r_ = Lo.r;
        kl_ = Lo.kl;
        ku_ = Lo.ku;
        ldab_ = Lo.ldab;
        perm_ = std::move(Lo.perm);
        ab_ = std::move(Lo.ab);
        Vt_ = std::move(Lo.Vt);
        ipiv_.assign(n_, 0);
        std::string failure = factor_border(pivot);   // empty, or why it is not usable
        if (r_ == 0 && pivot) {                        // a band LU with its own row pivoting
            if (!failure.empty()) throw std::runtime_error(failure);
            return;
        }
        growth_ = std::numeric_limits<double>::infinity();
        if (!whole_first && failure.empty() && !near.d.empty() && scaling_holds(A, near.d.data(), near.c.data())) {
            growth_ = interior_growth(near.c);
            if (growth_ * GROWTH_MARGIN <= BORDER_GROWTH_MAX) {
                border_check_ = check_solves(A, near.c);
                if (border_check_.error * ERROR_MARGIN <= CHECK_ERROR_SMALL) return;
            }
        }
        rescaled_ = true;
        std::vector<double> d, c;
        unit_scaling(A, d, c);
        if (!failure.empty()) {
            border_check_ = useless();
        } else {
            growth_ = interior_growth(c);
            border_check_ = check_solves(A, c);
            if (!whole_first && growth_ <= BORDER_GROWTH_MAX && border_check_.error <= CHECK_ERROR_SMALL) return;
        }
        auto whole = std::make_unique<PivotedBordered<T>>();
        const bool usable = whole->factor(A, perm_, r_, col_border_, d, c);
        // the bordered elimination met an exact zero, and so (nearly) does this one: singular
        if (!failure.empty() &&
            (!usable || whole->smallest_pivot() <= n_ * std::numeric_limits<double>::epsilon()))
            throw std::runtime_error(failure);
        if (usable) {
            whole_ = std::move(whole);
            whole_check_ = check_solves(A, c);
            if (failure.empty() && (whole_first ? !std::isfinite(whole_check_.error) : keep_border())) {
                whole_.reset();
            } else {
                for (int u = 0; u < n_unknowns_; ++u)
                    if (!(border_check_.unknowns[u] <= BORDER_LOST * whole_check_.unknowns[u]))
                        border_error_ = std::max(border_error_, border_check_.unknowns[u]);
            }
        }
        const Check& k = whole_ ? whole_check_ : border_check_;
        if (!failure.empty() && !(k.error <= REFUSED_ERROR) && !(k.backward <= REFUSED_BACKWARD))
            throw std::runtime_error(failure);
        if (refuse) check_accuracy();
        if (whole_) release_border();
    }

    // Throws InaccurateSolve when the elimination in use does not solve the system to rounding.
    void check_accuracy() const {
        const Check& k = whole_ ? whole_check_ : border_check_;
        if (!(k.error <= REFUSED_ERROR) && !(k.backward <= REFUSED_BACKWARD)) {
            char e[80];
            std::snprintf(e, sizeof e, "relative error %.1e, relative residual %.1e", k.error, k.backward);
            throw InaccurateSolve(std::string("a system of size ") + std::to_string(n_) +
                                  " is not solved to rounding, not even with row pivoting over the whole "
                                  "system (check solve: " + e + ")");
        }
    }

    // true: solved by the row-pivoted elimination of the whole system
    bool pivoted() const { return static_cast<bool>(whole_); }
    // true: judged with the factors of the matrix itself, not with those of a neighbour
    bool rescaled() const { return rescaled_; }
    // max|W1| (0 without border rows; inf when the interior block is exactly singular)
    double border_growth() const { return growth_; }
    // check solves of the factorisation in use: backward error (0 without border rows)
    double check_backward() const { return whole_ ? whole_check_.backward : border_check_.backward; }
    // error of the check solves, largest over the unknowns: by the elimination in use, by the bordered one
    // and by the pivoted one (inf: not usable; -1: not computed)
    double check_error() const { return whole_ ? whole_check_.error : std::max(0.0, border_check_.error); }
    double error_bordered() const { return border_check_.error; }
    double error_pivoted() const { return whole_check_.error; }
    // the same, one entry per unknown (empty: not computed)
    const std::vector<double>& errors_bordered() const { return border_check_.unknowns; }
    const std::vector<double>& errors_pivoted() const { return whole_check_.unknowns; }
    // what a solver that has only the bordered elimination (the GPU kernels) loses: its largest error over the
    // unknowns that the pivoted one gives much better (BORDER_LOST); 0 if there is none or if it is kept
    double border_error() const { return border_error_; }

    int n() const { return n_; }
    int kl() const { return kl_; }
    int ku() const { return ku_; }
    int rank() const { return r_; }
    bool col_border() const { return col_border_; }
    int col_border_nnz() const { return static_cast<int>(xrow_.size()); }
    double capacitance_cond() const { return cond_; }

    // Solve A X = B in place; b holds nrhs column vectors of length n contiguously.
    void solve(T* b, int nrhs) const {
        if (whole_) {
            for (int c = 0; c < nrhs; ++c) whole_->solve(b + static_cast<std::size_t>(c) * n_);
            return;
        }
        std::vector<T> y(n_);
        std::vector<T> z(r_);
        for (int c = 0; c < nrhs; ++c) {
            T* bc = b + static_cast<std::size_t>(c) * n_;
            for (int i = 0; i < n_; ++i) y[i] = bc[perm_[i]];
            lapack_check(lapack::gbtrs('N', n_, kl_, ku_, 1, ab_.data(), ldab_, ipiv_.data(), y.data(), n_),
                         "gbtrs", "BorderedBanded.solve");
            if (r_ > 0) {
                for (int k = 0; k < r_; ++k) {
                    T s = T(0);
                    const T* vk = Vt_.data() + static_cast<std::size_t>(k) * n_;
                    for (int i = 0; i < n_; ++i) s += vk[i] * y[i];
                    z[k] = s;
                }
                lapack_check(lapack::getrs('N', r_, 1, S_.data(), sipiv_.data(), z.data()), "getrs",
                             "BorderedBanded.solve");
                if (col_border_) std::fill(y.begin(), y.begin() + r_, T(0));   // x0 = z (W top = -I)
                for (int k = 0; k < r_; ++k) {
                    const T* wk = W_.data() + static_cast<std::size_t>(k) * n_;
                    for (int i = 0; i < n_; ++i) y[i] -= wk[i] * z[k];
                }
            }
            std::copy(y.begin(), y.end(), bc);
        }
    }

    // Build the transposed border data now (otherwise on the first solve_transpose). Not safe to
    // call concurrently on one object; the batched solve calls it for every system with the GIL
    // held, before the threads start, so that threads and concurrent Python callers only read.
    void prepare_transpose() const { ensure_transpose(); }

    // Solve A^T X = B in place (plain transpose, no conjugation): the discrete adjoint path.
    // A = P^T (Bt + U V^T)  =>  A^T x = b  <=>  (Bt^T + V U^T) y = b, x = P^T y.
    void solve_transpose(T* b, int nrhs) const {
        if (whole_) {
            for (int c = 0; c < nrhs; ++c) whole_->solve_transpose(b + static_cast<std::size_t>(c) * n_);
            return;
        }
        ensure_transpose();
        std::vector<T> y(n_);
        std::vector<T> z(r_);
        for (int c = 0; c < nrhs; ++c) {
            T* bc = b + static_cast<std::size_t>(c) * n_;
            std::copy(bc, bc + n_, y.begin());
            lapack_check(lapack::gbtrs('T', n_, kl_, ku_, 1, ab_.data(), ldab_, ipiv_.data(), y.data(), n_),
                         "gbtrs", "BorderedBanded.solve_transpose");
            if (col_border_) colborder_transpose(xptr_, xrow_, xval_, sd_, y.data());
            if (r_ > 0) {
                for (int k = 0; k < r_; ++k) z[k] = y[k];  // U^T y
                lapack_check(lapack::getrs('N', r_, 1, St_.data(), stipiv_.data(), z.data()), "getrs",
                             "BorderedBanded.solve_transpose");
                if (col_border_) std::fill(y.begin(), y.begin() + r_, T(0));   // x0 = z (Wt top = -I)
                for (int k = 0; k < r_; ++k) {
                    const T* wk = Wt_.data() + static_cast<std::size_t>(k) * n_;
                    for (int i = 0; i < n_; ++i) y[i] -= wk[i] * z[k];
                }
            }
            for (int i = 0; i < n_; ++i) bc[perm_[i]] = y[i];
        }
    }

private:
    struct Check {
        double error = -1.0, backward = 0.0;
        std::vector<double> unknowns;
    };

    // The bordered elimination: band LU of B, W = B^{-1} U, LU of the capacitance. Returns why it
    // cannot be used (an exactly singular block), or an empty string.
    std::string factor_border(bool pivot) {
        int info = pivot ? lapack::gbtrf(n_, kl_, ku_, ab_.data(), ldab_, ipiv_.data()) : gbtrf_unpivoted();
        if (info < 0)       // an illegal argument: a layout bug, never a usable factorization
            throw std::logic_error("BorderedBanded: gbtrf rejected argument " + std::to_string(-info));
        if (info > 0)
            return "BorderedBanded: banded part is singular at pivot " + std::to_string(info) +
                   "; the non-border rows must form an invertible banded operator "
                   "(check the row/column ordering of the plan)";
        if (r_ == 0) return "";
        W_.assign(static_cast<std::size_t>(n_) * r_, T(0));
        if (col_border_) {
            // W = [-I; W1], W1 = A11^{-1} A10 (B is block diagonal: the top stays 0, then -I);
            // S = A00 - A01 W1 = A00 + V^T[:, r:] W1 (Schur complement, see the top)
            for (int k = 0; k < r_; ++k)
                for (int q = xptr_[k]; q < xptr_[k + 1]; ++q)
                    W_[static_cast<std::size_t>(k) * n_ + xrow_[q]] = xval_[q];
            lapack_check(lapack::gbtrs('N', n_, kl_, ku_, r_, ab_.data(), ldab_, ipiv_.data(), W_.data(), n_),
                         "gbtrs", "BorderedBanded (column border)");
            for (int k = 0; k < r_; ++k)
                for (int i = 0; i < r_; ++i) W_[static_cast<std::size_t>(k) * n_ + i] = (i == k) ? T(-1) : T(0);
            S_ = schur(W_);
        } else {
            // W = B^{-1} U, U = first r unit vectors.
            for (int k = 0; k < r_; ++k) W_[static_cast<std::size_t>(k) * n_ + k] = T(1);
            lapack_check(lapack::gbtrs('N', n_, kl_, ku_, r_, ab_.data(), ldab_, ipiv_.data(), W_.data(), n_),
                         "gbtrs", "BorderedBanded (border)");
            S_ = capacitance(Vt_, W_);
        }
        sipiv_.assign(r_, 0);
        return factor_small(S_, sipiv_, cond_);
    }

    // max |W1| with the columns scaled by c. Row border: W = B^{-1} U has the top diag(1/s) and the
    // rest -W1 diag(1/s).
    double interior_growth(const std::vector<double>& c) const {
        double g = 0.0;
        for (int k = 0; k < r_; ++k) {
            const T* wk = W_.data() + static_cast<std::size_t>(k) * n_;
            const double top = std::abs(wk[k]);              // 1 with a column border
            for (int i = r_; i < n_; ++i) {
                const double v = std::abs(wk[i]) / top * (c[k] / c[i]);
                if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
                g = std::max(g, v);
            }
        }
        return g;
    }

    // +-1 for the entry i of a fixed vector
    static double sign(int i) {
        std::uint64_t h = 0x9E3779B97F4A7C15ull * (static_cast<std::uint64_t>(i) + 1);
        h ^= h >> 29;
        h *= 0xBF58476D1CE4E5B9ull;
        return h >> 63 ? 1.0 : -1.0;
    }

    // The verdict on an elimination that gives no solution
    Check useless() const {
        const double inf = std::numeric_limits<double>::infinity();
        return {inf, inf, std::vector<double>(n_unknowns_, inf)};
    }

    // The two check solves, by the elimination in use: worst error, of each unknown and of all, and worst
    // backward error.
    Check check_solves(const Csr<T>& A, const std::vector<double>& c) const {
        Check out{0.0, 0.0, std::vector<double>(n_unknowns_, 0.0)};
        std::vector<T> x0(n_), b(n_), x(n_);
        for (int kind = 0; kind < 2; ++kind) {
            for (int i = 0; i < n_; ++i) {
                const double s = 1.0 + 20.0 * i / n_;
                x0[i] = T(c[i] * (kind == 0 ? sign(i) : 1.0 / (s * s * s * s)));
            }
            A.matvec(x0.data(), b.data());
            x = b;
            solve(x.data(), 1);
            for (int i = 0; i < n_; ++i) {
                const double e = std::abs(x[i] - x0[i]) / c[i];
                T res = b[i];
                double size = std::abs(b[i]);
                for (int p = A.indptr[i]; p < A.indptr[i + 1]; ++p) {
                    const T t = A.data[p] * x[A.indices[p]];
                    res -= t;
                    size += std::abs(t);
                }
                const double w = size > 0.0 ? std::abs(res) / size : 0.0;
                if (!std::isfinite(e) || !std::isfinite(w)) return useless();
                out.backward = std::max(out.backward, w);
                const int u = unknown_.empty() ? 0 : unknown_[i];
                if (u >= 0) out.unknowns[u] = std::max(out.unknowns[u], e);
            }
        }
        for (double e : out.unknowns) out.error = std::max(out.error, e);
        return out;
    }

    // Is the bordered elimination as good as the pivoted one, unknown by unknown?
    bool keep_border() const {
        if (!std::isfinite(whole_check_.error)) return true;
        if (!std::isfinite(border_check_.error)) return false;
        if (!(border_check_.backward <= REFUSED_BACKWARD) && whole_check_.backward <= REFUSED_BACKWARD) return false;
        double loss = 0.0, gain = 0.0;
        for (int u = 0; u < n_unknowns_; ++u) {
            const double eb = std::max(border_check_.unknowns[u], CHECK_ERROR_FLOOR);
            const double ew = std::max(whole_check_.unknowns[u], CHECK_ERROR_FLOOR);
            loss = std::max(loss, eb / ew);
            gain = std::max(gain, ew / eb);
        }
        return loss <= BORDER_KEEP || loss <= gain;
    }

    // Band LU without row exchange, in the layout of gbtrf (what the GPU kernel does with pivot = false).
    int gbtrf_unpivoted() {
        for (int j = 0; j < n_; ++j) {
            T* d = ab_.data() + static_cast<std::size_t>(j) * ldab_ + (kl_ + ku_);
            ipiv_[j] = j + 1;
            if (*d == T(0)) return j + 1;
            const int m = std::min(kl_, n_ - 1 - j);
            for (int i = 1; i <= m; ++i) d[i] /= *d;
            for (int k = 1; k <= std::min(ku_, n_ - 1 - j); ++k) {
                T* e = ab_.data() + static_cast<std::size_t>(j + k) * ldab_ + (kl_ + ku_ - k);    // entry (j, j + k)
                if (*e == T(0)) continue;
                for (int i = 1; i <= m; ++i) e[i] -= detail::mul(d[i], *e);
            }
        }
        return 0;
    }

    // The memory of the bordered elimination, not used once the whole system is factored.
    void release_border() {
        for (auto* v : {&ab_, &Vt_, &W_, &S_, &xval_, &A00_, &sd_}) std::vector<T>().swap(*v);
        for (auto* v : {&ipiv_, &sipiv_}) std::vector<int>().swap(*v);
    }

    // S = I + Vt W (r x r, column-major).
    std::vector<T> capacitance(const std::vector<T>& Vt, const std::vector<T>& W) const {
        std::vector<T> S(static_cast<std::size_t>(r_) * r_, T(0));
        for (int a = 0; a < r_; ++a)
            for (int b = 0; b < r_; ++b) {
                T s = (a == b) ? T(1) : T(0);
                const T* va = Vt.data() + static_cast<std::size_t>(a) * n_;
                const T* wb = W.data() + static_cast<std::size_t>(b) * n_;
                for (int i = 0; i < n_; ++i) s += va[i] * wb[i];
                S[static_cast<std::size_t>(b) * r_ + a] = s;
            }
        return S;
    }

    // Column border: S = A00 + V^T[:, r:] W1 = A00 - A01 A11^{-1} A10 (r x r, column-major).
    std::vector<T> schur(const std::vector<T>& W) const {
        std::vector<T> S(static_cast<std::size_t>(r_) * r_, T(0));
        for (int a = 0; a < r_; ++a)
            for (int b = 0; b < r_; ++b) {
                T acc = A00_[static_cast<std::size_t>(a) * r_ + b];
                const T* va = Vt_.data() + static_cast<std::size_t>(a) * n_;
                const T* wb = W.data() + static_cast<std::size_t>(b) * n_;
                for (int i = r_; i < n_; ++i) acc += va[i] * wb[i];
                S[static_cast<std::size_t>(b) * r_ + a] = acc;
            }
        return S;
    }

    // LU-factor S in place; cond: its 1-norm condition number (explicit inverse, r is small).
    // Returns why S cannot be used (exactly singular), or an empty string.
    std::string factor_small(std::vector<T>& S, std::vector<int>& piv, double& cond) const {
        auto norm1 = [&](const std::vector<T>& X) {
            double m = 0.0;
            for (int b = 0; b < r_; ++b) {
                double s = 0.0;
                for (int a = 0; a < r_; ++a) s += std::abs(X[static_cast<std::size_t>(b) * r_ + a]);
                if (!(s <= m)) m = s;      // std::max(m, NaN) kept m: a NaN norm read as 0
            }
            return m;
        };
        double nS = norm1(S);
        int info = lapack::getrf(r_, S.data(), piv.data());
        if (info < 0)
            throw std::logic_error("BorderedBanded: getrf rejected argument " + std::to_string(-info));
        if (info > 0)
            return "BorderedBanded: capacitance matrix is singular: the boundary rows are not "
                   "independent of the banded operator (ill-posed or rank-deficient BCs)";
        std::vector<T> inv(static_cast<std::size_t>(r_) * r_, T(0));
        for (int k = 0; k < r_; ++k) inv[static_cast<std::size_t>(k) * r_ + k] = T(1);
        lapack_check(lapack::getrs('N', r_, r_, S.data(), piv.data(), inv.data()), "getrs",
                     "BorderedBanded (capacitance inverse)");
        const double c = nS * norm1(inv);
        // finite input (checked in make_bordered_layout) gives a finite or +inf condition (inf:
        // singular to working precision, reported as such); NaN: the interior solves overflowed
        if (std::isnan(c)) return "BorderedBanded: capacitance condition number is NaN";
        cond = c;
        return "";
    }

    void ensure_transpose() const {
        if (tr_ready_ || r_ == 0 || whole_) return;
        St_.assign(static_cast<std::size_t>(r_) * r_, T(0));
        if (col_border_) {
            // Wt = [-I; Wt1], Wt1 = A11^{-T} A01^T (A01 = -V^T[:, r:]); St = diag(1/s) S^T with
            // S recomputed unfactored (Schur complement, see the top of this file)
            Wt_.assign(static_cast<std::size_t>(n_) * r_, T(0));
            for (int k = 0; k < r_; ++k)
                for (int i = r_; i < n_; ++i)
                    Wt_[static_cast<std::size_t>(k) * n_ + i] = -Vt_[static_cast<std::size_t>(k) * n_ + i];
            lapack_check(lapack::gbtrs('T', n_, kl_, ku_, r_, ab_.data(), ldab_, ipiv_.data(), Wt_.data(), n_),
                         "gbtrs", "BorderedBanded (transposed column border)");
            for (int k = 0; k < r_; ++k)
                for (int i = 0; i < r_; ++i) Wt_[static_cast<std::size_t>(k) * n_ + i] = (i == k) ? T(-1) : T(0);
            const std::vector<T> S = schur(W_);
            for (int a = 0; a < r_; ++a)
                for (int b = 0; b < r_; ++b)       // St(a, b) = S(b, a) / s_a, column-major
                    St_[static_cast<std::size_t>(b) * r_ + a] = S[static_cast<std::size_t>(a) * r_ + b] / sd_[a];
        } else {
            // Wt = B^{-T} V  (V = Vt^T, stored as r columns of length n = rows of Vt).
            Wt_ = Vt_;
            lapack_check(lapack::gbtrs('T', n_, kl_, ku_, r_, ab_.data(), ldab_, ipiv_.data(), Wt_.data(), n_),
                         "gbtrs", "BorderedBanded (transposed border)");
            // St = I + U^T Wt: (a, b) entry = Wt[b][a].
            for (int a = 0; a < r_; ++a)
                for (int b = 0; b < r_; ++b)
                    St_[static_cast<std::size_t>(b) * r_ + a] =
                        (a == b ? T(1) : T(0)) + Wt_[static_cast<std::size_t>(b) * n_ + a];
        }
        stipiv_.assign(r_, 0);
        double cond = 0.0;
        const std::string failure = factor_small(St_, stipiv_, cond);
        if (!failure.empty()) throw std::runtime_error(failure);
        tr_ready_ = true;
    }

    int n_ = 0, r_ = 0, kl_ = 0, ku_ = 0, ldab_ = 1;
    bool col_border_ = false, rescaled_ = false;
    std::vector<int> xptr_, xrow_;      // column border (see the top of this file)
    std::vector<T> xval_, A00_, sd_;
    std::vector<int> perm_, ipiv_, sipiv_;
    std::vector<T> ab_, Vt_, W_, S_;
    double cond_ = 1.0, growth_ = 0.0, border_error_ = 0.0;
    std::vector<int> unknown_;                    // of each column, -1: not judged; empty: one for all
    int n_unknowns_ = 1;
    Check border_check_, whole_check_;
    std::unique_ptr<PivotedBordered<T>> whole_;   // set: the bordered elimination is not used
    mutable bool tr_ready_ = false;
    mutable std::vector<T> Wt_, St_;
    mutable std::vector<int> stipiv_;
};

}  // namespace conatus
