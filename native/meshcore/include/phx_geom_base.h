/*
 * Copyright © 2026 PHYDRA, Inc. All rights reserved.
 *
 * Layer 0 (Foundation) plain C ABI of the Phydrax native geometry core:
 * library identity, status codes, parallel worker dispatch, exact geometric
 * predicates, interval programs, deterministic binary64 math and small-matrix
 * inversion, angle kernels, exact polynomial/Bernstein kernels, and BVH
 * construction, pair streaming, and point queries.
 *
 * All array inputs are C-contiguous. Geometric decisions use the documented
 * exact coordinate domain. Functions returning int32_t report call status;
 * batched functions also report one item status per entry. No C++ exception
 * crosses the ABI: insufficient caller output storage reports
 * PHX_MC_CAPACITY_EXCEEDED, allocation failure reports
 * PHX_MC_ALLOCATION_FAILURE, and any other escaped failure reports
 * PHX_MC_INTERNAL_ERROR.
 */
#ifndef PHX_GEOM_BASE_H
#define PHX_GEOM_BASE_H

#include <stdint.h>

#if defined(_WIN32)
#if defined(PHX_MC_BUILDING)
#define PHX_MC_API __declspec(dllexport)
#else
#define PHX_MC_API __declspec(dllimport)
#endif
#else
#define PHX_MC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum phx_mc_status {
  PHX_MC_OK = 0,
  PHX_MC_INVALID_ARGUMENT = 1,  /* null pointer, negative or unaddressable count, bad extent */
  PHX_MC_NONFINITE_INPUT = 2,   /* NaN or infinity in coordinates/weights */
  PHX_MC_RANGE_ERROR = 3,       /* value outside the exact coordinate/weight domain */
  PHX_MC_DEGENERATE_INPUT = 4,  /* zero-measure cell, collinear/coplanar point set */
  PHX_MC_INVALID_INPUT = 5,     /* nonconvex polygon, bad index, zero normal */
  PHX_MC_CAPACITY_EXCEEDED = 6, /* caller-provided output buffer is too small */
  PHX_MC_CONSTRAINT_INTERSECTION = 7, /* constraint segments cross in their interiors */
  PHX_MC_UNRESOLVED = 8,              /* finite numerical resolution did not decide */
  PHX_MC_INTERNAL_ERROR = 9,
  PHX_MC_ALLOCATION_FAILURE = 10, /* ordinary native allocation failed */
  PHX_MC_INDEX_RANGE_ERROR = 11,  /* result cannot be represented by native indices */
  PHX_MC_STALE_GENERATION = 12,   /* requested mesh generation no longer current */
  PHX_MC_IO_FAILURE = 13          /* owned scratch storage operation failed */
};

/* ------------------------------------------------------------------ identity */

PHX_MC_API const char* phx_mc_version(void);
/* SHA-256 of the library sources recorded at configure time. */
PHX_MC_API const char* phx_mc_build_hash(void);
PHX_MC_API void phx_mc_exact_domain(int32_t* min_exponent, int32_t* max_exponent);

/* ---------------------------------------------------------------- predicates
 * Inputs a, b, ... are (count, 2) or (count, 3) arrays; signs is (count,) with
 * values in {-1, 0, 1}.
 *   orient2d(a, b, c)       = sign det[b - a, c - a]         (> 0 counterclockwise)
 *   orient3d(a, b, c, d)    = sign det[b - a, c - a, d - a]  (> 0 right-handed)
 *   incircle(a, b, c, d)    > 0 iff d is inside the circle of CCW (a, b, c)
 *   insphere(a, b, c, d, e) > 0 iff e is inside the sphere of positively oriented (a..d)
 * The *_sos variants take ids of shape (count, k) (distinct per row) and apply
 * index-ordered Simulation of Simplicity: orient*_sos never returns 0;
 * incircle_sos/insphere_sos return 0 only when all points are collinear/coplanar.
 */
PHX_MC_API int32_t phx_mc_orient2d(int64_t count, const double* a, const double* b, const double* c,
                                   int8_t* signs);
PHX_MC_API int32_t phx_mc_orient3d(int64_t count, const double* a, const double* b, const double* c,
                                   const double* d, int8_t* signs);
/* Exact positive orientation of every indexed tetrahedron. A nonpositive
 * cell or coordinate outside the native exact domain sets positive to zero. */
PHX_MC_API int32_t phx_mc_tetrahedra_positive_orientation(int64_t point_count, const double* points,
                                                          int64_t cell_count, const int32_t* cells,
                                                          int32_t parallelism, int8_t* positive);
PHX_MC_API int32_t phx_mc_incircle(int64_t count, const double* a, const double* b, const double* c,
                                   const double* d, int8_t* signs);
PHX_MC_API int32_t phx_mc_insphere(int64_t count, const double* a, const double* b, const double* c,
                                   const double* d, const double* e, int8_t* signs);
PHX_MC_API int32_t phx_mc_orient2d_sos(int64_t count, const double* a, const double* b,
                                       const double* c, const int64_t* ids, int8_t* signs);
PHX_MC_API int32_t phx_mc_orient3d_sos(int64_t count, const double* a, const double* b,
                                       const double* c, const double* d, const int64_t* ids,
                                       int8_t* signs);
PHX_MC_API int32_t phx_mc_incircle_sos(int64_t count, const double* a, const double* b,
                                       const double* c, const double* d, const int64_t* ids,
                                       int8_t* signs);
PHX_MC_API int32_t phx_mc_insphere_sos(int64_t count, const double* a, const double* b,
                                       const double* c, const double* d, const double* e,
                                       const int64_t* ids, int8_t* signs);

PHX_MC_API int32_t phx_mc_interval_program_execute(const int64_t* instructions,
                                                   int64_t instruction_count,
                                                   const int64_t* indices, int64_t index_count,
                                                   const double* parameters,
                                                   int64_t parameter_count, double* lower,
                                                   double* upper, int64_t workspace_size);
/* Execute one validated program over count independent, row-major workspaces.
 * The arithmetic matches the elementwise interval kernels, and the result does
 * not depend on parallelism. Workspaces must be disjoint and contain count *
 * workspace_size entries each. Unsupported opcodes are refused before writes.
 * Opcode 25 divides intervals using the elementwise host-kernel convention;
 * reduction opcode 7 uses a_index -2 to accumulate from positive zero and
 * -1 to begin from the first term. Opcode 27 evaluates power per element;
 * its second size output entries are -1 for invalid real domains, else 0.
 * Opcode 28 is the tangent: one operand, like the sine and cosine rows, with
 * the enclosure of phx_mc_interval_elementary's tangent, which is the whole
 * line for an interval that reaches a pole. */
PHX_MC_API int32_t phx_mc_interval_program_batch(const int64_t* instructions,
                                                 int64_t instruction_count, const int64_t* indices,
                                                 int64_t index_count, const double* parameters,
                                                 int64_t parameter_count, double* lower,
                                                 double* upper, int64_t workspace_size,
                                                 int64_t count, int32_t parallelism);
/* Bit n advertises interval-program opcode n; bit 0 is reserved. */
PHX_MC_API int32_t phx_mc_interval_program_capabilities(uint64_t* opcodes);
/* Point evaluation of a validated interval program at `count` points:
 * binary64 with ordinary rounding, for proposals, never a certificate. seeds
 * is a workspace_size template holding each seed's value at its entries; the
 * point's input_dimension coordinates occupy entries 0 .. input_dimension - 1;
 * points is (count, input_dimension) row-major. result is (count,
 * output_count): the values of workspace entries `outputs`. Min/max
 * winner-flag rows (21, 22) write zeros and decision rows (23) pass their
 * comparison through. Points are processed in cache-sized blocks. */
PHX_MC_API int32_t phx_mc_program_evaluate(const int64_t* instructions, int64_t instruction_count,
                                           const int64_t* indices, int64_t index_count,
                                           const double* parameters, int64_t parameter_count,
                                           const double* seeds, int64_t workspace_size,
                                           int64_t input_dimension, const double* points,
                                           int64_t count, const int64_t* outputs,
                                           int64_t output_count, double* result);
/* Second-order forward jets of the same program in its input_dimension (1 to
 * 3) inputs, as phx_mc_program_evaluate. result is (count, output_count,
 * components) with components = 1 + n + n (n + 1) / 2: the value, the
 * gradient, and the upper triangle of the Hessian row by row. */
PHX_MC_API int32_t phx_mc_program_jet(const int64_t* instructions, int64_t instruction_count,
                                      const int64_t* indices, int64_t index_count,
                                      const double* parameters, int64_t parameter_count,
                                      const double* seeds, int64_t workspace_size,
                                      int64_t input_dimension, const double* points, int64_t count,
                                      const int64_t* outputs, int64_t output_count, double* result);
/* Deterministic binary64 kernels: the same bits for the same input on every
 * platform, from correctly rounded + - * / and sqrt in a fixed order, without
 * libm or LAPACK. They steer floating-point proposals; their error bounds
 * (exp 4 ulp, log 6 ulp, x^(2/3) relative 2^-43 on [2^-128, 2^128]) are no
 * basis for an exact decision. Rows are independent and evaluated in order.
 * phx_mc_deterministic_float_self_test returns PHX_MC_OK when this build and
 * thread have the arithmetic the kernels assume and fixed kernel results have
 * their expected bits, else PHX_MC_INTERNAL_ERROR with `failed_check` naming
 * the first failure: 1 not round-to-nearest-even in binary64, 2 a product
 * fused with a sum, 3 subnormals flushed, 4 a kernel result differs. */
PHX_MC_API int32_t phx_mc_deterministic_float_self_test(int32_t* failed_check);
PHX_MC_API int32_t phx_mc_deterministic_exp(int64_t count, const double* values, double* results);
PHX_MC_API int32_t phx_mc_deterministic_log(int64_t count, const double* values, double* results);
PHX_MC_API int32_t phx_mc_deterministic_pow_two_thirds(int64_t count, const double* values,
                                                       double* results);
/* Cyclic Jacobi eigen decomposition of `count` symmetric 3x3 matrices, each
 * given by the upper triangle of nine row-major values. values[3r..] are the
 * eigenvalues of row r in ascending order and vectors[9r..] the row-major
 * matrix whose columns are the matching orthonormal eigenvectors.
 * converged[r] is 0, with zero outputs, for a non-finite matrix or one the
 * fixed sweep cap does not diagonalize. */
PHX_MC_API int32_t phx_mc_deterministic_symmetric_eigen3(int64_t count, const double* matrices,
                                                         double* values, double* vectors,
                                                         int8_t* converged);

/* Angles with one binary64 result per input on every platform: the values
 * the native meshers use, for host code that must agree with them. Rows are
 * independent and evaluated in order.
 *
 * phx_mc_angle_arcsine and phx_mc_angle_arccosine: asin and acos of a value
 * in [-1, 1] by binary64 operations in a fixed order, within 7 and 5 units in
 * the last place; NaN outside the interval and for NaN. asin keeps the sign
 * of a zero and acos(1) is +0.
 *
 * phx_mc_angle_between: the angle in [0, pi] of the direction
 * (along[r], across[r]) for across[r] >= 0, atan2(across, along), within 7
 * units in the last place: between two vectors, from the length of their
 * cross product and their dot product. The quadrant follows the sign of
 * along exactly; (0, 0) gives 0; a negative across and a value that is not
 * finite give NaN.
 *
 * phx_mc_angle_arctangent2: atan2(ordinates[r], abscissas[r]) in [-pi, pi],
 * within 7 units in the last place: phx_mc_angle_between of the magnitude of
 * the ordinate, with the ordinate's sign. Zeros follow IEEE 754: the result
 * has the sign of the ordinate, also of a negative zero, and a zero ordinate
 * gives a zero for an abscissa that is positive or +0 and pi for one that is
 * negative or -0. A value that is not finite gives NaN.
 *
 * phx_mc_angle_sine and phx_mc_angle_cosine: sin and cos of a finite value
 * as the lower endpoint of phx_mc_interval_elementary's enclosure, at most
 * the true value and at most four binary64 values below it; NaN for a value
 * that is not finite. Slower than the three kernels above.
 *
 * None is correctly rounded and no exact decision may rest on them; a bound
 * comes from phx_mc_interval_elementary. */
PHX_MC_API int32_t phx_mc_angle_sine(int64_t count, const double* values, double* results);
PHX_MC_API int32_t phx_mc_angle_cosine(int64_t count, const double* values, double* results);
PHX_MC_API int32_t phx_mc_angle_arcsine(int64_t count, const double* values, double* results);
PHX_MC_API int32_t phx_mc_angle_arccosine(int64_t count, const double* values, double* results);
PHX_MC_API int32_t phx_mc_angle_between(int64_t count, const double* across, const double* along,
                                        double* results);
PHX_MC_API int32_t phx_mc_angle_arctangent2(int64_t count, const double* ordinates,
                                            const double* abscissas, double* results);

/* Execute an interval program as phx_mc_interval_program_execute, then record
 * per-box branch evidence: smooth[b] and continuous[b] start at 1 for every
 * box b < box_count, and each event row (kind, test, size, a, a_index, boxes;
 * six int64 fields) clears them where its test holds on a workspace entry
 * a + (a_index < 0 ? k : indices[a_index + k]), k < size: kind 0 (kink) clears
 * smooth, kind 1 (jump) clears smooth and continuous, for box
 * indices[boxes + k], or every box when that entry or `boxes` is -1. Tests:
 * 0 the enclosure meets zero, 1 lower <= 0 (or NaN), 2 lower < 0 (or NaN),
 * 3 lower != upper, 4 a nonfinite endpoint, 5 always. The program and the
 * events are validated before any write. */
PHX_MC_API int32_t phx_mc_interval_program_branches(
    const int64_t* instructions, int64_t instruction_count, const int64_t* indices,
    int64_t index_count, const double* parameters, int64_t parameter_count, double* lower,
    double* upper, int64_t workspace_size, const int64_t* events, int64_t event_count,
    int64_t box_count, uint8_t* smooth, uint8_t* continuous);

/* Invoke disjoint indexed chunks through the native process-wide worker pool.
 * The callback receives [begin, end) and a stable zero-based chunk index.
 * Chunks all complete; the call returns the first non-OK callback status in
 * chunk order. A zero count invokes no callbacks but still validates the
 * request. */
typedef int32_t (*phx_mc_parallel_chunk_callback)(void* context, int64_t begin, int64_t end,
                                                  int64_t chunk_index);
PHX_MC_API int32_t phx_mc_parallel_for(int64_t count, int64_t chunk_size, int32_t parallelism,
                                       phx_mc_parallel_chunk_callback callback, void* context);

/* ------------------------------------------------------------- exact kernels
 * Batched exact and filtered kernels of Bernstein and box-pair proofs. Every
 * batched kernel takes `parallelism` >= 1 and splits items into fixed chunks by
 * item index; each item writes only its own output slots, so results are
 * bit-identical for every parallelism.
 *
 * Exact integer kernels read and write two's-complement words of
 * 8 * word_limbs little-endian bytes, word_limbs in {4, 8, 16, 32, 64} (256 to
 * 4096 bits) chosen by the caller per call. Every addition, product and shift
 * is checked: an item whose exact value leaves the word range reports
 * PHX_MC_RANGE_ERROR in its item status, its outputs are unspecified, and the
 * caller retries it with wider words or recomputes it on its own exact path.
 * Other items are unaffected.
 * Sizes and intermediate strides must be addressable even for zero items.
 * Malformed dimensions are rejected before output mutation.
 */
enum phx_mc_bernstein_domain {
  PHX_MC_BERNSTEIN_SIMPLEX = 0, /* degree (n); controls ordered by compositions of n
                                   into dimension + 1 parts, first part descending */
  PHX_MC_BERNSTEIN_BOX = 1,     /* degree (n_0..n_{d-1}); C order over control indices */
  PHX_MC_BERNSTEIN_PRISM = 2    /* dimension 3, degree (triangle, line); triangle
                                   compositions of 3 parts, then line index */
};
/* Interval de Casteljau restriction of Bernstein nets to [first, last] of [0, 1]
 * along axis 0. lower/upper/out_* are (count, degree + 1, width). parameters is
 * (count, 4): enclosures (last_lo, last_hi) of `last` and (ratio_lo, ratio_hi)
 * of first / last. sides bit 0 applies the left split (last < 1), bit 1 the
 * right split (first > 0). Each step encloses (1 - t) x_i + t x_{i+1} for t at
 * the parameter endpoints, rounded to nearest, widened by
 * 4 eps ((1 - t)|x_i| + t|x_{i+1}|) + 2^-1074 and stepped outward once. */
PHX_MC_API int32_t phx_mc_interval_bernstein_restrict(int64_t count, int32_t degree, int64_t width,
                                                      const double* lower, const double* upper,
                                                      const double* parameters,
                                                      const int32_t* sides, double* out_lower,
                                                      double* out_upper, int32_t parallelism);
/* Elementwise set-based interval product of count aligned interval pairs: a
 * zero endpoint times an unbounded one contributes 0, a NaN endpoint product
 * gives (-inf, inf). Each endpoint product is enclosed independently before
 * extrema reduction: it rounds outward one step unless proved error free
 * (Dekker TwoProduct within its exact window, or an exact zero factor).
 * Sign-fixed results keep their sign unless the NaN fallback applies. */
PHX_MC_API int32_t phx_mc_interval_multiply(int64_t count, const double* first_lower,
                                            const double* first_upper, const double* second_lower,
                                            const double* second_upper, double* lower,
                                            double* upper);
/* Elementwise interval sum (subtract = 0) or difference (subtract = 1) of count
 * aligned interval pairs: an endpoint rounds outward one step only when its
 * binary64 sum is not error free (TwoSum). Either NaN sum endpoint forces the
 * whole line, overriding exactness and sign retention of the other endpoint. */
PHX_MC_API int32_t phx_mc_interval_sum(int64_t count, const double* first_lower,
                                       const double* first_upper, const double* second_lower,
                                       const double* second_upper, int32_t subtract, double* lower,
                                       double* upper);
/* Batched simplex Bernstein restriction. Controls are shared across all items
 * and ordered by descending compositions of degree into dimension + 1 parts.
 * Corners have shape (count, dimension + 1, dimension); each lower/upper pair
 * encloses a Cartesian coordinate, including coordinates outside the reference
 * simplex. Results enclose all restricted controls, hence the polynomial on
 * each simplex. Nonfinite or reversed inputs and nonfinite intermediate
 * results produce the whole real line for the affected item. Dimension is
 * 1..3, degree and count are nonnegative, and workers is positive. Inputs and
 * outputs must not overlap. */
PHX_MC_API int32_t phx_mc_interval_simplex_restrict(
    int32_t dimension, int32_t degree, int64_t count, const double* control_lower,
    const double* control_upper, const double* corners_lower, const double* corners_upper,
    double* result_lower, double* result_upper, int32_t workers);
/* Bounds of linear combinations of common-degree Bernstein control banks.
 * Basis endpoints are (basis_count, controls), coefficient endpoints are
 * (count, basis_count, components), outputs are (count, components).
 * The inner endpoints bracket each exact extremal control from the opposite
 * side; they bound the possible excess of the outer endpoints. Input banks
 * may overlap each other, but output banks must not overlap any input or output
 * bank; overlapping banks are rejected with PHX_MC_INVALID_ARGUMENT. */
PHX_MC_API int32_t phx_mc_interval_basis_bounds(
    int64_t count, int64_t basis_count, int64_t controls, int64_t components,
    const double* basis_lower, const double* basis_upper, const double* coefficient_lower,
    const double* coefficient_upper, double* result_lower, double* result_upper,
    double* inner_lower, double* inner_upper, int32_t workers);
#define PHX_MC_ELEMENTARY_EXP 0
#define PHX_MC_ELEMENTARY_LOG 1
#define PHX_MC_ELEMENTARY_SIN 2
#define PHX_MC_ELEMENTARY_COS 3
#define PHX_MC_ELEMENTARY_TAN 4
#define PHX_MC_ELEMENTARY_ATAN 5
#define PHX_MC_ELEMENTARY_TANH 6
#define PHX_MC_ELEMENTARY_ASIN 7
#define PHX_MC_ELEMENTARY_ACOS 8
/* Elementwise rigorous enclosure [out_lower, out_upper] of the selected f over
 * each box [lower, upper] of count items (lower <= upper unless an endpoint is
 * NaN; infinite endpoints bound the real set and are never members), computed
 * without a platform libm from binary64 basic operations and fma in
 * round-to-nearest with gradual underflow. That mode is established before any
 * argument is inspected; if it cannot be, the call returns
 * PHX_MC_INTERNAL_ERROR. count < 0, parallelism < 1, an unknown function code
 * or a null pointer with count > 0 returns PHX_MC_INVALID_ARGUMENT. Outputs may
 * alias inputs (element i is read before it is written). Results are
 * bit-identical for every parallelism and platform.
 * Rules:
 *   - A NaN endpoint gives (-inf, inf) for every f.
 *   - Monotone f (exp, log, atan, tanh) bound f at the lower endpoint from below
 *     and at the upper endpoint from above (an inverted box stays inverted).
 *   - exp: exp(-inf) contributes 0 below and exp([-inf, -inf]) = [0, 2^-1074];
 *     exp(+inf) contributes +inf above and exp([+inf, +inf]) = [DBL_MAX, +inf].
 *   - log: lower <= 0 gives out_lower = -inf and upper <= 0 gives
 *     out_upper = +inf (a box <= 0 maps to the whole line); log(+inf) is
 *     bounded by [DBL_MAX, +inf].
 *   - atan(+-inf) contributes the outward-rounded +-pi/2 bound; tanh(+-inf)
 *     contributes +-1 exactly.
 *   - asin (increasing) and acos (decreasing): the box is clipped to [-1, 1];
 *     a box with no point in [-1, 1] (upper < -1 or lower > 1) gives the whole
 *     line, as log does for an empty domain. asin(+-1), acos(0) and acos(-1)
 *     enclose +-pi/2, pi/2 and pi outward.
 *   - sin, cos: an infinite endpoint, an inverted box or a width >= 2 pi
 *     (decided exactly) gives [-1, 1]; otherwise the endpoint enclosures widened
 *     to -1 or 1 wherever an extremum may lie in the box, clipped to [-1, 1].
 *   - tan: an infinite endpoint, an inverted box or a possible pole (decided or
 *     undecided) gives (-inf, +inf); otherwise [bound at lower, bound at upper].
 *   - The argument reduction of sin, cos and tan is exact Payne-Hanek with a
 *     proven error bound for every finite binary64 x (R = DBL_MAX), so no finite
 *     argument falls back to the full range; extremum and pole membership is
 *     decided from the reduced quadrants, undecided meaning contained.
 *   - Exact results are returned exactly: exp(0) = 1, log(1) = 0, cos(0) = 1,
 *     acos(1) = 0, and sin, tan, atan, tanh, asin of a signed zero return that
 *     zero; other zero results are +0, and zeros order as IEEE 754-2019
 *     minimum/maximum.
 * Point enclosures of finite non-exact results are one or two binary64 steps
 * wide; the error proofs are documented in src/elementary.cpp. */
PHX_MC_API int32_t phx_mc_interval_elementary(int32_t function, int64_t count, const double* lower,
                                              const double* upper, double* out_lower,
                                              double* out_upper, int32_t parallelism);
/* Exact Bernstein controls of polynomials sum_t N_t x^{e_t} / Q on a domain.
 * Item i owns terms [term_offsets[i], term_offsets[i + 1]) with exponents
 * (terms, dimension) and numerators (terms) words, degrees (count, degree_width)
 * with degree_width 1 (simplex), dimension (box) or 2 (prism), and controls
 * [control_offsets[i], control_offsets[i + 1]) of the domain's control count.
 * Control c equals controls[c] / (Q * denominators[i]); extremes[i] holds the
 * first local index of a least and of a greatest control. */
PHX_MC_API int32_t phx_mc_bernstein_controls(int64_t count, int32_t domain, int32_t dimension,
                                             const int32_t* degrees, const int64_t* term_offsets,
                                             const int32_t* exponents, const uint8_t* numerators,
                                             const int64_t* control_offsets, uint8_t* controls,
                                             int64_t* denominators, int64_t* extremes,
                                             int32_t* item_status, int32_t word_limbs,
                                             int32_t parallelism);
/* Ordinary Jacobian determinant integrated via its Bernstein control mean.
 * Matrix entries use the offsets/exponents/coefficients layout above. Each
 * successful item returns the signed control sum, its positive common control
 * denominator and control count. For input coefficient denominator Q, divide
 * the sum by Q^dimension, denominator and count, then multiply by the exact
 * reference volume (1/dimension! for simplex, 1 for box, 1/2 for prism).
 * Overflow or excessive control counts return per-item RANGE_ERROR. */
PHX_MC_API int32_t phx_mc_polynomial_jacobian_integrals(
    int64_t count, int32_t dimension, int32_t domain, const int64_t* offsets,
    const int32_t* exponents, const uint8_t* coefficients, uint8_t* sums, int64_t* denominators,
    int64_t* counts, int32_t* item_status, int32_t word_limbs, int32_t parallelism);
/* Shared nodal basis and routed exact coordinates. Sparse coordinates use
 * numerator/denominator words; a zero denominator refuses the owning item.
 * Successful sums are divided by (basis scale * returned coordinate scale)^d,
 * then by the returned control denominator and count and by the reference
 * volume denominator, as in phx_mc_polynomial_jacobian_integrals. */
PHX_MC_API int32_t phx_mc_basis_jacobian_integrals(
    int64_t count, int32_t dimension, int32_t domain, int64_t nodes, int64_t bank_rows,
    const int64_t* routes, const int64_t* significands, const int16_t* exponents,
    const int64_t* sparse_index, const int64_t* sparse_rows, const uint8_t* sparse_numerators,
    const uint8_t* sparse_denominators, const int64_t* basis_offsets,
    const int32_t* basis_exponents, const uint8_t* basis, uint8_t* sums, uint8_t* scales,
    int64_t* denominators, int64_t* counts, int32_t* item_status, int32_t word_limbs,
    int32_t parallelism);
/* Leading principal minors of J + J^T. Each matrix entry owns a term range
 * in offsets, with integer coefficients and dimension-wide nonnegative
 * exponents. Output slots are item-major then minor order; each has capacity
 * output_offsets[s+1]-output_offsets[s]. counts gives the written term count.
 * Checked overflow or insufficient per-slot capacity reports RANGE_ERROR for
 * that item. Caller supplies the common positive input coefficient scale Q;
 * minor m represents its integer output divided by (2 Q)^(m+1). */
PHX_MC_API int32_t phx_mc_symmetric_polynomial_minors(
    int64_t count, int32_t dimension, const int64_t* offsets, const int32_t* exponents,
    const uint8_t* coefficients, const int64_t* output_offsets, int32_t* out_exponents,
    uint8_t* out_coefficients, int64_t* counts, int32_t* item_status, int32_t word_limbs,
    int32_t parallelism);
/* Fused leading-minor Bernstein sign proofs. scales contains one positive
 * integer word Q per Jacobian. verdicts[i * dimension + m] is 1 when every
 * control of leading minor m is strictly positive, 0 otherwise. On either
 * verdict, digests stores 32 SHA-256 bytes per minor in item-major order.
 * RANGE_ERROR is a per-item typed refusal.
 * For each control set, write its controls as integer numerators n[i] over a
 * common positive denominator Q, then divide Q and every n[i] by their joint
 * gcd. The SHA-256 input begins with 24 bytes: ASCII
 * "phydrax-exact-controls", a zero byte, and ASCII 'R'. Next comes the
 * control count as an unsigned 64-bit big-endian integer, then Q as a framed
 * magnitude, then each n[i] in control order as a sign byte (0 nonnegative,
 * 1 negative) and framed magnitude. A framed magnitude is its unsigned 64-bit
 * big-endian byte length followed by its minimal unsigned big-endian bytes;
 * zero has length zero and a nonnegative sign. */
PHX_MC_API int32_t phx_mc_symmetric_polynomial_verdicts(
    int64_t count, int32_t dimension, int32_t domain, const int64_t* offsets,
    const int32_t* exponents, const uint8_t* coefficients, const uint8_t* scales, uint8_t* digests,
    int32_t* verdicts, int32_t* item_status, int32_t word_limbs, int32_t parallelism);
/* Restricted controls of simplex Bernstein nets: item i has degree degrees[i],
 * `parts` = simplex dimension + 1, controls [control_offsets[i], ...) in
 * composition order and corners (count, parts, parts) words, row j holding the
 * integer barycentric weights of corner j over one common positive scale s.
 * Output entry m (a composition of the degree: corner multiplicities) is the
 * blossom at the corners times s^degree; extremes as for bernstein_controls. */
PHX_MC_API int32_t phx_mc_simplex_bernstein_blossoms(
    int64_t count, int32_t parts, const int32_t* degrees, const int64_t* control_offsets,
    const uint8_t* controls, const uint8_t* corners, uint8_t* values, int64_t* extremes,
    int32_t* item_status, int32_t word_limbs, int32_t parallelism);
/* Halving de Casteljau split of multi-index Bernstein nets along slots
 * (first, second): indices is (control_count, slot_count); nets, left and right
 * are (count, control_count, components) words. The left half keeps slot
 * `first`; outputs are numerators over 2^(*exponent) times the input scale. */
PHX_MC_API int32_t phx_mc_bernstein_bisect(int64_t count, int64_t control_count, int32_t slot_count,
                                           int32_t components, const int32_t* indices,
                                           int32_t first, int32_t second, const uint8_t* nets,
                                           uint8_t* left, uint8_t* right, int32_t* exponent,
                                           int32_t* item_status, int32_t word_limbs,
                                           int32_t parallelism);
#define PHX_MC_SEPARATION_UNDECIDED 0
#define PHX_MC_SEPARATION_SEPARATED 1
#define PHX_MC_SEPARATION_NOT_SEPARATED 2
/* Filtered plane screen of point-set pairs: pair i has first points
 * [first_offsets[i], first_offsets[i + 1]) and second points likewise, each a
 * (points, dimension) interval box, and a binary64 normal (count, dimension).
 * SEPARATED proves max n.b < min n.a over the boxes, NOT_SEPARATED proves
 * max n.b >= min n.a for every point in the boxes, UNDECIDED leaves the exact
 * decision to the caller. */
PHX_MC_API int32_t phx_mc_separation_screen(
    int64_t count, int32_t dimension, const int64_t* first_offsets, const double* first_lower,
    const double* first_upper, const int64_t* second_offsets, const double* second_lower,
    const double* second_upper, const double* normals, int8_t* decisions, int32_t parallelism);

/* ------------------------------------------------------- BVH tree view */
/* One packed bounding-volume hierarchy built by the caller (PackedBVH): node
 * bounds (nodes, dimension), node_size (nodes) the descent key (the caller's
 * sum of node extents), left/right/leaf (nodes), leaf items (leaves,
 * leaf_width) with -1 padding, item bounds (items, dimension). Node 0 is the
 * root; reachable nodes must form a rooted tree (no cycles or shared
 * children); leaf nodes have left = right = -1. Every consumer validates the
 * view iteratively without a depth cap and only traverses it; the topology
 * comes from phx_mc_bvh_build. */
typedef struct phx_mc_bvh_tree_view {
  int64_t node_count;
  int64_t leaf_count;
  int64_t leaf_width;
  int64_t item_count;
  const double* node_min;
  const double* node_max;
  const double* node_size;
  const int64_t* left;
  const int64_t* right;
  const int64_t* leaf;
  const int64_t* leaf_items;
  const double* item_min;
  const double* item_max;
} phx_mc_bvh_tree_view;
/* Level-ordered BVH topology over item_count boxes (lower, upper: items x
 * dimension, row-major), a function of the boxes alone (ties break by item):
 * order (item_count) the item order, and per node in breadth-first level
 * order its item range [start, stop) of `order` and its children (left,
 * right; -1 for a leaf of at most leaf_size items). node_count <= 2
 * item_count - 1 nodes are written; level_offsets (capacity 2 item_count)
 * receives level_count + 1 node offsets. MEDIAN splits at the middle by
 * (center on the longest node-box axis, item); SAH by the binned
 * surface-area heuristic over sah_bins center bins (first plane and axis on
 * ties, the middle position when no plane separates), each side in item
 * order; MORTON is the Karras radix tree over the items sorted by (codes,
 * item), collapsed to leaves (lower and upper unused). */
enum phx_mc_bvh_build_kind {
  PHX_MC_BVH_BUILD_MEDIAN = 0,
  PHX_MC_BVH_BUILD_SAH = 1,
  PHX_MC_BVH_BUILD_MORTON = 2
};
PHX_MC_API int32_t phx_mc_bvh_build(int32_t kind, int64_t item_count, int32_t dimension,
                                    const double* lower, const double* upper, const uint64_t* codes,
                                    int64_t leaf_size, int32_t sah_bins, int64_t* order,
                                    int64_t* start, int64_t* stop, int64_t* left, int64_t* right,
                                    int64_t* level_offsets, int64_t* node_count,
                                    int64_t* level_count);

/* Simultaneous traversal of two views yielding overlapping item pairs in
 * bounded blocks. The caller keeps every array alive and unchanged until
 * phx_mc_bvh_pair_stream_free.
 * Blocks follow the LIFO node-block traversal of the host reference: node blocks are
 * split at node_block pairs, leaf pairs are tested in chunks of
 * max(1, item_block / (leaf_width_a * leaf_width_b)), and every chunk with a hit
 * is one block. A non-leaf node of the first tree descends when the second
 * node is a leaf or node_size is not smaller. Boxes overlap when
 * min(max) - max(min) > 0 on every axis or, with include_touching,
 * >= -(atol + rtol * max(1, |bounds|)). */
typedef struct phx_mc_bvh_pair_stream phx_mc_bvh_pair_stream;
PHX_MC_API int32_t phx_mc_bvh_pair_stream_create(
    const phx_mc_bvh_tree_view* first, const phx_mc_bvh_tree_view* second, int32_t dimension,
    int32_t include_touching, double absolute_tolerance, double relative_tolerance,
    int64_t item_block, int64_t node_block, int32_t parallelism, phx_mc_bvh_pair_stream** stream);
/* Copies whole blocks while they fit: pair_capacity must hold at least
 * max(1, item_block / (leaf_width_a * leaf_width_b)) * leaf_width_a * leaf_width_b
 * pairs. block_ends receives the exclusive end of each copied block.
 * On PHX_MC_OK, *blocks == 0 means traversal is complete. Invalid capacities
 * do not consume work and may be retried. An operational failure (including
 * allocation failure) is terminal: subsequent valid calls return that failure,
 * never successful incomplete traversal. Outputs of a failed call are
 * unspecified; the handle remains safe to free. */
PHX_MC_API int32_t phx_mc_bvh_pair_stream_next(phx_mc_bvh_pair_stream* stream,
                                               int64_t pair_capacity, int64_t block_capacity,
                                               int64_t* first_items, int64_t* second_items,
                                               int64_t* block_ends, int64_t* blocks);
PHX_MC_API void phx_mc_bvh_pair_stream_free(phx_mc_bvh_pair_stream* stream);

/* ---------------------------------------------------- BVH point queries */
/* Batched point queries over one three-dimensional view whose items are
 * triangles (faces, int32 (items, 3) into vertices (vertex_count, 3)) or
 * tetrahedra (cells, int32 (items, 4)). Item bounds must enclose their items.
 * Inputs remain unchanged during the call. Caller-owned output buffers have
 * one row per query and must be disjoint from one another and from inputs.
 * The query kernels do not use node_size; it may be null.
 * parallelism must be at least 1; workers process independent rows and results
 * are bit-identical for every valid parallelism.
 *
 * An invalid view, index or argument returns PHX_MC_INVALID_ARGUMENT before
 * writing. Operational failures (including PHX_MC_ALLOCATION_FAILURE and
 * PHX_MC_INTERNAL_ERROR) are returned to the caller; outputs are unspecified
 * on such a failure.
 *
 * Arithmetic: every query evaluates the expressions of the JAX owners
 * (phydrax._fixed_order: products rounded on their own, sums left to right,
 * no contraction), so each result equals the jitted JAX route bit for bit.
 *
 * Closest features: 0 the face interior, 1/2/3 the edges (a,b) (b,c) (c,a),
 * 4/5/6 the corners a/b/c of the face's vertex order. */
#define PHX_MC_BVH_FEATURE_COUNT 7
/* The k nearest faces per point, ordered by (squared distance, face index):
 * depth-first branch and bound visiting the nearer child first and every node
 * whose box distance does not exceed the current k-th distance, so exact ties
 * resolve to the lower index. A face's distance is that of its closest point
 * (the projection when its barycentrics are nonnegative, else the nearest
 * clamped edge point, first minimum in face/(a,b)/(b,c)/(c,a) order). Rows with
 * fewer than k finite distances are padded with -1, +inf, and feature -1.
 * faces_out/distance_squared/features are (count, k); closest (count, k, 3). */
PHX_MC_API int32_t phx_mc_bvh_query_nearest_triangles(
    const phx_mc_bvh_tree_view* tree, int64_t vertex_count, const double* vertices,
    const int32_t* faces, int64_t count, const double* points, int32_t k, int32_t* faces_out,
    double* distance_squared, double* closest, int8_t* features, int32_t parallelism);
/* Signed distance by angle-weighted pseudonormals: the nearest face (k = 1 as
 * above), and the sign of dot(point - closest, feature_normals[face, feature])
 * with feature_normals (items, 7, 3) indexed by closest feature; a zero dot is
 * outside (positive). distance (count), faces_out (count), closest (count, 3);
 * a point without a finite nearest face gets NaN, -1 and NaN. */
PHX_MC_API int32_t phx_mc_bvh_query_signed_distance(
    const phx_mc_bvh_tree_view* tree, int64_t vertex_count, const double* vertices,
    const int32_t* faces, const double* feature_normals, int64_t count, const double* points,
    double* distance, int32_t* faces_out, double* closest, int32_t parallelism);
/* Generalized winding numbers by a hierarchical cut from the root (children
 * visited left first). EXACT (route 0): a node whose closed box excludes the
 * point contributes the solid angle of its closing fan, the boundary edges
 * [boundary_offsets[node], boundary_offsets[node + 1]) of boundary_edges
 * (edges, 2) joined to the box center; an opened leaf sums its triangles' solid
 * angles. FAST_DIPOLE (route 1): a node whose dipole center lies farther than
 * opening_angle times its radius contributes dot(normal, center - point) /
 * |center - point|^3 with dipoles (nodes, 7) = (area normal, center, radius).
 * Solid angles are Van Oosterom-Strackee, 2 atan2(numerator, denominator); an
 * opened leaf sums every slot left to right (padding adds zero), a closing fan
 * sums chunks of PHX_MC_WINDING_FAN_CHUNK edges the same way and adds each
 * chunk to its total, and the cut adds contributions in visiting order; values
 * are sums over 4 pi. The arrays of the other route may be null. */
#define PHX_MC_WINDING_EXACT 0
#define PHX_MC_WINDING_FAST_DIPOLE 1
#define PHX_MC_WINDING_FAN_CHUNK 8
PHX_MC_API int32_t phx_mc_bvh_query_winding(
    const phx_mc_bvh_tree_view* tree, int64_t vertex_count, const double* vertices,
    const int32_t* faces, int32_t route, const int64_t* boundary_offsets,
    int64_t boundary_edge_count, const int32_t* boundary_edges, const double* dipoles,
    double opening_angle, int64_t count, const double* points, double* values, int32_t parallelism);
/* Point location in positively oriented affine tetrahedra. Candidates are the
 * cells (with a nonzero cell_mask entry; cell_mask may be null) whose item box
 * padded by tolerance contains the point, reached through node boxes padded
 * alike. A candidate with a finite positive Jacobian determinant accepts the
 * point when its reference coordinates r (signed-volume ratios,
 * x = v0 + [v1 - v0, v2 - v0, v3 - v0] r) satisfy r >= -tolerance and
 * sum(r) <= 1 + tolerance. cells_out is the lowest accepting cell (or -1),
 * reference (count, 3) its r, residual |x(r) - point| and condition
 * |J|_F |J^-1|_F; status follows phx_mc_locate_status; containing (count) the
 * number of accepting cells, of which the lowest min(containing, capacity) go
 * ascending into candidates (count, capacity) with their r in
 * candidate_reference (count, capacity, 3), -1 / 0 padded. */
enum phx_mc_locate_status {
  PHX_MC_LOCATE_LOCATED = 0,
  PHX_MC_LOCATE_OUTSIDE = 1,
  PHX_MC_LOCATE_DEGENERATE_CELL = 2,
  PHX_MC_LOCATE_NONFINITE = 3
};
/* Validates the tree and tetrahedral connectivity once. The prepared handle
 * owns its packed node records. The caller keeps vertices, cells, leaf_items,
 * item_min and item_max alive and unchanged until free; the tree view and
 * its other arrays are only needed during preparation. On failure no handle
 * is published. Independent queries can share a prepared handle. */
typedef struct phx_mc_affine_tet_locator phx_mc_affine_tet_locator;
PHX_MC_API int32_t phx_mc_affine_tet_locator_prepare(const phx_mc_bvh_tree_view* tree,
                                                     int64_t vertex_count, const double* vertices,
                                                     const int32_t* cells, double tolerance,
                                                     phx_mc_affine_tet_locator** locator);
PHX_MC_API void phx_mc_affine_tet_locator_free(phx_mc_affine_tet_locator* locator);
PHX_MC_API int32_t phx_mc_affine_tet_locator_query(
    const phx_mc_affine_tet_locator* locator, const uint8_t* cell_mask, int64_t count,
    const double* points, int32_t capacity, int32_t* cells_out, double* reference, double* residual,
    double* condition, int32_t* status, int32_t* containing, int32_t* candidates,
    double* candidate_reference, int32_t parallelism);

/* Oriented triangle ray intersection over one three-dimensional BVH view.
 * Status codes match phydrax.geometry.TriangleRayIntersectionStatus.
 * entity_ids may be null (each triangle defaults to its own index);
 * max_distances may be null (unbounded forward rays). any_hit is 0 (closest
 * hit with tie and ambiguity detection) or 1 (early exit on first valid hit).
 * stack_capacity >= 1 bounds DFS stack slots. max_traversal_steps caps total
 * visited nodes across passes. Zero selects tree->node_count (any-hit or zero
 * tie tolerance) or twice that (closest with a nonzero tolerance), capped at
 * INT32_MAX. Triangle tests count revisits in a second pass.
 * Outputs have one row per ray and must be disjoint from one another and inputs.
 * Results are bit-identical for every valid parallelism >= 1. */
enum phx_mc_ray_status {
  PHX_MC_RAY_SUCCESS = 0,
  PHX_MC_RAY_MISS = 1,
  PHX_MC_RAY_NONFINITE_INPUT = 2,
  PHX_MC_RAY_DEGENERATE_DIRECTION = 3,
  PHX_MC_RAY_AMBIGUOUS_HIT = 4,
  PHX_MC_RAY_TRAVERSAL_CAPACITY_EXHAUSTED = 5,
  PHX_MC_RAY_INVALID_GEOMETRY = 6
};
PHX_MC_API int32_t phx_mc_bvh_query_rays(
    const phx_mc_bvh_tree_view* tree, int64_t vertex_count, const double* vertices,
    const int32_t* faces, const int32_t* entity_ids, int64_t count, const double* origins,
    const double* directions, const double* max_distances, int32_t any_hit, int32_t stack_capacity,
    int32_t max_traversal_steps, double determinant_tolerance, double barycentric_tolerance,
    double forward_tolerance, double tie_tolerance, int32_t* triangles_out, int32_t* entity_ids_out,
    double* distances_out, double* points_out, double* barycentric_out, double* normals_out,
    uint8_t* front_facing_out, int32_t* tie_count_out, double* uniqueness_margin_out,
    int32_t* traversal_steps_out, int32_t* triangle_tests_out, int32_t* status_out,
    int32_t parallelism);

/* Batched binary64 partial-pivoting small-matrix inverse (1 <= dim <= 6).
 * Singular matrices write zeros (matching Krawczyk preconditioner contract). */
PHX_MC_API int32_t phx_mc_invert_small_matrices(int64_t count, int32_t dim, const double* matrices,
                                                double* inverses);

/* ------------------------------------------- BVH point clouds & exact bounds */
/* Exact k nearest 3D points over a caller-built packed BVH whose items are
 * points (point_count >= tree->item_count, row-major (point_count, 3)).
 * Ties break deterministically by ascending (dist_sq, item_index). Coincident
 * points at squared distance 0 are retained; when exclude_self_index != 0,
 * item_index == query_index is skipped by index (not by distance). Rows with
 * fewer than k finite candidates are padded with -1 and +inf. Results are
 * bit-identical for every parallelism >= 1. */
PHX_MC_API int32_t phx_mc_bvh_query_nearest_points(const phx_mc_bvh_tree_view* tree,
                                                   int64_t point_count, const double* points,
                                                   int64_t query_count, const double* queries,
                                                   int32_t k, int32_t exclude_self_index,
                                                   int32_t parallelism, int64_t* out_indices,
                                                   double* out_dist_sq);

/* Exact 3D point location in planar-face polyhedral cell complexes.
 * Prepares an owned SAH BVH over cell AABBs plus precomputed exact triangle
 * projection metadata from caller vertices (vertex_count, 3), CSR cell triangle
 * offsets (cell_count + 1), and triangle vertex triples (tri_count, 3).
 * cell_lower / cell_upper (cell_count, 3) are optional: when both are NULL,
 * outward-stepped cell AABBs are derived from each cell's triangle vertices.
 * leaf_size == 0 selects default leaf width 8.
 * Queries evaluate exact Shewchuk orient2d/orient3d (+x ray parity with SoS
 * perturbation matching phydrax.discretization._polyhedral_locator, plus exact
 * coplanar boundary touch) in parallel, returning all containing cells sorted
 * ascending up to max_cells_per_query (out_counts records total matches even
 * when exceeding max_cells_per_query; unused slots are padded with -1). */
enum phx_mc_polyhedral_locate_status {
  PHX_MC_POLY_LOCATE_OUTSIDE = 0,
  PHX_MC_POLY_LOCATE_INTERIOR = 1,
  PHX_MC_POLY_LOCATE_BOUNDARY = 2,
  PHX_MC_POLY_LOCATE_NONFINITE = 3
};
typedef struct phx_mc_polyhedral_locator phx_mc_polyhedral_locator;
PHX_MC_API int32_t phx_mc_polyhedral_locator_prepare(int64_t vertex_count, const double* vertices,
                                                     int64_t cell_count,
                                                     const int64_t* cell_tri_offsets,
                                                     int64_t tri_count, const int32_t* tri_vertices,
                                                     const double* cell_lower,
                                                     const double* cell_upper, int64_t leaf_size,
                                                     phx_mc_polyhedral_locator** out_locator);
PHX_MC_API int32_t phx_mc_polyhedral_locator_query(const phx_mc_polyhedral_locator* locator,
                                                   const uint8_t* cell_mask, int64_t query_count,
                                                   const double* points,
                                                   int32_t max_cells_per_query, int32_t parallelism,
                                                   int32_t* out_counts, int32_t* out_cells,
                                                   int32_t* out_statuses);
PHX_MC_API void phx_mc_polyhedral_locator_free(phx_mc_polyhedral_locator* locator);

/* Certified outward-rounded binary64 distance bounds [out_lower, out_upper]
 * from query points (query_mode == 0: queries is (query_count, 3)) or exact
 * triangle centroids (query_mode == 1: queries is (query_count, 9), query point
 * is (v0 + v1 + v2) / 3) to a triangle surface indexed by a PackedBVH.
 * Uses outward-rounded AABB lower-bound priority-queue traversal and exact
 * checked wide-integer point-triangle squared distance. When exact wide-integer
 * arithmetic overflows for an item, out_item_status[q] is set to
 * PHX_MC_RANGE_ERROR (other items remain unaffected) so the caller can escalate
 * that item to arbitrary-precision rationals. hint_faces (optional),
 * cutoff_lower (optional: early-exits with out_lower[q] = 0.0 once a certified
 * candidate proves exact floor_sqrt(dist_sq) <= cutoff_lower[q]), and
 * out_nearest_faces (optional) may be NULL. */
enum phx_mc_exact_dist_query_mode {
  PHX_MC_EXACT_DIST_POINTS = 0,
  PHX_MC_EXACT_DIST_TRIANGLE_CENTROIDS = 1
};
PHX_MC_API int32_t phx_mc_bvh_exact_triangle_distance_bounds(
    const phx_mc_bvh_tree_view* tree, int64_t vertex_count, const double* vertices,
    const int32_t* faces, int32_t query_mode, int64_t query_count, const double* queries,
    const int32_t* hint_faces, const double* cutoff_lower, int32_t parallelism, double* out_lower,
    double* out_upper, int32_t* out_nearest_faces, int32_t* out_item_status);

/* Batched deterministic LoS, SBR specular bounce + image-method visibility, and
 * Keller wedge-edge diffraction discovery directly over a PackedBVH.
 * Matches phydrax.geometry._path_discovery: short-segment (<= 2 * vis_tol)
 * rejection, exact FNV-1a 64-bit path hash sort order, max_paths truncation
 * via output->discovery_overflow, and unresolved visibility ray reporting via
 * PHX_MC_UNRESOLVED + output->unresolved_ray_status. Results are bit-identical
 * across every parallelism >= 1. */
enum phx_mc_path_interaction_kind {
  PHX_MC_PATH_INTERACTION_EMISSION = 0,
  PHX_MC_PATH_INTERACTION_SPECULAR = 1,
  PHX_MC_PATH_INTERACTION_DIFFRACTION = 2
};
typedef struct phx_mc_sbr_keller_request {
  const phx_mc_bvh_tree_view* tree;
  int64_t vertex_count;
  const double* vertices;         /* (vertex_count, 3) */
  const int32_t* faces;           /* (tree->item_count, 3) */
  const int32_t* entity_ids;      /* optional: (tree->item_count,) */
  const int32_t* face_object_ids; /* optional: (tree->item_count,) */
  const double* face_normals;     /* optional: (tree->item_count, 3) unit normals */
  double tx[3];
  double rx[3];
  int32_t max_bounces;            /* >= 0 */
  int32_t max_paths;              /* >= 1 */
  int32_t num_rays;               /* >= 0; required >= 1 when specular & max_bounces >= 1 */
  const double* ray_directions;   /* optional: (num_rays, 3); NULL -> Fibonacci sphere */
  int32_t include_los;            /* 0 or 1 */
  int32_t include_specular;       /* 0 or 1 */
  int32_t include_diffraction;    /* 0 or 1 */
  double visibility_tolerance;    /* > 0 */
  int32_t stack_capacity;         /* >= 1 */
  int32_t max_traversal_steps;    /* >= 0 (0 = automatic) */
  double determinant_tolerance;   /* > 0 */
  double barycentric_tolerance;   /* >= 0 */
  double forward_tolerance;       /* >= 0 */
  double tie_tolerance;           /* >= 0 */
  int64_t edge_count;             /* >= 0 */
  const double* edge_starts;      /* (edge_count, 3) when edge_count > 0 */
  const double* edge_axes;        /* (edge_count, 3) when edge_count > 0 */
  const double* edge_lengths;     /* (edge_count,) when edge_count > 0 */
  const double* edge_normal_zero; /* (edge_count, 3) when edge_count > 0 */
  const double* edge_normal_n;    /* (edge_count, 3) when edge_count > 0 */
  const uint8_t* edge_is_free;    /* (edge_count,) when edge_count > 0 */
  const int32_t* edge_face_zero;  /* (edge_count,) when edge_count > 0 */
  int32_t parallelism;            /* >= 1 */
} phx_mc_sbr_keller_request;

typedef struct phx_mc_sbr_keller_output {
  double* vertices;           /* (max_paths, max_bounces + 2, 3) */
  double* normals;            /* (max_paths, max_bounces, 3) when max_bounces > 0 */
  int32_t* face_indices;      /* (max_paths, max_bounces) when max_bounces > 0 */
  int32_t* edge_indices;      /* (max_paths, max_bounces) when max_bounces > 0 */
  int32_t* interaction_kinds; /* (max_paths, max_bounces) when max_bounces > 0 */
  int32_t* object_indices;    /* (max_paths, max_bounces) when max_bounces > 0 */
  uint8_t* valid_mask;        /* (max_paths,) */
  int32_t* bounce_counts;     /* (max_paths,) */
  uint64_t* path_hashes;      /* (max_paths,) */
  int32_t valid_path_count;
  int32_t total_discovered_count;
  int32_t discovery_overflow;    /* 1 if total_discovered_count > max_paths, else 0 */
  int32_t unresolved_ray_status; /* 0 on OK, phx_mc_ray_status on PHX_MC_UNRESOLVED */
} phx_mc_sbr_keller_output;

PHX_MC_API int32_t phx_mc_bvh_sbr_keller_discover(const phx_mc_sbr_keller_request* request,
                                                  phx_mc_sbr_keller_output* output);

/* ------------------------------------------- Host Morton, AMR & tet helpers */
/* Bit-exact 1D/2D/3D uint64 Morton encoding matching morton_encode_integer:
 * bit b of axis a lands at bit (dim * b + a), requiring dim in {1, 2, 3},
 * bits_per_axis >= 1, and dim * bits_per_axis <= 63. coords is (count, dim). */
PHX_MC_API int32_t phx_mc_morton_encode_u64(int32_t dim, int32_t bits_per_axis, int64_t count,
                                            const uint64_t* coords, uint64_t* out_codes);

/* Iterative ripple 2:1 balance closure over a forest of quadtrees/octrees
 * (dim in {1, 2, 3}) with periodic axis wrapping, matching
 * phydrax.discretization.amr._forest:_close_balance.
 * stencil: 0 = FACE, 1 = EDGE, 2 = CORNER.
 * Input leaves are in_levels (in_count,) and in_coords (in_count, dim).
 * max_leaves_limit > 0 aborts early with PHX_MC_CAPACITY_EXCEEDED if closure
 * would exceed that leaf count; 0 imposes no artificial limit beyond
 * out_capacity. Two-call protocol: out_capacity == 0 && out_levels == NULL &&
 * out_coords == NULL writes required *out_count and returns PHX_MC_OK (or
 * PHX_MC_CAPACITY_EXCEEDED if max_leaves_limit was exceeded). out_keys and
 * out_refinements are optional (may be NULL). */
enum phx_mc_amr_balance_stencil {
  PHX_MC_AMR_STENCIL_FACE = 0,
  PHX_MC_AMR_STENCIL_EDGE = 1,
  PHX_MC_AMR_STENCIL_CORNER = 2
};
PHX_MC_API int32_t phx_mc_amr_balance_2to1(int32_t dim, int32_t maximum_level, int32_t stencil,
                                           const int64_t* root_shape, const uint8_t* periodic_axes,
                                           int64_t in_count, const int64_t* in_levels,
                                           const int64_t* in_coords, int64_t max_leaves_limit,
                                           int64_t out_capacity, int64_t* out_levels,
                                           int64_t* out_coords, int64_t* out_keys,
                                           int64_t* out_count, int64_t* out_refinements);

/* Batched exact Shewchuk orient3d point-in-tetrahedron classification.
 * points is (count, 3); tets is (count, 4, 3) (12 doubles per row).
 * Works for either positively or negatively oriented nondegenerate tetrahedra;
 * degenerate tetrahedra yield 0. strict_interior != 0 excludes faces/edges/
 * vertices; strict_interior == 0 tests closed tetrahedra. Coordinates must be
 * finite and within the native exact domain. Results are bit-identical across
 * parallelism >= 1. */
PHX_MC_API int32_t phx_mc_points_in_tetrahedra(int64_t count, const double* points,
                                               const double* tets, int32_t strict_interior,
                                               int32_t parallelism, int8_t* out_inside);

/* ------------------------------------------- Castagnoli CRC-32C & E57 pages */
/* Reflected Castagnoli CRC-32C (polynomial 0x82F63B78). init_crc is the
 * finalized prior CRC (0 for a fresh buffer; pass prior *out_crc to stream
 * chunks). Uses hardware CRC32C when available (ARMv8 / SSE4.2) with a
 * portable slicing-by-8 fallback. */
PHX_MC_API int32_t phx_mc_crc32c(const uint8_t* data, int64_t length, uint32_t init_crc,
                                 uint32_t* out_crc);

/* Verify all ASTM E2807 E57 pages in data[0..length). length must be a
 * nonnegative multiple of page_size (> 4). Each page holds (page_size - 4)
 * logical payload bytes followed by a big-endian uint32 CRC-32C trailer.
 * On PHX_MC_OK, *out_bad_page is -1 if all pages verify, or the zero-based
 * index of the first page whose CRC-32C mismatches. */
PHX_MC_API int32_t phx_mc_e57_verify_pages(const uint8_t* data, int64_t length, int64_t page_size,
                                           int64_t* out_bad_page);

#ifdef __cplusplus
}
#endif

#endif /* PHX_GEOM_BASE_H */
