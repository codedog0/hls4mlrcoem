#ifndef NNET_MULT_H_
#define NNET_MULT_H_

#include "hls_stream.h"
#include "nnet_common.h"
#include "nnet_helpers.h"
#include <iostream>
#include <math.h>

namespace nnet {

namespace product {

/* ---
 * different methods to perform the product of input and weight, depending on the
 * types of each.
 * --- */

class Product {};

template <class x_T, class w_T> class both_binary : public Product {
  public:
    static x_T product(x_T a, w_T w) {
        // specialisation for 1-bit weights and incoming data
        #pragma HLS INLINE
        return a == w;
    }
};

template <class x_T, class w_T> class weight_binary : public Product {
  public:
    static auto product(x_T a, w_T w) -> decltype(-a) {
        // Specialisation for 1-bit weights, arbitrary data
        #pragma HLS INLINE
        if (w == 0)
            return -a;
        else
            return a;
    }
};

template <class x_T, class w_T> class data_binary : public Product {
  public:
    static auto product(x_T a, w_T w) -> decltype(-w) {
        // Specialisation for 1-bit data, arbitrary weight
        #pragma HLS INLINE
        if (a == 0)
            return -w;
        else
            return w;
    }
};

template <class x_T, class w_T> class weight_ternary : public Product {
  public:
    static auto product(x_T a, w_T w) -> decltype(-a) {
        // Specialisation for 2-bit weights, arbitrary data
        #pragma HLS INLINE
        if (w == 0)
            return 0;
        else if (w == -1)
            return -a;
        else
            return a; // if(w == 1)
    }
};

template <class x_T, class w_T> class mult : public Product {
  public:
    static auto product(x_T a, w_T w) -> decltype(a * w) {
        // 'Normal' product
        #pragma HLS INLINE
        return a * w;
    }
};

/* ---
 * Lower-Part-OR (LPOR) approximate multiplier.
 *
 * Splits each operand's raw two's-complement bit vector into a signed high
 * part and an unsigned k-bit low part. The three partial products involving
 * at least one high part are computed exactly; the k x k low*low partial
 * product (which contributes at most on the order of 2^(2k) raw units, i.e.
 * a bounded but non-negligible share of the result for small k) is replaced
 * by a bitwise OR of the two low parts, eliminating that quadrant's
 * multiply/carry logic. This is a bit-exact reimplementation of how
 * ap_fixed/ap_int operator* works internally (integer multiply of the raw
 * bits, result type just relabels the binary point), so it is valid for any
 * x_T/w_T pairing of ap_fixed or ap_int types.
 * --- */
template <class x_T, class w_T, int K> class lower_part_or_base : public Product {
  public:
    static auto product(x_T a, w_T w) -> decltype(a * w) {
        #pragma HLS INLINE
        using r_T = decltype(a * w);
        static const int WA = x_T::width;
        static const int WW = w_T::width;
        static const int KA = (K < WA) ? K : WA - 1;
        static const int KW = (K < WW) ? K : WW - 1;
        static const int WOUT = WA + WW;

        ap_int<WA> raw_a;
        raw_a.range(WA - 1, 0) = a.range(WA - 1, 0);
        ap_int<WW> raw_w;
        raw_w.range(WW - 1, 0) = w.range(WW - 1, 0);

        // Natural (narrow) widths for the high parts -- keeping these at their
        // true bit-width, rather than pre-widening to WOUT, is what lets downstream
        // synthesis actually infer smaller multipliers for the un-approximated quadrants.
        ap_int<WA - KA> a_hi = raw_a >> KA; // arithmetic (signed) shift
        ap_int<WW - KW> w_hi = raw_w >> KW;
        ap_uint<KA> a_lo = raw_a.range(KA - 1, 0);
        ap_uint<KW> w_lo = raw_w.range(KW - 1, 0);

        ap_int<WOUT> hi_hi = a_hi * w_hi; // natural-width multiplies; widened only on assignment
        ap_int<WOUT> hi_lo = a_hi * w_lo;
        ap_int<WOUT> lo_hi = w_hi * a_lo;
        ap_int<WOUT> lo_lo_approx = ap_int<WOUT>(a_lo | w_lo); // <-- the approximation

        ap_int<WOUT> raw_result = (hi_hi << (KA + KW)) + (hi_lo << KW) + (lo_hi << KA) + lo_lo_approx;

        r_T result;
        result.range(WOUT - 1, 0) = raw_result.range(WOUT - 1, 0);
        return result;
    }
};

template <class x_T, class w_T> class lpor_k4 : public Product {
  public:
    static auto product(x_T a, w_T w) -> decltype(a * w) {
        #pragma HLS INLINE
        return lower_part_or_base<x_T, w_T, 4>::product(a, w);
    }
};

template <class x_T, class w_T> class lpor_k8 : public Product {
  public:
    static auto product(x_T a, w_T w) -> decltype(a * w) {
        #pragma HLS INLINE
        return lower_part_or_base<x_T, w_T, 8>::product(a, w);
    }
};

/* ---
 * LSB-zeroing (truncated) approximate multiplier.
 *
 * Simpler than lower_part_or_base: rather than reconstructing the low k x k
 * quadrant via a bitwise OR, this just ties the bottom k bits of both
 * operands to zero and performs the ordinary exact multiply on the
 * truncated values. No extra shift/add logic is introduced, so downstream
 * synthesis sees a plain multiply whose operands are provably zero in their
 * low k bits (which it can use to narrow the inferred multiplier).
 * --- */
template <class x_T, class w_T, int K> class lsb_zero_base : public Product {
  public:
    static auto product(x_T a, w_T w) -> decltype(a * w) {
        #pragma HLS INLINE
        static const int WA = x_T::width;
        static const int WW = w_T::width;
        static const int KA = (K < WA) ? K : WA - 1;
        static const int KW = (K < WW) ? K : WW - 1;

        x_T a_trunc = a;
        w_T w_trunc = w;
        a_trunc.range(KA - 1, 0) = 0;
        w_trunc.range(KW - 1, 0) = 0;

        return a_trunc * w_trunc;
    }
};

template <class x_T, class w_T> class lsb_zero_k4 : public Product {
  public:
    static auto product(x_T a, w_T w) -> decltype(a * w) {
        #pragma HLS INLINE
        return lsb_zero_base<x_T, w_T, 4>::product(a, w);
    }
};

template <class x_T, class w_T> class weight_exponential : public Product {
  public:
    using r_T = ap_fixed<2 * (decltype(w_T::weight)::width + x_T::width), (decltype(w_T::weight)::width + x_T::width)>;
    static r_T product(x_T a, w_T w) {
        // Shift product for exponential weights
        #pragma HLS INLINE

        // Shift by the exponent. Negative weights shift right
        r_T y = static_cast<r_T>(a) << w.weight;

        // Negate or not depending on weight sign
        return w.sign == 1 ? y : static_cast<r_T>(-y);
    }
};

} // namespace product

template <class data_T, class res_T, typename CONFIG_T>
inline typename std::enable_if<std::is_same<data_T, ap_uint<1>>::value &&
                                   std::is_same<typename CONFIG_T::weight_t, ap_uint<1>>::value,
                               ap_int<nnet::ceillog2(CONFIG_T::n_in) + 2>>::type
cast(typename CONFIG_T::accum_t x) {
    return static_cast<ap_int<nnet::ceillog2(CONFIG_T::n_in) + 2>>(x * 2 - CONFIG_T::n_in);
}

template <class data_T, class res_T, typename CONFIG_T>
inline typename std::enable_if<
    std::is_same<data_T, ap_uint<1>>::value && !std::is_same<typename CONFIG_T::weight_t, ap_uint<1>>::value, res_T>::type
cast(typename CONFIG_T::accum_t x) {
    return (res_T)x;
}

template <class data_T, class res_T, typename CONFIG_T>
inline typename std::enable_if<(!std::is_same<data_T, ap_uint<1>>::value), res_T>::type cast(typename CONFIG_T::accum_t x) {
    return (res_T)x;
}

} // namespace nnet

#endif
