/* Exposed finite binary32 exp value algorithm from NumPy v2.4.0's
 * AVX2/FMA3 kernel. Attribution and complete license:
 * native_exp32_NUMPY_LICENSE.txt. Exception flags are not an observation.
 * RNE, FTZ=DAZ=0; no NaNs admitted. No ideal exponential accuracy premise.
 */
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define API __declspec(dllexport)
#define V(x) _mm256_set1_ps(x)

static __m256 scale_response(__m256 a, __m256 k) {
    __m256 lower = V(-125.0f);
    __m256 mask = _mm256_cmp_ps(k, lower, _CMP_LE_OQ);
    if (_mm256_movemask_ps(mask)) {
        __m256 diff = _mm256_sub_ps(k, lower);
        diff = _mm256_sub_ps(_mm256_setzero_ps(), diff);
        diff = _mm256_blendv_ps(_mm256_setzero_ps(), diff, mask);
        __m256i power = _mm256_sllv_epi32(_mm256_set1_epi32(1), _mm256_cvtps_epi32(diff));
        k = _mm256_max_ps(k, lower);
        __m256i offset = _mm256_slli_epi32(_mm256_cvtps_epi32(k), 23);
        a = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(a), offset));
        __m256 denormal = _mm256_div_ps(a, _mm256_cvtepi32_ps(power));
        return _mm256_blendv_ps(a, denormal, mask);
    }
    __m256i offset = _mm256_slli_epi32(_mm256_cvtps_epi32(k), 23);
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(a), offset));
}

static __m256 response(__m256 input, float *trace) {
    __m256 zero = _mm256_setzero_ps();
    __m256 high = _mm256_cmp_ps(input, V(88.72283935546875f), _CMP_GE_OQ);
    __m256 low = _mm256_cmp_ps(input, V(-103.97208404541015625f), _CMP_LE_OQ);
    __m256 x = _mm256_blendv_ps(input, zero, _mm256_or_ps(high, low));
    /* The separately retained literal-source attempt failed at range boundaries.
     * This contracted version is a proposed installed-binary law until the
     * complete finite-carrier comparison succeeds. Do not infer this FMA from
     * the separate multiply/add spelling in the upstream C source. */
    __m256 k = _mm256_fmadd_ps(x, V(1.442695040888963407359924681001892137F), V(12582912.0f));
    k = _mm256_sub_ps(k, V(12582912.0f));
    __m256 r = _mm256_fmadd_ps(k, V(-6.93145752e-1f), x);
    r = _mm256_fmadd_ps(k, V(-1.42860677e-6f), r);
    r = _mm256_fmadd_ps(k, zero, r);
    __m256 p = _mm256_fmadd_ps(V(5.082762527590693718096e-04f), r, V(6.757896990527504603057e-03f));
    p = _mm256_fmadd_ps(p, r, V(5.114512081637298353406e-02f));
    p = _mm256_fmadd_ps(p, r, V(2.473615434895520810817e-01f));
    p = _mm256_fmadd_ps(p, r, V(7.257664613233124478488e-01f));
    p = _mm256_fmadd_ps(p, r, V(9.999999999980870924916e-01f));
    __m256 q = _mm256_fmadd_ps(V(2.159509375685829852307e-02f), r, V(-2.742335390411667452936e-01f));
    q = _mm256_fmadd_ps(q, r, V(1.000000000000000000000e+00f));
    __m256 a = _mm256_div_ps(p, q);
    __m256 y = scale_response(a, k);
    if (trace) {
        _mm256_storeu_ps(trace, k); _mm256_storeu_ps(trace+8, r);
        _mm256_storeu_ps(trace+16, p); _mm256_storeu_ps(trace+24, q);
        _mm256_storeu_ps(trace+32, a); _mm256_storeu_ps(trace+40, y);
    }
    __m256 inf = _mm256_castsi256_ps(_mm256_set1_epi32(0x7f800000));
    y = _mm256_blendv_ps(y, inf, high);
    return _mm256_blendv_ps(y, zero, low);
}

API unsigned int native_exp32_mxcsr(void) { return _mm_getcsr(); }
API void native_exp32(const float *input, float *output, size_t count) {
    size_t i=0;
    for (; i+8<=count; i+=8) _mm256_storeu_ps(output+i, response(_mm256_loadu_ps(input+i), NULL));
    if (i<count) {
        float source[8]={0}, result[8];
        memcpy(source,input+i,(count-i)*sizeof(float));
        _mm256_storeu_ps(result,response(_mm256_loadu_ps(source),NULL));
        memcpy(output+i,result,(count-i)*sizeof(float));
    }
}
API void native_exp32_trace8(const float *input, float *trace, float *output) {
    _mm256_storeu_ps(output,response(_mm256_loadu_ps(input),trace));
}
