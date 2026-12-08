// Compiler flags disable implicit contraction. The second path requests exactly one FMA.
extern "C" int check_words(int n, const unsigned short *src,
                           const unsigned short *eff, float scale, float bias,
                           int *active, int *first) {
    float left_max[3] = {};
    float right_max[3] = {};
    int right_top[3] = {};
    for (int i=0; i<n; ++i) {
        float a = src[i], b = eff[i];
        float l[3] = {scale*a+bias, __builtin_fmaf(scale,a,bias),
                      (float)((double)scale*a+bias)};
        float r[3] = {scale*b+bias, __builtin_fmaf(scale,b,bias),
                      (float)((double)scale*b+bias)};
        for (int k=0; k<3; ++k) {
            if (!__builtin_isfinite(l[k]) || !__builtin_isfinite(r[k])) return i+1;
            bool al = l[k]>-16.f, ar = r[k]>-16.f;
            if (al != ar || (al && src[i] != eff[i])) return i+1;
            active[k] += al;
            if (i==0 || l[k]>left_max[k]) {left_max[k]=l[k]; first[k]=i;}
            if (i==0 || r[k]>right_max[k]) {right_max[k]=r[k]; right_top[k]=i;}
        }
    }
    for (int k=0; k<3; ++k) if (first[k]!=right_top[k]) return -1-k;
    return 0;
}
extern "C" {int _fltused=0;}
