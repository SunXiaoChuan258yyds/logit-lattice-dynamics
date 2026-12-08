// Host adapter for the unmodified upstream PplGate::row method inserted below.
using size_t = __SIZE_TYPE__;
using uint8_t = unsigned char;
using uint16_t = unsigned short;
using int32_t = int;
using int64_t = long long;
using uint64_t = unsigned long long;
extern "C" { int _fltused = 0; }
using Exp = float(*)(float);
using Log = double(*)(double);
using Format = int(*)(uint64_t, char*, size_t, const char*, void*, __builtin_va_list);
static Exp exp32;
static Log log64;
static Format format_ucrt;
struct Result {
    int64_t ids[6]; // chunk, position, target, same_top, top, top_base
    double scores[4]; // nll, nll_base, kld, dlogp_top_base
    char text[384];
    int length;
};
static void write_text(Result* out, const char* fmt, ...) {
    __builtin_va_list args;
    __builtin_va_start(args, fmt);
    out->length = format_ucrt(0, out->text, sizeof(out->text), fmt, nullptr, args);
    __builtin_va_end(args);
}
namespace std {
    template<class T> struct vector {
        T* p;
        size_t n;
        void resize(size_t count) { if (count != n) __builtin_trap(); }
        size_t size() const { return n; }
        T* data() const { return p; }
        const T& operator[](size_t i) const { return p[i]; }
    };
    static void memcpy(void* dst, const void* src, size_t n) {
        auto* w = static_cast<uint8_t*>(dst);
        auto* r = static_cast<const uint8_t*>(src);
        for (size_t i=0; i<n; ++i) w[i]=r[i];
    }
    static float exp(float x) { return exp32(x); }
    static double log(double x) { return log64(x); }
    static double fabs(double x) { return __builtin_fabs(x); }
    static void fprintf(Result* out, const char* fmt, int chunk, long long pos, int target,
                        double nll, double nll_base, double kld, int same_top, long long top,
                        long long top_base, double dlogp) {
        out->ids[0]=chunk; out->ids[1]=pos; out->ids[2]=target;
        out->ids[3]=same_top; out->ids[4]=top; out->ids[5]=top_base;
        out->scores[0]=nll; out->scores[1]=nll_base; out->scores[2]=kld; out->scores[3]=dlogp;
        write_text(out,fmt,chunk,pos,target,nll,nll_base,kld,same_top,top,top_base,dlogp);
    }
}
struct Gate {
    int64_t n_ctx_, n_vocab_, n_chunk_, row_u16_;
    uint64_t hdr_, expected_offset;
    int chunk_;
    std::vector<int32_t> tok_;
    std::vector<uint16_t> base_;
    Result* out_;
    int64_t first() const { return n_ctx_/2; }
    bool read_at(void* dest, size_t n, uint64_t offset) const {
        return dest==base_.p && n==2*base_.size() && offset==expected_offset;
    }
    // INSERT_UNCHANGED_UPSTREAM_ROW
};
extern "C" __declspec(dllexport) int halo_row(int ctx, int v, int chunks, int chunk, int pos,
    uint64_t expected, int32_t* tokens, uint16_t* words, float* logits,
    Exp exp, Log log, Format format, Result* result) {
    exp32=exp; log64=log; format_ucrt=format;
    int width=4+2*((v+1)/2);
    Gate g{ctx,v,chunks,width,20,expected,chunk,{tokens,(size_t)ctx},{words,(size_t)width},result};
    return g.row(pos,{logits,(size_t)v}) && result->length>0 && result->length<(int)sizeof(result->text);
}
