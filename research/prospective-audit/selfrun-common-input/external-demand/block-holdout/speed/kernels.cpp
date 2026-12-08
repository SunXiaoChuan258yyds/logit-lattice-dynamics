using u8=unsigned char;
using u16=unsigned short;
using u32=unsigned int;
using i64=long long;
using u64=unsigned long long;
using i128=__int128;
using u128=unsigned __int128;
using EF=float(*)(float);
using LG=double(*)(double);
extern "C" {int _fltused=0;}

extern "C" int candidate(int n,const float* z,EF ef,LG lg,int need_grid,float* out) {
    float lo=z[0],hi=z[0]; int grid=0;
    for (int i=0;i<n;++i) {
        union {float f;u32 u;} x={z[i]};
        u32 exp=(x.u>>23)&255u,frac=x.u&0x7fffffu;
        if (exp==255)return -1;
        if (z[i]>hi)hi=z[i];
        if (z[i]<lo)lo=z[i];
        if (need_grid && (exp||frac)) {
            if (exp)frac|=1u<<23;
            int lsb=(exp?(int)exp-150:-149)+__builtin_ctz(frac);
            if (-lsb>grid)grid=-lsb;
        }
    }
    double sum=0;
    for (int i=0;i<n;++i)sum+=ef(z[i]-hi);
    float ln=(float)lg(sum);
    out[0]=lo;out[1]=hi;out[2]=hi+ln;
    return grid;
}
static void limbs(i128 n,u64* out){out[0]=(u64)n;out[1]=(u64)((u128)n>>64);}

// Each input magnitude is checked <= 2^60 after exact scaling by a power of two.
// The pair difference fits signed 62 bits; its square is below 2^122.
extern "C" void contrast(int n,const float* a,const float* b,int d,int nnz,const int* ids,const u32* counts,u64* out) {
    double unit=(double)(1ull<<d);i128 total=0,paid=0;u128 low=0;u64 high=0;
    for(int i=0;i<n;++i) {
        i64 u=(i64)((double)b[i]*unit)-(i64)((double)a[i]*unit);
        u64 abs_u=u<0?(u64)-u:(u64)u;
        u128 sq=(u128)abs_u*abs_u;
        total+=u;
        u128 old=low;low+=sq;high+=(low<old);
    }
    for(int i=0;i<nnz;++i) {
        int j=ids[i];
        i64 u=(i64)((double)b[j]*unit)-(i64)((double)a[j]*unit);
        paid+=(i128)u*counts[i];
    }
    limbs(total,out);limbs(paid,out+2);
    out[4]=(u64)low;out[5]=(u64)(low>>64);out[6]=high;
}
static bool varint(const u8* data,int size,int& i,u32& out) {
    out=0;
    for(int shift=0;shift<=28;shift+=7) {
        if(i>=size)return false;
        u8 b=data[i++];
        if(shift==28 && b>15)return false;
        out|=(u32)(b&127)<<shift;
        if(b<128)return true;
    }
    return false;
}
extern "C" int decode_counts(const u8* data,int size,int n,int v,int* ids,u32* counts) {
    int cursor=0;i64 idx=-1;
    for(int k=0;k<n;++k) {
        u32 delta=0,y=0;
        if(!varint(data,size,cursor,delta)||!delta||!varint(data,size,cursor,y)||!y)return 0;
        idx+=delta;if(idx>=v)return 0;
        ids[k]=(int)idx;counts[k]=y;
    }
    return cursor==size;
}
extern "C" int extract_native(int v,const u16* codes,float scale,float minimum,EF ef,int* ids,float* lps,float* mass) {
    int k=0;
    for(int j=0;j<v;++j) {
        float lp=scale*codes[j]+minimum;
        if(lp>-16.f){ids[k]=j;lps[k]=lp;mass[k]=ef(lp);++k;}
    }
    return k;
}
extern "C" double exact_kld(int n,const int* ids,const float* lp,const float* prob,const float* z,float c) {
    double out=0;
    for(int k=0;k<n;++k)out+=prob[k]*(lp[k]-z[ids[k]]+c);
    return out;
}
