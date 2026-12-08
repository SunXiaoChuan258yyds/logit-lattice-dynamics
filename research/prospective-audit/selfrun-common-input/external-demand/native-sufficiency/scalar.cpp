// The driver inserts the unchanged pinned token scorer above this file.
extern "C" __declspec(dllexport) void reference_score(int n, const float *z, const uint16_t *row,
    int token, EF e, LG l, double *out) {
    expf=e; log=l;
    kl_divergence_result s;
    auto res=log_softmax(n,z,row,token,s);
    out[0]=res.first;
    out[1]=(float)res.first;
    out[2]=s.sum_nll;
    out[3]=s.sum_nll_base;
    out[4]=res.second;
    out[5]=(double)s.n_same_top;
    out[6]=s.sum_nll2;
    out[7]=s.sum_nll_base2;
    out[8]=s.sum_nll_nll_base;
    out[9]=s.sum_kld2;
    out[10]=s.sum_p_diff2;
    out[11]=s.sum_p_diff4;
}

// Independent ordered sparse evaluator. Its inputs carry only active log
// probabilities plus two target diagnostics needed beyond the KLD statistic.
extern "C" __declspec(dllexport) void sparse_score(int n, const float *z, int k,
    const int *ids, const float *lp, int target, float target_lp, int top, EF e, LG l,
    double *out) {
    int win=0;
    for(int j=1;j<n;++j) if(z[j]>z[win]) win=j;
    const float mx=z[win];
    double partition=0.;
    for(int j=0;j<n;++j) partition+=(double)e(z[j]-mx);
    const float normalizer=mx+(float)l(partition);
    double kl=0.;
    for(int j=0;j<k;++j) {
        const float error=(lp[j]-z[ids[j]])+normalizer;
        const float term=e(lp[j])*error;
        kl+=(double)term;
    }
    const float nll=normalizer-z[target];
    const float base=-target_lp;
    const float diff=e(-nll)-e(-base);
    const double dd=diff*diff;
    out[0]=kl;out[1]=(float)kl;out[2]=nll;out[3]=base;out[4]=diff;
    out[5]=win==top?1.:0.;out[6]=nll*nll;out[7]=base*base;out[8]=nll*base;
    out[9]=kl*kl;out[10]=dd;out[11]=dd*dd;
}
