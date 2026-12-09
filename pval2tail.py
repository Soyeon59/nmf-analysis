import numpy as np
from statsmodels.distributions.empirical_distribution import ECDF
from scipy.interpolate import interp1d

def pval2tail(s0, s):
    # p-value computation routine
    # s0: null statistic, s: observed statistic
    # p-value : computed by two-tail test

    stacked_s0 = np.hstack(s0)
    ecdf_res = ECDF(stacked_s0)
    s0 = ecdf_res.x[1:]
    f0 = ecdf_res.y[1:]

    f = interp1d(s0,f0,bounds_error=False)
    p = f(s)
    p[np.isnan(p)] = 0
    p = 2*np.min(np.c_[p, 1-p],axis=1)

    # M = N - numNans[col]
    # x = np.arange(0,N,(N-1)/(M-1));y = sortedVals[0:M]
    # f = interp1d(x,y,fill_value='extrapolate')
    # xnew = np.arange(0,N);ynew = f(xnew)

    if np.sum(p!=0)!=0:
        p[p==0] = np.nanmin(p[p!=0]) / 2
    else:
        p[p==0] = 1e-10
    p[p==1] = (1-np.max(p[p!=1]))/2 + np.max(p[p!=1])

    return p
