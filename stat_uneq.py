import numpy as np
from scipy.stats import rankdata
import pandas as pd

# Statistics for identifying DEGs - t-stat, rank-stat and median difference

# [tstat,rank,mdiff] = stat2(x,y)

# Input arguments
#   x : treatment data (m x nx)
#   y : control data (m x ny)
#   All statistical tests are performed by x-y
# Output arguments
#   tstat : t-statistic from two sample t-test
#   rank : statistic from Wilcoxon's ranksum test
#   mdiff : median difference


def stat_uneq(x, y):
    [m, n] = np.shape(x)

    nx = np.sum(~np.isnan(x),axis=1)
    ny = np.sum(~np.isnan(y),axis=1)

    # Median difference
    mdiff = np.nanmedian(x,axis=1) - np.nanmedian(y,axis=1)

    # two-sample t-test (unequal variance of two groups is assumed)
    difference = np.nanmean(x,axis=1) - np.nanmean(y,axis=1)

    s2x = np.nanvar(x,axis=1)
    s2y = np.nanvar(y,axis=1)

    s2xbar = np.divide(s2x, nx)
    s2ybar = np.divide(s2y, ny)
    dfe = np.divide(np.power(s2xbar + s2ybar, 2), np.divide(np.power(s2xbar,2), (nx-1)) + np.divide(np.power(s2ybar,2), (ny-1)))
    se = np.sqrt(s2xbar + s2ybar)

    t = np.divide(difference, se)

    # Ranksum Statistic
    r = pd.DataFrame(np.concatenate((x, y),axis=1).T).rank(method='average',axis=0).to_numpy()
    w = np.zeros([m])
    wvar = np.zeros([m])

    for i in range(m):
        tmp_nx = nx[i]
        tmp_ny = ny[i]

        wvar[i] = ((tmp_nx * tmp_ny) * (tmp_nx + tmp_ny + 1)) / 12
        if tmp_nx <= tmp_ny:
            w[i] = np.nansum(r[0:tmp_nx,i])
            if np.sum(~np.isnan(r[0:tmp_nx,i])) == 0 :
                w[i] = np.nan
                wvar[i] = np.nan
        elif tmp_nx > tmp_ny:
            w[i] = np.nansum(r[tmp_nx:(tmp_nx + tmp_ny),i])
            if np.sum(~np.isnan(r[tmp_nx:(tmp_nx + tmp_ny),i])) == 0 :
                w[i] = np.nan
                wvar[i] = np.nan
    min_n =np.min(np.c_[nx,ny], axis=1)
    
    # Z-Transformation
    wmean = np.multiply(min_n, nx + ny + 1) / 2
    wc = w - wmean
    wz = np.divide(wc - 0.5 * np.sign(wc), np.sqrt(wvar))

    wz[np.isnan(wz)] = 0
    wz[np.isinf(wz)] = 0
    t[np.isnan(t)] = 0
    t[np.isinf(t)] = 0

    return t, w, mdiff, wz
