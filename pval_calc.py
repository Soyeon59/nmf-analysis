import numpy as np
from scipy.stats import norm
from pval2tail import *
from stat_uneq import *
from auto import *
from nwpv import *


def pval_calc(trnd,wrnd,mrnd,wzrnd,x,y,pscale,pcomb):
    # Input arguments
    # x: treatment data (m by nx)
    # y: control data (m by ny)
    # pscale: type=bool, if True, scale p-value using Liptak-Stouffer's Z method
    # pcomb: p-value combination option
    #        1 - pt & pm
    #        2 - pwz & pm
    #        3 - pt & pwz & pm

    [tobs, wobs, mobs, wzobs] = stat_uneq(x,y);
    pt = pval2tail(trnd, tobs)
    pw = pval2tail(wrnd, wobs)
    pm = pval2tail(mrnd, mobs)
    pwz = pval2tail(wzrnd, wzobs)

    if pcomb == 1:
        pall = np.c_[pt, pm]
    elif pcomb == 2:
        pall = np.c_[pwz, pm]
    elif pcomb == 3:
        pall = np.c_[pt, pwz, pm]

    if pscale == True:
        pall = 1-norm.cdf(auto(-norm.ppf(pall)))
    ovp = np.array(nwpv(pall,3)[0])

    return pt, pw, pm, pwz, ovp