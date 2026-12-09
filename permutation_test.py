import numpy as np
import pandas as pd
from stat_uneq import *

# Permutation for p-value computation (combination based)

# Input arguments
# x and y are data matrices of each class (e.g. x = data matrix of tumor
# and y = data matrix of normal tissues)
# Output arguments
# t, w and m : t-statistics, ranksum and median difference (median fold)
# computed by the permutation of sample labels 

def permutation_test(X, treat_num, control_num, Iter_num):
    # X: row - genes
    #    column - samples

    X = np.array(X)
    [row_num, col_num] = X.shape

    try:
        if col_num < (treat_num + control_num):
            raise Exception('Total sample number exceeds data matrix column size!')
    except Exception as e:
        print('InputError: ',e)


    # Initialize variables
    t = np.zeros([row_num,Iter_num])
    w = np.zeros([row_num,Iter_num])
    m = np.zeros([row_num,Iter_num])
    wz = np.zeros([row_num,Iter_num])

    for i in range(Iter_num):
        col_order = np.random.permutation(col_num)
        xp = X[:,col_order[0:treat_num]]
        yp = X[:,col_order[treat_num:treat_num + control_num]]    
        [t[:,i], w[:,i], m[:,i], wz[:,i]] = stat_uneq(xp, yp)

        if i%100 == 0:
            print('\t%d permutation(s) done (out of %d)' %(i, Iter_num))
    
    return t, w, m, wz
