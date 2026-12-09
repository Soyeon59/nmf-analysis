import pandas as pd
import numpy as np

def auto(X):
    [m,n] = X.shape
    mx = np.nanmean(X,axis=0)
    stdx = np.nanstd(X,axis=0)
    ax = np.divide(X - mx, stdx)
    return ax