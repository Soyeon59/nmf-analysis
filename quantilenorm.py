import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.interpolate import interp1d

def quantilenorm(values):
    # set defaults
    values = np.array(values)
    tiedFlag = True

    # allocate some space for the normalized values
    normalizedVals = values
    valSize = values.shape
    rankedVals = np.zeros(valSize) * np.nan

    # find nans
    nanvals = np.isnan(values)
    numNans = np.sum(nanvals,axis=0)
    ndx = np.ones(valSize,dtype=np.int64)
    N = valSize[0]

    # create space for output
    if (tiedFlag == True):
        rr = np.empty([valSize[1]],dtype=object)

    # for each column we want to ordered values and the ranks with ties
    for col in range(valSize[1]):
        sortedVals = np.sort(values[:,col])
        ndx[:,col] = np.argsort(values[:,col])
        if (tiedFlag):
            rr[col] = np.sort(rankdata(values[~nanvals[:,col],col]))
        M = N - numNans[col]
        x = np.arange(0,N,(N-1)/(M-1));y = sortedVals[0:M]
        f = interp1d(x,y,fill_value='extrapolate')
        xnew = np.arange(0,N);ynew = f(xnew)
        rankedVals[:,col] = ynew
        
    # take the mean of the ranked values
    mean_vals = np.nanmean(rankedVals,axis=1)

# Extract the values from the normalized distribution
    for col in range(valSize[1]):
        M = N-numNans[col]
        if tiedFlag:
            x = np.arange(0,N);y = mean_vals
            f = interp1d(x,y,fill_value='extrapolate')
            xnew = (N-1)*(rr[col]-1)/(M-1);ynew = f(xnew)
            normalizedVals[ndx[0:M,col],col] = ynew
        else:
            x = np.arange(0,N);y = mean_vals
            f = interp1d(x,y,fill_value='extrapolate')
            xnew = np.arange(0,N,(N-1)/(M-1));ynew = f(xnew)
            normalizedVals[ndx[0:M,col],col] = ynew
    
    return normalizedVals