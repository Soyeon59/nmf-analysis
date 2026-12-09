import numpy as np
from scipy.stats import chi2, t, norm
import matplotlib.pyplot as plt

def realcomp(x,opt):
    [n, k] = x.shape

    if opt==1:
        z = -2 * np.log(x)
        k = np.sum(~np.isnan(z),axis=1)
        z = np.nansum(z,axis=1)
        y = 1 - chi2.cdf(z, 2* k)
    elif opt==2:
        z = np.log(np.divide(x, 1-x))
        k = np.sum(~np.nan(z),axis=1)
        z = np.multiply( np.nansum(z,axis=1), np.divide( -np.sqrt(15*k*+12), np.multiply( (5*k+2), k * np.power(np.pi,2))) )
        y = 1 - t.cdf(z, 5*k + 4)
    elif opt==3:
        z = - norm.ppf(x)
        k = np.sum(~np.isnan(z), axis=1)
        z = np.divide(np.nansum(z,axis=1), np.sqrt(k))
        y = 1 - norm.cdf(z)
    return y, z


def vidz(d, opt, idx):
    if d.shape[1] > 2:
        px, _ =np.array(realcomp(d[:,:-1],opt))
    else:
        px = d[:,0]
    plt.plot(px.reshape(px.size,1),d[:,-1].reshape(d[:,-1].size,1),'g.')
    plt.plot(px[idx].reshape(px[idx].size,1), d[idx,-1].reshape(d[idx,-1].size,1), 'mo')


def nwpv(d,opt):
    eps =  np.finfo(d.dtype).eps

    [n,k] = d.shape
    for i in range(k):
        tn=np.array(np.where(d[:,i] == 0))
        if np.array(tn).size != 0:
            d[np.where(d[:,i]==0),i]=np.linspace(1.e-10,eps,len(tn)).T
        if np.array(np.where(d[:,i] < eps)).size != 0:
            d[np.where(d[:,i] < eps),i] = eps
        if np.array(np.where(d[:,i] > 0.99999999999999994)).size != 0:
            d[np.where(d[:,i] > 0.99999999999999994),i] = 0.99999999999999994
    [y, z] = realcomp(d,opt)
    idx = np.where(y < 0.05)
    vidz(d, opt, idx)
    
    return y, idx
