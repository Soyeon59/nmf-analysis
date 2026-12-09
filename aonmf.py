import numpy as np
import numpy.matlib

def aonmf(X, InitW, InitH, early_stopping=0.15, Nbasis=2, Max_iter=1000):
    # A-orthogonal NMF based on Steifel manifold
    # X: data_matrix (m*k)
    # W: Weight Matrix
    # H: Feature Matrix
    # maxiter : maximum iteration 
    # Nbasis : number of basis
    [m, n] = X.shape
    if InitW==[]:
        W = np.random.rand(m,Nbasis)
    else:
        W = InitW;
    
    if InitH==[]:
        H = np.random.rand(Nbasis,n)
    else:
        H = InitH;

    pre_err=np.Inf
    pre10_err=np.Inf
    tot_err = np.zeros(Max_iter)
    eps =  np.finfo(W.dtype).eps

    for Its in range(Max_iter):
        
        # H = np.multiply(H,np.sqrt(np.divide(np.matmul(np.transpose(W), X) + eps, np.matmul(np.matmul(np.transpose(W),W),H) + eps)))
        # W = np.multiply(W,np.sqrt(np.divide(np.matmul(X,np.transpose(H)) + eps, np.matmul(np.matmul(W,H),np.matmul(np.transpose(X),W)) + eps)))

        H = np.multiply(H,np.sqrt(np.divide(np.nan_to_num(np.matmul(np.transpose(W), X),nan=eps) + eps, np.nan_to_num(np.matmul(np.matmul(np.transpose(W),W),H),nan=eps) + eps)))
        W = np.multiply(W,np.sqrt(np.divide(np.nan_to_num(np.matmul(X,np.transpose(H)),nan=eps) + eps, np.nan_to_num(np.matmul(np.matmul(W,H),np.matmul(np.transpose(X),W)),nan=eps) + eps)))
        W = np.divide(W,np.matlib.repmat(np.sum(W,axis=0),m,1))

        err = np.linalg.norm(X-np.matmul(W,H),'fro')
        tot_err[Its] = err

        if (Its > 10):
            pre10_err = tot_err[Its-10]
        
        if early_stopping > 0.0:
            # if (pre_err < err) or (pre10_err - err) < early_stopping:
            if (pre_err < err):
                print('    NMF converged after %d Iteration \n' %(Its))
                break

        # print(err)
        pre_err = err

    return W, H, tot_err