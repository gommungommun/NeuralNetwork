# %%
import numpy as np
import scipy.io
import numpy.matlib as mb

np.random.seed(42)
def sigmoid(in_=None):
    out = 1.0 / (1 + np.exp(-in_))
    return out

def forwardProp(x=None, A=None, S=None, W=None):
    y = sigmoid(np.dot(A, np.concatenate((x,np.ones((1,1))), axis=0)))
    z = sigmoid(np.dot(S, np.concatenate((y,np.ones((1,1))), axis=0)))
    P = np.exp(np.dot(W, np.concatenate((z,np.ones((1,1))), axis=0)))
    P = P / sum(P)
    return y, z, P

mat = scipy.io.loadmat('set2p3.mat')
for key,val in mat.items():
        exec(key + '=val')
train_X=train_X.astype(np.float32)
test_X=test_X.astype(np.float32)
M=784
K=70
D=16
N=10
alpha=0.0005
W=np.dot(0.24,np.random.rand(N,D + 1)) - 0.12
S=np.dot(0.24,np.random.rand(D,K + 1)) - 0.12
A=np.dot(0.24,np.random.rand(K,M + 1)) - 0.12
# train
for iter in range(20):
    print('Iteration %d' % iter)
    for idx in range(35000):
        x=train_X[idx,:].reshape(-1,1)
        y,z,P=forwardProp(x,A,S,W)
        I = np.zeros((N, 1), dtype=np.float32)
        I[train_t[idx,:]]=1
        # ---------- make your implementation here -------------
        d_softmax = P - I
        z_aug = np.concatenate((z, np.ones((1, 1))), axis=0)
        grad_W = np.dot(d_softmax, z_aug.T)

        d_z = np.dot(W[:,:-1].T, d_softmax)*z*(1-z)

        y_aug = np.concatenate((y, np.ones((1, 1))), axis=0)
        grad_S = np.dot(d_z, y_aug.T)
        
        d_y = np.dot(S[:,:-1].T, d_z)*y*(1-y)
                
        x_aug = np.concatenate((x, np.ones((1, 1))), axis=0)
        grad_A = np.dot(d_y, x_aug.T)
        # -------------------------------------------------
        W=W - np.dot(alpha,grad_W)
        S=S - np.dot(alpha,grad_S)
        A=A - np.dot(alpha,grad_A)

result=np.zeros((35000,1))
for ii in range(35000):
    x=test_X[ii,:].reshape(-1,1)
    y,z,P=forwardProp(x,A,S,W)
    I=np.argmax(P)
    result[ii,:]=I

test_accuracy=sum(result == test_t) / test_t.size
print('Test accuracy %.4f' % test_accuracy)
# %%
