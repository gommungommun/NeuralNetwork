import numpy as np

class fn_batchnorm2d:
    def __init__(self, num_features, momentum=0.9, eps=1e-5, name='batchnorm2d'):
        self.name = name
        self.num_features = num_features 
        self.momentum = momentum
        self.eps = eps
        self.gamma = np.ones((1, num_features, 1, 1))
        self.beta = np.zeros((1, num_features, 1, 1))

        self.running_mean = np.zeros((1, num_features, 1, 1))
        self.running_var = np.ones((1, num_features, 1, 1))

        self.dgamma = None
        self.dbeta = None
        
        self.cache = None
        self.mode = 'train'

    def train(self):
        self.mode = 'train'

    def eval(self):
        self.mode = 'eval'

    def forward(self, x):
        N, C, H, W = x.shape
        
        if self.mode == 'train':
            batch_mean = np.mean(x, axis=(0, 2, 3), keepdims=True)
            batch_var = np.var(x, axis=(0, 2, 3), keepdims=True)

            x_norm = (x - batch_mean) / np.sqrt(batch_var + self.eps)
            
            self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * batch_mean
            self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * batch_var

            self.cache = (x, x_norm, batch_mean, batch_var)

        elif self.mode == 'eval':
            x_norm = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)
        
        else:
            raise ValueError("Invalid mode")

        out = self.gamma * x_norm + self.beta
        return out

    def backward(self, dout):
        if self.mode != 'train':
            raise ValueError("Invalid mode")
            
        x, x_norm, batch_mean, batch_var = self.cache
        N, C, H, W = x.shape
        N_total = N * H * W 
        
        inv_std = 1.0 / np.sqrt(batch_var + self.eps)

        self.dbeta = np.sum(dout, axis=(0, 2, 3), keepdims=True)
        self.dgamma = np.sum(dout * x_norm, axis=(0, 2, 3), keepdims=True)

        dx_norm = dout * self.gamma

        dx = (1.0 / N_total) * inv_std * (
            N_total * dx_norm
            - np.sum(dx_norm, axis=(0, 2, 3), keepdims=True)
            - x_norm * np.sum(dx_norm * x_norm, axis=(0, 2, 3), keepdims=True)
        )
        
        return dx
    
    def extract(self):
        cache = {
            'gamma': self.gamma,
            'beta': self.beta,
            'running_mean': self.running_mean,
            'running_var': self.running_var
        }
        return cache
    
class fn_batchnorm1d:
    def __init__(self, num_features, momentum=0.9, eps=1e-5, name='batchnorm1d'):
        self.name = name
        self.num_features = num_features 
        self.momentum = momentum
        self.eps = eps

        self.gamma = np.ones((1, num_features))
        self.beta = np.zeros((1, num_features))

        self.running_mean = np.zeros((1, num_features))
        self.running_var = np.ones((1, num_features))

        self.dgamma = None
        self.dbeta = None
        
        self.cache = None
        self.mode = 'train'

    def train(self):
        self.mode = 'train'

    def eval(self):
        self.mode = 'eval'

    def forward(self, x):
        N, C = x.shape
        
        if self.mode == 'train':
            batch_mean = np.mean(x, axis=0, keepdims=True)
            batch_var = np.var(x, axis=0, keepdims=True)

            x_norm = (x - batch_mean) / np.sqrt(batch_var + self.eps)
            
            self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * batch_mean
            self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * batch_var

            self.cache = (x, x_norm, batch_mean, batch_var)

        elif self.mode == 'eval':
            x_norm = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)
        
        else:
            raise ValueError("Invalid mode")

        out = self.gamma * x_norm + self.beta
        return out

    def backward(self, dout):
        if self.mode != 'train':
            raise ValueError("Invalid mode")
            
        x, x_norm, batch_mean, batch_var = self.cache
        N, C = x.shape
        N_total = N 
        
        inv_std = 1.0 / np.sqrt(batch_var + self.eps)

        self.dbeta = np.sum(dout, axis=0, keepdims=True)
        self.dgamma = np.sum(dout * x_norm, axis=0, keepdims=True)

        dx_norm = dout * self.gamma

        dx = (1.0 / N_total) * inv_std * (
            N_total * dx_norm
            - np.sum(dx_norm, axis=0, keepdims=True)
            - x_norm * np.sum(dx_norm * x_norm, axis=0, keepdims=True)
        )
        
        return dx
    
    def extract(self):
        cache = {
            'gamma': self.gamma,
            'beta': self.beta,
            'running_mean': self.running_mean,
            'running_var': self.running_var
        }
        return cache