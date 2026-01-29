import numpy as np

class fn_softmax:
    def __init__(self):
        pass
    def forward(self, input):
        self.batch_size = input.shape[0]
        # ---------- make your implementation here -------------
        max_input = np.max(input, axis=1, keepdims=True)
        stable_input = input - max_input
        
        exp = np.exp(stable_input, dtype=np.float64)
        
        self.out = exp / np.sum(exp, axis=1, keepdims=True)
        # -------------------------------------------------
        return self.out

    def backward(self, dv_output):
        # ---------- make your implementation here -------------
        sum_prod = np.sum(dv_output * self.out, axis=1, keepdims=True)
        dv_input = self.out * (dv_output - sum_prod)
        # -------------------------------------------------
        return dv_input 

    def extract(self):
        return