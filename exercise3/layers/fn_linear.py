import numpy as np
class fn_linear:
    def __init__(self, num_input, num_output, name):
        self.name = name
        # initialize weights
        self.W = 0.01*np.random.rand(num_input, num_output)
        self.b = np.zeros((num_output, 1))


    def forward(self, input):
        self.input = input
        self.batch_size = input.shape[0]
        # ---------- make your implementation here -------------
        output = np.dot(input, self.W) + self.b.T
        # -------------------------------------------------
        return output

    def backward(self, dv_output):
        # ---------- make your implementation here -------------
        dv_input = np.dot(dv_output, self.W.T)
        self.dW = np.dot(self.input.T, dv_output)
        self.db = np.sum(dv_output, axis=0, keepdims=True).T
        # -------------------------------------------------
        return dv_input

    def extract(self):
        return {self.name+'.W':self.W, self.name+'.b':self.b}

    def feed(self, weights, bias):
        self.W = weights
        self.b = bias