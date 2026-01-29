import numpy as np
class fn_pool:

    def __init__(self, pool_size, stride, name):
        self.pool = pool_size
        self.stride = stride
        self.name = name

    def forward(self, input):
        self.input = input
        batch_size, input_channel, W, H = input.shape
        WW = (W - self.pool) // self.stride + 1
        HH = (H - self.pool) // self.stride + 1
        output = np.zeros((batch_size, input_channel, WW, HH))
        for ib in range(batch_size):
            for ic in range(input_channel):
                for iw in range(W // self.stride):
                    for ih in range(H // self.stride):
                        output[ib, ic, iw, ih] = np.max(self.input[ib, ic, iw * self.stride:iw * self.stride + self.pool, ih * self.stride:ih * self.stride + self.pool])
        return output

    def backward(self, dv_output):
        batch_size, input_channel, W, H = self.input.shape
        dv_input = np.zeros(self.input.shape)

        for ib in range(batch_size):
            for ic in range(input_channel):
                for iw in range(0, W, self.pool):
                    for ih in range(0, H, self.pool):
                        st = np.argmax(self.input[ib, ic, iw:iw + self.pool, ih:ih + self.pool])
                        (idx, idy) = np.unravel_index(st, (self.pool, self.pool))
                        dv_input[ib, ic, iw + idx, ih + idy] = dv_output[ib, ic, iw // self.pool, ih // self.pool]
        return dv_input

    def extract(self):
        return