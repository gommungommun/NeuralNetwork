import numpy as np

class fn_conv:
    def __init__(self, input_channel, output_channel, kernel_size, padding, stride, name):
        # weight size: (output_channel, input_channel, kernel_size, kernel_size)
        # bias size: (output_channel)
        self.output_channel = output_channel
        self.kernel_size = kernel_size
        self.input_channel = input_channel

        self.padding = padding
        self.stride = stride
        self.name = name

        self.W = np.zeros((self.output_channel, self.input_channel, self.kernel_size, self.kernel_size))
        self.b = np.zeros((self.output_channel, 1))
        # initialize weights
        for ifilter in range(0,self.output_channel):
            self.W[ifilter,:,:,:] = np.random.normal(loc=0, scale=np.sqrt(1./(self.input_channel*self.kernel_size*self.kernel_size)), size=(self.input_channel, self.kernel_size, self.kernel_size))

    def zero_padding(self, input, size):
        b, c, w, h = input.shape
        new_w = 2 * size + w
        new_h = 2 * size + h
        out = np.zeros((b, c, new_w, new_h))
        out[:, :, size:w+size, size:h+size] = input
        return out

    def forward(self, input):
        # input size: (batch_size, input_channel, W, H)
        # output size: (batch_size, output_channel, WW, HH)
        batch_size = input.shape[0]
        input_channel = input.shape[1]
        W = input.shape[2]+2*self.padding
        H = input.shape[3]+2*self.padding
        self.input = self.zero_padding(input, self.padding)

        WW = (W - self.kernel_size)//self.stride + 1
        HH = (H - self.kernel_size)//self.stride + 1
        output = np.zeros((batch_size, self.output_channel, WW, HH))
        
        for ib in range(batch_size):
            for ifilter in range(self.output_channel):
                for iw in range(0, WW, self.stride):
                    for ih in range(0, HH, self.stride):
                        # ---------- make your implementation here -------------
                        w_start = iw * self.stride
                        w_end = w_start + self.kernel_size
                        h_start = ih * self.stride
                        h_end = h_start + self.kernel_size
                        
                        input_slice = self.input[ib, :, w_start:w_end, h_start:h_end]
                        filter_W = self.W[ifilter, :, :, :]

                        output[ib,ifilter,iw,ih] = np.sum(input_slice * filter_W) + self.b[ifilter]
                        # -------------------------------------------------
        return output

    def backward(self, dv_output):
        dv_input = np.zeros(self.input.shape)
        self.dW = np.zeros(self.W.shape)
        self.db = np.zeros(self.b.shape)
        batch_size, output_channel, W, H = dv_output.shape
        for ib in range(batch_size):
            for ifilter in range(output_channel):
                for iw in range(0, W, self.stride):
                    for ih in range(0, H, self.stride):
                        # ---------- make your implementation here -------------
                        w_start = iw * self.stride
                        w_end = w_start + self.kernel_size
                        h_start = ih * self.stride
                        h_end = h_start + self.kernel_size
                        
                        input_patch = self.input[ib, :, w_start:w_end, h_start:h_end]
                        dv = dv_output[ib, ifilter, iw, ih]
                        self.dW[ifilter,:,:,:] += input_patch * dv
                        dv_input[ib,:,w_start:w_end,h_start:h_end] += self.W[ifilter, :, :, :] * dv
                        # -------------------------------------------------
        for ifilter in range(output_channel):
            # ---------- make your implementation here -------------
            self.db[ifilter, 0] = np.sum(dv_output[:, ifilter, :, :])
            # -------------------------------------------------
        return dv_input

    def extract(self):
        return {self.name+'.W':self.W, self.name+'.b':self.b}

    def feed(self, weights, bias):
        self.W = weights
        self.b = bias
