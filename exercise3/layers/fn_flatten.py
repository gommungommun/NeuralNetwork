class fn_flatten:
    def __init__(self):
        pass
    def forward(self, input):
        self.batch_size, self.input_channel, self.W, self.H = input.shape
        return input.reshape(self.batch_size, self.input_channel*self.W*self.H)

    def backward(self, dv_output):
        dv_input = dv_output.reshape(self.batch_size, self.input_channel, self.W, self.H)
        return dv_input

    def extract(self):
        return
