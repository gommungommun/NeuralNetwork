class fn_relu:
    def __init__(self):
        pass
    def forward(self, input):
        self.input = input
        ret = input.copy()
        ret[ret < 0] = 0
        return ret

    def backward(self, dv_output):
        dv_input = dv_output.copy()
        dv_input[self.input < 0] = 0
        return dv_input

    def extract(self):
        return