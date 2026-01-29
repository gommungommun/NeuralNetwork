from layers import *

class Net:
    def __init__(self, args):
        # Lenet
        # input: 28x28
        # conv1: (5x5x6)@s1p2 -> 28x28x6 {(28-5+2x2)/1+1}
        # maxpool2: (2x2)@s2 -> 14x14x6 {(28-2)/2+1}
        # conv3: (5x5x16)@s1p0 -> 10x10x16 {(14-5)/1+1}
        # maxpool4: (2x2)@s2 -> 5x5x16 {(10-2)/2+1}
        # conv5: (5x5x120)@s1p0 -> 1x1x120 {(5-5)/1+1}
        # fc6: 120 -> 84
        # fc7: 84 -> 10
        # softmax: 10 -> 10
        self.layers = []
        self.layers.append(
            fn_conv.fn_conv(input_channel=1, output_channel=6, kernel_size=5, padding=2, stride=1, name='conv1'))
        self.layers.append(fn_relu.fn_relu())
        self.layers.append(fn_pool.fn_pool(pool_size=2, stride=2, name='maxpool2'))
        self.layers.append(fn_conv.fn_conv(input_channel=6, output_channel=16, kernel_size=5, padding=0, stride=1, name='conv3'))
        self.layers.append(fn_relu.fn_relu())
        self.layers.append(fn_pool.fn_pool(pool_size=2, stride=2, name='maxpool4'))
        self.layers.append(fn_conv.fn_conv(input_channel=16, output_channel=120, kernel_size=5, padding=0, stride=1, name='conv5'))
        self.layers.append(fn_relu.fn_relu())
        self.layers.append(fn_flatten.fn_flatten())
        self.layers.append(fn_linear.fn_linear(num_input=120, num_output=84, name='fc6'))
        self.layers.append(fn_relu.fn_relu())
        self.layers.append(fn_linear.fn_linear(num_input=84, num_output=10, name='fc7'))
        self.layers.append(fn_softmax.fn_softmax())
        self.lay_num = len(self.layers)




