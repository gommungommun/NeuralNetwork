from layers import *
from layers.fn_BN import fn_batchnorm2d, fn_batchnorm1d
import numpy as np

class Net:
    def __init__(self, args):
        # Lenet with Batch Normalization
        # input: 28x28x1
        # conv1: (5x5x6)@s1p2 -> 28x28x6
        # BN -> ReLU
        # maxpool2: (2x2)@s2 -> 14x14x6
        # conv3: (5x5x16)@s1p0 -> 10x10x16
        # BN -> ReLU
        # maxpool4: (2x2)@s2 -> 5x5x16
        # conv5: (5x5x120)@s1p0 -> 1x1x120
        # BN -> ReLU
        # flatten -> 120
        # fc6: 120 -> 84
        # BN -> ReLU
        # fc7: 84 -> 10
        # softmax: 10 -> 10
        
        self.layers = []
        
        # --- Block 1 ---
        self.layers.append(fn_conv.fn_conv(input_channel=1, output_channel=6, kernel_size=5, padding=2, stride=1, name='conv1'))
        self.layers.append(fn_batchnorm2d(num_features=6, name='bn1'))
        self.layers.append(fn_relu.fn_relu())
        self.layers.append(fn_pool.fn_pool(pool_size=2, stride=2, name='maxpool2'))

        # --- Block 2 ---
        self.layers.append(fn_conv.fn_conv(input_channel=6, output_channel=16, kernel_size=5, padding=0, stride=1, name='conv3'))
        self.layers.append(fn_batchnorm2d(num_features=16, name='bn3'))
        self.layers.append(fn_relu.fn_relu())
        self.layers.append(fn_pool.fn_pool(pool_size=2, stride=2, name='maxpool4'))

        # --- Block 3 (Conv-FC) ---
        self.layers.append(fn_conv.fn_conv(input_channel=16, output_channel=120, kernel_size=5, padding=0, stride=1, name='conv5'))
        self.layers.append(fn_batchnorm2d(num_features=120, name='bn5')) 
        self.layers.append(fn_relu.fn_relu())
        
        # --- Classifier ---
        self.layers.append(fn_flatten.fn_flatten())
        
        self.layers.append(fn_linear.fn_linear(num_input=120, num_output=84, name='fc6'))
        self.layers.append(fn_batchnorm1d(num_features=84, name='bn6'))
        self.layers.append(fn_relu.fn_relu())
        
        self.layers.append(fn_linear.fn_linear(num_input=84, num_output=10, name='fc7'))
        self.layers.append(fn_softmax.fn_softmax())
        
        self.lay_num = len(self.layers)

    def train(self):
        for layer in self.layers:
            try:
                layer.train()
            except AttributeError:
                pass

    def eval(self):
        for layer in self.layers:
            try:
                layer.eval()
            except AttributeError:
                pass
