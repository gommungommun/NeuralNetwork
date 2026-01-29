from load_MNIST_data import *
import pickle
from model_BN import Net
from layers.loss_cross_entropy import cross_entropy
import time
from random import shuffle
import numpy as np


class Trainer:
    def __init__(self, args):
        self.args = args
        self.batch_size = args.batch_size
        self.batch_size_test = args.batch_size_test
        self.model = Net(args)
        self.training_data, self.training_label, self.test_data, self.test_label = mnist()
        self.lr = args.lr

    def train(self, epoch):
        self.model.train()
        total_acc = 0.
        avg_loss = 0.
        losses = 0.
        start_epoch = time.perf_counter()
        ind_list = [i for i in range(self.training_data.shape[0])]
        shuffle(ind_list)
        ind_list = ind_list[:int(self.args.num_samples_per_epoch)]
        self.training_data_shuffled = self.training_data[ind_list,:,:,:]
        self.training_label_shuffled = self.training_label[ind_list,:]
        
        for batch_idx in range(0, self.training_data_shuffled.shape[0], self.batch_size):
            # batch input
            if batch_idx + self.batch_size < self.training_data_shuffled.shape[0]:
                x = self.training_data_shuffled[batch_idx:batch_idx + self.batch_size]
                y = self.training_label_shuffled[batch_idx:batch_idx + self.batch_size]
            else:
                x = self.training_data_shuffled[batch_idx:self.training_data_shuffled.shape[0]]
                y = self.training_label_shuffled[batch_idx:self.training_data_shuffled.shape[0]]

            # forward pass
            for l in range(self.model.lay_num):
                output = self.model.layers[l].forward(x)
                x = output
            loss = cross_entropy(output, y)
            
            for ib in range(x.shape[0]):
                if np.argmax(output[ib,:]) == np.argmax(y[ib,:]):
                    total_acc += 1

            # backward pass
            dv_output = output - y
            for l in range(self.model.lay_num - 1, -1, -1):
                dv_input = self.model.layers[l].backward(dv_output)
                dv_output = dv_input

            self.update_weights()
            
            # avg_loss = 0.99*avg_loss + 0.01*loss  
            avg_loss = 0.99*avg_loss + 0.01*np.mean(loss)      
            losses += np.sum(loss)
            if batch_idx % self.args.log_interval == 0:
                print('Epoch: {0:d}/{1:d} | Iter:{2:d}/{3:d} | Avg Loss: {4:.4f} | Accurate samples: {5:d}/{6:d}'.format(epoch, self.args.epochs, batch_idx+self.batch_size, self.training_data_shuffled.shape[0], avg_loss, int(total_acc), batch_idx+self.batch_size))
                
        total_acc /= self.training_data_shuffled.shape[0]
        losses /= self.training_data_shuffled.shape[0]

        return losses, total_acc, time.perf_counter() - start_epoch

    def test(self, epoch):
        self.model.eval() 
        
        total_acc = 0.
        losses = 0.
        start_epoch = time.perf_counter()
        for batch_idx in range(0, self.test_data.shape[0], self.batch_size_test):
            # batch input
            if batch_idx + self.batch_size_test < self.test_data.shape[0]:
                x = self.test_data[batch_idx:batch_idx + self.batch_size_test]
                y = self.test_label[batch_idx:batch_idx + self.batch_size_test]
            else:
                x = self.test_data[batch_idx:self.test_data.shape[0]]
                y = self.test_label[batch_idx:self.test_label.shape[0]]

            # forward pass
            for l in range(self.model.lay_num):
                output = self.model.layers[l].forward(x)
                x = output
            loss = cross_entropy(output, y)
            for ib in range(x.shape[0]):
                if np.argmax(output[ib, :]) == np.argmax(y[ib, :]):
                    total_acc += 1
            losses += np.sum(loss)

        total_acc /= self.test_data.shape[0]
        losses /= self.test_data.shape[0]

        return losses, total_acc, time.perf_counter() - start_epoch

    def update_weights(self):
        # ---------- make your implementation here -------------
        for l in range(self.model.lay_num):
            layer = self.model.layers[l]
            
            try:
                layer.W -= self.lr * layer.dW
            except AttributeError:
                pass
            
            try:
                layer.b -= self.lr * layer.db
            except AttributeError:
                pass

            try:
                layer.gamma -= self.lr * layer.dgamma
            except AttributeError:
                pass
            
            try:
                layer.beta -= self.lr * layer.dbeta
            except AttributeError:
                pass
        # -------------------------------------------------
        return

    def save_model(self, epoch):
        obj = []
        for i in range(self.model.lay_num):
            cache = self.model.layers[i].extract() 
            obj.append(cache)
        with open('weights_best.pkl', 'wb') as handle:
            pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)