import numpy as np

def cross_entropy(inputs, labels):
    batch_size = labels.shape[0]
    p = np.sum(labels*inputs, axis=1)
    loss = -np.log(p)
    return loss