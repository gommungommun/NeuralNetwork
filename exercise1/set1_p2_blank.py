# %%
import numpy as np
from numpy.linalg import svd, norm
import matplotlib.pyplot as plt
from PIL import Image

# read the image and convert it to greyscale
X =  np.array(Image.open('./data/harvey-saturday-goes7am.jpg').convert('L'))

# umcomment this block to check whether we read the image correctly
plt.imshow(X)
plt.show()

# perform SVD
U, s, V  = svd(X, full_matrices=False)
S = np.diag(s)
# %%
# reconstruct the image with k={2,10,40} singular vectors
for i in [2,10,40]:
    # ---------- make your implementation here ------------
    m, n = X.shape
    U_i, S_i, V_i = U[:,:i], S[:i, :i], V[:i, :]
    X_compressed = np.dot(U_i, np.dot(S_i, V_i))
    Used_numbers = i * (m + n + 1)
    # ---------- make your implementation here -------------
    plt.imshow(X_compressed)
    plt.show()
    print("img shape: {}, {}".format(m, n))
    print("Relative error is: {:.4f}".format(norm(X-X_compressed)/norm(X)))
    print("Used numbers: {}".format(Used_numbers))
# %%
