
import numpy as np
g=np.load('gen_chunks.npy'); np.save('gen_train_chunks.npy', g[:5500]); np.save('gen_val_chunks.npy', g[5500:]); print(g.shape)
