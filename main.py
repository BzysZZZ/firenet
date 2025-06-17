import numpy as np

if __name__ == '__main__':
    data = np.load('dataset_stats.npz')
    print(data['mean'])
    print(data['std'])
