import numpy as np

class NoiseInjector:
    def __init__(self, noise_type="gaussian", level=0.05):
        self.noise_type = noise_type
        self.level = level

    def inject(self, data):
        if self.noise_type == "gaussian":
            noise = np.random.normal(0, self.level, data.shape)
            return data + noise
        elif self.noise_type == "laplacian":
            noise = np.random.laplace(0, self.level, data.shape)
            return data + noise
        return data
