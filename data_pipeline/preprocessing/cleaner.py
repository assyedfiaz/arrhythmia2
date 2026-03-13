import numpy as np
from scipy.stats import zscore

class SignalCleaner:
    @staticmethod
    def z_score_normalization(data):
        return zscore(data, axis=0)
