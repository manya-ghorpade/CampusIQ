from ml.train_model import train, predict
class PredictionAgent:
    def train(self, data=None, **kwargs): return train(data, **kwargs)
    def predict(self, features, **kwargs): return predict(features, **kwargs)
