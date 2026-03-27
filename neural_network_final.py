import numpy as np


class MLMatrix(np.matrix):
    """
    Small wrapper around np.matrix so your project can use MLMatrix
    as a named type. Behaves like np.matrix.
    """
    def __new__(cls, data=None, dtype=float, copy=False):
        if data is None:
            data = [[]]
        obj = np.matrix(data, dtype=dtype, copy=copy).view(cls)
        return obj

    def row(self):
        if self.shape[0] == 1:
            return self
        if self.shape[1] == 1:
            return self.T
        return self

    def col(self):
        if self.shape[1] == 1:
            return self
        if self.shape[0] == 1:
            return self.T
        return self


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_deriv(a):
    return a * (1.0 - a)


def relu(x):
    return np.maximum(0.0, x)


def relu_deriv(z):
    return (z > 0).astype(float)


def binary_cross_entropy(y_true, y_pred, sample_weights=None, eps=1e-12):
    y_true = y_true.reshape(-1, 1)
    y_pred = np.clip(y_pred.reshape(-1, 1), eps, 1 - eps)

    loss = -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    if sample_weights is not None:
        sample_weights = sample_weights.reshape(-1, 1)
        loss = loss * sample_weights

    return np.mean(loss)


def train_val_split_stratified(X, y, val_size=0.15, random_state=42):
    """
    Small internal stratified split without sklearn dependency.
    """
    rng = np.random.RandomState(random_state)

    y = np.asarray(y)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]

    rng.shuffle(idx0)
    rng.shuffle(idx1)

    n0_val = max(1, int(len(idx0) * val_size))
    n1_val = max(1, int(len(idx1) * val_size))

    val_idx = np.concatenate([idx0[:n0_val], idx1[:n1_val]])
    train_idx = np.concatenate([idx0[n0_val:], idx1[n1_val:]])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


class MLLayer:
    def __init__(self, n_in, n_out, activation="relu"):
        self.n_in = n_in
        self.n_out = n_out
        self.activation = activation

        if activation == "relu":
            scale = np.sqrt(2.0 / n_in)   # He init
        else:
            scale = np.sqrt(1.0 / n_in)   # Xavier-like init

        self.matrix = np.random.randn(n_in, n_out) * scale
        self.bias = np.zeros((1, n_out))

        self.last_input = None
        self.last_z = None
        self.last_output = None

        self.matrix_loss = None
        self.bias_loss = None

    def activate(self, z):
        if self.activation == "relu":
            return relu(z)
        elif self.activation == "sigmoid":
            return sigmoid(z)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

    def activation_derivative(self, z, a):
        if self.activation == "relu":
            return relu_deriv(z)
        elif self.activation == "sigmoid":
            return sigmoid_deriv(a)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

    def run(self, data):
        z = np.dot(data, self.matrix) + self.bias
        return self.activate(z)

    def forward(self, data):
        self.last_input = data
        self.last_z = np.dot(data, self.matrix) + self.bias
        self.last_output = self.activate(self.last_z)
        return self.last_output

    def step(self, learning_rate, l2_lambda=0.0):
        if self.matrix_loss is None or self.bias_loss is None:
            return

        # L2 regularization on weights only
        self.matrix -= learning_rate * (self.matrix_loss + l2_lambda * self.matrix)
        self.bias -= learning_rate * self.bias_loss


class Perceptron:
    def __init__(self, layers):
        self.layers = layers
        self.loss_history_ = []
        self.val_loss_history_ = []

    def run(self, data):
        x = data
        for layer in self.layers:
            x = layer.run(x)
        return x

    def forward(self, data):
        x = data
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def back_propagation(self, y, y_hat, sample_weights=None):
        y = y.reshape(-1, 1)
        y_hat = y_hat.reshape(-1, 1)

        if sample_weights is None:
            w = np.ones_like(y_hat)
        else:
            w = sample_weights.reshape(-1, 1)

        # BCE + sigmoid output gradient
        delta = (y_hat - y) * w

        output_layer = self.layers[-1]
        batch_size = output_layer.last_input.shape[0]
        output_layer.matrix_loss = np.dot(output_layer.last_input.T, delta) / batch_size
        output_layer.bias_loss = np.mean(delta, axis=0, keepdims=True)

        delta_prev = delta

        for i in range(len(self.layers) - 2, -1, -1):
            current_layer = self.layers[i]
            next_layer = self.layers[i + 1]

            delta_prev = np.dot(delta_prev, next_layer.matrix.T) * current_layer.activation_derivative(
                current_layer.last_z,
                current_layer.last_output
            )

            batch_size = current_layer.last_input.shape[0]
            current_layer.matrix_loss = np.dot(current_layer.last_input.T, delta_prev) / batch_size
            current_layer.bias_loss = np.mean(delta_prev, axis=0, keepdims=True)

    def fit(
        self,
        x,
        y,
        epochs=300,
        learning_rate=0.001,
        batch_size=32,
        sample_weights=None,
        random_state=42,
        l2_lambda=1e-4,
        early_stopping=True,
        patience=20,
        validation_data=None,
        validation_sample_weights=None
    ):
        np.random.seed(random_state)
        n = len(x)

        self.loss_history_ = []
        self.val_loss_history_ = []

        best_val_loss = np.inf
        best_weights = None
        wait = 0

        for epoch in range(epochs):
            indices = np.arange(n)
            np.random.shuffle(indices)

            x_shuffled = x[indices]
            y_shuffled = y[indices]

            if sample_weights is not None:
                w_shuffled = sample_weights[indices]
            else:
                w_shuffled = None

            for start in range(0, n, batch_size):
                end = start + batch_size
                xb = x_shuffled[start:end]
                yb = y_shuffled[start:end]

                wb = w_shuffled[start:end] if w_shuffled is not None else None

                y_hat = self.forward(xb)
                self.back_propagation(yb, y_hat, sample_weights=wb)

                for layer in self.layers:
                    layer.step(learning_rate, l2_lambda=l2_lambda)

            # training loss
            y_train_pred = self.run(x)
            train_loss = binary_cross_entropy(
                y.reshape(-1, 1),
                y_train_pred.reshape(-1, 1),
                sample_weights=sample_weights
            )
            self.loss_history_.append(train_loss)

            # validation loss
            if validation_data is not None:
                X_val, y_val = validation_data
                y_val_pred = self.run(X_val)

                val_loss = binary_cross_entropy(
                    y_val.reshape(-1, 1),
                    y_val_pred.reshape(-1, 1),
                    sample_weights=validation_sample_weights
                )
                self.val_loss_history_.append(val_loss)

                if early_stopping:
                    if val_loss < best_val_loss - 1e-6:
                        best_val_loss = val_loss
                        wait = 0
                        best_weights = [
                            (layer.matrix.copy(), layer.bias.copy())
                            for layer in self.layers
                        ]
                    else:
                        wait += 1
                        if wait >= patience:
                            break

        # restore best weights
        if best_weights is not None:
            for layer, (best_w, best_b) in zip(self.layers, best_weights):
                layer.matrix = best_w
                layer.bias = best_b

    def predict_proba(self, x):
        return self.run(x)

    def predict(self, x, threshold=0.5):
        probs = self.predict_proba(x).ravel()
        return (probs >= threshold).astype(int)


class StrokeNN:
    """
    sklearn-style wrapper for the custom neural network
    """
    def __init__(
        self,
        learning_rate=0.001,
        epochs=300,
        batch_size=32,
        class_weight="balanced",
        random_state=42,
        hidden_units=(16, 8),
        l2_lambda=1e-4,
        early_stopping=True,
        patience=20,
        val_size=0.15
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.class_weight = class_weight
        self.random_state = random_state
        self.hidden_units = hidden_units
        self.l2_lambda = l2_lambda
        self.early_stopping = early_stopping
        self.patience = patience
        self.val_size = val_size

        self.model = None
        self.loss_history_ = None
        self.val_loss_history_ = None

    def _build_model(self, n_features):
        np.random.seed(self.random_state)

        h1, h2 = self.hidden_units

        layers = [
            MLLayer(n_features, h1, activation="relu"),
            MLLayer(h1, h2, activation="relu"),
            MLLayer(h2, 1, activation="sigmoid")
        ]
        return Perceptron(layers)

    def _make_sample_weights(self, y):
        if self.class_weight != "balanced":
            return None

        n = len(y)
        n_pos = max((y == 1).sum(), 1)
        n_neg = max((y == 0).sum(), 1)

        class_weights = {
            0: n / (2 * n_neg),
            1: n / (2 * n_pos)
        }

        return np.array([class_weights[int(label)] for label in y], dtype=float)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        self.model = self._build_model(X.shape[1])

        X_train, X_val, y_train, y_val = train_val_split_stratified(
            X, y,
            val_size=self.val_size,
            random_state=self.random_state
        )

        train_weights = self._make_sample_weights(y_train)
        val_weights = self._make_sample_weights(y_val)

        self.model.fit(
            X_train,
            y_train,
            epochs=self.epochs,
            learning_rate=self.learning_rate,
            batch_size=self.batch_size,
            sample_weights=train_weights,
            random_state=self.random_state,
            l2_lambda=self.l2_lambda,
            early_stopping=self.early_stopping,
            patience=self.patience,
            validation_data=(X_val, y_val),
            validation_sample_weights=val_weights
        )

        self.loss_history_ = self.model.loss_history_
        self.val_loss_history_ = self.model.val_loss_history_
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        probs = self.model.predict_proba(X).ravel()
        return np.vstack([1 - probs, probs]).T

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        probs = self.model.predict_proba(X).ravel()
        return (probs >= 0.5).astype(int)