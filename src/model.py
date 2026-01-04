from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

def build_lstm(seq_len, n_features, out_dim, hidden_size, dropout, lr):
    model = Sequential([
        LSTM(hidden_size, input_shape=(seq_len, n_features)),
        Dropout(dropout),
        Dense(hidden_size, activation="relu"),
        Dense(out_dim)
    ])
    model.compile(optimizer=Adam(learning_rate=lr), loss="mse")
    return model
