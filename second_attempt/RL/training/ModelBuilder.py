from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten , Dense
from tensorflow.keras.optimizers import Adam


def build_model (state, actions):
    model = Sequential()
    model.add(Flatten(input_shape=(1, state)))
    model.add(Dense(24, activation='relu'))
    model.add(Dense(24, activation='relu'))
    model.add(Dense(actions, activation='linear'))
    return model



if __name__ == "__main__":
    model = build_model(3,3)
    model.summary()
    