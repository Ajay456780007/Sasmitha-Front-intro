import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from keras.layers import Input, Conv1D, MaxPool1D, Flatten, Dense
from keras.models import Model
from Sub_Functions.Evaluate import main_est_parameters


def split_clients(x_train, y_train, num_clients):

    client_data = []

    size = len(x_train) // num_clients

    for i in range(num_clients):

        start = i * size
        end = (i + 1) * size

        client_x = x_train[start:end]
        client_y = y_train[start:end]

        client_data.append((client_x, client_y))

    return client_data

def federated_average(client_weights):

    avg_weights = []

    for weights in zip(*client_weights):

        avg_weights.append(
            np.mean(weights, axis=0)
        )

    return avg_weights


def Build_local_model(input_shape, num_classes):

    inputs = Input(shape=input_shape)

    x = Conv1D(256, kernel_size=3, activation="relu", padding="same")(inputs)
    x = MaxPool1D(pool_size=2)(x)

    x = Conv1D(128, kernel_size=3, activation="relu", padding="same")(x)
    x = MaxPool1D(pool_size=2)(x)

    x = Conv1D(64, kernel_size=3, activation="relu", padding="same")(x)
    x = MaxPool1D(pool_size=2)(x)

    x = Flatten()(x)

    x = Dense(128, activation="relu")(x)
    x = Dense(64, activation="relu")(x)
    x = Dense(32, activation="relu")(x)

    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

def proposed_model(x_train,x_test,y_train,y_test):

    num_classes = len(np.unique(y_train))

    Num_clients = 5
    rounds = 3
    input_shape = x_train.shape[1:]

    global_model = Build_local_model(input_shape, num_classes)

    clients = split_clients(x_train, y_train, num_clients)

    for r in range(rounds):
        print("Round:", r + 1)
        client_weights = []

        for client_x, client_y in clients:
            local_model = Build_local_model(input_shape, num_classes)
            local_model.set_weights(global_model.get_weights())

            local_model.fit(client_x, client_y,
                            epochs=1,
                            batch_size=32,
                            verbose=0)
            client_weights.append(local_model.get_weights())

            new_weights = federated_average(client_weights)

            global_model.set_weights(new_weights)

