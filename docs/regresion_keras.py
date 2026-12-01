"""Regresión con Keras 3. Ejecutar junto a viviendas.csv."""
from pathlib import Path

import keras
import numpy as np

# 1. Leer los datos y separar entradas del precio en millones de CRC.
keras.utils.set_random_seed(42)
csv_path = Path(__file__).with_name("viviendas.csv")
data = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype="float32")
data = np.random.default_rng(42).permutation(data)
train, val, test = np.split(data, [int(.70 * len(data)), int(.85 * len(data))])
x_train, y_train = train[:, :4], train[:, 4:5]
x_val, y_val = val[:, :4], val[:, 4:5]
x_test, y_test = test[:, :4], test[:, 4:5]

# 2. Ajustar la escala exclusivamente con el conjunto de entrenamiento.
scale = keras.layers.Normalization(axis=-1)
scale.adapt(x_train)

# 3. Definir dos capas ocultas ReLU y una salida lineal.
model = keras.Sequential([
    keras.Input(shape=(4,)),
    scale,
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1, activation="linear"),
])
model.summary()

# 4. Optimizar MSE y registrar métricas en millones de CRC.
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=.003),
    loss="mse",
    metrics=[
        keras.metrics.MeanAbsoluteError(name="mae"),
        keras.metrics.RootMeanSquaredError(name="rmse"),
    ],
)

# 5. Entrenar y recuperar los pesos de menor pérdida de validación.
history = model.fit(
    x_train, y_train, validation_data=(x_val, y_val),
    epochs=150, batch_size=32, verbose=0,
    callbacks=[keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=15, restore_best_weights=True,
    )],
)
print("Épocas ejecutadas:", len(history.history["loss"]))

# 6. Evaluar una vez en prueba y comparar con una constante (media de entrenamiento).
scores = model.evaluate(x_test, y_test, verbose=0, return_dict=True)
baseline_error = float(y_train.mean()) - y_test
print(f"Red · MAE: {scores['mae']:.2f} · RMSE: {scores['rmse']:.2f} millones CRC")
print(f"Base · MAE: {np.abs(baseline_error).mean():.2f} · "
      f"RMSE: {np.sqrt(np.square(baseline_error).mean()):.2f} millones CRC")

# 7. Predecir una vivienda nueva. Orden: área, habitaciones, edad, distancia.
home = np.array([[120, 3, 10, 8]], dtype="float32")
price = model.predict(home, verbose=0)[0, 0]
print(f"Precio estimado: {price:.2f} millones CRC")
