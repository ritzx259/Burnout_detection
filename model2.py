import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, callbacks # type: ignore
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

df = pd.read_csv('/Users/ritzmk/Documents/research _paper/mental_health_workplace_survey.csv')

feature_columns = [col for col in df.columns if col not in ['EmployeeID', 'BurnoutRisk']]
label_column = 'BurnoutRisk'

X = df[feature_columns]
y = df[label_column]

# Handle categorical features using one-hot encoding
X = pd.get_dummies(X, drop_first=True)
X = X.fillna(0)
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Keep labels as numpy integer arrays (needed for class_weight and fit)
y_train = y_train.astype(int).values
y_test  = y_test.astype(int).values

print("Data preprocessing complete.")
print("x_train shape:", x_train.shape)
print("y_train shape:", y_train.shape)
print("x_test shape:", x_test.shape)
print("y_test shape:", y_test.shape)

#strong regularization,larg dropout small learning rate.
model = models.Sequential([
    layers.Dense(128, activation='relu', input_shape=(x_train.shape[1],),
                 kernel_regularizer=regularizers.l2(1e-4)),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')  # Sigmoid for binary classification
])

# Lower starting learning rate
opt = tf.keras.optimizers.Adam(learning_rate=1e-4)

model.compile(optimizer=opt,
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()
#Reduce epochs & add callbacks: EarlyStopping + ReduceLROnPlateau + optional ModelCheckpoint
epochs = 5000
batch_size = 32

es = callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
rlrop = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6, min_lr=1e-6, verbose=1)
mc = callbacks.ModelCheckpoint('best_model.h5', monitor='val_loss', save_best_only=True, verbose=1)

#class weights to handle imbalance
classes = np.unique(y_train)
cw_vals = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
class_weight = {int(c): float(w) for c, w in zip(classes, cw_vals)}

history = model.fit(x_train, y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_data=(x_test, y_test),
                    class_weight=class_weight,
                    callbacks=[es, rlrop, mc],
                    verbose=1)

print("\nModel training complete.")

loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Plot training and validation accuracy & loss
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.show()

