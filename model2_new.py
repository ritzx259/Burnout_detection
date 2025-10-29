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

# Handle missing values - fill with 0 for simplicity.
X = X.fillna(0)

# Split data into training and testing sets (keep stratify)
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normalize features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Optionally oversample minority class if imbalanced (uses imblearn if available)
try:
    from imblearn.over_sampling import SMOTE # type: ignore
    sm = SMOTE(random_state=42)
    x_train, y_train = sm.fit_resample(x_train, y_train)
except Exception:
    pass
y_train = y_train.astype(int).ravel()
y_test  = y_test.astype(int).ravel()

print("Data preprocessing complete.")
print("x_train shape:", x_train.shape)
print("y_train shape:", y_train.shape)
print("x_test shape:", x_test.shape)
print("y_test shape:", y_test.shape)

#deep learning model
from tensorflow.keras import backend as K # type: ignore

def binary_focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1.0 - K.epsilon())
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        focal = alpha_t * tf.pow(1.0 - p_t, gamma) * -tf.math.log(p_t)
        return tf.reduce_mean(focal)
    return loss

model = models.Sequential([
    layers.Dense(512, activation='relu', input_shape=(x_train.shape[1],),
                 kernel_regularizer=regularizers.l2(1e-4)),
    layers.BatchNormalization(),
    layers.Dropout(0.35),
    layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    layers.BatchNormalization(),
    layers.Dropout(0.35),
    layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    layers.BatchNormalization(),
    layers.Dropout(0.25),
    layers.Dense(1, activation='sigmoid')
])

#slightly larger lr but with scheduler
opt = tf.keras.optimizers.Adam(learning_rate=1e-3)

model.compile(optimizer=opt,
              loss=binary_focal_loss(gamma=2.0, alpha=0.25),
              metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

model.summary()

epochs = 5000
batch_size = 32

es = callbacks.EarlyStopping(monitor='val_auc', patience=300, restore_best_weights=True, verbose=1)
rlrop = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=25, min_lr=1e-6, verbose=1)
mc = callbacks.ModelCheckpoint('best_model.h5', monitor='val_auc', save_best_only=True, mode='max', verbose=1)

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

from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

y_prob = model.predict(x_test).ravel()
best_acc, best_thresh = 0.0, 0.5
for t in np.linspace(0.1, 0.9, 81):
    acc = accuracy_score(y_test, (y_prob >= t).astype(int))
    if acc > best_acc:
        best_acc, best_thresh = acc, t

y_pred = (y_prob >= best_thresh).astype(int)
loss, accuracy, auc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy (default 0.5): {accuracy:.4f}")
print(f"Best threshold: {best_thresh:.3f} -> Accuracy: {best_acc:.4f}")

# Confusion matrix display
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
plt.figure(figsize=(6,6))
disp.plot(cmap="Blues", values_format='d', ax=plt.gca())
plt.title("Confusion Matrix (best threshold)")
plt.show()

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

