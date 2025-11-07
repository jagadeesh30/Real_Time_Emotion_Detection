import tensorflow as tf
from tensorflow.keras import layers, models

EMO_CLASSES = ['angry','disgust','fear','happy','sad','surprise','neutral']

def build_mask_model(input_shape=(128,128,3)):
    base = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights=None)
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(128, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(base.input, out)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_emotion_model(input_shape=(64,64,3), num_classes=7):
    base = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights=None)
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(128, activation='relu')(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(base.input, out)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
