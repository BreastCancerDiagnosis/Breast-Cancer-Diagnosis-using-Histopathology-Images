import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121
from Evaluation import evaluation


# -------------------------------------------------
# DenseNet121 Model
# -------------------------------------------------
def DenseNet121_Model(input_shape, output_shape):

    base_model = DenseNet121(
        include_top=False,
        weights='imagenet',   # Use None if grayscale or non-natural images
        input_shape=input_shape
    )

    base_model.trainable = True   # Set False for feature extraction

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=True)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(output_shape, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    return model


# -------------------------------------------------
# Training Function
# -------------------------------------------------
def Model_DenseNet121(Train_Data, Train_Target,
                      Test_Data, Test_Target,
                      Epoch):

    input_shape = Train_Data.shape[1:]
    output_shape = Train_Target.shape[1]

    model = DenseNet121_Model(input_shape, output_shape)
    model.summary()

    model.compile(
        optimizer='Adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        Train_Data,
        Train_Target,
        batch_size=32,
        epochs=Epoch,
        verbose=1,
        validation_split=0.3
    )

    Pred = model.predict(Test_Data)
    Pred = (Pred == Pred.max(axis=1, keepdims=True)).astype(int)

    Eval = evaluation(Test_Target, Pred)

    return Eval, Pred
