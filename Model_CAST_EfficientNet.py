import tensorflow as tf
import numpy as np
from keras import Input
from keras.src.layers import LayerNormalization, MultiHeadAttention, MaxPooling2D
from keras.src.ops import Add
from tensorflow.keras.layers import *
from tensorflow.keras.models import Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.python.keras.layers.convolutional import DepthwiseConv2D, Conv2D
from tensorflow.python.keras.layers.core import Activation, Reshape
from tensorflow.python.keras.layers.merge import Multiply
from tensorflow.python.keras.layers.pooling import GlobalAveragePooling2D


# Convolution Attention Module
def ConvAttentionBlock(inputs, filters):

    # Depthwise Convolution
    x = DepthwiseConv2D(kernel_size=3, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    # Channel Attention (SE Block)
    se = GlobalAveragePooling2D()(x)
    se = Dense(filters // 8, activation='relu')(se)
    se = Dense(filters, activation='sigmoid')(se)
    se = Reshape((1, 1, filters))(se)
    x = Multiply()([x, se])

    # Spatial Attention
    spatial = Conv2D(1, kernel_size=7, padding='same', activation='sigmoid')(x)
    x = Multiply()([x, spatial])

    return x


# Swin Transformer Feature Extractor (Simplified)
def SwinFeatureExtractor(sol, input_tensor):

    # Patch Embedding
    x = Conv2D(int(sol[0]), kernel_size=4, strides=4, padding='same')(input_tensor)
    x = LayerNormalization()(x)

    # Window Attention Simulation
    x = MultiHeadAttention(num_heads=4, key_dim=24)(x, x)
    x = Add()([x, input_tensor[:, ::4, ::4, :96]])  # Residual approx

    x = Conv2D(192, kernel_size=3, padding='same', activation='relu')(x)
    x = MaxPooling2D(pool_size=2)(x)

    return x


def Model_CAST_EfficientNet(X_train, y_train, X_test, Y_test, Epoch, sol=None):
    if sol is None:
        sol = [5, 0.01, 5, 0.01]
    input_shape = (224, 224, 3)
    num_classes = y_train.shape[1]

    inputs = Input(shape=input_shape)

    # ----- Swin Transformer -----
    swin_features = SwinFeatureExtractor(sol, inputs)

    # ----- Convolution Attention -----
    attention_features = ConvAttentionBlock(swin_features, filters=192)

    # ----- Adaptive EfficientNet -----
    base_model = EfficientNetB0(
        include_top=False,
        weights=None,
        input_tensor=attention_features
    )

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.4)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer=Adam(learning_rate=sol[3]),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Training
    model.fit(
        X_train,
        y_train,
        epochs=Epoch,
        batch_size=32,
        verbose=1
    )

    # Prediction
    pred = model.predict(X_test)

    from Evaluation import evaluation
    Eval = evaluation(pred, Y_test)

    return Eval, pred
