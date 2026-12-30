import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from Evaluation import evaluation


# Patch Embedding Layer
class PatchEmbedding(layers.Layer):
    def __init__(self, patch_size, embed_dim):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.projection = layers.Dense(embed_dim)

    def call(self, feature_map):
        batch_size = tf.shape(feature_map)[0]
        patches = tf.image.extract_patches(
            images=feature_map,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding='VALID'
        )
        patch_dim = patches.shape[-1]
        patches = tf.reshape(patches, [batch_size, -1, patch_dim])
        return self.projection(patches)


# Transformer Encoder Block
def Transformer_Block(x, embed_dim, num_heads, ff_dim, dropout=0.1):

    # Multi-Head Self Attention
    attention = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embed_dim
    )(x, x)

    attention = layers.Dropout(dropout)(attention)
    x = layers.LayerNormalization(epsilon=1e-6)(x + attention)

    # Feed Forward Network
    ffn = layers.Dense(ff_dim, activation='relu')(x)
    ffn = layers.Dense(embed_dim)(ffn)
    ffn = layers.Dropout(dropout)(ffn)

    x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)
    return x


# CNN + Vision Transformer Model
def CNN_ViT(input_shape, output_shape):

    inputs = layers.Input(shape=input_shape)

    # ---------------- CNN Backbone ----------------
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)

    # ---------------- Patch Embedding --------------
    x = PatchEmbedding(patch_size=2, embed_dim=128)(x)

    # ---------------- Transformer Encoder ----------
    for _ in range(4):
        x = Transformer_Block(x,
                              embed_dim=128,
                              num_heads=4,
                              ff_dim=256)

    # ---------------- Classification Head ----------
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(output_shape, activation='softmax')(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    return model

def Model_CNN_ViT(Train_Data, Train_Target,
                  Test_Data, Test_Target,
                  Epoch):

    input_shape = Train_Data.shape[1:]
    output_shape = Train_Target.shape[1]

    model = CNN_ViT(input_shape, output_shape)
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

    # Prediction
    Pred = model.predict(Test_Data)
    Pred = (Pred == Pred.max(axis=1, keepdims=True)).astype(int)

    # Evaluation
    Eval = evaluation(Test_Target, Pred)

    return Eval, Pred
