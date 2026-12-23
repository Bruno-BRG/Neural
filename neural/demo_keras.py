"""Demonstração em Keras com TensorFlow, com `model.fit` comum."""

import keras
from keras import layers as L

import neural
from neural import demo_data


@keras.saving.register_keras_serializable()
class Residual(L.Layer):
    def __init__(self, channels, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = L.Conv2D(channels, 3, padding="same", name="conv1")
        self.norm = L.BatchNormalization(name="norm")
        self.relu = L.ReLU(name="relu")
        self.conv2 = L.Conv2D(channels, 3, padding="same", name="conv2")

    def call(self, x, training=None):
        y = self.relu(self.norm(self.conv1(x), training=training))
        return keras.ops.relu(x + self.conv2(y))


@keras.saving.register_keras_serializable()
class PatchTransformer(keras.Model):
    """Transformer pequeno: divide a imagem em 16 blocos de 7×7."""

    def __init__(self, dim=48, heads=4, **kwargs):
        super().__init__(**kwargs)
        self.patches = L.Conv2D(dim, 7, strides=7, name="patches")
        self.flat = L.Reshape((16, dim), name="tokens")
        self.position = self.add_weight(shape=(1, 16, dim), name="position",
                                        initializer=keras.initializers.RandomNormal(stddev=0.02))
        self.norm1 = L.LayerNormalization(name="norm1")
        self.attention = L.MultiHeadAttention(heads, dim // heads, name="attention")
        self.norm2 = L.LayerNormalization(name="norm2")
        self.up = L.Dense(dim * 2, activation="gelu", name="mlp_up")
        self.down = L.Dense(dim, name="mlp_down")
        self.head = L.Dense(10, name="head")

    def call(self, x):
        x = self.flat(self.patches(x)) + self.position
        y = self.norm1(x)
        x = x + self.attention(y, y, return_attention_scores=True)[0]
        x = x + self.down(self.up(self.norm2(x)))
        return self.head(keras.ops.mean(x, axis=1))


def build(name):
    if name == "transformer":
        return PatchTransformer()
    head = L.Dense(10, name="head")
    body = {
        "mlp": lambda: [L.Flatten(name="flatten"), L.Dense(128, activation="relu", name="dense1"),
                        L.Dense(64, activation="relu", name="dense2")],
        "resnet": lambda: [L.Conv2D(16, 3, padding="same", activation="relu", name="conv"),
                           L.MaxPooling2D(name="pool1"), Residual(16, name="block"),
                           L.MaxPooling2D(name="pool2"), L.Flatten(name="flatten")],
        "lstm": lambda: [L.Reshape((28, 28), name="rows"), L.LSTM(48, name="lstm")],
        "cnn": lambda: [L.Conv2D(8, 3, padding="same", activation="relu", name="conv1"),
                        L.MaxPooling2D(name="pool1"),
                        L.Conv2D(16, 3, padding="same", activation="relu", name="conv2"),
                        L.MaxPooling2D(name="pool2"), L.Flatten(name="flatten"),
                        L.Dense(64, activation="relu", name="dense"), L.Dropout(0.2, name="dropout")],
    }[name]()
    return keras.Sequential([keras.Input((28, 28, 1)), *body, head], name=name)


def main(args):
    keras.utils.set_random_seed(0)
    x, y, xt, yt = demo_data.load(args.data)
    x, xt = x[..., None], xt[..., None]
    model = build(args.model)
    model.compile(keras.optimizers.Adam(args.lr),
                  keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])

    w = neural.watch(model, title=f"{args.model} · Keras", labels=range(10),
                     port=args.port, open_browser=not args.no_browser)
    w.playground(image_shape=(28, 28, 1), samples=list(zip(xt, yt)),
                 preprocess=lambda drawing: demo_data.center(drawing[..., 0])[..., None])
    w.store.set(delay=args.delay)
    try:
        with w:
            model.fit(x, y, batch_size=args.batch, epochs=args.epochs,
                      validation_data=(xt, yt), verbose=0)
    except KeyboardInterrupt:
        print("Treino interrompido.")
    w.wait()
