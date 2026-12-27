import json
import os

import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
np = pytest.importorskip("numpy")
tf = pytest.importorskip("tensorflow")
keras = pytest.importorskip("keras")

import neural  # noqa: E402
from tests.helpers import last, start, web_of  # noqa: E402,F401

L = keras.layers
X, Y = np.random.default_rng(0).normal(size=(64, 12, 12, 1)).astype("float32"), np.arange(64) % 3


def cnn(**kw):
    return keras.Sequential([
        keras.Input((12, 12, 1)), L.Conv2D(4, 3, activation="relu"), L.MaxPooling2D(),
        L.Flatten(), L.Dropout(0.2), L.Dense(3, name="head", **kw)])


def compiled(model):
    model.compile("adam", keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    return model


def frames(w):
    return [json.loads(f[0]) for f in w.store.frames.values()]


def test_fit_captures_everything(start):  # noqa: F811
    model = cnn()
    w = start(model)
    compiled(model).fit(X, Y, batch_size=16, epochs=2, validation_data=(X, Y), verbose=0)
    assert w.step == 8
    train = [f for f in frames(w) if f["mode"] == "train"]
    assert [f["step"] for f in train] == list(range(1, 9))
    frame = train[-1]
    assert set(frame["phases"]) == {"data", "forward", "loss", "backward", "optimizer"}
    assert all(v >= 0 for v in frame["phases"].values())
    graph = json.loads(w.store.graphs[frame["graph"]])
    assert graph["total"] == model.count_params()
    for n in graph["nodes"]:
        assert n["kind"] == "input" or n["inputs"], n["id"]
        if n["size"]:
            node = frame["nodes"][n["id"]]
            assert node["pgrad"] > 0 and node["update"] > 0 and node["grad"]["rms"] > 0
    assert any(f["mode"] == "infer" for f in frames(w))
    names = {m[2] for m in w.store.metrics}
    assert {"loss", "accuracy", "val_loss", "val_accuracy"} <= names
    assert [m[1] for m in w.store.metrics if m[2] == "val_loss"] == [4, 8]


@pytest.mark.parametrize("steps", [1, 3])
def test_capture_keeps_the_same_training(start, steps):  # noqa: F811
    def run(fps):
        keras.utils.set_random_seed(3)
        model = cnn()
        if fps:
            w = start(model, max_fps=fps)
        model.compile("sgd", keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                      steps_per_execution=steps)
        loss = model.fit(X, Y, batch_size=16, epochs=2, verbose=0).history["loss"]
        if fps:
            assert w.step == 8
        return loss, model.get_weights()

    (loss, plain), (watched_loss, watched), = run(0), run(1e9)
    assert loss == pytest.approx(watched_loss, rel=1e-4)
    for a, b in zip(plain, watched):
        np.testing.assert_allclose(a, b, atol=2e-6)


def test_values_match_keras(start):  # noqa: F811
    model = keras.Sequential([keras.Input((4,)), L.Dense(3, activation="tanh", name="d"), L.Dense(2)])
    optimizer = keras.optimizers.SGD(0.1)
    w = start(model, optimizer)
    x, y = tf.random.normal((8, 4)), tf.constant([0, 1] * 4)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    before = model.layers[0].get_weights()
    with tf.GradientTape() as tape:
        loss = loss_fn(y, model(x, training=True))
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    w.log(loss=loss)
    assert w.step == 1
    node = last(w)[0]["nodes"]["d"]
    norm = np.sqrt(sum(np.square(g).sum() for g in grads[:2]))
    size = np.sqrt(sum(np.square(b).sum() for b in before))
    assert node["pgrad"] == pytest.approx(norm, rel=1e-4)
    assert node["update"] == pytest.approx(0.1 * norm / size, rel=1e-3)
    assert node["act"]["mean"] == pytest.approx(
        np.tanh(x.numpy() @ before[0] + before[1]).mean(), abs=1e-6)


def test_signals_explain_the_output(start):  # noqa: F811
    model = cnn()
    w = start(model)
    out = model(X[:1], training=False).numpy()
    cols, links = web_of(w)
    link = links["conv2d" if "conv2d" in cols else next(c for c in cols if "conv" in c), "head"]
    assert link["grouped"]
    bias = model.get_layer("head").get_weights()[1]
    for unit in range(3):  # flatten com canais por último
        total = sum(s for s, b in zip(link["s"], link["b"]) if b == unit)
        assert total + bias[unit] == pytest.approx(out[0, unit], abs=2e-3)


@pytest.mark.parametrize("layer", [
    L.Conv2DTranspose(3, 2, strides=2), L.Conv2D(4, 1, groups=2),
    L.DepthwiseConv2D(1, depth_multiplier=2), L.SeparableConv2D(5, 1, depth_multiplier=3)])
def test_convolution_signals_are_exact(start, layer):  # noqa: F811
    model = keras.Sequential([keras.Input((6, 6, 2)), layer])
    for v in model.trainable_variables:
        v.assign(np.random.default_rng(1).normal(size=v.shape))
    w = start(model)
    out = model(np.random.default_rng(2).normal(size=(1, 6, 6, 2)).astype("float32")).numpy()
    link = next(iter(web_of(w)[1].values()))
    assert link["kind"] == "conv"
    for unit in range(out.shape[-1]):
        total = sum(s for s, b in zip(link["s"], link["b"]) if b == unit)
        assert total + float(np.asarray(layer.bias)[unit]) == pytest.approx(
            out[0, ..., unit].mean(), abs=2e-3)


class Residual(L.Layer):
    def __init__(self):
        super().__init__(name="block")
        self.a, self.b = L.Conv2D(4, 3, padding="same", name="a"), L.Conv2D(4, 3, padding="same", name="b")

    def call(self, x):
        return tf.nn.relu(x + self.b(tf.nn.relu(self.a(x))))


class GCN(keras.Model):
    """Rede de grafos com pesos próprios."""

    def __init__(self):
        super().__init__()
        self.w1 = self.add_weight(shape=(5, 7), name="w1")
        self.w2 = self.add_weight(shape=(7, 2), name="w2")

    def call(self, inputs):
        x, adj = inputs
        return adj @ (tf.nn.relu(adj @ (x @ self.w1)) @ self.w2)


def functional(inputs, build):
    return keras.Model(inputs, build(inputs))


def unet(i):
    a = L.Conv2D(4, 3, padding="same", activation="relu", name="a")(i)
    b = L.Conv2D(8, 3, 2, padding="same", name="b")(a)
    up = L.Conv2DTranspose(4, 2, 2, name="up")(b)
    return L.Conv2D(1, 1)(L.Concatenate(name="cat")([a, up]))


def text(cell):
    return lambda: functional(keras.Input((9,), dtype="int32"), lambda i: L.Dense(3, name="head")(
        cell()(L.Embedding(50, 6, name="emb")(i))))


def transformer(i):
    y = L.LayerNormalization()(i)
    x = i + L.MultiHeadAttention(2, 4, name="mha")(y, y)
    return L.Dense(3, name="head")(L.GlobalAveragePooling1D()(x))


ZOO = {
    "residual": (lambda: keras.Sequential([keras.Input((8, 8, 1)), L.Conv2D(4, 3, name="in"), Residual()]),
                 (2, 8, 8, 1), {("in", "block/add"): "identity", ("block/b", "block/add"): "identity"}),
    "unet": (lambda: functional(keras.Input((8, 8, 1)), unet), (2, 8, 8, 1),
             {("a", "cat"): "identity", ("up", "cat"): "identity", ("b", "up"): "conv"}),
    "lstm": (text(lambda: L.LSTM(5, name="rnn")), "ids",
             {("input", "emb"): "embedding", ("emb", "rnn"): "gate", ("rnn", "head"): "weight"}),
    "bigru": (text(lambda: L.Bidirectional(L.GRU(5), name="rnn")), "ids", {("emb", "rnn"): "gate"}),
    "simple_rnn": (text(lambda: L.SimpleRNN(5, name="rnn")), "ids", {("emb", "rnn"): "weight"}),
    "transformer": (lambda: functional(keras.Input((5, 8)), transformer), (2, 5, 8),
                    {("input", "mha"): "value", ("mha", "add"): "identity", ("add", "head"): "weight"}),
    "gcn": (GCN, "graph", {("input", "matmul"): "weight"}),
    "mlp": (lambda: keras.Sequential([L.Flatten(), L.Dense(6, name="a"), L.ReLU(), L.Dense(2, name="b")]),
            (2, 7, 7), {("input", "a"): "weight", ("a", "b"): "weight"}),
    "conv1d": (lambda: keras.Sequential([keras.Input((9, 2)), L.Conv1D(3, 2, name="a"), L.Conv1D(4, 2, name="b")]),
               (2, 9, 2), {("input", "a"): "conv", ("a", "b"): "conv"}),
}


@pytest.mark.parametrize("name", ZOO)
def test_architectures(start, name, recwarn):  # noqa: F811
    make, shape, expected = ZOO[name]
    model = make()
    x = (tf.random.uniform((2, 9), 0, 50, tf.int32) if shape == "ids" else
         (tf.random.normal((6, 5)), tf.eye(6)) if shape == "graph" else tf.random.normal(shape))
    model(x)
    optimizer = keras.optimizers.SGD(0.01)
    w = start(model, optimizer)
    for training in (False, True):
        if not training:
            model(x)
        else:
            with tf.GradientTape() as tape:  # sem training=True: a fita indica o treino
                loss = tf.reduce_mean(tf.square(model(x)))
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
        frame, _, _ = last(w)
        assert frame["mode"] == ("train" if training else "infer")
        cols, links = web_of(w)
        for pair, kind in expected.items():
            assert pair in links, (pair, list(links))
            assert links[pair]["kind"] == kind, pair
        for link in links.values():
            for side, col in (("a", cols[link["from"]]), ("b", cols[link["to"]])):
                assert all(0 <= i < len(col["values"] or []) for i in link.get(side, []))
        assert {a for a, _ in links} | {b for _, b in links} == set(cols)
    assert not [r for r in recwarn if "Neural" in str(r.message)]


def test_predict_playground_and_labels(start):  # noqa: F811
    from neural.server import Request
    model = compiled(cnn(activation="softmax"))
    w = start(model, labels=["a", "b", "c"])
    w.playground(image_shape=(12, 12, 1), samples=list(zip(X, Y)))
    plain = model(X[:8], training=False).numpy()
    np.testing.assert_allclose(model.predict(X[:8], verbose=0), plain, atol=1e-6)
    frame = last(w)[0]
    assert frame["mode"] == "infer" and frame["prediction"][0][1] == pytest.approx(plain[0].max(), abs=1e-5)
    for payload in ({"pixels": [0.5] * 144}, {"index": 4}):
        req = Request(payload)
        w.store.requests.append(req)
        w._serve_requests()
        assert req.error is None and last(w)[0]["origin"] == "playground"
    assert last(w)[0]["info"]["label"] == "b"
    assert w.store.playground["image"] == [1, 12, 12]


def test_custom_compiled_step(start):  # noqa: F811
    model, optimizer = cnn(), keras.optimizers.SGD(0.1)
    w = start(model, optimizer, max_fps=20)
    traces = []

    def step(x, y):
        traces.append(tf.executing_eagerly())
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(
                y, model(x, training=True), from_logits=True))
        optimizer.apply_gradients(zip(tape.gradient(loss, model.trainable_variables),
                                      model.trainable_variables))
        return loss

    step = w.function(step)
    for _ in range(60):
        step(tf.constant(X[:8]), tf.constant(Y[:8]))
    assert w.step == 60 and int(optimizer.iterations) == 60
    assert False in traces and True in traces
    assert 1 <= len(w.store.frames) < 60


def test_close_restores_the_model(start):  # noqa: F811
    model = compiled(cnn())
    w = start(model)
    model.fit(X, Y, verbose=0)
    w.close()
    assert "call" not in vars(model) and "evaluate" not in vars(model)
    assert not hasattr(model.train_function, "neural_original")
    assert all("call" not in vars(layer) for layer in model.layers)
    model.fit(X, Y, verbose=0)
    assert w.step == 2


def test_error_in_model_leaves_it_usable(start):  # noqa: F811
    model = cnn()
    w = start(model)
    with pytest.raises(Exception):
        model(np.zeros((1, 5, 5, 3), "float32"))
    model(X[:1])
    assert last(w)[0]["mode"] == "infer"
    assert all("call" not in vars(layer) for layer in model.layers)


def test_unknown_model_has_a_clear_message():
    with pytest.raises(TypeError, match="não reconhecido"):
        neural.watch(object())


def test_steps_inside_layers(start):  # noqa: F811
    model = keras.Sequential([keras.Input((6,)), L.Dense(40, activation="tanh", name="d"),
                              L.Dropout(0.5, name="drop"), L.Dense(3, name="head")])
    w = start(model)
    x = X[:16, :6, 0, 0]
    compiled(model).fit(x, Y[:16], batch_size=16, shuffle=False, verbose=0)
    tanh, drop = web_of(w)[0]["d"]["steps"]
    assert tanh["kind"] == "activation" and drop["kind"] == "dropout"
    assert np.tanh(tanh["before"]) == pytest.approx(tanh["after"], abs=1e-3)
    assert 5 < sum(v == 1 for v in drop["off"]) < 35
    assert model.get_layer("d").activation is keras.activations.tanh
    assert "activation" in vars(model.get_layer("d"))


def test_signal_in_keras(start):  # noqa: F811
    model = keras.Sequential([keras.Input((60, 16)), keras.layers.Conv1D(8, 5, activation="elu"),
                              keras.layers.Flatten(), keras.layers.Dense(1, activation="sigmoid")])
    w = start(model, labels=["Esquerda", "Direita"])
    x = np.random.default_rng(0).normal(size=(2, 60, 16)).astype("float32")
    chance = model(x, training=False).numpy()[0, 0]
    assert dict(last(w)[0]["prediction"])["Direita"] == pytest.approx(chance, abs=1e-5)
    cols, _ = web_of(w)
    waves = [c["wave"] and (c["wave"]["n"], c["wave"]["w"]) for c in cols.values()]
    assert waves == [(16, 60), (8, 56), None]


def test_fit_shows_the_epoch(start):  # noqa: F811
    model = cnn()
    model.compile("sgd", "sparse_categorical_crossentropy")
    w = start(model)
    model.fit(X[:16], Y[:16], epochs=2, batch_size=8, verbose=0, validation_data=(X[:8], Y[:8]))
    p = w.store.progress
    assert (p["phase"], p["epoch"], p["epochs"]) == ("test", 2, 2)
    w._set_learning_rate(.005)
    assert w._learning_rate() == pytest.approx(.005)


# ================= qualquer entrada e saída =================
def test_any_input_and_output_in_keras(start):  # noqa: F811
    class Text(keras.Model):
        def __init__(self):
            super().__init__()
            self.layer = keras.layers.Dense(2)

        def call(self, x):
            size = tf.cast(tf.strings.length(x["texto"]), tf.float32)[:, None]
            return {"y": self.layer(size + x["n"]), "texto": x["texto"], "linhas": tf.RaggedTensor.from_tensor(x["n"])}

    model = Text()
    w = start(model)
    model({"texto": tf.constant(["oi", "olá"]), "n": tf.ones((2, 1))}, training=False)
    w.playground(samples=[({"texto": "bom dia", "n": np.float32([1])}, "certo")])
    w._infer({"index": 0})
    frame = json.loads(list(w.store.frames.values())[-1][0])
    parts = {p["name"]: p for p in frame["answer"]}
    assert parts["y"]["shape"] == [1, 2] and parts["texto"]["text"] == "bom dia"
    assert frame["info"]["expected"] == "certo"
    w._infer({"text": '{"texto": "a", "n": [2]}'})
    assert json.loads(list(w.store.frames.values())[-1][0])["info"]["own"]


def test_two_inputs_in_keras(start):  # noqa: F811
    a, b = keras.Input((3,)), keras.Input((3,))
    model = keras.Model([a, b], [keras.layers.Add()([a, b]), keras.layers.Dense(1)(a)])
    w = start(model)
    w.playground(samples=[((np.ones(3, "float32"), np.ones(3, "float32")), 0)])
    w._infer({"index": 0})
    frame = json.loads(list(w.store.frames.values())[-1][0])
    assert [p["shape"] for p in frame["answer"]] == [[1, 3], [1, 1]] and frame["answer"][0]["values"] == [2, 2, 2]
