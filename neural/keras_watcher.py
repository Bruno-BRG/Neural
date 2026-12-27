"""Captura de modelos Keras 3 com TensorFlow: ativações, gradientes, pesos e tempos.

O `model.fit` compila cada passo, e um passo compilado não mostra o que acontece
dentro dele. Por isso, nos passos capturados, a ferramenta executa o mesmo
`train_step` do modelo em modo eager. Os outros passos continuam compilados.
"""

import functools
import re
import time
import warnings
import weakref

import keras
import numpy as np

if keras.backend.backend() != "tensorflow":
    raise ImportError(f"O Neural aceita Keras com TensorFlow. O seu Keras usa "
                      f"{keras.backend.backend()}. Defina KERAS_BACKEND=tensorflow.")

import tensorflow as tf  # noqa: E402
from tensorflow.python.eager import record  # noqa: E402
from tensorflow.python.framework import op_callbacks  # noqa: E402

from . import anything, keras_weights, summary  # noqa: E402
from .watcher import Watcher  # noqa: E402
from .web import Weights  # noqa: E402

# Operações que só mudam a forma ou o tipo: o resultado mantém a origem do tensor.
PASSTHROUGH = {
    "Reshape", "Transpose", "Cast", "Identity", "StridedSlice", "Slice", "Squeeze", "ExpandDims",
    "Split", "SplitV", "Unpack", "Tile", "BroadcastTo", "StopGradient", "Gather", "GatherV2",
    "Bitcast", "EnsureShape", "PreventGradient", "Snapshot",
}
IGNORED = {"Const", "Shape", "ShapeN", "Size", "Rank", "NoOp", "Assert", "ZerosLike", "OnesLike"}
NAMES = {"ConcatV2": "cat", "RealDiv": "div", "BatchMatMulV2": "matmul", "BatchMatMulV3": "matmul"}


def tensors(value):
    """Todos os tensores dentro de uma estrutura, também os de um tf.RaggedTensor ou de um objeto."""
    found = []
    for leaf in tf.nest.flatten(value, expand_composites=True):
        if isinstance(leaf, tf.Tensor):
            found.append(leaf)
        elif not type(leaf).__module__.startswith(("tensorflow", "keras")) and anything.children(leaf):
            found += [t for _, t in anything.walk(leaf, tf.is_tensor) if isinstance(t, tf.Tensor)]
    return found


def _patch(obj, name, make):
    """Troca um método só neste objeto. Devolve a função que desfaz a troca."""
    original = getattr(obj, name)
    # object.__setattr__ evita o rastreamento de atributos do Keras.
    object.__setattr__(obj, name, functools.wraps(original)(make(original)))
    return lambda: vars(obj).pop(name, None)


class _Progress(keras.callbacks.Callback):
    def __init__(self, watcher):
        super().__init__()
        self._watcher = watcher

    def on_train_begin(self, logs=None):
        self._watcher._clock, self._watcher._waited = time.monotonic(), 0.0

    def on_epoch_begin(self, epoch, logs=None):
        self._watcher._advance(phase="train", epoch=epoch + 1, epochs=self.params.get("epochs"),
                               batch=0, batches=self.params.get("steps"))

    def on_train_batch_begin(self, batch, logs=None):
        self._watcher._advance(phase="train", batch=batch + 1)

    def on_test_begin(self, logs=None):
        self._watcher._advance(phase="test", batch=0, batches=None)

    def on_test_batch_begin(self, batch, logs=None):
        self._watcher._advance(batch=batch + 1)


class KerasWatcher(Watcher):
    note = ("Keras: cada quadro capturado roda sem compilação (modo eager). Os tempos mostrados "
            "são maiores que os do treino compilado.")

    # ================= instalação =================
    def _install(self):
        self._channels_last = keras.config.image_data_format() == "channels_last"
        self._undo, self._undo_pass = [], []
        self._mode_hint = None     # "train" ou "infer" dentro de fit, evaluate e predict
        self._suspended = False    # verdadeiro enquanto o Keras compila ou usa o passo compilado
        self._grads, self._before = {}, {}
        self._variables, self._conv_names = {}, {}
        self._last_log = 0.0
        undo = self._undo.append
        undo(_patch(self.model, "call", lambda f: functools.partial(self._root_call, f)))
        if self.optimizer is not None:
            undo(_patch(self.optimizer, "apply", lambda f: functools.partial(self._apply, f)))
        if isinstance(self.model, keras.Model):
            for kind in ("train", "test", "predict"):
                undo(_patch(self.model, f"make_{kind}_function",
                            lambda f, k=kind: functools.partial(self._make_function, k, f)))
                if getattr(self.model, f"{kind}_function", None) is not None:
                    self._wrap_function(kind)
            undo(_patch(self.model, "fit", lambda f: functools.partial(self._fit, f)))
            undo(_patch(self.model, "evaluate",
                        lambda f: functools.partial(self._evaluate, f)))

    def _uninstall(self):
        for kind in ("train", "test", "predict"):
            f = getattr(self.model, f"{kind}_function", None)
            if hasattr(f, "neural_original"):
                setattr(self.model, f"{kind}_function", f.neural_original)
        while self._undo:
            self._undo.pop()()

    def _sync(self):
        if tf.config.list_logical_devices("GPU"):
            tf.experimental.sync_devices()

    def _array(self, t, layer=None):
        if isinstance(t, tf.IndexedSlices):
            t = tf.convert_to_tensor(t)
        if t.dtype.base_dtype in (tf.string, tf.variant, tf.resource):
            return summary.Opaque([d or 0 for d in t.shape])
        layout = getattr(layer, "data_format", None)
        last = self._channels_last if layout is None else layout == "channels_last"
        return summary.Array(t.numpy(), channels_last=last)

    # ================= fit, evaluate e predict =================
    def _make_function(self, kind, original, *args, **kwargs):
        result = original(*args, **kwargs)
        self._wrap_function(kind)
        return result

    def _wrap_function(self, kind):
        name = f"{kind}_function"
        compiled = getattr(self.model, name)
        if hasattr(compiled, "neural_original"):
            return
        run = self._predict_batch if kind == "predict" else self._iterator_step

        @functools.wraps(compiled)
        def function(data):
            return run(kind, compiled, data)

        function.neural_original = compiled
        setattr(self.model, name, function)

    def _can_capture(self, mode):
        if not self._should_capture(mode):
            return False
        if self.model.distribute_strategy.num_replicas_in_sync > 1:
            if not getattr(self, "_warned", False):
                self._warned = True
                warnings.warn("Neural: não há captura com tf.distribute em vários dispositivos.")
            return False
        return True

    def _compiled(self, function, *args, **kwargs):
        self._suspended = True
        try:
            return function(*args, **kwargs)
        finally:
            self._suspended = False

    def _iterator_step(self, kind, compiled, iterator):
        mode = "train" if kind == "train" else "infer"
        self._running()
        count = self.model.steps_per_execution
        if self._can_capture(mode):
            step = getattr(self.model, f"{kind}_step")
            convert = getattr(self.model, "_autoconvert_optionals", None)
            step, done, out = convert(step) if convert else step, 0, None
            for _ in range(count):
                try:
                    data = next(iterator)
                except StopIteration:
                    if not done:
                        raise
                    break
                # Com steps_per_execution > 1, só o primeiro passo do grupo é capturado.
                out = self._eager(mode, step, data) if not done else self._compiled(step, data)
                done += 1
            count = done
        else:
            out = self._compiled(compiled, iterator)
        if mode == "train":
            self._forwarded = False
            step_before = self.store.step
            self.store.step += count  # as métricas pertencem ao passo que terminou
            self._auto_log(out)
            self.store.step = step_before
            self._finish_step(count)
        elif self.store.step == 0:
            self._gate()
        return out

    def _predict_batch(self, kind, compiled, data):
        self._running()
        if len(data) == 1 and self._can_capture("infer"):
            step = self.model.predict_step
            convert = getattr(self.model, "_autoconvert_optionals", None)
            out = self._eager("infer", convert(step) if convert else step, data[0])
        else:
            out = self._compiled(compiled, data)
        if self.store.step == 0:
            self._gate()
        return out

    def _eager(self, mode, step, data):
        self._mode_hint = mode
        optimizer = getattr(self.model, "optimizer", None)
        undo = None
        if mode == "train" and optimizer is not None and optimizer is not self.optimizer:
            undo = _patch(optimizer, "apply", lambda f: functools.partial(self._apply, f))
        try:
            return step(data)
        except BaseException:
            self._pending = None
            raise
        finally:
            self._mode_hint = None
            if undo:
                undo()

    def _fit(self, original, *args, **kwargs):
        """Mostra a época e o lote do `model.fit`."""
        given = kwargs.get("callbacks")
        if len(args) < 6 and not isinstance(given, keras.callbacks.CallbackList):
            given = [] if given is None else given if isinstance(given, (list, tuple)) else [given]
            kwargs["callbacks"] = [*given, _Progress(self)]
        return original(*args, **kwargs)

    def _evaluate(self, original, *args, **kwargs):
        result = original(*args, **kwargs)
        if isinstance(result, dict):  # é assim que o fit chama a validação
            self.log(**{f"val_{k}": v for k, v in result.items() if np.ndim(v) == 0})
        return result

    def _auto_log(self, logs):
        now = time.monotonic()
        if isinstance(logs, dict) and (self._pending is not None or now - self._last_log > 0.05):
            self._last_log = now
            self.log(**{k: float(v) for k, v in logs.items() if np.ndim(v) == 0})

    def function(self, step):
        """Compila um passo de treino próprio, como tf.function, sem perder a captura.

            train_step = w.function(train_step)
        """
        compiled = tf.function(step)

        @functools.wraps(step)
        def run(*args, **kwargs):
            if self._should_capture("train"):
                return step(*args, **kwargs)
            self._running()
            out = self._compiled(compiled, *args, **kwargs)
            self._finish_step()
            return out

        return run

    def _running(self):
        if self.store.state != "running":
            self.store.set(state="running")

    # ================= forward =================
    def _root_call(self, original, *args, **kwargs):
        if self._suspended or self._depth or not tf.executing_eagerly():
            return original(*args, **kwargs)
        mode = self._mode_hint
        if self._origin == "playground":
            mode = "infer"
        elif mode is None:
            training = kwargs.get("training")
            training = record.could_possibly_record() if training is None else bool(training)
            mode = "train" if training else "infer"
        if mode == "train":
            if self._optimizer() is None and self._forwarded:
                self._finish_step()
            self._forwarded = True
        if self.store.state == "waiting":
            self.store.set(state="running")
        rec = None
        self._depth += 1
        try:
            if self._mode_hint is None and not self._should_capture(mode):
                return original(*args, **kwargs)
            inputs = tensors((args, kwargs))
            rec = self._begin(mode, [(t, self._array(t)) for t in inputs])
            self._start_pass(rec)
            rec.t_start = time.perf_counter()
            try:
                out = original(*args, **kwargs)
            finally:
                self._stop_pass()
            outs = tensors(out)
            sources = rec.tags.sources(outs)
            array = self._array(outs[0]) if outs else None
            if mode == "train":
                out = self._probe(out, lambda g: self._mark_backward(rec))
            self._end_forward(rec, sources, array, output=out)
            return out
        finally:
            self._depth -= 1
            if (self._origin == "model" and self._mode_hint is None and self.store.step == 0
                    and not self._forwarded):
                self._gate()

    def _optimizer(self):
        return self.optimizer or getattr(self.model, "optimizer", None)

    def _start_pass(self, rec):
        """Prepara cada camada. Só dura uma passada, para não atrapalhar a compilação."""
        self._scan()
        for layer, (path, leaf) in self._layers.items():
            make = self._leaf_call if leaf else self._scope_call
            self._undo_pass.append(_patch(
                layer, "call", lambda f, m=make, y=layer, p=path: functools.partial(m, rec, y, p, f)))
        callback = self._on_op  # o TensorFlow compara a função na remoção
        op_callbacks.add_op_callback(callback)
        self._undo_pass.append(lambda: op_callbacks.remove_op_callback(callback))

    def _stop_pass(self):
        self._pass, self._leaf = None, 0
        while self._undo_pass:
            self._undo_pass.pop()()

    def _scan(self):
        """Encontra camadas e pesos. O modelo pode criar camadas no primeiro uso."""
        self._layers, self._variables, self._conv_names = {}, {}, {}
        self._variable_names, self._handles = {}, {}

        def add_variables(layer):
            for v in layer.weights:
                if id(v) in self._variable_names:
                    continue
                name, n = v.path, 2
                while name in self._variables:
                    name, n = f"{v.path}_{n}", n + 1
                self._variables[name] = v
                self._variable_names[id(v)] = name
                self._handles[id(v.value.handle)] = name
                if isinstance(layer, keras_weights.CONVS) and len(v.shape) >= 3:
                    self._conv_names[name] = isinstance(layer, keras_weights.UP_CONVS)

        def walk(parent, prefix):
            for layer in parent._flatten_layers(include_self=False, recursive=False):
                if layer in self._layers or isinstance(layer, keras.layers.InputLayer):
                    continue
                if isinstance(parent, keras.Sequential) and layer is getattr(
                        parent, "_functional", None):
                    continue
                path = prefix + layer.name
                leaf = self._is_leaf(layer)
                self._layers[layer] = (path, leaf)
                if leaf:
                    add_variables(layer)
                else:
                    walk(layer, path + "/")

        if self._is_leaf(self.model):
            self._layers[self.model] = (self.model.name, True)
        else:
            walk(self.model, "")
        add_variables(self.model)

    @staticmethod
    def _is_leaf(layer):
        if isinstance(layer, keras.Model):
            return False
        if type(layer).__module__.startswith("keras."):
            return True
        # Camada própria: abre se tiver outras camadas ou uma matriz de pesos.
        children = layer._flatten_layers(include_self=False, recursive=False)
        return not children and all(len(w.shape) < 2 for w in layer.weights)

    @staticmethod
    def _probe(out, on_grad):
        """Devolve a mesma saída, mas avisa quando o gradiente passar por ela."""
        flat = tf.nest.flatten(out)
        i = next((i for i, t in enumerate(flat)
                  if isinstance(t, tf.Tensor) and t.dtype.is_floating), None)
        if i is None:
            return out

        @tf.custom_gradient
        def probe(x):
            def grad(g):
                on_grad(g)
                return g
            return tf.identity(x), grad

        old = flat[i]
        flat[i] = probe(old)
        if hasattr(old, "_keras_mask"):
            flat[i]._keras_mask = old._keras_mask
        return tf.nest.pack_sequence_as(out, flat)

    def _scope_call(self, rec, layer, path, original, *args, **kwargs):
        rec.scopes.append(path)
        try:
            return original(*args, **kwargs)
        finally:
            rec.scopes.pop()

    def _leaf_call(self, rec, layer, path, original, *args, **kwargs):
        if self._leaf:
            return original(*args, **kwargs)
        inputs = tensors((args, kwargs))
        sources = rec.tags.sources(inputs)
        activation = getattr(getattr(layer, "activation", None), "__name__", None)
        if isinstance(layer, keras.layers.RNN) or activation == "linear":
            activation = None
        inner = activation and not isinstance(layer, keras.layers.Activation)
        raw = []  # valores antes da ativação embutida na camada
        applied = layer.activation if inner and rec.web is not None else None

        def spy(x, *a, **k):
            raw[:] = tensors(x)[:1]
            return applied(x, *a, **k)

        if applied:
            object.__setattr__(layer, "activation", spy)
        self._sync()
        start = time.perf_counter()
        self._leaf += 1
        try:
            out = original(*args, **kwargs)
        finally:
            self._leaf -= 1
            if applied:
                object.__setattr__(layer, "activation", applied)
        self._sync()
        now = time.perf_counter()
        outs = tensors(out)
        if not outs:
            return out
        self._busy = True
        try:
            nid = rec.unique(path)
            kind = type(layer).__name__
            array = self._array(outs[0], layer)
            merge = keras_weights.MERGES.get(kind)
            self._node(
                rec, nid, merge or kind, "op" if merge else "module", sources, array,
                ms=(now - start) * 1e3, info=self._info(layer, activation), activation=activation,
                params=[self._variable_names[id(v)] for v in layer.weights
                        if id(v) in self._variable_names],
                web=lambda: {
                    **self._web(layer, inputs, array), "via": activation if inner else None,
                    "raw": self._array(raw[0], layer).first() if raw else None})
            if isinstance(layer, keras.layers.MultiHeadAttention) and len(outs) > 1:
                rec.details[nid]["attention"] = summary.attention_maps(outs[1].numpy()[0])
            if rec.mode == "train":
                out = self._probe(out, lambda g: self._record_grad(
                    rec, nid, lambda: self._array(g, layer)))
            for t in tensors(out):
                rec.tags.set(t, nid)
        finally:
            self._busy = False
        rec.overhead += time.perf_counter() - now
        return out

    def _web(self, layer, inputs, array):
        first = array.first()
        last = array.channels_last and array.raw.ndim == 3
        return {"weights": keras_weights.read(layer, inputs, first,
                                              lambda t: self._array(t, layer), self._channels_last),
                "role": keras_weights.role(layer, last)}

    @staticmethod
    def _info(layer, activation):
        parts = []
        for name in ("units", "filters", "kernel_size", "strides", "padding", "pool_size", "rate",
                     "input_dim", "output_dim", "num_heads", "key_dim", "equation"):
            v = getattr(layer, name, getattr(layer, f"_{name}", None))
            if v is not None and not callable(v):
                parts.append(f"{name}={v}")
        return ", ".join(parts + ([f"activation={activation}"] if activation else []))

    def _on_op(self, op_type, inputs, attrs, outputs, op_name=None, graph=None):
        """Operação solta, fora de qualquer camada."""
        rec = self._pass
        if isinstance(op_type, bytes):  # o TensorFlow às vezes dá o nome em bytes
            op_type = op_type.decode()
        if rec is None or self._busy or self._leaf or graph is not None or op_type in IGNORED:
            return
        now = time.perf_counter()
        self._busy = True
        try:
            if op_type == "ReadVariableOp":
                name = self._handles.get(id(inputs[0]))
                if name:
                    rec.weights_read = getattr(rec, "weights_read", {})
                    rec.weights_read[id(outputs[0])] = (weakref.ref(outputs[0]), name)
                return
            sources = rec.tags.sources(inputs)
            if not sources or not outputs or outputs[0].dtype in (tf.bool, tf.string):
                return
            nid = sources[0]
            if op_type not in PASSTHROUGH:
                name = NAMES.get(op_type) or re.sub(r"V\d+$", "", op_type).lower()
                nid = rec.unique((rec.scopes[-1] + "/" if rec.scopes else "") + name)
                read = getattr(rec, "weights_read", {})
                params = [read[id(t)][1] for t in inputs if id(t) in read and read[id(t)][0]() is t]
                self._node(rec, nid, name, "op", sources, self._array(outputs[0]), params=params,
                           web=lambda: {"weights": self._op_weights(op_type, inputs, attrs, params)})
            for t in outputs:
                rec.tags.set(t, nid)
        finally:
            self._busy = False
            rec.overhead += time.perf_counter() - now

    def _op_weights(self, op_type, inputs, attrs, params):
        """`x @ W` com um peso do modelo."""
        if not params or not op_type.endswith(("MatMul", "MatMulV2", "MatMulV3")):
            return None
        x, w = inputs[:2]
        options = dict(zip(attrs[::2], attrs[1::2]))
        if len(w.shape) != 2 or any(options.get(k) for k in (
                "transpose_a", "transpose_b", "adj_x", "adj_y")) or len(x.shape) < 2:
            return None
        array = self._array(x)
        return Weights(keras_weights.value(w).T, array.first(), array.size,
                       interleaved=self._channels_last)

    # ================= pesos =================
    def _apply(self, original, grads, trainable_variables=None, **kwargs):
        if self._suspended or not tf.executing_eagerly():
            return original(grads, trainable_variables, **kwargs)
        rec = self._pending
        grads = list(grads)
        if rec is not None:
            optimizer = self._optimizer()
            variables = list(trainable_variables if trainable_variables is not None
                             else optimizer._trainable_variables)

            def save():
                self._grads, self._before = {}, {}
                for v, g in zip(variables, grads):
                    name = self._variable_names.get(id(v))
                    if name and g is not None:
                        self._grads[name] = self._array(g).raw
                        self._before[name] = v.value.numpy().copy()
            self._before_optimizer(rec, save)
        result = original(grads, trainable_variables, **kwargs)
        if rec is not None:
            self._after_optimizer(rec)
        if self._mode_hint is None:  # treino próprio: o otimizador termina o passo
            self._finish_step()
        return result

    def _params(self):
        return {n: (tuple(v.shape), v.trainable) for n, v in self._variables.items()}

    def _param(self, name):
        return keras_weights.value(self._variables[name])

    def _param_image(self, name, value):
        value = summary.to_float(value)
        if name in self._conv_names:
            if self._conv_names[name]:  # transposta: [..., saída, entrada]
                value = np.swapaxes(value, -1, -2)
            return summary.param_maps(value, filters_last=True)
        return summary.param_maps(value.reshape(value.shape[0], -1) if value.ndim > 2 else value)

    def _update(self, name):
        def square(a):
            return float(np.square(a, dtype=np.float64).sum())
        now, before, grad = self._param(name), self._before.get(name), self._grads.get(name)
        weight = now if before is None else before
        return (square(weight), None if grad is None else square(grad),
                None if before is None else square(now - before), grad)

    def _learning_rate(self):
        optimizer = self._optimizer()
        return float(optimizer.learning_rate) if optimizer is not None else None

    def _set_learning_rate(self, value):
        optimizer = self._optimizer()
        if optimizer is not None:
            optimizer.learning_rate = value

    # ================= testes =================
    def _image_size(self, shape):
        if len(shape) == 2:
            return (1, *shape)
        return (shape[2], shape[0], shape[1]) if self._channels_last else tuple(shape)

    def _drawing(self, pixels, shape, preprocess):
        if len(shape) == 3:
            pixels = np.repeat(np.expand_dims(pixels, -1 if self._channels_last else 0),
                               self._image_size(shape)[0], axis=-1 if self._channels_last else 0)
        return preprocess(pixels) if preprocess else pixels

    def _predict(self, x):
        options = {"training": False} if self.model._call_has_training_arg else {}
        if self._runner is not None:
            return self._runner(x)

        def batch(v):
            v = np.asarray(v)
            return tf.constant([v.item()]) if v.dtype.kind in "SU" else v[None]
        x = np.asarray(x) if anything.numbers(x) else x
        x = anything.rebuild(x, lambda v: v if v is None else batch(v))
        inputs = getattr(self.model, "inputs", None)
        if isinstance(x, tuple) and inputs is not None and len(inputs) == len(x):
            x = list(x)
        self.model(x, **options)

    def _is_tensor(self, x):
        return tf.is_tensor(x)

    def _plain(self, x):
        if not tf.is_tensor(x):
            return None
        if isinstance(x, tf.RaggedTensor):
            x = x.to_tensor()
        elif isinstance(x, tf.SparseTensor):
            x = tf.sparse.to_dense(x)
        a = np.asarray(x)
        return a.astype(np.float32) if a.dtype.kind == "V" else a  # bfloat16

    def _answers(self, output):
        return [self._array(t) for t in tensors(output)]
