"""Neural: veja uma rede neural por dentro, em tempo real. Aceita PyTorch e TensorFlow/Keras."""

__all__ = ["watch"]


def _framework(model):
    roots = {c.__module__.split(".")[0] for c in type(model).__mro__}
    if "torch" in roots:  # inclui o Keras 3 com PyTorch por baixo
        return "torch"
    if "keras" in roots:
        return "keras"
    if roots & {"tf_keras", "tensorflow"}:
        raise TypeError("Este modelo usa o Keras 2 ou tf.Module. O Neural precisa do Keras 3 "
                        "(TensorFlow 2.16 ou mais novo), com `import keras`.")
    raise TypeError(f"Modelo não reconhecido: {type(model).__name__}. "
                    "Use um torch.nn.Module ou um keras.Model.")


def watch(model, optimizer=None, **options):
    """Abre a interface e mostra o modelo por dentro, em tempo real.

    `model` é um torch.nn.Module ou um keras.Model. Em Keras com `model.fit`, não é
    preciso informar o otimizador.

    Opções:
        title:        nome mostrado na interface.
        labels:       nomes das classes. Ativa o painel de previsão. Com dois nomes, a rede pode
                      terminar em um só valor: a chance da segunda classe.
        inputs:       nomes dos neurônios da entrada, por exemplo os eletrodos de um EEG.
        host, port:   endereço do servidor. Porta 0 escolhe uma porta livre.
        open_browser: abre o navegador ao iniciar.
        connect:      endereço do site Neural. O treino aparece lá, e não neste computador. Use no
                      Google Colab, por exemplo.
        key:          chave da sua conta no site. Sem ela, usa a variável NEURAL_KEY.
        max_fps:      limite de quadros completos por segundo.
        max_frames, max_bytes: limites do histórico na memória.
    """
    if _framework(model) == "torch":
        from .torch_watcher import TorchWatcher as Backend
    else:
        from .keras_watcher import KerasWatcher as Backend
    return Backend(model, optimizer, **options)
