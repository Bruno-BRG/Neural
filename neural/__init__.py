"""Neural: veja um modelo por dentro, em tempo real.

Aceita PyTorch, TensorFlow/Keras, scikit-learn, XGBoost, LightGBM, CatBoost e qualquer função de previsão.
"""

from .knobs import Param as param

__all__ = ["param", "studio", "team", "watch"]


def _framework(model):
    roots = {c.__module__.split(".")[0] for c in type(model).__mro__}
    if "torch" in roots:  # inclui o Keras 3 com PyTorch por baixo
        return "torch"
    if "keras" in roots:
        return "keras"
    if roots & {"tf_keras", "tensorflow"}:
        raise TypeError("Este modelo usa o Keras 2 ou tf.Module. O Neural precisa do Keras 3 "
                        "(TensorFlow 2.16 ou mais novo), com `import keras`.")
    if any(hasattr(model, k) for k in ("fit", "predict", "transform")) or callable(model):
        return "classic"
    raise TypeError(f"Modelo não reconhecido: {type(model).__name__}. Use um torch.nn.Module, um keras.Model, "
                    "um objeto com fit ou predict, ou uma função.")


def watch(model, optimizer=None, **options):
    """Abre a interface e mostra o modelo por dentro, em tempo real.

    `model` é um torch.nn.Module, um keras.Model, um modelo do scikit-learn (regressão, SVM, vizinhos,
    árvores, grupos...), do XGBoost, LightGBM ou CatBoost, ou uma função que recebe X e devolve a
    resposta. Em Keras com `model.fit` e nos modelos clássicos, não é preciso informar o otimizador.

    Opções:
        data:         só para modelos clássicos: (X, y) de teste. A tela usa estes exemplos nas notas,
                      no mapa e na área de teste.
        title:        nome mostrado na interface.
        labels:       nomes das classes. Ativa o painel de previsão. Com dois nomes, a rede pode
                      terminar em um só valor: a chance da segunda classe.
        inputs:       nomes dos neurônios da entrada, por exemplo os eletrodos de um EEG.
        scale:        para uma rede que responde com um número, por exemplo
                      {"BIS": [0, 40, 60, 80, 100]}. `labels` são os nomes das faixas.
        answer:       função que recebe a saída do modelo e devolve o que a tela mostra como resposta:
                      um texto, um número, uma imagem, um dicionário... Sem ela, a tela mostra a
                      saída como ela é, de qualquer tipo.
        host, port:   endereço do servidor. Porta 0 escolhe uma porta livre.
        open_browser: abre o navegador ao iniciar.
        connect:      endereço do site Neural. O treino aparece lá, e não neste computador. Use no
                      Google Colab, por exemplo.
        key:          chave da sua conta no site. Sem ela, usa a variável NEURAL_KEY.
        max_fps:      limite de quadros completos por segundo.
        max_frames, max_bytes: limites do histórico na memória.
    """
    return backend(model)(model, optimizer, **options)


def backend(model):
    kind = _framework(model)
    if kind == "torch":
        from .torch_watcher import TorchWatcher as Backend
    elif kind == "classic":
        from .classic import ClassicWatcher as Backend
    else:
        from .keras_watcher import KerasWatcher as Backend
    return Backend


def team(nets, fusion="mean", *, head=None, views=None):
    """Junta várias redes PyTorch em um só modelo. A tela mostra a resposta de cada uma.

        model = neural.team({"a": RedeA(), "b": RedeB()}, fusion="mean")

    Opções:
        fusion: "mean" (média das respostas), "weights" (média com pesos que o treino aprende),
                "product" (a rede com mais certeza pesa mais) ou "features" (junta as
                características das redes e passa por `head`).
        head:   camadas finais, só para "features".
        views:  {nome: função} que escolhe a parte da entrada de cada rede.

    Depois de cada forward, `model.outputs` tem a resposta de cada rede. Use para dar uma loss a
    cada uma.
    """
    from .multi import Team
    return Team(nets, fusion, head, views)


def studio(train, params, **options):
    """Centro de controle: a tela inicia, para e refaz o treino com outros parâmetros.

        def treinar(p, watch):
            model = Rede(p.neuronios)
            optimizer = torch.optim.Adam(model.parameters(), lr=p.lr)
            w = watch(model, optimizer)
            for epoch in w.epochs(p.epocas):
                for x, y in w.batches(loader):
                    ...
                    w.log(loss=loss)
                for x, y in w.batches(teste, "test"):
                    ...

        neural.studio(treinar, {
            "epocas": neural.param(10, 1, 100, label="Épocas"),
            "lr": neural.param(1e-3, 1e-6, 1, label="Taxa de aprendizado", live=True),
            "neuronios": neural.param(64, 1, 1024, label="Neurônios"),
        })

    A chamada fica aberta até Ctrl+C. Um parâmetro com `live=True` muda durante o treino; o que se
    chama `lr` vai direto para o otimizador.

    Opções, além das de `watch`:
        goal:  nome da métrica usada para comparar os treinos.
        start: True começa o primeiro treino sem esperar a tela.
    """
    from .center import Studio
    Studio(train, params, **options).run()
