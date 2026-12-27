# Neural

Veja um modelo por dentro, em tempo real, no treino e na inferência: redes neurais PyTorch e
TensorFlow/Keras, SVM, vizinhos (KNN), regressões, árvores, boosting, grupos e outros.

![Treino](docs/treino.png)

## Teste rápido

```bash
pip install -e ".[torch]"         # ou ".[tensorflow]"
python -m neural.demo --model resnet
python -m neural.demo --framework keras --model resnet
```

O navegador abre em `http://127.0.0.1:8765`. O programa baixa o MNIST (11 MB) na primeira vez.
Sem internet, use `pip install -e ".[torch,digits]"` e a opção `--data digits`.

Modelos da demonstração: `cnn`, `mlp`, `resnet`, `transformer` e `lstm`.

## Uso no seu código

### Treino em PyTorch

```python
import neural

w = neural.watch(model, optimizer, labels=["gato", "cachorro"])
with w:
    for x, y in loader:
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        w.log(loss=loss)      # cada nome vira um gráfico
w.wait()                      # mantém a interface aberta depois do treino
```

### Treino em Keras

```python
w = neural.watch(model, labels=["gato", "cachorro"])
with w:
    model.fit(x, y, validation_data=(xt, yt))   # loss e métricas aparecem sem `w.log`
w.wait()
```

`evaluate` e `predict` também aparecem. Para um treino próprio com `GradientTape`:

```python
w = neural.watch(model, optimizer)

@w.function                   # no lugar de @tf.function
def train_step(x, y):
    ...
```

O `model.fit` compila cada passo, e um passo compilado não mostra o que ocorre dentro dele. Por
isso, a ferramenta executa os passos capturados em modo eager. Os outros passos continuam
compilados.

### ML clássico: SVM, KNN, regressões, árvores

```python
from sklearn.svm import SVC

model = SVC()
w = neural.watch(model, data=(X_test, y_test), labels=["gato", "cachorro"])
model.fit(X, y)               # aparece sem outras mudanças
w.wait()
```

`data` é opcional. Com esses exemplos, a tela mostra as notas do teste e você escolhe amostras na
inferência. A tela mostra as partes de verdade do modelo:

| Modelo | O que aparece como camada |
| --- | --- |
| SVM | os vetores de suporte e o peso de cada um na decisão |
| KNN | os vizinhos que votam |
| Regressão linear, Ridge, Lasso, logística | a parte de cada entrada na resposta |
| Árvore | as regras de cada nível e o caminho da amostra |
| Floresta, boosting, votação, stacking | cada árvore ou modelo que participa |
| Naive Bayes, processo gaussiano, MLP | as evidências, os exemplos parecidos, as camadas |
| KMeans, mistura gaussiana, DBSCAN | os centros e os grupos |
| XGBoost | cada árvore, a soma delas e cada rodada do treino. Aceita categorias e valores vazios |
| LightGBM, CatBoost | a contribuição das entradas e cada rodada do treino |
| statsmodels, `Pipeline`, `GridSearchCV`, texto | as etapas, os coeficientes, as palavras |
| Outro objeto com `fit` ou `predict`, ou uma função | o efeito medido de cada entrada |

A aba **Mapa** mostra as regiões de decisão, a tabela de erros, a importância das entradas e o motivo
da resposta atual.

![Mapa de um KNN](docs/mapa.png)

- `w.learn(X, y, parts=10)` treina com cada vez mais exemplos. A curva mostra se mais dados ajudam.
- `w.show(X)` mostra um modelo que já está treinado.
- `neural.studio` funciona do mesmo modo. O notebook `classicos_colab.ipynb`, no painel do site,
  compara oito tipos de modelo. Há também notebooks de random forest, SVM, regressão e Transformer.

### Google Colab, pelo site

O treino roda no Colab e a tela aparece no seu site Neural, no computador ou no celular:

```python
w = neural.watch(model, optimizer, connect="https://seu-site.com", key="nk_...")
```

O painel do site cria a chave, mostra a linha do `pip install` e entrega dois notebooks prontos com a EEGNet: um para
controlar o treino pelo site e outro só para acompanhar.
O treino só faz pedidos de saída e nunca espera a rede. Se a conexão cair, ele continua e envia as
métricas depois. O mesmo vale para o Kaggle ou qualquer computador com internet.

### Centro de controle

Com `neural.studio`, você inicia, para e refaz o treino pela tela, com outros parâmetros:

```python
def treinar(p, watch):              # roda do zero a cada pedido
    model = Rede(p.camada).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=p.lr)
    w = watch(model, optimizer)
    for epoch in w.epochs(p.epocas):          # mostra a época e o tempo que falta
        for x, y in w.batches(loader):        # mostra o lote
            ...
            w.log(loss=loss)
        for x, y in w.batches(teste, "test"):
            ...

neural.studio(treinar, {
    "epocas": neural.param(10, 1, 200, label="Épocas"),
    "camada": neural.param(64, 8, 512),
    "lr": neural.param(1e-3, 1e-6, 0.1, live=True),   # muda durante o treino
}, goal="acerto_teste")
```

Aceita números, `True`/`False` e listas (`choices=[...]`). O parâmetro `live` chamado `lr` vai direto para o
otimizador. Os outros valores `live` são lidos de `p` a cada uso. A tela guarda o resultado de cada treino e
compara a curva atual com a do treino anterior. Com `connect` e `key`, tudo funciona pelo site.

`w.epochs` e `w.batches` também funcionam com `neural.watch`. No Keras, `model.fit` já informa a época e o lote.

`group="Rede A"` junta parâmetros na tela. `when={"redes": [2, 3]}` só mostra um parâmetro quando outro tem um
desses valores.

### Várias redes

Duas ou mais redes pequenas podem trabalhar juntas, no lugar de uma rede grande (PyTorch):

```python
model = neural.team({"A": RedeA(), "B": RedeB()}, fusion="mean")
```

| `fusion` | Como as redes se juntam |
|---|---|
| `"mean"` | média das respostas |
| `"weights"` | média com pesos que o treino aprende |
| `"product"` | a rede com mais certeza pesa mais |
| `"features"` | junta as características das redes e passa por `head=` |

`views={"B": lambda x: x[:, :, 8:]}` escolhe a parte da entrada que cada rede vê. `model.outputs` tem a resposta
de cada rede, para uma loss por rede. A tela desenha as redes lado a lado e mostra a previsão de cada uma. O
notebook do centro de controle monta de uma a três redes pela tela.

### Inferência

```python
w = neural.watch(model.eval(), labels=classes)
with torch.no_grad():
    model(x)                  # cada chamada aparece na interface
w.wait()
```

Em Keras, use `neural.watch(model)` e chame `model(x)` ou `model.predict(x)`.

### Área de teste

```python
w.playground(
    image_shape=(1, 28, 28),  # permite desenhar a entrada; em Keras, (28, 28, 1)
    preprocess=normalize,     # aplicada ao desenho antes do modelo
    samples=test_dataset,     # permite testar amostras: (entrada, classe)
    window=prepare,           # sinais: aplicada à janela da pessoa antes do modelo
)
```

Na tela, escolha a **classe** ou o número da amostra. Se as amostras são sinais `[canais, tempo]`, você também pode:

- abrir uma **janela sua** em CSV, com os canais em linhas ou em colunas. Com os nomes de `inputs=` no arquivo, a
  tela acha os canais certos em qualquer ordem;
- baixar a janela atual, mudar os valores e abrir de novo;
- mudar o volume, o ruído e a posição no tempo, e desligar canais.

### Qualquer entrada e qualquer saída

O modelo pode receber e devolver qualquer coisa: tensores de qualquer formato e tipo, textos, números, listas,
dicionários, tuplas ou objetos com tudo isso. Você não precisa configurar nada. A tela mostra a **resposta inteira**.

```python
w = neural.watch(
    model,
    answer=lambda saida: tokenizer.decode(saida.logits[0].argmax(-1)),  # opcional: o que mostrar como resposta
)
w.playground(
    samples=[({"ids": ids, "mask": mask}, "resposta certa")],  # a entrada, sem o lote, e a resposta certa
    read=lambda conteudo, nome: tokenizer(conteudo),           # opcional: lê o que a pessoa escreve ou abre
    predict=lambda x: model.generate(**x),                     # opcional: chama o modelo do seu jeito
)
```

- Em **Outra entrada**, escreva um texto, números ou JSON, ou abra um arquivo: `.npy`, `.npz`, `.json`, `.csv`,
  `.txt`, `.wav` ou imagem. O Neural ajusta a entrada à estrutura das amostras. **Copiar** põe a amostra atual no
  campo, para você mudar os valores.
- Uma imagem vai para o modelo com valores de 0 a 1. Se o treino usa outra escala, prepare a imagem em `read`.
- `read` recebe um `str` com nome `None` (texto escrito) ou `bytes` com o nome do arquivo. Com ela, a tela aceita
  qualquer formato de arquivo, até 16 MB.
- `answer` pode devolver um texto, um número, um dicionário, um tensor ou uma imagem: `uint8`, `[altura, largura, 3]`.
- Cada item de `samples` pode ser só a entrada. Uma tupla de dois itens é sempre (entrada, resposta certa).

Uma rede que responde com **um número** pode ter uma escala com faixas:

```python
w = neural.watch(model, scale={"BIS": [0, 40, 60, 80, 100]}, labels=["Profunda", "Geral", "Leve", "Acordado"])
```

Você pode testar o modelo durante o treino. O teste ocorre entre dois passos, em modo de inferência e
sem gradiente. Ele não altera o treino.

## O que a interface mostra

- **Onde o treino está:** treino, época, lote e tempo que falta.
- **Centro de controle:** parâmetros, início, parada e histórico dos treinos (`neural.studio`).
- **Etapas:** tempo de dados, forward, loss, backward e otimizador.
- **Modelo:** o grafo real da execução. Inclui operações soltas, como `x + y`.
- **Camada:** ativação, gradiente, pesos, atenção, histogramas e estatísticas.
- **Comparar camadas:** gradiente, mudança dos pesos, tempo, memória e zeros.
- **Alertas:** NaN, gradiente quase zero ou muito alto, unidades em zero e saturação.
- **Controles:** pausa, avanço de um passo, câmera lenta e volta no histórico.
- **Animação:** o caminho dos dados (forward) e do gradiente (backward) pela rede. Clique em uma
  etapa para repetir só ela e ler o que ela faz. A animação é uma ilustração, mais lenta que o
  cálculo real.

Atalhos: `Espaço` pausa, `←` e `→` mudam o quadro, `Esc` solta a seleção.

### Tamanho dos painéis

- Arraste a divisória entre dois painéis para mudar a largura. Arraste a que fica embaixo do desenho para mudar a altura.
- Arraste uma lateral até o fim para esconder. Clique na divisória para mostrar de novo.
- Clique duas vezes em uma divisória para voltar ao padrão.
- Clique no título de um painel lateral para recolher.
- O botão **Painéis da tela**, no topo, mostra ou esconde cada parte e restaura o padrão.
- No teclado, use Tab até a divisória e depois as setas. Enter esconde ou mostra a lateral.

O navegador guarda a sua escolha.

## Neurônios

![Neurônios](docs/neuronios.png)

![Teia](docs/teia.png)

A visão **Neurônios** mostra cada neurônio e as ligações entre eles. Há três formas: **3D**,
**Colunas** e **Teia**. Na forma 3D, arraste para girar; `Shift` e arrastar move; `Ctrl` e a roda do
mouse aproxima. A cor do ponto é o valor do neurônio: azul é positivo e vermelho é negativo. A linha mostra o peso ou o sinal (peso × entrada).
Aponte para um neurônio para ver as ligações dele. Clique para fixar e ver os valores.

![Etapas da camada](docs/etapas.png)

Ativação, dropout, normalização e pooling não criam neurônios. Eles aparecem como etapas da camada:

- **Ativação** (ReLU, GELU, tanh e outras): o nome e a curva ficam junto da camada. No painel, você vê
  a curva com os valores reais e o valor do neurônio antes e depois.
- **Dropout**: um × marca cada neurônio desligado neste passo de treino. Na inferência, o dropout não
  desliga nada. Um neurônio que já estava em zero não recebe o ×.
- **Normalização e pooling**: o painel mostra o valor do neurônio. Para a camada, ele mostra o desvio
  padrão antes e depois da normalização e o tamanho antes e depois do pooling.

No **3D** e na **Teia**, cada camada tem um cartão com essas etapas, ligado a ela. No 3D, o botão
**Cartões** esconde ou mostra os cartões. Os pontos na curva são os
neurônios da camada; σ é o desvio padrão. Clique em um cartão para escolher a camada. Em redes fundas, os cartões mostram
menos detalhe para caber na tela. No 3D, uma rede funda demais mostra só os nomes.

### Sinais: EEG com a EEGNet

![EEGNet](docs/eeg.png)

```bash
python -m neural.demo_eeg
```

O exemplo treina a EEGNet com EEG real de 16 eletrodos. A pessoa imagina fechar a mão esquerda ou a
direita, e a rede termina em um só valor binário. Com 40 pessoas e 10 épocas, a rede acerta cerca de
65% dos trechos de uma gravação que ela não viu; o acaso acerta 50%. Os dados são do EEG Motor
Movement/Imagery Dataset, da PhysioNet (ODC-By 1.0).

Em uma rede sua, use `inputs=["C3", "C4", ...]` para mostrar o nome dos eletrodos e
`labels=["Esquerda", "Direita"]` para mostrar a previsão. Cada canal de um sinal mostra a própria onda;
clique em uma placa para ver a onda inteira.

| Tipo de camada | O que é um neurônio | O que a ligação mostra |
|---|---|---|
| Linear, Dense, `x @ W` | cada valor | o peso exato |
| Convolução, também em grupos, separável e transposta | cada canal | a soma do filtro |
| RNN, LSTM, GRU de uma camada | cada valor do estado | o peso da entrada; em LSTM e GRU, no estado candidato |
| MultiheadAttention | cada valor do vetor | o caminho de valor, sem os pesos de atenção |
| Embedding | cada item e cada valor | o valor da tabela |
| Soma e concatenação | cada valor ou canal | passagem direta |
| Outras operações | cada valor ou canal | uma faixa entre os grupos, sem peso por par |

![Transformer em Keras](docs/keras.png)

O desenho usa WebGL2, sem bibliotecas externas. Em uma máquina lenta, a página reduz a resolução do
desenho; abra com `?q=max` para manter a resolução máxima. Sem WebGL2, a página usa um desenho 2D
simples, sem a forma 3D.

Os testes automáticos cobrem MLP, CNN, ResNet, U-Net, autoencoder, LSTM, GRU, Transformer e redes de
grafos. Em um modelo com várias redes, como uma GAN, use um `neural.watch` para cada rede.

Camadas com mais de 1.024 neurônios mostram uma amostra regular. Entre camadas grandes, a ferramenta
guarda as ligações mais fortes de cada neurônio.

## O site

```bash
python -m neural.hub          # http://127.0.0.1:8000, com o código de convite no terminal
```

Para publicar em uma VPS com HTTPS, siga [docs/publicar.md](docs/publicar.md). O site usa **um só
servidor**, com os dados na pasta `/data`.

| Variável | Uso |
|---|---|
| `NEURAL_INVITE` | código para criar conta. Sem ela, o site cria um código e mostra no log |
| `NEURAL_SIGNUP=open` | qualquer pessoa cria conta |
| `NEURAL_DEMO` | id de um treino público, para o botão da página inicial |
| `NEURAL_DATA`, `HOST`, `PORT` | pasta dos dados e endereço |

- O site recebe os resumos das camadas, as métricas e a **primeira amostra** dos quadros enviados. Ele
  não recebe o conjunto de dados nem um arquivo do modelo. Com dados de pacientes, confira antes se
  você pode enviar essa amostra.
- Cada treino guarda os últimos 120 quadros, até 48 MB, e 20.000 valores de métricas. Cada conta tem até
  40 treinos.
- Um treino é privado. O botão **Compartilhar** cria um link em que as outras pessoas só veem.
- Sem e-mail, não há recuperação de senha pela página. Use `python -m neural.hub reset <usuário>`.
- Quem tem uma conta pode baixar o pacote `neural`, com o código-fonte dele.

## Limites

- O modelo deve ser um `torch.nn.Module`, um `keras.Model`, um objeto com `fit` ou `predict`, ou uma
  função. A entrada e a saída podem ser de qualquer tipo.
- ML clássico: com mais de duas entradas, o mapa é um corte pelos dois eixos principais dos dados.
- ML clássico: a importância e o motivo são medidas do modelo. Eles não provam causa.
- `torch.compile`: chame `watch` antes do primeiro passo. Nos quadros capturados, o modelo roda sem
  a compilação. TorchScript não foi testado.
- A tela mostra até 8 partes de uma resposta e resume tensores e textos grandes.

- TensorFlow: a ferramenta precisa do Keras 3 (TensorFlow 2.16 ou mais novo). Ela não aceita Keras
  com JAX, `tf_keras` ou `tf.Module`.
- Keras: um passo dentro de um `@tf.function` seu não aparece. Use `w.function`.
- Keras: os quadros capturados rodam em modo eager. Os tempos deles são maiores, e os últimos
  dígitos dos resultados podem ser diferentes dos do passo compilado.
- Keras: operações soltas não mostram o gradiente da saída. As camadas mostram.
- Para limitar o custo, a ferramenta captura no máximo 8 quadros por segundo (`max_fps`). As
  métricas de `w.log` são enviadas em todos os passos.
- Um quadro capturado é mais lento que um passo normal. Para medir a velocidade máxima do treino,
  remova o `watch`.
- As imagens mostram a primeira amostra do lote, com até 16 canais e 64×64 posições. As
  estatísticas usam o tensor inteiro.
- Em cada quadro de treino capturado, a memória recebe uma cópia temporária dos pesos.
- A atenção só aparece se o modelo pedir os pesos: `need_weights=True` em PyTorch e
  `return_attention_scores=True` em Keras.
- GPU e treino distribuído não foram testados. Com `tf.distribute` em vários
  dispositivos, não há captura.
- Se o treino estiver em pausa e você fechar o navegador, ele continua em pausa. Abra o endereço
  de novo para continuar.
- Sem `connect`, o servidor aceita só conexões do seu computador. Ele não tem senha: não use `host="0.0.0.0"` em
  uma rede que você não controla.

## Desenvolvimento

```bash
pip install -e ".[dev]"
pytest
```

A fonte da interface é Hanken Grotesk, com licença SIL OFL (`neural/static/font-LICENSE.txt`).
