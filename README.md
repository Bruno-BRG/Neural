# Neural

Veja uma rede neural PyTorch por dentro, em tempo real, no treino e na inferência.

![Treino](docs/treino.png)

## Teste rápido

```bash
pip install -e .
python -m neural.demo --model resnet
```

O navegador abre em `http://127.0.0.1:8765`. O programa baixa o MNIST (11 MB) na primeira vez.
Sem internet, use `pip install -e ".[digits]"` e a opção `--data digits`.

Modelos da demonstração: `cnn`, `mlp`, `resnet` e `transformer`.

## Uso no seu código

### Treino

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

### Inferência

```python
w = neural.watch(model.eval(), labels=classes)
with torch.no_grad():
    model(x)                  # cada chamada aparece na interface
w.wait()
```

### Área de teste

```python
w.playground(
    image_shape=(1, 28, 28),  # permite desenhar a entrada; pixels de 0 a 1
    preprocess=normalize,     # aplicada ao desenho antes do modelo
    samples=test_dataset,     # permite testar amostras: (tensor, classe)
)
```

Você pode testar o modelo durante o treino. O teste ocorre entre dois passos, em modo `eval` e
sem gradiente. Ele não altera o treino.

## O que a interface mostra

- **Etapas:** tempo de dados, forward, loss, backward e otimizador.
- **Modelo:** o grafo real da execução. Inclui operações soltas, como `x + y`.
- **Camada:** ativação, gradiente, pesos, atenção, histogramas e estatísticas.
- **Comparar camadas:** gradiente, mudança dos pesos, tempo, memória e zeros.
- **Alertas:** NaN, gradiente quase zero ou muito alto, unidades em zero e saturação.
- **Controles:** pausa, avanço de um passo, câmera lenta e volta no histórico.

## Limites

- A versão atual aceita só PyTorch. O servidor e a interface não dependem do framework, então o
  TensorFlow precisa só de um novo módulo de captura.
- Para limitar o custo, a ferramenta captura no máximo 8 quadros por segundo (`max_fps`). As
  métricas de `w.log` são enviadas em todos os passos.
- Um quadro capturado é mais lento que um passo normal. Para medir a velocidade máxima do treino,
  remova o `watch`.
- As imagens mostram a primeira amostra do lote, com até 16 canais e 64×64 posições. As
  estatísticas usam o tensor inteiro.
- Em cada quadro de treino capturado, a memória recebe uma cópia temporária dos pesos.
- `nn.MultiheadAttention` só entrega os pesos de atenção com `need_weights=True`.
- `torch.compile` e treino distribuído não foram testados.
- Se o treino estiver em pausa e você fechar o navegador, ele continua em pausa. Abra o endereço
  de novo para continuar.
- O servidor aceita só conexões do seu computador. Ele não tem senha: não use `host="0.0.0.0"` em
  uma rede que você não controla.

## Desenvolvimento

```bash
pip install -e ".[dev]"
pytest
```
