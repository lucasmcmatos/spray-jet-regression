# spray-jet-regression

Modelos de regressão (MLR, PCR e PLS) que **preveem o diâmetro e a velocidade de um jato de spray** a partir de simulações CFD. O objetivo é acelerar o estudo do jato: dado o diâmetro do orifício e a posição de interesse, o modelo devolve o que a simulação calcularia, sem rodá-la.

## Resumo dos resultados

Validação aninhada e agrupada por simulação (a escolha do grau e do número de componentes é refeita dentro de cada fold de treino):

| Saída | Modelo | RMSE | MAE | R² |
|---|---|---|---|---|
| Diâmetro (mm) | MLR | 0,381 | 0,263 | 0,9980 |
| Diâmetro (mm) | PCR | 0,381 | 0,263 | 0,9980 |
| Diâmetro (mm) | PLS | 0,375 | 0,259 | 0,9981 |
| Velocidade (log10 m/s) | MLR | 0,163 | 0,084 | 0,924 |
| Velocidade (log10 m/s) | PCR | **0,145** | 0,082 | 0,940 |
| Velocidade (log10 m/s) | PLS | 0,151 | 0,083 | 0,935 |

Na escala original, a velocidade tem RMSE de 20,3 m/s (R² 0,83) na MLR e de 14,5 m/s (R² 0,91) na PCR e 14,7 m/s (R² 0,91) na PLS. Para a velocidade, PCR e PLS superam a MLR de forma consistente. Para o diâmetro, os três empatam.

## Dados

- 36 simulações, uma para cada diâmetro inicial D de 2,8 a 9,8 mm (passo de 0,2 mm).
- Cada simulação tem 10 cortes transversais ao longo do jato (X de 0,5 a 90,5 mm) e, em cada corte, 48 a 50 pontos ao longo do raio (Y, de 0 a cerca de 0,3 m), com pressão e velocidade.
- Os CSVs brutos (`data/raw/`) e a base processada (`data/processed/`) não são versionados. O parser (`src/data/create_database.py`) lê os blocos de cada arquivo, converte unidades (a pressão aparece em atm ou em Pa) e descarta pontos sem valor, gerando `data/processed/database.csv` com 17.520 linhas.

## Formulação

Dois modelos separados, porque as saídas têm unidades de observação diferentes.

- **Modelo A, diâmetro** (uma linha por corte, 360 linhas). Entradas: D e X. O diâmetro é definido como 2 × o raio onde a velocidade cai a 5% da velocidade no eixo, com interpolação em log entre dois pontos da grade.
- **Modelo B, velocidade** (uma linha por ponto, 11.880 linhas). Entradas: D, X e Y. O alvo é `log10(Velocity)`, porque a velocidade cobre várias ordens de grandeza. Pontos com Y > 0,20 m são descartados, por sofrerem efeito do limite do domínio.

Pressão e velocidade locais **não** são entradas: são saídas da simulação, e usá-las seria vazamento de informação. A velocidade só é usada para construir o rótulo do diâmetro.

Uso combinado: escolhe-se D e X, o Modelo A dá o diâmetro e portanto o raio, escolhe-se Y entre 0 e o raio, e o Modelo B dá a velocidade nesse ponto.

## Método

- **Pipeline:** padronização das entradas, expansão polinomial (potências e interações), e então MLR, PCR (PCA via SVD seguida de regressão) ou PLS. A padronização antes do polinômio evita colinearidade artificial entre os termos.
- **Busca:** para cada modelo testam-se todos os subconjuntos de entradas, graus de 1 a 10 (com no máximo 500 termos) e, em PCR e PLS, o número de componentes. Entre os candidatos até 1% acima do melhor RMSE, fica o mais simples.
- **Validação:** agrupada por simulação (`GroupKFold`, 6 folds). Pontos da mesma simulação são muito parecidos, e o uso real é prever um D que o modelo não viu. A validação aninhada reestima o grau e os componentes dentro de cada fold de treino, para medir o otimismo de escolher entre muitos candidatos (2,7 a 4,6% no diâmetro e 27 a 34% na velocidade).

## Prever com os modelos

`src/model/predict.py` ajusta os modelos escolhidos (MLR, PCR ou PLS) com as 36 simulações e prevê para novos pontos. As entradas são em **milímetros**: `D` (diâmetro do orifício), `X` (distância ao orifício) e, opcionalmente, `Y` (distância ao eixo). As saídas são o diâmetro e o raio do jato em mm e a velocidade em m/s.

```bash
# um ponto (sem --model: PLS para o diâmetro e PCR para a velocidade)
uv run python -m src.model.predict --D 5.0 --X 40 --Y 10

# escolhendo o modelo (o mesmo nos dois) ou cada um separadamente
uv run python -m src.model.predict --D 5.0 --X 40 --Y 10 --model MLR
uv run python -m src.model.predict --D 5.0 --X 40 --Y 10 --diameter-model PCR --velocity-model PLS

# só o diâmetro (sem Y)
uv run python -m src.model.predict --D 6 --X 50.5

# lote: CSV com as colunas D_mm, X_mm e (opcional) Y_mm
uv run python -m src.model.predict --input data/examples/input_example.csv --output predicoes.csv
```

Colunas de saída: `diameter_mm`, `radius_mm`, `velocity_ms`, `inside_jet` (o ponto está dentro da largura prevista do jato), `velocity_reliability` e `status`. Pontos fora da faixa de validade (D de 2,8 a 9,8 mm, X de 0,5 a 90,5 mm, Y até 196 mm) **não são previstos**, e o motivo aparece em `status`. Em Python: `SprayJetPredictor(diameter_model="PLS", velocity_model="PCR").predict(dataframe)`.

## Limitações

- **Faixa de validade:** D de 2,8 a 9,8 mm, X de 0,5 a 90,5 mm e Y até 0,20 m. Os polinômios de grau alto não extrapolam: ao deixar de fora parte da faixa de D, o erro explode.
- **O "diâmetro" é uma largura do perfil de velocidade**, e não uma medida física do jato. A grade de Y tem passo fixo de cerca de 6,1 mm, maior que o raio do jato (1,4 a 4,9 mm), então só o ponto do eixo cai dentro dele. O resultado depende da fração do limiar (5%).
- **O erro da velocidade depende da região.** As métricas agregadas são dominadas pela cauda lenta (Y ≥ 25 mm, 85% dos pontos), onde o erro relativo mediano é de 8 a 10%. Perto do eixo (Y < 25 mm), onde está o jato, o erro mediano é de 22% a 48%, porque o perfil cai de forma quase abrupta de 320 m/s para alguns m/s entre dois pontos da grade e o polinômio não reproduz essa quebra. A coluna `velocity_reliability` sinaliza isso.
- A escolha das entradas não está dentro da validação aninhada, então resta um pouco de otimismo.

## Como rodar

Requer Python 3.13 e [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # instala as dependências
uv run python -m src.data.create_database   # gera data/processed/database.csv (precisa dos CSVs em data/raw)
uv run pytest                            # testes
uv run python -m src.model.train_mlr     # busca da MLR (também train_pcr e train_pls)
uv run python -m src.model.compare       # tabela comparativa e teste de extrapolação
uv run python -m src.model.nested        # validação aninhada
```

O `Makefile` traz os mesmos comandos como alvos (`make database`, `make test`, `make compare`, `make nested` e `make predict-example`).

## Estrutura

```
src/data/create_database.py     parser dos CSVs brutos
src/data/build_model_tables.py  tabelas dos Modelos A e B
src/model/common.py             validação agrupada e busca
src/model/train_mlr.py          MLR
src/model/train_pcr.py          PCR
src/model/train_pls.py          PLS
src/model/compare.py            comparação e extrapolação
src/model/nested.py             validação aninhada
src/model/predict.py            predição de um ponto ou de um lote
data/examples/input_example.csv entrada de exemplo para o lote
notebooks/02-eda-spray-jet.ipynb  análise exploratória
tests/                          testes (espelham src/)
```

## Licença

Ver [LICENSE](LICENSE).
