# TP3 icv — Reconhecimento de Captcha (DCC/UFMG)

CNN que reconhece os 6 caracteres (0–9, A–Z) de captchas 50×180, sem segmentação.
Compara o efeito de filtros de mediana (sem, 3×3, 5×5) no pré-processamento.

## Arquitetura

![Arquitetura da rede](figuras/arquitetura.png)

## Executar

```bash
pip install keras torch opencv-python numpy matplotlib
python tp.py
```

Os dados devem estar em `dados/CAPTCHA-10k/{treinamento,validacao,teste,labels10k}`.

## Saídas (`resultados/`)

- `grafico_reconhecimento.png`: taxa de reconhecimento × nº mínimo de caracteres corretos
- `medianaX/`: cada imagem de teste com a string reconhecida (erros em vermelho)
- `resumo.txt`, `log_medianaX.csv`, `curvas_medianaX.png`: métricas e curvas de treino

## Resultados (teste)

| Pré-processamento | Acurácia/caractere | Captcha inteiro |
|---|---|---|
| sem mediana | 86,1% | 39,4% |
| mediana 3×3 | 83,6% | 33,6% |
| mediana 5×5 | 80,1% | 24,4% |

![Mesmo captcha com cada filtro: a mediana borra os traços e gera erros (em vermelho)](figuras/medianas.png)

Relatório completo: [`docs/relatorio.pdf`](docs/relatorio.pdf)
