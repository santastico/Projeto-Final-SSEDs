# `tp_sseds` — Álgebra Max-Plus e Simulação Estocástica de GET Incertos

Projeto em Python para **modelagem em Álgebra Max-Plus**, **síntese de controladores de entrada via Modelo Surrogate Determinístico** e **avaliação estocástica por Monte Carlo** de Grafos de Eventos Temporizados (GET) sujeitos a incertezas nos tempos de processamento.

---

## 1. Visão Geral

Considera-se uma planta de manufatura em série composta por duas estações de processamento ($M_1$ e $M_2$) acopladas por transportes fixos ($\tau_1 = 4{,}0$ e $\tau_2 = 5{,}0$) e um buffer intermediário:

- $x_1(k) = \max(\tau_1 + u(k),\ z_1(k - 1))$
- $z_1(k) = T_1(k) + x_1(k)$
- $x_2(k) = \max(\tau_2 + z_1(k),\ z_2(k - 1))$
- $z_2(k) = T_2(k) + x_2(k)$
- $W(k) = x_2(k) - z_1(k)$ (tempo de permanência/espera no 2º buffer)

Como a estação $M_1$ é mais rápida do que $M_2$ ($E[T_1] = 3{,}0 < E[T_2] = 4{,}0$), em malha aberta o buffer intermediário diverge linearmente. O projeto implementa uma biblioteca independente de Álgebra Max-Plus (`maxplus/`) para sintetizar e causalizar controladores sobre o **Modelo Surrogate Determinístico** ($T_1 = 3{,}0$, $T_2 = 4{,}0$, $\lambda(A) = 4{,}0$, $\rho_{\text{teórica}} = 0{,}25$), e avalia seu desempenho e **robustez** sob perturbações estocásticas via o **Método das Replicações Independentes** ($R = 10$ rodadas, $N = 10\,000$ peças/rodada, *warm-up* $M = 1\,000$, IC de 95% via distribuição $t$-Student).

---

## 2. Os 4 Cenários e o Teste de Robustez

### Cenários de Controle

| Cenário | Classe | Lei de Controle | Parâmetros Padrão | Objetivo / Característica |
| :--- | :--- | :--- | :--- | :--- |
| **Cenário 1** | `OpenLoopController` | $u(k) = 0$ | — | Referência em malha aberta; buffer diverge linearmente |
| **Cenário 2** | `Z1FeedbackController` | $u(k) = f + z_1(k - m)$ | $f = 1{,}0,\ m = 2$ | Realimentação causalizada em $z_1$ ($l = 1$); estabiliza apenas no regime Nominal |
| **Cenário 3** | `Z1Z2CausalFeedbackController` | $u(k) = \max(f_1 + z_1(k - m),\ f_2 + z_2(k - m))$ | $f_1 = 8{,}0,\ f_2 = 0{,}0,\ m = 4$ | Realimentação causalizada em $z_1$ e $z_2$ ($l = 3$); robusto a perturbações em $T_2$ |
| **Cenário 4** | `DynamicZ2Controller` | $u(k) = \alpha + \max(u(k - 1),\ z_2(k - m))$ | $\alpha = 4{,}0,\ m = 4$ | Controle dinâmico recursivo na saída $y = z_2$ ($m = \lceil 16 / 4 \rceil = 4$); robusto e adaptativo |

### Regimes de Operação (Teste de Robustez)

| Regime | Distribuição de $T_1$ | Média de $T_1$ | Distribuição de $T_2$ | Média de $T_2$ | Taxa Teórica Máxima ($\rho = 1 / E[T_2]$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`NOMINAL`** | $U(2{,}6,\ 3{,}4)$ | $3{,}0$ | $U(3{,}7,\ 4{,}3)$ | $4{,}0$ | $0{,}2500$ peças/u.t. |
| **`PERTURBED`** | $U(2{,}6,\ 3{,}4)$ | $3{,}0$ | $U(3{,}9,\ 4{,}5)$ | $4{,}2$ | $\approx 0{,}2381$ peças/u.t. |

---

## 3. Arquitetura do Projeto

```text
tp_sseds/
├── .gitignore                   # Exclusões Python, .venv e artefatos gerados (preservando .gitkeep)
├── README.md                    # Documentação técnica do projeto
├── requirements.txt             # Dependências (numpy, scipy, pandas, matplotlib, pytest)
├── config.py                    # Parâmetros globais (R, N, M, seeds, regimes e caminhos Path)
├── main.py                      # Orquestrador end-to-end (verificação algébrica, simulações e saídas)
├── maxplus/                     # Biblioteca independente e reutilizável de Álgebra Max-Plus
│   ├── __init__.py              # API pública do pacote maxplus
│   ├── core.py                  # ZERO, ONE, oplus, otimes, mp_eye, mp_power, kleene_star
│   ├── residuation.py           # left_residuation (A \ B) e right_residuation (B / A)
│   └── spectral.py              # eigenvalue, eigenvectors e causalize_feedback
├── simulation/                  # Motor de simulação do GET estocástico
│   ├── __init__.py              # API pública do pacote simulation
│   ├── plant.py                 # Matrizes Surrogate, SimulationTrace, gerador de tempos e planta GET
│   ├── controllers.py           # Interface Controller(ABC) e os 4 controladores concretos
│   └── runner.py                # Replicações independentes com SeedSequence e descarte de warm-up
├── analysis/                    # Estatística, gráficos científicos e exportação acadêmica
│   ├── __init__.py              # API pública do pacote analysis
│   ├── statistics.py            # Estimadores pontuais e intervalos de confiança t-Student
│   ├── plotting.py              # Gráficos Matplotlib (Agg) em .pdf vetorial e .png (300 DPI)
│   └── latex_export.py          # Consolidação Pandas, exportação CSV e tabela LaTeX (booktabs)
├── tests/                       # Suíte automatizada de testes unitários (pytest)
│   ├── __init__.py
│   ├── test_config.py           # Validação de parâmetros e caminhos em config.py
│   ├── test_maxplus.py          # Propriedades algébricas e verificação do modelo Surrogate
│   ├── test_controllers.py      # Dinâmica determinística passo a passo dos 4 controladores e planta
│   ├── test_runner_stats.py     # Estimadores t-Student, fatiamento de warm-up e reprodutibilidade
│   └── test_analysis_outputs.py # Geração de gráficos (.pdf/.png), CSVs e tabela LaTeX (.tex)
└── outputs/                     # Artefatos gerados pela execução de main.py
    ├── data/                    # CSVs consolidado e detalhado por replicação
    ├── figures/                 # Figuras científicas em .pdf e .png (300 DPI)
    └── tables/                  # Tabela LaTeX formatada com booktabs
```

---

## 4. Instalação e Execução

### 4.1. Criar ambiente virtual e instalar dependências

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4.2. Executar a suíte de testes

```bash
pytest -v
```

Com relatório de cobertura (statements e branches) — requer `pytest-cov`:
```bash
pytest --cov=config --cov=maxplus --cov=simulation --cov=analysis --cov-branch --cov-report=term-missing
```

### 4.3. Executar o pipeline completo

```bash
python main.py
```

O script executa automaticamente:
1. A verificação algébrica em Álgebra Max-Plus do Modelo Surrogate ($T_1 = 3$, $T_2 = 4$).
2. As 8 baterias de simulação estocástica (4 cenários $\times$ 2 regimes, $R = 10$, $N = 10\,000$, $M = 1\,000$).
3. A exportação de todos os dados CSV, figuras científicas (`.pdf` e `.png`) e tabela LaTeX (`.tex`).

---

## 5. Reutilização da Biblioteca `maxplus/`

O pacote `maxplus/` depende apenas de `numpy` e pode ser reutilizado diretamente em outros projetos de Sistemas a Eventos Discretos:

```python
import numpy as np
from maxplus import (
    ONE,
    ZERO,
    causalize_feedback,
    eigenvalue,
    left_residuation,
    oplus,
    otimes,
    right_residuation,
)

# Modelo Surrogate (T1 = 3, T2 = 4)
A = np.array([
    [ZERO,  0.0, ZERO, ZERO],
    [ZERO,  3.0, ZERO, ZERO],
    [ZERO,  8.0, ZERO,  0.0],
    [ZERO, 12.0, ZERO,  4.0],
])
B = np.array([[4.0], [7.0], [12.0], [16.0]])
C2 = np.array([[ZERO, ZERO, ZERO, 0.0]])

# Análise espectral e produto Max-Plus
lam = eigenvalue(A)                         # 4.0
v = otimes(B, ONE)                          # [4, 7, 12, 16]^T
A_plus_I = oplus(A, np.diag([0.0] * 4))

# Síntese por residuação: F_max = B \ (lam ⊗ v) / (C2 ⊗ v)
F_max = right_residuation(
    left_residuation(B, otimes(lam, v)),
    otimes(C2, v),
)                                           # [[-12.0]]

# Causalização da realimentação
l_steps, F_causal = causalize_feedback(A, B, C2, F_max)
print(f"lambda(A) = {lam}, l = {l_steps}, F_causal = {F_causal}")
# Saída: lambda(A) = 4.0, l = 3, F_causal = [[-inf, 8., -inf, 0.]]
```

---

## 6. Artefatos Gerados

Após executar `python main.py`, os seguintes arquivos são gerados em `outputs/`:

- **Dados (`outputs/data/`)**
  - `simulation_results.csv`: resumo consolidado dos 8 pares *(regime, cenário)* com médias, variâncias, limites do IC 95% e status de estabilidade.
  - `replication_details.csv`: métricas individuais $(L_i, \rho_i)$ e semente (`Seed`) de cada uma das $8 \times 10 = 80$ rodadas independentes.
- **Figuras (`outputs/figures/`)**
  - `waiting_time_nominal.pdf` e `waiting_time_nominal.png`: evolução de $W(k)$ no regime Nominal (visão geral + zoom nos controladores estáveis).
  - `waiting_time_perturbed.pdf` e `waiting_time_perturbed.png`: evolução de $W(k)$ no regime Perturbado (evidenciando a perda de estabilidade do Cenário 2 e a robustez dos Cenários 3 e 4).
  - `robustness_comparison.pdf` e `robustness_comparison.png`: comparação Nominal vs. Perturbado de $\hat{\theta}$ (escala logarítmica) e $\hat{\rho}$ com barras de erro (IC 95%) e linhas de referência teórica.
- **Tabelas LaTeX (`outputs/tables/`)**
  - `results_table.tex`: tabela formatada no padrão `booktabs`, pronta para inclusão direta no Overleaf com:
    ```latex
    % No preâmbulo do documento LaTeX:
    \usepackage{booktabs}

    % No corpo do artigo:
    \input{tables/results_table.tex}
    ```
