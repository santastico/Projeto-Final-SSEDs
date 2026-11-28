# Contrato de IDs do SVG (`web/SVG_CONTRACT.md`)

Este documento especifica todos os identificadores (`id`) e classes CSS esperados por `web/sim.js` no diagrama SVG embutido em `web/index.html` entre os marcadores:

```html
<!-- BEGIN_GET_SVG -->
<svg id="get-svg" ...>
  ...
</svg>
<!-- END_GET_SVG -->
```

Respeitando este contrato, é possível redesenhar a planta e o controlador no **Inkscape**, exportar como **Plain SVG**, atribuir os `id`s via *Object Properties* (`Ctrl+Shift+O`) e substituir o bloco `<!-- BEGIN_GET_SVG --> ... <!-- END_GET_SVG -->` em `web/index.html` **sem modificar `web/sim.js`**.

---

## 1. Blocos de Máquinas na Planta (`M₁` e `M₂`)

| `id` | Tipo recomendado | Papel visual |
| :--- | :--- | :--- |
| `box-m1` | `<g>` (contendo `<rect class="machine-box">` + `<text class="machine-box-label">M₁</text>`) | Caixa pontilhada vermelha englobando $x_1$, `place-m1-busy`, $z_1$ e `place-m1-idle` |
| `box-m2` | `<g>` (contendo `<rect class="machine-box">` + `<text class="machine-box-label">M₂</text>`) | Caixa pontilhada vermelha englobando $x_2$, `place-m2-busy`, $z_2$ e `place-m2-idle` |

---

## 2. Transições da Planta (Flash Visual no Disparo)

Ao detectar o disparo de uma transição no instante `t`, `sim.js` aplica temporariamente a classe `.firing` (~220 ms) ao respectivo elemento.

| `id` obrigatório | Tipo recomendado | Transição | Efeito aplicado pelo JS |
| :--- | :--- | :--- | :--- |
| `trans-u` | `<g class="transition-group">` | Entrada $u$ | Alterna classe `.firing` |
| `trans-x1` | `<g class="transition-group">` | Início em $M_1$ ($x_1$) | Alterna classe `.firing` |
| `trans-z1` | `<g class="transition-group">` | Fim em $M_1$ ($z_1$) | Alterna classe `.firing` |
| `trans-x2` | `<g class="transition-group">` | Início em $M_2$ ($x_2$) | Alterna classe `.firing` |
| `trans-z2` | `<g class="transition-group">` | Saída / fim em $M_2$ ($z_2$) | Alterna classe `.firing` |

---

## 3. Lugares da Planta e Grupos de Fichas

Cada lugar requer um elemento geométrico `place-*` (`<circle>`, `<ellipse>` ou `<path>` — `sim.js` lê centro e raio automaticamente) e um grupo `<g>` vazio `tokens-*` acima dele para renderização dinâmica das fichas (1–6 bolinhas simétricas, contador numérico para `> 6` e `∞` em Malha Aberta).

| `id` do lugar | `id` do grupo de fichas | Semântica | Comportamento dinâmico |
| :--- | :--- | :--- | :--- |
| `place-buf1` | `tokens-buf1` | Entrada / Transporte 1 ($\tau_1 = 4$) | Exibe `∞` em Malha Aberta; $N_u(t) - N_{x_1}(t)$ nos demais |
| `place-m1-busy` | `tokens-m1-busy` | $M_1$ processando ($T_1$) | $N_{x_1}(t) - N_{z_1}(t) \in \{0, 1\}$ |
| `place-m1-idle` | `tokens-m1-idle` | $M_1$ livre ($m_0 = 1$) | $1 - m_{\text{m1-busy}}(t) \in \{0, 1\}$ |
| `place-buf2` | `tokens-buf2` | **2º Buffer** ($\tau_2 = 5$) | $N_{z_1}(t) - N_{x_2}(t)$; recebe `.buf-warn` ($> 5$) e `.buf-crit` ($> 15$) |
| `place-m2-busy` | `tokens-m2-busy` | $M_2$ processando ($T_2$) | $N_{x_2}(t) - N_{z_2}(t) \in \{0, 1\}$ |
| `place-m2-idle` | `tokens-m2-idle` | $M_2$ livre ($m_0 = 1$) | $1 - m_{\text{m2-busy}}(t) \in \{0, 1\}$ |

### Rótulos Dinâmicos de Processamento

| `id` obrigatório | Tipo | Atualização ao vivo |
| :--- | :--- | :--- |
| `label-t1` | `<text>` | Atualizado pelos sliders de $E[T_1]$ (ex.: `M₁ (T₁≈3,0)` ou `M₁ (T₁=3,0)`) |
| `label-t2` | `<text>` | Atualizado pelos sliders de $E[T_2]$ (ex.: `M₂ (T₂≈4,2)` ou `M₂ (T₂=4,2)`) |

---

## 4. Região do Controlador (GET Dinâmico)

A região inferior `CONTROLADOR (GET)` alterna automaticamente os ramos e lugares ativos do controlador conforme o cenário selecionado, usando `.ctrl-visible` e `.ctrl-hidden`.

### Cabeçalho e Aviso de Malha Aberta

| `id` obrigatório | Tipo | Função |
| :--- | :--- | :--- |
| `controller-zone` | `<rect>` | Moldura pontilhada da região do controlador; recebe `.zone-open-loop` (C1) ou `.zone-bonus` (4b) |
| `controller-subtitle` | `<text>` | Resumo do cenário e lei de controle ativa no canto superior direito da região |
| `ctrl-open-loop-msg` | `<g>` | Aviso centralizado *"Malha Aberta — Sem realimentação"*, exibido somente em `open_loop` |

### Ramos e Lugares Dinâmicos do GET do Controlador

| Ramo (`<g id>`) | Lugar (`<circle id>`) | Fichas (`<g id>`) | Rótulo (`<text id>`) | Cenários ativos e lei de marcação |
| :--- | :--- | :--- | :--- | :--- |
| `ctrl-branch-z1` | `place-ctrl-z1` | `tokens-ctrl-z1` | `label-ctrl-z1` | **C2** ($\tau = 1, m_0 = 2$): $2 + N_{z_1}(t) - N_u(t)$<br>**C3** ($\tau = 8, m_0 = 4$): $4 + N_{z_1}(t) - N_u(t)$ |
| `ctrl-branch-u` | `place-ctrl-u` | `tokens-ctrl-u` | `label-ctrl-u` | **C4 / 4b** (auto-laço $u \to u$, $\tau = 4, m_0 = 1$): $1$ ficha fixa (cadenciador) |
| `ctrl-branch-z2` | `place-ctrl-z2` | `tokens-ctrl-z2` | `label-ctrl-z2` | **C3** ($\tau = 0, m_0 = 4$): $4 + N_{z_2}(t) - N_u(t)$<br>**C4** ($\tau = 4, m_0 = 4$): $4 + N_{z_2}(t) - N_u(t)$<br>**4b** ($\tau = 4, m_0 = 5$, classe `.branch-bonus`): $5 + N_{z_2}(t) - N_u(t)$ |

---

## 5. Checklist para Substituição via Inkscape (Plain SVG)

1. Utilize `viewBox="0 0 960 440"` (ou proporção similar ~2,2:1).
2. Mantenha os `<marker>` de seta `#arrow-plant`, `#arrow-ctrl` e `#arrow-ctrl-bonus` dentro de `<defs>`.
3. Atribua todos os `id`s das Seções 1 a 4 via **Object $\to$ Object Properties (`Ctrl+Shift+O`)** no Inkscape.
4. Para cada lugar (`place-*` e `place-ctrl-*`), inclua um grupo `<g id="tokens-...">` vazio posicionado acima da forma do lugar.
5. Exporte como **Plain SVG** e substitua o conteúdo entre `<!-- BEGIN_GET_SVG -->` e `<!-- END_GET_SVG -->` em `web/index.html`.
