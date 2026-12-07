# Proposta de Método Construtivo para o ICUAS 2027 (v2, revisada)

**Data:** 05/12/2026 (v1) · **revisão:** 07/12/2026 (v2, após revisão crítica; decisões em `DECISIONS_NBRP.md`)
**Alvo:** ICUAS 2027 (deadline `05/02/2027`, IEEE 2 colunas, 8 páginas, *double-blind*)
**Objetivo deste documento:** diagnóstico atual + método construtivo de Robótica Móvel (*Non-Revisiting Belief-Guided Ray Planner*, NBRP), com a ordem de execução e os critérios já fixados.

> **Mudança principal da v2:** o NBRP só é implementado depois de um **gate de teto (oracle)** que mede se escolher o rumo tem valor acima do acaso (§4.1). A contribuição do artigo é **diagnóstico + método**: o artigo se sustenta mesmo que o NBRP apenas empate com a `Straight`.

---

## 1. Contexto e Problema Editorial
- **Problema:** Localização visual global **ativa** de UAV sem GNSS sobre mapas de satélite **pré-desastre (desatualizados por enchentes)**. Dados reais da enchente de maio/2024 no RS (Taquari, Porto Alegre, Canoas), validação em ortomosaicos reais de UAV pós-enchente (CBPMESP, Mathias Velho, Canoas) e 3 voos reais brutos (DJI Matrice 100 + Parrot Sequoia).
- **Estado atual (puramente diagnóstico):**
  - `Greedy (map)` (ganho de informação clássico, Burgard 1997) é sistematicamente a **pior estratégia informada** (`36,9%` em Canoas satélite; **`4,4%`** em Canoas UAV real, pior que `Random` com `11,9%`).
  - `PPO (ANL)` em *belief space* empata com `Straight` sob descritor artesanal (`70,7%` vs. `70,0%`, voando 1/3 menos, porém com mais falsas loc.: `20,2%` vs. `13,0%`). Perde sob alta ambiguidade controlada L3 (`72,7%` vs. `89,9%` a 100 m e `91,2%` a 150 m) e **colapsa *zero-shot* em Canoas UAV real** (`11,7%` para PPO L0; **`7,5%`** para PPO L3, que passou 4/5 no *learning gate*).
  - `Straight` (linha reta em rumo aleatório fixo, rebatendo na borda) lidera todos os regimes difíceis (`89,9%`/`91,2%` em L3; `64,5%`/`70,6%` em Canoas sat.; **`35,5%`** com `0,0%` falsas loc. em Canoas UAV real).
- **Contribuições alegadas:**
  1. Benchmark e diagnóstico em dados reais de mapa desatualizado, com 3 modos de falha.
  2. NBRP como resposta construtiva, junto com a medição de **quanto espaço existe** acima da `Straight` (oracle).

---

## 2. Diagnóstico dos 3 Modos de Falha (Base do Novo Método)
1. **Por que `Greedy (map)` falha:** (i) horizonte míope de 1 passo, que leva a loops locais; (ii) confia literalmente na aparência do mapa pré-enchente para prever a próxima observação (onde alagou, a previsão é falsa).
2. **Por que `PPO (ANL)` falha:** (i) não possui memória explícita de células visitadas (revisita terreno); (ii) aprende micro-ações de 8 direções do zero e sofre *overfitting* ao domínio/tamanho de janela de treino ($128\times 128$ rural vs. $40\times 40$ urbano em UAV real).
3. **Por que `Straight` é forte, e qual é a sua fraqueza:** nunca revisita células e cruza rapidamente áreas homogêneas, **mas escolhe o rumo cegamente**. *Hipótese a testar (gate §4.1):* esse rumo cego desperdiça tempo/sucesso de forma mensurável.

---

## 3. Método Proposto: NBRP

**Princípio central:** preservar a **cobertura sem revisita** da linha reta (zero treino, sem *overfitting* de domínio/janela, `< 5 ms/passo` em CPU) e, **depois que a crença concentra**, substituir o rumo aleatório por seleção de raios retos guiada pela crença $b_t$.

**Notação:** $z_c$ = descritor do mapa (pré-evento) na célula $c$; $m_x \in [0,1]$ = prior de mudança independente da imagem observada (Copernicus EMS, `localization/change_prior.py`). Na v1 deste documento o descritor era $m_c$, o que colidia com o prior.

### Componentes do Algoritmo
0. **Fase inicial (crença difusa):** enquanto a massa das top-8 hipóteses for $< \tau = 0{,}5$ e $t < T_0 = 8$ passos (400 m) (fixados a priori, N19), o NBRP voa **exatamente como a `Straight`**, com o mesmo rumo sorteado pela mesma semente. Em $t=0$ a crença é uniforme, as top-$M$ são arbitrárias e $J$ seria ruído. Com isso, NBRP − Straight isola o efeito do replanejamento guiado pela crença.
1. **Memória relativa de cobertura ($\mathcal{V}_t$):** conjunto de deslocamentos relativos já visitados, no referencial de odometria, discretizados na grade. $\text{revisit}(d)$ = número de células de $\mathcal{V}_t$ atravessadas pelo raio $d$ nos próximos $H$ passos.
2. **Macro-raios com persistência ($H, K$):** avalia as 8 direções $d \in \mathcal{D}$ como raios retos de $H$ passos. Escolhida $d^*$, mantém o rumo por $K$ passos, ou até bater na borda. **$H$ e $K$ são fixados em metros** (física do voo/footprint), não em fração da janela.
   - **Rebatimento por hipótese:** o raio previsto a partir de cada hipótese $c_i$ rebate na borda da janela **vista a partir de $c_i$**, como a trajetória real faria se o drone estivesse em $c_i$.
3. **Critério de seleção (Variante A + prior = NBRP):**
   Top-$M$ picos da crença, separados por $> 100$ m ($M \in \{8,16\}$), com pesos normalizados $\tilde b_t(c_i)$. Com $p^i_k(d)$ = célula prevista após $k$ passos a partir de $c_i$ (com rebatimento):
   $$J(d) = \sum_{k=1}^{H} \gamma^{k-1} \sum_{i<j} \tilde b_t(c_i)\,\tilde b_t(c_j)\,\big(1 - z_{p^i_k}^\top z_{p^j_k}\big)\,w(p^i_k)\,w(p^j_k)\,\mathbb{I}_{\text{ok}}(p^i_k)\,\mathbb{I}_{\text{ok}}(p^j_k) \;-\; \lambda_{\text{rev}}\,\text{revisit}(d)$$
   com $w(x) = 1 - (1-\varepsilon)\,m_x$ e **piso $\varepsilon = 0{,}2$** (seco = 1,0; alagado = 0,2).
   *Intuição:* busca a direção em que as hipóteses concorrentes mais divergem, **descontando** células que o prior independente indica como provavelmente alagadas (onde a diferença no mapa antigo não deve valer na observação).
   *Por que o piso:* em Mathias Velho (Canoas UAV), 89,7% da área tem $m \ge 0{,}5$ (média 0,896). Com $(1-m)$ puro, $J$ zera onde $m=1$ e a penalidade de revisita (calibrada no Taquari, prior médio 8%) passa a dominar. $\varepsilon$ é fixado a priori: não é identificável na calibração do Taquari.

### Ablações (todas calibradas com o mesmo orçamento no treino do Taquari)
| Linha | Diferença para o NBRP | Pergunta que responde |
|---|---|---|
| NBRP sem prior | $w \equiv 1$ | O desconto do mapa desatualizado ajuda? |
| Variante B | soma da distintividade ponderada pela crença, $O(M\cdot H)$ | A divergência par-a-par é necessária? |
| Sem memória | $\lambda_{\text{rev}} = 0$ | A penalidade de revisita é o que importa? |
| Multi-passo sem restrição (AML-like) | $K=1$, $\lambda_{\text{rev}}=0$ | A restrição estrutural (raios persistentes sem revisita) é o que faz diferença em relação ao planejamento clássico? |

### Fora do escopo do ICUAS 2027
- **Adaptive Altitude Trigger:** cortado. O NBRP roda só a 100 m (comparação limpa com `Straight 100 m`); trabalho futuro.
- **PPO com canal de memória de cobertura:** cortado. O método é 100% *training-free*; o PPO existente fica só como baseline diagnóstico.

### Posicionamento (Related Work)
O critério de desambiguação entre hipóteses é **clássico** (Active Markov Localization, Fox, Burgard & Thrun 1998; *Localizing a robot with minimum travel*, Dudek et al. 1998). A novidade alegada é:
(i) restringir o espaço de ações a **raios persistentes sem revisita**, motivado pelo diagnóstico;
(ii) **pesar pelo prior independente de mudança** do mapa;
(iii) validação em **dados reais de mapa desatualizado**, incluindo UAV real *cross-view*.
A ablação "multi-passo sem restrição" sustenta (i). Um ponto a explicar no texto: a calibração do filtro escolheu α = 0 (V36, prior desligado na verossimilhança). Se o prior ajudar no planejamento, o artigo precisa dizer por que ele ajuda ali e não na verossimilhança; a ablação com e sem prior é a evidência.

---

## 4. Protocolo Experimental (Sem Vazamento)

### 4.1 Gate de teto (oracle), ANTES de implementar o NBRP
- **Oracle no ponto de troca (principal):** `Straight` aleatória até $\tau/T_0$; a partir daí, o melhor dos 8 rumos retos. Avaliado **por sucesso e por tempo até localizar**.
- **Oracle em $t=0$:** o melhor dos 8 rumos desde o início; só referência.
- **Ruído fixo:** os 8 rumos usam a mesma semente de ruído de observação; só o rumo varia.
- **Controle nulo:** best-of-8 da `Straight` com o **mesmo rumo** e 8 sementes de ruído. O espaço útil é **oracle − controle nulo**, não oracle − Straight.
- **Decisão:** plano principal se Δ sucesso ≥ 5 p.p. em ≥ 3 de 5 cenários; senão, Plano B se Δ mediana do tempo ≥ 20% em ≥ 3 de 5; senão, o NBRP entra só como confirmação (`DECISIONS_NBRP.md` §2.1). Se houver espaço em sucesso, segue o plano principal. Se houver espaço só em tempo, aplica-se o **Plano B**: o desfecho primário vira a curva Sucesso × Orçamento, registrado no DECISIONS antes de rodar o NBRP.
- **Prior em Mathias Velho (verificado 07/12):** `canoas_prior_25m.npy` cobre 100% da caixa CBPMESP (rows 78:164, cols 100:348); 89,7% da área com $m \ge 0{,}5$, média 0,896. Daí o piso $\varepsilon$.

### 4.2 Calibração
$H, K, M, \gamma, \lambda_{\text{rev}}$ calibrados **exclusivamente na faixa de treino do Taquari** (L3 / S2) e congelados antes de qualquer avaliação de teste ($\tau, T_0, \varepsilon$ já fixados a priori). A sensibilidade a $H/K$ é reportada como **análise post-hoc**, rotulada assim, sem reescolha.

### 4.3 Avaliação pareada (1.000 episódios, seeds `2024 + i`)
1. **Taquari S2 L3** ($\sigma = 12$, *in-domain*, $128\times 128$)
2. **Taquari S2 hand-crafted** (*in-domain*, $64\times 64$)
3. **Porto Alegre Ilhas & Centro** (*zero-shot*, $128\times 128$)
4. **Canoas Satélite C1** (*zero-shot*, $128\times 128$)
5. **Canoas UAV Real (CBPMESP)** (*zero-shot cross-view*, $40\times 40$). Os 1.000 episódios vêm de só **64 janelas**, com passo de 5 células (125 m) e muita sobreposição. As janelas formam só ~3 blocos independentes (W: 8 janelas; E1 e E2: 56 no leste). Por isso o cenário é **descritivo** (fora do Holm), com resultados por bloco (N20).

Nos cenários 1–4 (os do teste primário): bootstrap hierárquico seeds → janelas (B = 2000), como no resto do estudo.

### 4.4 Métricas e critério (hierárquico, pré-especificado)
- **Comparador primário:** `Straight (100 m)`. `Straight 150 m` e o oracle aparecem na tabela só como referência.
- **Primário:** Δ sucesso (NBRP − Straight) nos 4 cenários de satélite, com **Holm** (α = 0,05) **e** não inferioridade em falsas localizações (margem +2 p.p.).
- **Secundário** (testado só se o primário não for pior): tempo/distância nos sucessos e a curva Sucesso × Orçamento (60, 120, 180 s).
- Critérios exatos: `DECISIONS_NBRP.md`.

---

## 5. Orçamento de Páginas (8 p. IEEE)
| Seção | Páginas |
|---|---|
| Introdução + related work | ~1,5 |
| Problema, dados e cenários | ~1 |
| Diagnóstico: **1 tabela-resumo** (Greedy/PPO/Straight × 5 cenários) + **1 figura** de trajetórias dos 3 modos de falha | ~1,5 |
| Método NBRP | ~1,5 |
| Resultados: oracle, NBRP, ablações | ~2 |
| Conclusão | ~0,5 |

Detalhes do PPO, níveis L0–L3 e MOPPO vão para material suplementar/arXiv.

---

## 6. Ordem de Execução
1. Registrar os critérios (`DECISIONS_NBRP.md`), **antes** de qualquer episódio novo.
2. Gate: oracle no ponto de troca + oracle $t=0$ + controle nulo + checar o prior de Canoas.
3. Decidir entre o plano principal e o Plano B, e registrar.
4. Implementar o NBRP + ablações, calibrar no treino do Taquari e congelar.
5. Avaliação completa e vereditos.
6. Escrita (o diagnóstico pode ser escrito em paralelo aos passos 2–5).

**Cronograma:** a definir (os marcos entram no DECISIONS quando forem fixados).
