# DECISIONS_NBRP: método NBRP para o ICUAS 2027

Complementa `DECISIONS_V3.md`. Proposta do método: `docs/PROPOSTA_METODO_ICUAS2027.md` (v2).
Vocabulário: "pré-especificado" = escrito e commitado **antes** da avaliação correspondente; nunca "pré-registrado".
Itens marcados **[A CONFIRMAR]** ainda não estão fixados e precisam ser fechados e commitados antes de rodar o passo a que se referem.

## 1. Decisões da revisão crítica (07/12/2026)

| # | Data | Decisão | Motivo | Alternativa descartada |
|---|---|---|---|---|
| N0 | 07/12 | Contribuição = **diagnóstico + método** | O artigo se sustenta mesmo que o NBRP empate com a Straight | Método como única contribuição (artigo dependeria de vencer) |
| N1 | 07/12 | **Gate de teto (oracle) antes de implementar o NBRP** | Saber se há espaço acima da Straight antes de iterar em variantes | Implementar em paralelo e usar o oracle só como linha na tabela |
| N2 | 07/12 | Oracle com **ruído de observação fixo** entre os 8 rumos + **controle nulo** (best-of-8 da Straight com o mesmo rumo e 8 sementes de ruído). Espaço útil = oracle − controle nulo | O máximo de 8 tentativas ruidosas supera uma tentativa mesmo que o rumo não importe | Comparar oracle − Straight diretamente |
| N3 | 07/12 | Fase inicial do NBRP = **Straight idêntica** (mesma semente) até a massa das top-M ≥ τ ou t ≥ T0 | Com b₀ uniforme, as top-M são arbitrárias e J é ruído. Assim, NBRP − Straight isola o replanejamento guiado pela crença | Prior do mapa em t=0; amostrar M partículas |
| N4 | 07/12 | Oracle principal = **no ponto de troca** (Straight até τ/T0, depois o melhor dos 8 rumos); oracle em t=0 só como referência | Por N3, o NBRP não decide em t=0 | Manter só o oracle em t=0 |
| N5 | 07/12 | J pesado por **(1 − m)** nas duas células previstas, com m = prior EMS independente (`change_prior.py`). Ablação com e sem prior | Descontar diferenças em células provavelmente alagadas. Reutiliza infraestrutura sem ler a imagem pós-evento | Descritor ft como única defesa; tratar só como limitação |
| N6 | 07/12 | NBRP = Variante A + prior. Ablações: sem prior, Variante B, λ_rev = 0 e multi-passo sem restrição (K = 1, λ_rev = 0) | Cobre as perguntas do método em poucas linhas da tabela | Escolher A ou B no treino; só B |
| N7 | 07/12 | **H e K fixos em metros.** Sensibilidade só post-hoc, rotulada assim, sem reescolha | Físicos (voo/footprint); não exige conhecer o tamanho da janela | Proporcionais à janela; eliminar K |
| N8 | 07/12 | Critério **hierárquico com Holm** (§2) | O critério "sucesso OU tempo" em 5 cenários dava ~10 formas de passar | Métrica composta; cenário primário único |
| N9 | 07/12 | **Altitude adaptativa fora do escopo.** NBRP só a 100 m; comparador primário = Straight 100 m; Straight 150 m como referência | Comparação na mesma altitude; um hiperparâmetro a menos (T_stall) | Comparar com max(Straight 100, 150); manter como ablação |
| N10 | 07/12 | ~~Canoas UAV real no Holm primário, com bootstrap por blocos espaciais~~ **(substituída por N20)** | 1000 episódios vêm de 64 janelas 40×40 com passo de 5 células (125 m), ~85% de sobreposição entre vizinhas; o bootstrap por janela daria IC estreito demais | Tirar do primário; manter bootstrap por janela |
| N11 | 07/12 | Novidade = **restrição estrutural (raios sem revisita) + prior de mudança + dados reais**. O critério de desambiguação é admitido como clássico (AML 1998) | Evitar alegação de novidade frágil em revisão de Robótica Móvel | Vender J_div como novo |
| N12 | 07/12 | **Sem PPO + memória de cobertura;** método 100% training-free | Os pilotos v3 falharam em todos os gates de aprendizado; o tempo vai para o gate, o método e a estatística | Ablação PPO opcional ou obrigatória |
| N13 | 07/12 | **Plano B:** se o oracle mostrar espaço só em tempo, o desfecho primário vira a curva Sucesso × Orçamento. A troca é registrada **depois do oracle e antes de rodar o NBRP** | Mantém a troca pré-especificada em relação ao NBRP | Resultado negativo como achado; mudar de método |
| N14 | 07/12 | Artigo: diagnóstico em 1 tabela + 1 figura (~1,5 p.); PPO, L0–L3 e MOPPO em material suplementar | Caber método + oracle + ablações em 8 páginas | Cortar o PPO quase todo; decidir depois |
| N15 | 07/12 | Notação: descritor = z_c; m = prior de mudança | Na v1 da proposta, m_c (descritor) colidia com m_x (prior) do código | — |
| N16 | 07/12 | Raio previsto a partir de cada hipótese c_i rebate na borda da janela vista a partir de c_i. revisit(d) = nº de células de 𝒱_t atravessadas pelo raio nos próximos H passos | Definições que faltavam na v1 | — |
| N17 | 07/12 | Cronograma: **a definir** | Decisão do Vitor | Marcos fixos agora |
| N18 | 07/12 | Peso do prior com **piso**: w(x) = 1 − 0,8·m_x (ε = 0,2), aplicado às duas células previstas. **ε fixado a priori, fora da calibração** | Checagem do prior: `canoas_prior_25m.npy` cobre 100% da caixa CBPMESP (rows 78:164, cols 100:348), mas 89,7% da área tem m ≥ 0,5 (média 0,896). Com (1 − m) puro, J zera onde m = 1 (empates) e λ_rev, calibrado no Taquari (prior médio 8%), domina. ε não é identificável no Taquari | (1 − m) puro; max(0,1; 1 − m) (descontínuo na derivada, mesmo efeito) |
| N19 | 07/12 | **τ = 0,5** (massa das top-M, com **M = 8** no gatilho) e **T0 = 8 passos (400 m)**, fixados a priori e congelados também no NBRP (fora da calibração). Troca quando massa ≥ τ **ou** t ≥ T0 | O oracle no ponto de troca precisa do ponto de troca antes da calibração; assim ele mede exatamente o teto do NBRP final | Vários pontos de troca (teto otimista); calibrar τ/T0 antes do gate |
| N20 | 07/12 | **Canoas UAV real sai do Holm e vira descritivo**, reportado por bloco espacial: **W** (col0 ≤ 115; 8 janelas), **E1** (245 ≤ col0 ≤ 265), **E2** (col0 ≥ 270). Por bloco: Δ sucesso e Δ falsa com IC por bootstrap de seeds → janelas dentro do bloco | As 64 janelas formam só 2 aglomerados (oeste, 8; leste, 56), com ~3 blocos efetivamente independentes. Um bootstrap com 3 blocos dá IC degenerado | Manter no Holm com IC por seeds (otimista); critério de sinal nos 3 blocos |

## 2. Critérios pré-especificados

### 2.1 Gate de teto (antes de implementar o NBRP) — **CONCLUÍDO (07/12/2026): `PLANO_PRINCIPAL`**
- **Resultado oficial (`scripts/v4_nbrp_oracle_gate.py`, 1000 episódios pareados, GPU T4):**
  - `taquari_S2_L3`: Straight 89,9% · Null-8 99,8% · Oracle(troca) 100,0% · $\Delta_s = +0{,}20$ p.p. · $\Delta_t = 0{,}0\%$
  - `poa_ilhas_P1`: Straight 79,1% · Null-8 83,4% · Oracle(troca) 99,3% · **$\Delta_s = +15{,}90$ p.p.** · **$\Delta_t = +24{,}2\%$**
  - `poa_centro_P1`: Straight 67,9% · Null-8 75,0% · Oracle(troca) 99,7% · **$\Delta_s = +24{,}70$ p.p.** · **$\Delta_t = +27{,}3\%$**
  - `canoas_sat_C1`: Straight 64,5% · Null-8 70,0% · Oracle(troca) 97,8% · **$\Delta_s = +27{,}80$ p.p.** · **$\Delta_t = +33{,}3\%$**
  - `canoas_uav_C1`: Straight 35,5% · Null-8 50,8% · Oracle(troca) 87,3% · **$\Delta_s = +36{,}50$ p.p.** · $\Delta_t = +6{,}7\%$
- **Veredito:** 4/5 cenários com $\Delta_s \ge 5$ p.p. (e 3/5 com $\Delta_t \ge 20\%$) → **`PLANO_PRINCIPAL`** (desfecho primário = sucesso).

### 2.2 Calibração (fixada em 07/12/2026, antes de rodar o NBRP)
- **Conjunto:** faixa de **treino** de `taquari_S2_L3` (200 episódios pareados, `seeds = 50000 + i`, disjuntos dos de teste `2024 + i`).
- **Parâmetros congelados a priori (N18–N19):** $\tau = 0{,}5$, $M_{\text{trig}} = 8$, $T_0 = 8$ passos, $\varepsilon = 0{,}2$, $\gamma = 0{,}95$.
- **Grade de calibração (27 configurações):**
  - $H \in \{4, 6, 8\}$ passos ($200, 300, 400\text{ m}$);
  - $K \in \{4, 6, 8\}$ passos ($200, 300, 400\text{ m}$);
  - $M = 8$ picos (fixado igual ao gatilho, com sensibilidade a $M=16$ opcional na análise post-hoc);
  - $\lambda_{\text{rev}} \in \{0{,}05, 0{,}2, 0{,}8\}$.
- **Regra de escolha:** maximizar `sucesso − falsa_localização` no treino; empate → menor tempo médio de voo nos sucessos. Os valores escolhidos são congelados em `nbrp_calibration.json` antes de qualquer avaliação em teste.

### 2.3 Avaliação NBRP vs. Straight (100 m)
- **Primário:** Δ sucesso nos **4 cenários de satélite** (1–4), Holm (α = 0,05). Um cenário é contado como ganho se o IC 95% da diferença pareada estiver inteiramente > 0 e o p ajustado por Holm for < 0,05. Também exige **não inferioridade em falsas localizações:** limite superior do IC 95% de Δ falsa ≤ **+2 p.p.**
- **Secundário** (só nos cenários em que o primário não é pior): tempo/distância nos sucessos e a curva Sucesso × Orçamento (60, 120, 180 s).
- **IC:** bootstrap hierárquico seeds → janelas (B = 2000) nos cenários 1–4.
- **Canoas UAV real (descritivo, N20):** Δ sucesso e Δ falsa por bloco (W, E1, E2), IC por bootstrap seeds → janelas dentro do bloco; sem veredito, frase fixa "evidência descritiva, ~3 regiões independentes".
- **Ablações:** descritivas (Δ vs. NBRP com IC), sem Holm.
- **Sob o Plano B:** o primário troca para a área sob a curva Sucesso × Orçamento, com as mesmas regras de Holm e de não inferioridade em falsas localizações.
