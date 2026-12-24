# Fase A, etapas 6 e 7: cidade e campo, e mapa de prioridade com nota 4 (24/12/2026)

Notebooks: `notebooks/phase_a/06_cidade_e_campo.ipynb` e `07_mapa_prioridade_2022.ipynb`. Código: `scripts/robustness/phase_a_cuts.py`. Tabelas: `A6_*.csv` e `A7_*.csv`.

## Etapa 6: três recortes com o mesmo método

| Recorte | O que entra |
|---|---|
| RMSP inteira | todas as células de 200 m com população (cidade e campo) |
| Só área urbana | ≥ 50% da célula na classe 24 do MapBiomas no ano (base principal) |
| Fora da área urbana | < 50% na classe 24 |

- Unidade: células de 200 m nos dois censos, nos três recortes.
- Classes de DP: 20,7/158,9 hab/ha. As classes 47/95 entram como sensibilidade.
- Mesmo rigor da análise principal: Dutilleul, sup-Wald e IC das quebras por bootstrap de blocos (B = 999), BIC, BIC com N efetivo, CV por blocos, GAM, Moran, erro espacial, SAR e validação fora da amostra.

### Fora da análise

- **Células de 1 km da Grade.** Elas ficam na área rural:
  - 2010: 2.884 células, 2.672 km² e 84.618 hab (0,4% da população);
  - 2022: 2.558 células, 2.356 km² e 42.155 hab.
- **Células sem população** (passam nos outros filtros):

| Recorte | 2010 | 2022 |
|---|---|---|
| RMSP inteira | 59.635 células; 2.359 km²; NDVI 0,736 | 60.519; 2.395 km²; 0,737 |
| Só área urbana | 4.888 células; 195 km²; NDVI 0,360 | 6.071; 243 km²; 0,368 |
| Fora da área urbana | 54.747 células; 2.163 km²; NDVI 0,770 | 54.448; 2.152 km²; 0,779 |

### Base e correlação geral (Pearson NDVI × DP, p corrigido de Dutilleul)

| Recorte | Ano | N | População | NDVI médio | DP mediana | r | N_eff | p corrigido |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RMSP inteira | 2010 | 66.234 | 19.062.610 | 0,454 | 33,5 | −0,651 | 35 | 2,2e−5 |
| RMSP inteira | 2022 | 66.467 | 20.584.152 | 0,446 | 41,0 | −0,637 | 41 | 8,5e−6 |
| Só área urbana | 2010 | 41.317 | 18.311.135 | 0,307 | 95,8 | −0,438 | 279 | 1,6e−14 |
| Só área urbana | 2022 | 43.471 | 19.876.084 | 0,309 | 98,0 | −0,416 | 286 | 2,4e−13 |
| Fora da área urbana | 2010 | 24.917 | 751.475 | 0,698 | 3,0 | −0,304 | 4.222 | < 1e−90 |
| Fora da área urbana | 2022 | 22.996 | 708.068 | 0,704 | 3,0 | −0,368 | 3.371 | < 1e−100 |

Na RMSP inteira, o N efetivo cai para 35–41. O gradiente cidade–campo é uma única grande estrutura espacial, então o r alto vem de poucas "observações independentes". Mesmo assim, ele continua significativo.

### Por classe de DP 20,7/158,9 (r; p corrigido)

| Recorte | Ano | Baixa (< 20,7) | Média (20,7–158,9) | Alta (≥ 158,9) |
|---|---|---|---|---|
| RMSP inteira | 2010 | −0,371 (p < 1e−13; n 29.303) | −0,473 (p < 1e−13) | −0,071 (p 0,015) |
| RMSP inteira | 2022 | −0,395 (p < 1e−13; n 27.331) | −0,483 (p < 1e−13) | −0,009 (p 0,74) |
| Só área urbana | 2010 | +0,014 (p 0,58) | −0,384 | −0,074 (p 0,013) |
| Só área urbana | 2022 | +0,009 (p 0,62) | −0,402 | −0,005 (p 0,86) |
| Fora da área urbana | 2010 | −0,252 (n 22.785) | −0,309 (n 2.103) | sem células |
| Fora da área urbana | 2022 | −0,334 (n 20.905) | −0,245 (n 2.066) | sem células |

- A classe baixa só tem relação quando o campo entra. Dentro da cidade, ela é nula.
- A classe alta é fraca ou nula em todos os recortes. Na RMSP inteira ela é praticamente a mesma da área urbana.
- **Sensibilidade com 47/95:** a classe < 47 dá r = −0,538 (2010) e −0,560 (2022) na RMSP inteira, contra −0,122 e −0,152 só na área urbana. Isso confere a estimativa rápida do coordenador (−0,55/−0,58 e −0,12/−0,16).

### Quebras (regressão segmentada em log DP; IC 95% por blocos)

| Recorte | Ano | Blocos | 1 quebra | 2 quebras | Nº de quebras (BIC / BIC-N_eff / CV) | GAM mais íngreme |
|---|---|---|---|---|---|---|
| RMSP inteira | 2010 | 17,6 km; 34 | 2,9 (1,8–4,9) | 4,1 (2,6–6,0) e 133,0 (104,8–198,2) | 2 / 0 / 2 | 22 |
| RMSP inteira | 2022 | 16,8 km; 38 | 3,4 (2,3–5,3) | 4,9 (3,6–7,1) e 139,3 (113,3–167,5) | 2 / 0 / 2 | 68 |
| Só área urbana | 2010 | 15,8 km; 36 | 15,6 (10,8–27,5) | 21,8 (16,3–33,8) e 168,6 (131,9–228,3) | 2 / 1 / 2 | 84 |
| Só área urbana | 2022 | 14,8 km; 41 | 13,8 (10,9–19,2) | 20,3 (16,6–31,2) e 155,8 (138,1–195,6) | 2 / 1 / 2 | 79 |
| Fora da área urbana | 2010 | 19,6 km; 29 | 2,1 (1,6–4,2) | 2,0 (0,7–2,7) e 19,4 (2,0–67,2) | 2 / 1 / 1 | 39 |
| Fora da área urbana | 2022 | 15,6 km; 42 | 3,4 (2,4–4,6) | 0,9 (0,2–3,1) e 4,2 (3,1–8,8) | 1 / 1 / 2 | 29 |

- O sup-Wald dá p = 0,001 nos seis casos.
- **Quebras da RMSP inteira** (só informação):
  - A 2ª quebra, de 133 a 139, tem IC que contém 158,9.
  - A 1ª quebra fica em ~4–5 hab/ha, bem abaixo de 20,7. Ela marca a passagem do campo para a ocupação, não uma mudança dentro da cidade.
  - O BIC com N efetivo escolhe 0 quebras: com N_eff ≈ 40, o ganho não paga os parâmetros.
- **Fora da área urbana:** as quebras são instáveis (IC largos, critérios discordam). Não há limiar claro.

Os IC da área urbana diferem um pouco dos de `A2_ic_quebras.csv` (por exemplo, 131,9–228,3 contra 132,7–225,7). Os valores pontuais são os mesmos. A diferença vem da semente do bootstrap, que muda com o recorte.

### Autocorrelação e regressão espacial (inclinação de NDVI em log DP)

| Recorte | Ano | Moran dos resíduos (k = 8) | OLS | Erro espacial | SAR |
|---|---|---:|---:|---:|---:|
| RMSP inteira | 2010 | 0,58 | −0,090 | −0,045 | −0,037 |
| RMSP inteira | 2022 | 0,50 | −0,089 | −0,048 | −0,039 |
| Só área urbana | 2010 | 0,60 | −0,040 | −0,027 | −0,026 |
| Só área urbana | 2022 | 0,54 | −0,045 | −0,029 | −0,028 |
| Fora da área urbana | 2010 | 0,50 | −0,028 | −0,023 | −0,023 |
| Fora da área urbana | 2022 | 0,36 | −0,029 | −0,025 | −0,025 |

Todos os Moran têm p = 0,001. Na RMSP inteira, os modelos espaciais cortam a inclinação pela metade, mais do que na área urbana (cerca de 2/3).

### Validação fora da amostra

As quebras são estimadas em metade dos blocos e as correlações medidas na outra metade, com 50 repetições. O número é a mediana do r. As classes vêm das quebras do próprio recorte.

| Recorte | Ano | Baixa | Média | Alta |
|---|---|---:|---:|---:|
| RMSP inteira (≈ 4 / 133) | 2010 | −0,09 | −0,63 | −0,08 |
| RMSP inteira | 2022 | −0,14 | −0,62 | −0,03 |
| Só área urbana (≈ 21 / 160) | 2010 | 0,00 | −0,38 | −0,09 |
| Só área urbana | 2022 | 0,00 | −0,38 | −0,01 |
| Fora da área urbana | 2010 | −0,03 | −0,23 | −0,24 |
| Fora da área urbana | 2022 | −0,04 | −0,13 | −0,35 |

### Sensibilidades

**DP = 0 incluída.** As células sem população entram com DP = 0.

| Recorte | Ano | Pearson r | Spearman ρ |
|---|---|---:|---:|
| RMSP inteira | 2010 | −0,674 | −0,744 |
| RMSP inteira | 2022 | −0,660 | −0,748 |
| Só área urbana | 2010 | −0,426 | −0,445 |
| Só área urbana | 2022 | −0,403 | −0,435 |
| Fora da área urbana | 2010 | −0,275 | −0,422 |
| Fora da área urbana | 2022 | −0,290 | −0,458 |

Todos continuam significativos com Dutilleul.

**Células de 1 km.** Aqui as células de 200 m são somadas e as de 1 km nativas entram também.

| Recorte | Ano | N | r |
|---|---|---:|---:|
| RMSP inteira | 2010 | 6.137 | −0,812 |
| RMSP inteira | 2022 | 6.198 | −0,826 |
| Só área urbana | 2010 | 1.787 | −0,539 |
| Só área urbana | 2022 | 1.905 | −0,572 |
| Fora da área urbana | 2010 | 4.350 | −0,541 |
| Fora da área urbana | 2022 | 4.293 | −0,571 |

A 1 km, as quebras ficam instáveis em todos os recortes, como já se via na etapa 5.

**Nota técnica.** Os códigos das células de 1 km usam km, não 100 m, e o N é a borda sul. Isso foi conferido: as células de 1 km encaixam nas de 200 m sem sobreposição. O `cell_xy` foi corrigido. As análises anteriores não mudam, porque só usavam células de 200 m.

## Etapa 7: mapa de prioridade de 2022 com nota 4

A base é só a área urbana de 2022: classe 24, células de 200 m (0,04 km²), DP 20,7/158,9. A matriz é a atual, com a nota 4 nova (código 13, DP alta com NDVI baixo).

| NDVI \ DP | baixa | média | alta |
|---|---|---|---|
| baixo | 2 | 3 | **4** |
| médio | 1 | 2 | 3 |
| alto | 1 | 1 | 2 |

| Regra de NDVI | Nota 1 | Nota 2 | Nota 3 | Nota 4 |
|---|---|---|---|---|
| < 0,3 / 0,6 (principal) | 5.167 cél.; 206,7 km²; 223.048 hab (1,1%) | 13.134; 525,4 km²; 3.368.039 (16,9%) | 15.980; 639,2 km²; 7.456.287 (37,5%) | **9.190; 367,6 km²; 8.828.710 (44,4%)** |
| < 0,2 / 0,6 | 6.145; 245,8 km²; 256.180 (1,3%) | 21.053; 842,1 km²; 6.821.505 (34,3%) | 13.007; 520,3 km²; 9.630.988 (48,5%) | 3.266; 130,6 km²; 3.167.411 (15,9%) |
| Tercis 0,228 / 0,346 | 14.596; 583,8 km²; 2.557.995 (12,9%) | 10.771; 430,8 km²; 4.376.503 (22,0%) | 12.397; 495,9 km²; 7.441.625 (37,4%) | 5.707; 228,3 km²; 5.499.961 (27,7%) |

- **Estimativas do coordenador conferidas:** a nota 4 dá 368 km² e 44% da população com 0,3, e 131 km² e 16% com 0,2.
- O total é de 43.471 células, 1.738,8 km² e 19.876.084 hab.
- **Saídas:**
  - `A7_mapa_prioridade_2022.png`, com as três regras;
  - `A7_prioridade_2022_celulas.csv`, com a nota por célula, para juntar à Grade pelo `ID_UNICO`.

**Limitação.** O mapa não considera renda, acesso a parques nem espaço disponível para plantio. Ele mostra onde há pouca vegetação para muita gente, não onde a intervenção é viável.

## Pendente

- O Bruno valida os resultados.
- Depois da validação, notebooks, figuras e scripts passam para inglês (regra do Bruno, 24/12).
