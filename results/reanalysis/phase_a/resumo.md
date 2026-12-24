# Fase A: NDVI × densidade populacional na Grade Estatística (versão de 24/12/2026, tarde)

A análise principal foi refeita com as decisões do Bruno de 24/12 (11h19):
- **classes de DP:** 20,7 e 158,9 hab/ha, as quebras comuns a 2010 e 2022 (etapa 5);
- **máscara urbana:** classe 24 do MapBiomas nos dois anos;
- **sensibilidade:** as Áreas Urbanizadas do IBGE em 2022 e as classes 47/95.

A rodada pode ser refeita com os notebooks `notebooks/phase_a/00` a `05` (PR #8). Nos p-valores, "ingênuo" trata as células como independentes, e "corrigido" (Dutilleul) leva em conta a autocorrelação espacial.

## Base
- **Regras:**
  - células de 200 m nos dois censos;
  - ≥ 50% da área na classe 24 do ano;
  - população > 0;
  - ≥ 50% de pixels válidos estáveis;
  - NDVI = `ndvi_media_estavel`.

| | 2010 | 2022 |
|---|---:|---:|
| Células | 41.317 | 43.471 |
| População nas células | 18.311.135 | 19.876.084 |
| DP mediana (hab/ha) | 95,75 | 98,00 |
| NDVI médio | 0,307 | 0,309 |
| Células por classe (< 20,7 / 20,7–158,9 / ≥ 158,9) | 6.518 / 24.586 / 10.213 | 6.426 / 25.846 / 11.199 |

- **Células urbanas sem população (excluídas):** 4.888 em 2010 e 6.071 em 2022, com NDVI médio de 0,360 e 0,368.
- **Concordância das máscaras em 2022:** a classe 24 e as Áreas Urbanizadas do IBGE (≥ 50%) concordam em 92,6% das células de 200 m. Há 46.937 células urbanas nas duas, 3.088 só no MapBiomas e 7.261 só no IBGE.

## Correlações e teste de Dutilleul (classes 20,7/158,9)

| Ano | Classe | N | r | ρ | p corrigido (r) | N efetivo |
|---|---|---:|---:|---:|---:|---:|
| 2010 | todas | 41.317 | −0,438 | −0,472 | 1,6 × 10⁻¹⁴ | 279 |
| 2010 | < 20,7 | 6.518 | +0,014 | +0,025 | 0,58 | 1.519 |
| 2010 | 20,7–158,9 | 24.586 | −0,384 | −0,364 | 8,0 × 10⁻¹⁴ | 352 |
| 2010 | ≥ 158,9 | 10.213 | −0,074 | −0,089 | 0,013 | 1.111 |
| 2022 | todas | 43.471 | −0,416 | −0,467 | 2,4 × 10⁻¹³ | 286 |
| 2022 | < 20,7 | 6.426 | +0,009 | +0,013 | 0,62 | 3.381 |
| 2022 | 20,7–158,9 | 25.846 | −0,402 | −0,386 | 1,3 × 10⁻¹⁵ | 364 |
| 2022 | ≥ 158,9 | 11.199 | −0,005 | −0,019 | 0,86 | 1.454 |

- **Onde está a relação:**
  - a relação negativa está na faixa intermediária;
  - abaixo de 20,7 hab/ha não há relação em nenhum dos anos;
  - acima de 158,9 hab/ha a relação é fraca em 2010 (r = −0,07, p = 0,013) e nula em 2022.
  - Isso se confirmou fora da amostra (etapa 5): com as quebras estimadas em metade dos blocos e as correlações na outra metade, o r mediano é ≈ 0,00 na classe baixa, −0,37/−0,39 na média e −0,08/−0,01 na alta.
- **Ressalva:** as classes saem do mesmo NDVI × DP. A validação fora da amostra confirma o desenho das classes, mas não é prova independente de causa.
- **2010 × 2022:** com a mesma máscara, r é −0,438 e −0,416, e as quebras não diferem entre os anos (etapa 5). Não há base para dizer que a relação se intensificou.
- **DEGURBA:** no centro urbano (30), r = −0,383 (2010) e −0,360 (2022), com p corrigido < 0,001. Nos estratos rurais 11 e 12, a correlação não é significativa.
- **Sensibilidade com 47/95:** as três classes ficam negativas e fracas, com r de −0,09 a −0,19, todas significativas após a correção. Os limites 47/95 cortam no meio da faixa onde a relação acontece.

## Limiares (A2)
- **Teste de mudança de inclinação:** sup-Wald, com p por bootstrap selvagem por blocos (B = 999).
  - 2010: max |t| = 50,7, p = 0,001.
  - 2022: max |t| = 49,3, p = 0,001.
  - Com metade e com o dobro do bloco, o p é o mesmo.
- **Blocos:** têm o alcance da autocorrelação dos resíduos, 15,8 km em 2010 e 14,8 km em 2022 (36 e 41 blocos, pesos de Webb).
- **Quebras por ano, IC 95% por blocos (hab/ha):**
  - 2 quebras:
    - 2010: 21,8 (16,3–34,4) e 168,6 (132,7–225,7);
    - 2022: 20,3 (16,4–34,7) e 155,8 (138,8–192,9);
    - os IC contêm as classes adotadas (20,7 e 158,9) e não contêm 47 nem 95.
  - 1 quebra: 15,6 (11,3–26,1) em 2010 e 13,8 (11,0–19,2) em 2022.
- **Quebras comuns aos dois anos (etapa 5):** 20,7 (16,5–34,0) e 158,9 (132,6–202,8). As diferenças entre os anos não são significativas: 1ª quebra −1,5 (−8,0 a 2,9); 2ª quebra −13,5 (−44,2 a 6,7).
- **Número de quebras:** o BIC comum e a validação cruzada por blocos escolhem 2. O BIC com N efetivo (246 e 287) escolhe 1.
  - Nas reamostragens por blocos, 2 quebras superam 1 na validação cruzada em 99,5% (2010) e 100% (2022) dos casos.
  - O ganho de previsão é pequeno: 0,6% e 1,5% do erro quadrático médio.
- **GAM:**
  - inclinação negativa significativa entre ~9 e ~316 hab/ha (2010) e entre ~6 e ~185 hab/ha (2022);
  - mais íngreme perto de 84 e 79 hab/ha;
  - curva suave, sem degrau.
- **Escala:** em 1 km as quebras são instáveis: 8,1/42,4 em 2010 e 26,1/126,9 em 2022, com IC muito largos. O par vale para 200 m, e o MAUP fica como limitação.

## Autocorrelação (A3)
- **Moran:** I de Moran dos resíduos do OLS, com k = 8: 0,60 (2010) e 0,54 (2022), p = 0,001.
- **Inclinação de NDVI sobre log(DP):**

| Modelo | 2010 | 2022 |
|---|---:|---:|
| OLS | −0,040 | −0,045 |
| Erro espacial | −0,027 (λ = 0,85) | −0,029 (λ = 0,83) |
| Defasagem espacial | −0,026 (ρ = 0,49) | −0,028 (ρ = 0,60) |

- A inclinação continua negativa, com IC longe de zero, mas fica em cerca de 2/3 do valor do OLS.

## Mapa de prioridade de 2022 (regra de NDVI atual: baixo < 0,3)

| Classe | 20,7/158,9 (adotado) | 47/95 (sensibilidade) |
|---|---|---|
| DP alta | 11.199 células; 448,0 km²; 10.763.018 hab (54,2%) | 22.346; 893,8 km²; 16.333.680 hab (82,2%) |
| DP média | 25.846; 1.033,8 km²; 8.884.719 hab (44,7%) | 9.023; 360,9 km²; 2.559.535 hab (12,9%) |
| DP baixa | 6.426; 257,0 km²; 228.347 hab (1,1%) | 12.102; 484,1 km²; 982.869 hab (4,9%) |
| DP alta e NDVI baixo | 9.190; 367,6 km²; 8.828.710 hab | 17.179; 687,2 km²; 12.865.700 hab |
| Prioridade 3 da matriz atual | 25.170; 1.006,8 km²; 16.284.997 hab | 26.655; 1.066,2 km²; 17.584.298 hab |

- **Classe alta:** com as classes novas, a classe alta tem metade da área.
- **Prioridade 3:** quase não muda, porque na matriz atual a DP média com NDVI baixo também vale 3.
- Com a máscara do IBGE, os números do par adotado são quase iguais (448,2 km² na DP alta e 1.006,5 km² na prioridade 3).

## Sensibilidade (tabela A4_sensibilidade.csv)
- **Corte urbano:** com 25%, r fica em −0,50 (2010) e −0,48 (2022); com 75%, em −0,39 e −0,36.
- **Outras variantes:** 75% de pixels válidos, NDVI com mudança de uso, NDVI da seca e NDVI de um ano só mudam r em no máximo 0,01 e as quebras em menos de 1 hab/ha.
- **Máscara do IBGE em 2022:** N = 47.024, r = −0,498. A 1ª quebra cai para 4,8 hab/ha, e o BIC com N efetivo escolhe 0 quebras. A diferença em relação a 2010 vem da troca de máscara.
- **1 km (preliminar):** r = −0,54 (2010) e −0,57 (2022).
