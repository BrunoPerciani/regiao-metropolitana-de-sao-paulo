# Fase A: NDVI × densidade populacional na Grade Estatística (24/12/2026)

Rodado nos dados reais com os notebooks `notebooks/phase_a/00` a `04` (PR #8). A entrada é `cells_long.parquet` (Release data-v2.0). Os p-valores "ingênuos" tratam as células como independentes; os "corrigidos" levam em conta a autocorrelação espacial.

## Base (etapa 0)
- **Regras:** células de 200 m nos dois censos, ≥ 50% urbanas na máscara do ano, população > 0, ≥ 50% de pixels válidos estáveis, NDVI = `ndvi_media_estavel`. A máscara é a classe 24 do MapBiomas em 2010 e as Áreas Urbanizadas do IBGE em 2022.

| | 2010 | 2022 |
|---|---:|---:|
| Células | 41.317 | 47.024 |
| População nas células | 18.311.135 | 19.949.157 |
| DP mediana (hab/ha) | 95,75 | 88,25 |
| Tercis da DP (hab/ha) | 57,2 / 135,0 | 46,2 / 130,0 |
| NDVI médio | 0,307 | 0,341 |

- Ficaram de fora as células urbanas sem população: 4.888 em 2010 e 6.064 em 2022. O NDVI médio delas é 0,360 e 0,390.
- **Máscaras em 2022:** das 54.198 células ≥ 50% nas Áreas Urbanizadas do IBGE, 46.937 também são ≥ 50% classe 24 do MapBiomas. Há ainda 3.088 células que são urbanas só no MapBiomas. A concordância simples é 0,926.

## Correlações (etapa 1; p ingênuo e corrigido de Dutilleul na etapa 3)

| Ano | Classe de DP | N | r | ρ | p corrigido de r | N efetivo |
|---|---|---:|---:|---:|---:|---:|
| 2010 | todas | 41.317 | −0,438 | −0,472 | 1,6 × 10⁻¹⁴ | 279 |
| 2010 | < 47 | 11.919 | −0,122 | −0,115 | 8,3 × 10⁻⁵ | 1.030 |
| 2010 | 47–95 | 8.575 | −0,158 | −0,152 | 8,0 × 10⁻¹² | 1.860 |
| 2010 | ≥ 95 | 20.823 | −0,170 | −0,190 | 2,1 × 10⁻⁹ | 1.226 |
| 2022 | todas | 47.024 | −0,498 | −0,568 | 6,6 × 10⁻¹⁰ | 136 |
| 2022 | < 47 | 15.785 | −0,378 | −0,381 | 1,2 × 10⁻¹³ | 361 |
| 2022 | 47–95 | 8.930 | −0,195 | −0,181 | 8,3 × 10⁻¹⁵ | 1.564 |
| 2022 | ≥ 95 | 22.309 | −0,089 | −0,109 | 0,006 | 954 |

- Com a correção espacial, o N efetivo cai de dezenas de milhares para centenas, e os p sobem muitas ordens de grandeza. Mesmo assim, todas as correlações por classe de DP continuam significativas a 1%.
- **DEGURBA:** de 84% (2022) a 91% (2010) das células são "30 centro urbano" (r = −0,383 em 2010 e −0,378 em 2022, os dois significativos depois da correção). Nos estratos rurais pequenos ("11" e "12" em 2010; "11" em 2022), a correlação não é significativa.
- **2010 × 2022:** não dá para dizer que a relação ficou mais forte em 2022. Com a mesma máscara nos dois anos (classe 24), 2022 dá r = −0,416, contra −0,438 em 2010. A diferença das tabelas acima vem em parte da troca de fonte da máscara (etapa 4).

## Limiares (A2)
- **Tamanho dos blocos:** o correlograma dos resíduos fica abaixo de 0,05 só a cerca de 16 km (15,8 km em 2010 e 16,4 km em 2022). Os blocos principais têm esse lado e dão 36 e 35 blocos. Por isso o bootstrap selvagem usa os pesos de Webb, que são indicados para menos de 50 blocos. Os testes com metade (8 km, 104–114 blocos) e com o dobro (32 km, 11 blocos) do tamanho estão nas tabelas.
- **Teste sup-Wald:** max |t| = 50,7 (2010) e 52,0 (2022). O p é 0,001 com os três tamanhos de bloco (0,002 com 32 km em 2022). Esse é o menor valor possível com B = 999: há mudança de inclinação.

**Quebras (hab/ha), com IC 95% por blocos de cerca de 16 km:**

| Modelo | 2010 | 2022 |
|---|---|---|
| 1 quebra | 15,6 (11,3–26,1) | 3,8 (3,0–4,9); com a máscara classe 24: 13,8 |
| 2 quebras, 1ª | 21,8 (16,3–34,4) | 4,8 (4,1–6,3) |
| 2 quebras, 2ª | 168,6 (132,7–225,7) | 146,9 (121,2–186,4) |

- A quebra de 3,8 hab/ha de 2022 depende da máscara do IBGE. Com a classe 24 do MapBiomas, a mesma fonte de 2010, ela vai a 13,8 hab/ha (etapa 4).
- Nenhum IC contém 47 nem 95.
- A segunda quebra fica perto do tercil superior da grade (135,0 e 130,0), que cai dentro dos dois IC.
- Os IC por blocos são de 2 a 6 vezes mais largos que os do bootstrap comum. Por exemplo, a 2ª quebra de 2010 vai de 157,9 a 175,8 com o bootstrap comum.
- **Número de quebras:** os critérios discordam.
  - O BIC comum e a validação cruzada por blocos preferem 2 quebras, com ganho pequeno: em 2010, o EQM fica em 0,0097 tanto com 1 quanto com 2 quebras.
  - O BIC com N efetivo (246 em 2010; 105 em 2022) prefere 1 quebra em 2010 e nenhuma em 2022.
- **GAM:**
  - A inclinação negativa é significativa de cerca de 9 a 316 hab/ha (2010) e de 4 a 192 hab/ha (2022).
  - É mais forte perto de 84 e 75 hab/ha.
  - Acima disso a curva se achata.
  - Não há um degrau nítido: a forma é uma curva suave.

## Autocorrelação (A3)
- **I de Moran dos resíduos do OLS (k = 8):** 0,60 (2010) e 0,57 (2022), p = 0,001 nas permutações. Com a banda de 500 m, o resultado é parecido.
- **Inclinação de NDVI sobre log(DP):**

| Modelo | 2010 | 2022 |
|---|---:|---:|
| OLS | −0,040 | −0,070 |
| Erro espacial | −0,027 (λ = 0,85) | −0,034 (λ = 0,87) |
| Defasagem espacial (SAR) | −0,026 (ρ = 0,49) | −0,030 (ρ = 0,70) |

- A inclinação se mantém negativa, com IC longe de zero, mas cai à metade ou a dois terços do OLS.

## Sensibilidade (etapa 4; tabela A4_sensibilidade.csv)
- **Corte urbano:** com corte de 25%, r fica mais forte (−0,50 e −0,55); com 75%, mais fraco (−0,39 e −0,44).
- **Outras variantes:** 75% de pixels válidos, NDVI com mudança de uso, NDVI da seca e NDVI de um ano só mudam r em no máximo 0,012 e a 1ª quebra em no máximo 0,3 hab/ha.
- **2022 com a máscara MapBiomas:** r = −0,416. A 1ª quebra vai a 13,8 hab/ha, perto de 2010, e o BIC com N efetivo escolhe 1 quebra. A quebra muito baixa de 2022 (3,8) depende, portanto, da máscara do IBGE.
- **1 km (preliminar):** r = −0,54 (2010) e −0,59 (2022).

## Pontos para decisão (conversa de metodologia)
1. Os limiares 47/95 não aparecem como quebras nos dados da grade. Pela regra do plano ("rever 47/95 só se as quebras caírem longe"), isso pede uma decisão.
2. **Alcance de 16 km:**
   - deixa só cerca de 35 blocos;
   - parte desse alcance é estrutura de grande escala (gradiente centro–periferia), não ruído local;
   - os resultados se mantêm com 8 km e com 32 km.
3. **N efetivo maior que N:** em 4 testes por estrato pequeno, a fórmula de Dutilleul deu N efetivo maior que N. Nesses casos ele foi limitado a N (coluna `n_eff_raw`).
4. **Linha de 2022 abaixo de ~5 hab/ha:** a quebra baixa de 2022 é sensível à máscara. Convém não interpretá-la sem o teste com a máscara do MapBiomas.
