# Fase A, etapa 5: escolha das classes de DP pelas quebras (24/12/2026)

Notebook `notebooks/phase_a/05_escolha_das_classes.ipynb`. A análise principal não mudou. Os IC são por bootstrap por blocos de 16 km (36–37 blocos, B = 999). A estabilidade usa B = 199.

## 1. Quebras comuns × separadas (modelo conjunto 2010 + 2022)

| Máscara de 2022 | Quebras comuns (hab/ha) | 2010 separado | 2022 separado | Diferença 2022 − 2010 (IC 95%) |
|---|---|---|---|---|
| Classe 24 (mesma de 2010) | **20,7 (16,5–34,0) e 158,9 (132,6–202,8)** | 21,8 e 169,3 | 20,3 e 155,8 | 1ª: −1,5 (−8,0 a 2,9); 2ª: −13,5 (−44,2 a 6,7) |
| IBGE | 6,5 (4,9–9,7) e 147,0 (118,2–171,3) | 21,8 e 169,3 | 4,8 e 146,7 | 1ª: −17,0 (−28,8 a −11,4); 2ª: −22,7 (−61,2 a −2,5) |

- **Com a mesma máscara nos dois anos:**
  - os IC das diferenças contêm zero, então as quebras de 2010 e 2022 não diferem;
  - o teste F ingênuo concorda: p = 0,079;
  - um par comum, ≈ 21/159 hab/ha, serve aos dois anos.
- **Com a máscara do IBGE em 2022:**
  - as quebras diferem, sobretudo a 1ª (4,8 contra 21,8);
  - essa diferença vem da troca de máscara, não de uma mudança entre os anos.

## 2. Estabilidade: 2 quebras superam 1 na validação cruzada por blocos?

| Conjunto | N | 2 quebras (IC 95%) | Fração das reamostragens com 2 > 1 | Ganho mediano de EQM |
|---|---:|---|---:|---:|
| 2010, 200 m | 41.317 | 21,8 (16,4–33,5) / 168,6 (131,2–223,0) | 99,5% | 0,6% |
| 2022 classe 24, 200 m | 43.471 | 20,3 (16,3–34,0) / 155,8 (129,8–188,2) | 100% | 1,5% |
| 2022 IBGE, 200 m | 47.024 | 4,8 (4,0–6,2) / 146,9 (124,6–185,7) | 100% | 2,1% |
| 2010, 1 km | 1.786 | 8,1 (1,0–49,1) / 42,4 (12,2–280,8) | 59% | 0,1% |
| 2022 IBGE, 1 km | 1.929 | 9,6 (5,1–28,2) / 159,2 (108,6–255,7) | 72% | 0,2% |

- Em 200 m, o modelo de 2 quebras vence quase sempre, mas o ganho de previsão é pequeno, de 0,6% a 2%.
- Em 1 km, as quebras são instáveis: os IC cobrem quase toda a faixa de DP, e 2 quebras vencem só em 59–72% das reamostragens.
- **O par depende da escala:** ele vale para células de 200 m, e o resultado de 1 km (MAUP) deve ser relatado como limitação.

## 3. Impacto no mapa de prioridade de 2022 (base de 2022, máscara do IBGE; NDVI baixo < 0,3)

| Classe | 47/95 (atual) | 20,7/158,9 (quebras comuns) |
|---|---|---|
| DP alta | 22.309 células; 892,4 km²; 16.317.209 hab (81,8%) | 11.205; 448,2 km²; 10.767.080 hab (54,0%) |
| DP média | 8.930; 357,2 km²; 2.534.201 hab (12,7%) | 25.942; 1.037,7 km²; 8.864.080 hab (44,4%) |
| DP baixa | 15.785; 631,4 km²; 1.097.747 hab (5,5%) | 9.877; 395,1 km²; 317.997 hab (1,6%) |
| (a) DP alta e NDVI baixo | 17.175; 687,0 km²; 12.863.980 hab | 9.190; 367,6 km²; 8.828.731 hab |
| (b) Prioridade 3 da matriz atual | 26.606; 1.064,2 km²; 17.561.015 hab | 25.163; 1.006,5 km²; 16.282.576 hab |

- **Classe alta:** com o par novo, a classe alta cai à metade em área e passa de 82% para 54% da população. A combinação "DP alta e NDVI baixo" cai de 687 para 368 km².
- **Prioridade 3:** pela matriz atual, a prioridade 3 quase não muda (1.064 → 1.007 km²), porque a DP média com NDVI baixo também conta como 3.

## 4. Validação cruzada espacial (quebras em metade dos blocos, correlações na outra metade; 50 repetições)

| Conjunto | Classes | r na classe baixa | r na média | r na alta |
|---|---|---:|---:|---:|
| 2010 | quebras (≈ 22/170) | 0,00 (−0,07 a 0,06) | −0,37 (−0,42 a −0,32) | −0,08 (−0,13 a −0,03) |
| 2010 | 47/95 | −0,12 | −0,16 | −0,17 |
| 2022 classe 24 | quebras (≈ 20/156) | 0,00 (−0,05 a 0,04) | −0,39 (−0,44 a −0,35) | −0,01 (−0,07 a 0,04) |
| 2022 classe 24 | 47/95 | −0,15 | −0,19 | −0,09 |
| 2022 IBGE | quebras (≈ 5/144) | +0,12 | −0,54 | −0,02 |

Os valores entre parênteses vão do percentil 5 ao 95 das repetições.

- Fora da amostra em que as quebras foram estimadas, o padrão se mantém:
  - abaixo de ~21 hab/ha e acima de ~160 hab/ha, o NDVI praticamente não varia com a DP;
  - entre as duas quebras está quase toda a relação negativa.
- Com 47/95, as três classes mostram relações fracas e parecidas.
- **Ressalva:** isso confirma o desenho das classes fora da amostra. Não é uma prova independente de causa, porque a relação continua vindo do mesmo NDVI × DP.
