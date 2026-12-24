# Fase C, etapa 1 (C1): transições do uso do solo 2000–2010–2022

MapBiomas Coleção 11, seis classes, cruzamento pixel a pixel na RMSP inteira (7.946,92 km²; IBGE: 7.946,95 km²).
Notebook: `notebooks/phase_c/01_transicoes_e_sankey.ipynb`. Funções: `scripts/robustness/phase_c_*.py`.

## Resultados (RMSP inteira)

| Classe | 2000 (km²) | 2010 (km²) | 2022 (km²) | Saldo 2000–2010 | Saldo 2010–2022 |
|---|---:|---:|---:|---:|---:|
| Formação natural | 3.930,3 | 3.753,5 | 3.623,2 | −176,7 | −130,3 |
| Silvicultura | 86,9 | 168,5 | 219,1 | +81,6 | +50,6 |
| Agropecuária | 1.882,2 | 1.824,4 | 1.760,2 | −57,9 | −64,1 |
| Área urbanizada | 1.757,8 | 1.899,1 | 2.041,2 | +141,3 | +142,1 |
| Água | 249,0 | 255,2 | 245,1 | +6,2 | −10,1 |
| Outras não vegetadas | 40,7 | 46,2 | 58,0 | +5,4 | +11,8 |

- **A cidade cresceu sobretudo sobre a agropecuária:** 114,4 dos 147,4 km² ganhos em 2000–2010 (78%) e 119,4 dos
  148,2 km² em 2010–2022 (81%). A formação natural deu 31,5 (21%) e 27,8 km² (19%).
- **A formação natural perdeu 307 km² líquidos em 22 anos (−7,8%).** A maior parte da perda bruta foi para a
  agropecuária: 278,5 de 377,7 km² (74%) e 264,1 de 340,3 km² (78%).
- **Há muita troca escondida no saldo:** a formação natural perdeu 377,7 km² e ganhou 201,0 km² em 2000–2010
  (340,3 e 210,0 km² em 2010–2022).
- **O ritmo de mudança caiu:** 0,98% da RMSP por ano em 2000–2010 e 0,80% em 2010–2022. O ganho urbano foi de 14,7
  para 12,4 km² por ano.
- **Intensidade:** a expansão urbana toma agropecuária 2,6 e 2,7 vezes mais do que tomaria se crescesse por igual
  sobre toda a área não urbana, e formação natural só 0,3 vez.
- **A silvicultura foi de 87 para 219 km²**, com o maior aumento em Salesópolis nos dois períodos. Agrupada com a vegetação
  nativa, como na versão publicada, ela esconderia parte da perda.
- **Municípios:** as maiores perdas líquidas de formação natural foram em Salesópolis e Cajamar (2000–2010) e em São
  Paulo e São Bernardo do Campo (2010–2022). Cajamar perdeu 19% e depois 18% da sua.

## Cautelas para o texto

1. **Mosaico de usos.** De 81% a 90% dos fluxos entre formação natural e agropecuária, nos dois sentidos, e 87% da
   agropecuária que virou cidade passam pelo código 21, em que o MapBiomas não separa pastagem de agricultura. Não se
   deve escrever "a floresta virou lavoura (ou pasto)" a partir destes números.
2. **Idas e voltas.** 19,7% do que mudou em 2000–2010 estava de volta à classe original em 2022 (153,6 km²). Pode ser
   rotação real ou erro de classificação; estes dados não separam as duas coisas. Quase tudo (120,9 km²) é entre
   formação natural e agropecuária.
3. **Silvicultura no Sankey.** Nenhuma origem da silvicultura chega a 1% da RMSP (79,5 km²). Por decisão do Bruno
   (24/12/2026), os ganhos dela são exceção à regra e aparecem à parte: +83,7 km² em 2000–2010 (46,8 da formação natural
   e 36,9 da agropecuária) e +61,8 km² em 2010–2022 (30,9 e 30,8). São ganhos brutos; os saldos são +81,6 e +50,6. As
   demais transições pequenas somam 118,2 e 124,7 km² em "Outras transições". A legenda da figura deve citar a exceção.
4. **Área urbana de 2022.** O recorte fixo usa as Áreas Urbanizadas do IBGE. A classe 24 de 2022, agora a máscara
   principal da análise NDVI × densidade, não serve aqui: tudo dentro dela termina em "urbana" por definição. Mesmo com o
   IBGE, o recorte escolhe áreas que acabaram urbanas, então ele não mede a perda típica da RMSP. Dentro dele, a
   formação natural caiu de 145,3 para 56,1 km².
5. **Coleção 11 × Coleção 9.** A área urbana passa a ser 1.758 → 2.041 km²; os trabalhos publicados dizem 1.716 → 1.948.
6. **Sem erro de mapeamento.** As áreas são contagens de pixels, sem intervalo de confiança. Transições pequenas exigem
   cautela.

## Conferência

As 1.889 transições dos dois períodos (RMSP, área urbana e 39 municípios) são iguais às de
`phase_b/transitions.csv`, feitas antes por outro script (diferença máxima: 0,00005 km², o arredondamento).
O agrupamento das classes é o mesmo nos dois, então isso confere o cálculo, não a escolha das classes.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `C1_matrizes_transicao.csv` | de, para, km², % do recorte, % da origem; RMSP, área urbana e 39 municípios; inclui 2000–2022 direto |
| `C1_ganho_perda_troca.csv` | Ganho, perda, saldo, troca e persistência por classe |
| `C1_intensidade_*.csv` | Intensidade por período, classe e transição (% ao ano) |
| `C1_municipios.csv` | Saldos por município e período |
| `C1_trajetorias_2000_2010_2022.csv`, `C1_peso_do_mosaico.csv` | Base das cautelas 1 e 2 |
| `C1_sankey_en/pt.png`, `C1_sankey_en.svg` | Diagrama de Sankey |
| `C1_mapa_transicoes_en/pt.png` | Mapa das transições principais |
