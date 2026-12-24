# Fase C, etapa 2 (C2): mudanças de NDVI acima do ruído

NDVI médio de janelas de 5 anos, harmonizado (Fase B), 30 m. Só conta a mudança maior que o maior entre 2σ dos pixels
pseudoinvariantes e 0,03 (decisão do Bruno, 24/12/2026). Pixels de água em um dos dois anos ficam fora.
Notebook: `notebooks/phase_c/02_mudancas_ndvi.ipynb`. Funções: `scripts/robustness/phase_c_ndvi_change.py` e `phase_c_change_figures.py`.

## Resultado principal

| Período (limiar) | Recorte | Perda (km²) | Ganho (km²) | Saldo (km²) | Perda | Ganho |
|---|---|---:|---:|---:|---:|---:|
| 2010–2022 (±0,109) | RMSP inteira | 408,1 | 287,3 | −120,8 | 5,3% | 3,7% |
| | Área urbana (IBGE 2022) | 223,5 | 130,6 | −92,9 | 10,1% | 5,9% |
| | Fora da área urbana | 184,6 | 156,7 | −27,9 | 3,4% | 2,9% |
| 2000–2022 (±0,145) | RMSP inteira | 364,7 | 469,8 | +105,1 | 4,8% | 6,1% |
| | Área urbana (IBGE 2022) | 239,3 | 160,0 | −79,3 | 10,8% | 7,2% |
| | Fora da área urbana | 125,3 | 309,8 | +184,4 | 2,3% | 5,7% |

- **Na área urbana, a perda supera o ganho em todas as versões do cálculo** (a principal e 7 testes diferentes, nos 2 períodos). É o resultado mais firme da etapa.
- **Na RMSP inteira, o sinal do saldo não é firme.** Ele muda com o limiar, a série e a correção da média. Não se deve
  escrever que a RMSP "perdeu" ou "ganhou" vegetação no total.
- **A perda está na expansão.** Dentro da área urbana de 2022, o que já era urbano em 2000 ficou quase empatado em
  2010–2022 (perda de 106,2 e ganho de 101,0 km²). O restante, 24% da área, concentra 52% da perda (117,3 km²; 22% dele perdeu NDVI).
- **Transições** (2010–2022, sem os pixels que mudaram de classe dentro das janelas): de agropecuária para urbana, 52%
  da área perdeu NDVI acima do limiar. Onde a formação natural se manteve, 0,4%.
- **Densidade** (2010–2022, área urbana, classe de 2010): a perda foi de 15,3% da área com menos de 20,7 hab/ha, 7,5%
  entre 20,7 e 158,9 e 2,7% a partir de 158,9. Nas células sem população, 19,5%.
- **Municípios** (2010–2022): as maiores proporções de perda são Itaquaquecetuba (17,0%), Vargem Grande Paulista
  (12,9%) e Ferraz de Vasconcelos (12,7%). Os maiores saldos negativos em km² são Cotia (−15,4), Guarulhos (−12,1) e Cajamar (−11,6).

## Cautelas para o texto

1. **O "ruído" inclui mudança real.** O σ da cidade que não mudou de classe (0,081 em 2010–2022) é mais de três vezes o da
   floresta estável (0,024), porque um bairro pode perder ou ganhar árvores e continuar "urbano". O limiar principal é,
   por isso, conservador e deixa de fora mudanças moderadas. Com o 2σ só da floresta (0,048), a perda na área urbana em
   2010–2022 vai de 223,5 para 549,6 km².
2. **Só 0,03 é pouco.** Com esse limiar, a RMSP teria 1.453,6 km² de perda e 1.806,7 km² de ganho em 2010–2022, muito
   disso dentro da variação dos pixels estáveis.
3. **Parte das mudanças é cauda da distribuição.** Em 2010–2022, 36% da perda e 50% do ganho da RMSP caem em pixels que
   não mudaram de classe em nenhum ano; na área urbana, 48% e 80%. Pode ser arborização ou resto de ruído; os dados não separam.
4. **Subida sem causa identificada desde 2000.** Os pixels estáveis subiram 0,022 em média entre 2000 e 2022 (floresta,
   0,031). Descontando essa média, o saldo da RMSP passa de +105,1 para −115,6 km². O ganho fora da cidade em
   2000–2022 pode vir em parte disso.
5. **Os períodos não se comparam direto.** Cada um tem o seu limiar (0,109 e 0,145).
6. **Densidade é descrição, não causa.** Onde já havia pouco verde, há menos NDVI para perder. A classe de 2010 é a do
   início do período; a de 2022 está no mesmo arquivo como comparação, e nela a menor perda na classe alta continua (5,4%).
7. **O recorte do IBGE de 2022 inclui áreas que viraram cidade no período**, então ele tende a mostrar mais perda do que a
   cidade antiga. O teste "cidade antiga × expansão" mostra o tamanho disso.
8. **NDVI não é área verde.** Perda de NDVI pode ser corte, seca, obra ou troca de cultura.

## Conferência

As mudanças médias nos pixels estáveis repetem as da Fase B, calculadas antes por outro script: floresta +0,031
(2000–2022) e +0,009 (2010–2022; Fase B: +0,008 com valores arredondados); cidade −0,002 e −0,008.

## Arquivos (`C2_*`)

| Arquivo | Conteúdo |
|---|---|
| `ruido_pseudoinvariantes.csv`, `ruido_en/pt.png` | σ por classe e limiares |
| `perda_ganho_recortes.csv`, `perda_ganho_em_estaveis.csv` | Totais por recorte e cautela 3 |
| `cidade_antiga_expansao.csv` | Já urbano em 2000 × restante |
| `municipios.csv`, `municipios_en/pt.png` | 39 municípios, inteiros e só na área urbana |
| `transicoes.csv`, `origem_da_mudanca.csv` | Por transição de uso do solo |
| `classes_densidade.csv` | Por classe de densidade de 2010 e de 2022 |
| `sensibilidade.csv` | A versão principal e os testes, por período ("só 2 sigma" coincide com a principal) |
| `mapa_perda_ganho_en/pt.png` | Mapa |
