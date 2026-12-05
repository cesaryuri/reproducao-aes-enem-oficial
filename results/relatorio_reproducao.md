# Relatório de Reprodução — *Evaluating Automated Scoring Models on Official ENEM Essays* (PROPOR 2026)

Este relatório registra os resultados **realmente executados e verificados** pela reprodução passo a passo do artigo de Rossman, Silveira & Mauá (IME-USP, PROPOR 2026).

---

## 1. Dataset Oficial e Divisão Temporal Anti-Leakage (`etapa1_dados.py`)

- **Fonte oficial (Hugging Face):** `laisnuto/self-collected-ENEM-dataset-with-prompts-and-text-support`
- **Total de redações:** **157** (exatamente como no artigo)
- **Divisão por ano (anti-leakage):**
  - **Treino (2019, 2020, 2021, 2024):** **114 redações**
  - **Teste (2016, 2018, 2022, 2023):** **43 redações**
- **Distribuição de notas finais (0–1000):** Média = **839,49** | Mediana = **900,00** | Mín = **380** | Máx = **980** (evidencia o viés para notas altas apontado nas Limitações).
- **Figuras geradas:** `results/fig1_distribuicao_notas.png` e `results/fig2_notas_por_competencia.png`.

---

## 2. Reprodução da Tabela 1 — Características Linguísticas (`etapa2_analise_textual.py`)

| Métrica | Official ENEM (Reproduzido) | Official ENEM (Artigo) | Mock Exams (Artigo) |
| :--- | :---: | :---: | :---: |
| Characters per essay | 2184.3 | 2158.3 | 1653.1 |
| Words per essay | 331.6 | 335.4 | 263.8 |
| Sentences per essay | 11.89 | 11.9 | 9.7 |
| Average word length | 5.34 | 5.28 | 5.13 |
| Type-token ratio | 0.583 | 0.581 | 0.619 |
| Hapax ratio | 0.434 | 0.431 | 0.472 |
| Commas per sentence | 2.53 | 2.53 | 2.14 |
| Connectives per 100 words | 8.10 | 7.94 | 8.29 |
| Sentence length (words) | 28.76 | 29.0 | 29.4 |

---

## 3. Reprodução Exata das Tabelas 2, 3, 4, 5 e 6 — BERTuguês (`etapa4_avaliacao_modelos.py`)

Avaliação dos 15 checkpoints reais publicados pelos autores (`kamel-usp` e `laisnuto`) nas **43 redações oficiais de teste**, utilizando a escala completa de 20 pontos (`labels=range(0, 201, 20)`) no `cohen_kappa_score(..., weights="quadratic")`.

### Tabela 2 — QWK (Reprodução 100% exata até a 3ª casa decimal)
| Cenário | C1 | C2 | C3 | C4 | C5 | Média Reproduzida | Média Artigo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-shot** (`kamel-usp`) | 0.382 | 0.375 | 0.290 | 0.619 | 0.271 | **0.387** | **0.387** |
| **Pretrained FT** (`laisnuto`, `jbsc`) | 0.467 | 0.449 | 0.286 | 0.685 | 0.489 | **0.475** | **0.475** |
| **Exclusive FT** (`laisnuto`) | 0.073 | 0.313 | 0.150 | 0.315 | 0.020 | **0.174** | **0.174** |

### Tabela 3 — Weighted F1
| Cenário | C1 | C2 | C3 | C4 | C5 | Média Reproduzida | Média Artigo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-shot** | 0.295 | 0.565 | 0.221 | 0.369 | 0.272 | **0.344** | **0.345** |
| **Pretrained FT** | 0.372 | 0.625 | 0.195 | 0.376 | 0.373 | **0.388** | **0.388** |
| **Exclusive FT** | 0.288 | 0.595 | 0.161 | 0.279 | 0.187 | **0.302** | **0.302** |

### Tabela 4 — Variações ΔQWK e Tabela 5 — Bootstrap (IC 95%)
| Competência | Δ (Pretrained FT vs Zero-shot) | Sig. Bootstrap | Δ (Pretrained FT vs Exclusive FT) | Sig. Bootstrap |
| :---: | :---: | :---: | :---: | :---: |
| **C1** | +0.085 | Não | +0.394 | Não |
| **C2** | +0.074 | Não | +0.136 | Não |
| **C3** | -0.004 | Não | +0.136 | Não |
| **C4** | +0.066 | Não | +0.370 | Não |
| **C5** | +0.218 | Não | **+0.470** | **Sim** |
| **Média** | **+0.088** | — | **+0.301** | — |

### Tabela 6 (Apêndice A) — Protocolos de Arredondamento no Pretrained FT (100% exato)
| Competência | `no_changes` | `duplicate` | `floor` | `ceiling` | Amplitude |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** | 0.467 | 0.384 | 0.501 | 0.308 | 0.193 |
| **C2** | 0.449 | 0.442 | 0.456 | 0.426 | 0.030 |
| **C3** | 0.286 | 0.263 | 0.284 | 0.246 | 0.040 |
| **C4** | 0.685 | 0.642 | 0.625 | 0.660 | 0.060 |
| **C5** | 0.489 | 0.471 | 0.491 | 0.450 | 0.041 |

---

## 4. Detalhe Técnico Importante para Explicar ao Professor

Um detalhe crucial descoberto durante a reprodução: ao chamar `cohen_kappa_score(y_true, y_pred, weights="quadratic")` no `scikit-learn`, **é obrigatório passar o parâmetro `labels=list(range(0, 201, 20))`** (para `no_changes`) e **`labels=[0, 40, 80, 120, 160, 200]`** (para os protocolos de 40 pontos). Sem esse parâmetro, o `scikit-learn` calcula distâncias quadráticas usando apenas os índices das notas presentes no teste, distorcendo o QWK quando alguma nota intermediária não aparece na amostra.

Para expandir a reprodução para os outros dois modelos (`BERTimbau` e `mBERT`), basta executar:
```powershell
.\.venv\Scripts\python.exe src\etapa4_avaliacao_modelos.py --models bertugues bertimbau mbert
```
