# Reprodução Passo a Passo — *Evaluating Automated Scoring Models on Official ENEM Essays* (PROPOR 2026)

> **Universidade Federal Rural de Pernambuco (UFRPE) — Unidade Acadêmica de Belo Jardim (UABJ)**  
> **Disciplina:** Mineração de Texto | **Professor:** Dr. Anderson Cavalcanti  
> **Artigo reproduzido:** Laís Nuto Rossman, Igor Cataneo Silveira e Denis Deratani Mauá (IME-USP), *Proceedings of the 17th International Conference on Computational Processing of Portuguese (PROPOR 2026)*, ACL Anthology, págs. 161–171.

---

## 1. Links Oficiais (Artigo, Dataset, Modelos e Código Base)

A maior parte dos artefatos deste artigo está publicada no **Hugging Face** dos autores (`laisnuto` e `kamel-usp`), e o código base do laboratório está no **GitHub**:

| Recurso | Plataforma | Link Oficial |
| :--- | :---: | :--- |
| **Artigo Original (PROPOR 2026)** | ACL Anthology | [aclanthology.org/2026.propor-1.16](https://aclanthology.org/2026.propor-1.16/) |
| **Dataset Oficial (157 redações ENEM)** | Hugging Face | [laisnuto/self-collected-ENEM-dataset-with-prompts-and-text-support](https://huggingface.co/datasets/laisnuto/self-collected-ENEM-dataset-with-prompts-and-text-support) |
| **Modelos Fine-tuned Oficiais (`Pretrained FT` e `Exclusive FT`)** | Hugging Face | [huggingface.co/laisnuto](https://huggingface.co/laisnuto) (30 checkpoints: 3 arquiteturas × 5 competências × 2 cenários) |
| **Modelos Pré-treinados em Simulados (`Zero-shot`, JBCS 2025)** | Hugging Face | [huggingface.co/kamel-usp](https://huggingface.co/kamel-usp) (15 checkpoints: 3 arquiteturas × 5 competências) |
| **Dataset de Simulados (PROPOR 2024)** | Hugging Face | [kamel-usp/aes_enem_dataset](https://huggingface.co/datasets/kamel-usp/aes_enem_dataset) |
| **Repositório Base de Código (IME-USP)** | GitHub | [github.com/kamel-usp/aes_enem](https://github.com/kamel-usp/aes_enem) |
| **Ferramenta de Complexidade Textual (NILC-Metrix)** | GitHub | [github.com/nilc-nlp/nilc-metrix](https://github.com/nilc-nlp/nilc-metrix) |

### Mapeamento Exato dos 45 Checkpoints dos Encoders (3 Arquiteturas × 3 Cenários × 5 Competências)

| Arquitetura Base (~110M params) | Cenário 1: Zero-shot (só simulados) | Cenário 2: Pretrained FT (simulado + oficial) | Cenário 3: Exclusive FT (só oficial) |
| :--- | :--- | :--- | :--- |
| **BERTuguês** (`ricardoz/BERTugues-base-portuguese-cased`) | `kamel-usp/jbcs2025_BERTugues-base-portuguese-cased-encoder_classification-{C1..C5}-essay_only` | `laisnuto/finetuning-with-official-enem-essays-jbsc-bertugues-{C1..C5}` | `laisnuto/finetuning-with-official-enem-essays-bertugues-{C1..C5}` |
| **BERTimbau** (`neuralmind/bert-base-portuguese-cased`) | `kamel-usp/jbcs2025_bertimbau_base-{C1..C5}` | `laisnuto/finetuning-with-official-enem-essays-jbsc-bertimbau-{C1..C5}` | `laisnuto/finetuning-with-official-enem-essays-bertimbau-{C1..C5}` |
| **mBERT** (`google-bert/bert-base-multilingual-cased`) | `kamel-usp/jbcs2025_mbert_base-{C1..C5}` | `laisnuto/finetuning-with-official-enem-essays-jbsc-mbert-{C1..C5}` | `laisnuto/finetuning-with-official-enem-essays-mbert-{C1..C5}` |

---

## 2. Status do Projeto: O Que Foi Feito vs. O Que Falta / É Opcional

### ✅ Já Concluído e Validado Localmente
1. **Etapa 1 — Dataset e Divisão Anti-Leakage (`src/etapa1_dados.py`):**
   - Download real do dataset oficial (`157` redações, 8 edições do ENEM: 2016–2024).
   - Split temporal exato por ano: **`train.csv` (114 redações: 2019, 2020, 2021, 2024)** e **`test.csv` (43 redações: 2016, 2018, 2022, 2023)**, evitando *prompt leakage*.
   - Conversão de notas na escala de 20 pontos para classes `0..5` via arredondamento de piso (*floor*) múltiplo de 40 (usado apenas no treino).
   - Geração das **Figuras 1 e 2** (`results/fig1_distribuicao_notas.png` e `results/fig2_notas_por_competencia.png`), evidenciando média de **839,49** e mediana de **900,00**.
2. **Etapa 2 — Análise de Complexidade Textual / RQ1 (`src/etapa2_analise_textual.py`):**
   - Reprodução da **Tabela 1** (`results/tabela1_estatisticas_linguisticas.csv`) com médias praticamente idênticas às do artigo (ex: 11,89 sentenças/redação vs 11,9; TTR 0,583 vs 0,581; 2,53 vírgulas/sentença vs 2,53).
   - Regressão Linear Múltipla com padronização **z-score** para cada competência C1–C5 (`results/rq1_regressao_linear_zscore.csv`).
3. **Etapa 3 — Métricas, Escalas e Bootstrap (`src/etapa3_metricas.py`):**
   - Implementação fiel de **QWK** (com escala explícita `labels=range(0, 201, 20)` para `no_changes` e `[0, 40, 80, 120, 160, 200]` para 40 pts), **Weighted F1**, os **4 protocolos de arredondamento do Apêndice A** (`no_changes`, `duplicate`, `floor`, `ceiling`) e **Bootstrap Resampling** (1.000 reamostragens, IC 95%).
4. **Etapa 4 — Avaliação dos Checkpoints Oficiais para BERTuguês (`src/etapa4_avaliacao_modelos.py`):**
   - Inferência real nos 15 checkpoints do **BERTuguês** (`kamel-usp` e `laisnuto`) sobre as 43 redações oficiais de teste.
   - **Reprodução 100% exata até a 3ª casa decimal** das Tabelas 2, 3, 4, 5 e 6 do artigo (salvas em `results/`).
5. **Etapa 5 — Código de Fine-Tuning Implementado (`src/etapa5_treino_finetuning.py`):**
   - Implementação completa do protocolo de treinamento (4-Fold CV estratificado por ano + Grid Search `lr=1e-5`, `batch_size ∈ {16, 32}`, `epochs ∈ {8, 12, 16}`), pronto para execução em GPU/Colab.
6. **Notebook Didático e Relatório (`notebooks/Reproducao_Passo_a_Passo_ENEM_AES.ipynb` e `results/relatorio_reproducao.md`).**

### ⏳ O Que Falta / Próximos Passos Opcionais
1. **Completar a Etapa 4 para `BERTimbau` e `mBERT` (30 checkpoints restantes):**
   - Já está 100% programado — basta rodar `python src/etapa4_avaliacao_modelos.py --models bertugues bertimbau mbert` (leva ~10–15 min em CPU ou ~2 min em GPU no Colab; exige ~12 GB de espaço temporário no cache do Hugging Face).
2. **Rodar a Etapa 5 (Re-treinamento do zero em GPU / Google Colab):**
   - O script `src/etapa5_treino_finetuning.py` já está pronto. Por ser CPU-only na máquina local, recomenda-se rodar em GPU T4 gratuita no **Google Colab** (~3 min por competência) para comparar os resultados re-treinados por vocês com os checkpoints originais (lembrando que pequenas variações estocásticas por *random seed* são normais no re-treinamento).
3. **Avaliação complementar com GPT-4o (Opcional):**
   - Exige chave paga da API da OpenAI (`OPENAI_API_KEY`) usando o prompt *"Student"* em zero-shot (Barbosa et al., 2025).
4. **Extração completa das 72 métricas via NILC-Metrix oficial (Opcional):**
   - A Etapa 2 atual reproduz fielmente todas as 9 métricas da Tabela 1 e features de regressão sem dependências pesadas (como `spaCy` + modelos linguísticos grandes). Caso deseje rodar o pacote `nilc-metrix` completo, basta seguir o repositório `github.com/nilc-nlp/nilc-metrix`.

---

## 3. Estrutura Organizada do Projeto

```text
reproducao-aes-enem-oficial/
├── README.md                                        # Documentação completa do projeto
├── requirements.txt                                 # Dependências Python
├── .gitignore                                       # Ignora .venv, __pycache__ e pesos pesados
├── data/
│   ├── raw/
│   │   └── official_enem_essays.csv                 # Dataset oficial (157 redações, Hugging Face)
│   └── processed/
│       ├── train.csv                                # 114 redações (2019, 2020, 2021, 2024)
│       └── test.csv                                 # 43 redações (2016, 2018, 2022, 2023)
├── src/
│   ├── config.py                                    # Constantes, split por ano e IDs dos 45 modelos HF
│   ├── etapa1_dados.py                              # Download, limpeza, floor rounding e Figuras 1 e 2
│   ├── etapa2_analise_textual.py                    # Tabela 1 + Regressão Linear com z-score (RQ1)
│   ├── etapa3_metricas.py                           # QWK, Weighted F1, Apêndice A e Bootstrap (IC 95%)
│   ├── etapa4_avaliacao_modelos.py                  # Inferência nos checkpoints HF -> Tabelas 2 a 6
│   ├── etapa5_treino_finetuning.py                  # Fine-tuning completo (4-Fold CV + Grid Search)
│   └── gerar_notebook.py                            # Script gerador do notebook didático
├── notebooks/
│   └── Reproducao_Passo_a_Passo_ENEM_AES.ipynb      # Notebook interativo (local ou Google Colab)
└── results/
    ├── fig1_distribuicao_notas.png                  # Reprodução da Figura 1 do artigo
    ├── fig2_notas_por_competencia.png               # Reprodução da Figura 2 do artigo
    ├── predicoes_teste.json                         # Cache das 43 predições reais por competência
    ├── relatorio_reproducao.md                      # Relatório consolidado com tabelas comparativas
    ├── rq1_regressao_linear_zscore.csv              # Top 5 preditores por competência
    ├── tabela1_estatisticas_linguisticas.csv        # Reprodução da Tabela 1
    ├── tabela2_qwk.csv                              # Reprodução da Tabela 2 (QWK)
    ├── tabela3_weighted_f1.csv                      # Reprodução da Tabela 3 (Weighted F1)
    ├── tabela4_variacoes_qwk.csv                    # Reprodução da Tabela 4 (ΔQWK)
    ├── tabela5_bootstrap_significancia.csv          # Reprodução da Tabela 5 (Bootstrap IC 95%)
    └── tabela6_arredondamento_qwk.csv               # Reprodução da Tabela 6 (Apêndice A)
```

---

## 4. Resumo dos Resultados Reproduzidos (BERTuguês — 100% Exato)

| Cenário | C1 | C2 | C3 | C4 | C5 | Média Reproduzida | Média Artigo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-shot** (`kamel-usp`) | 0.382 | 0.375 | 0.290 | 0.619 | 0.271 | **0.387** | **0.387** |
| **Pretrained FT** (`laisnuto`, `jbsc`) | 0.467 | 0.449 | 0.286 | 0.685 | 0.489 | **0.475** | **0.475** |
| **Exclusive FT** (`laisnuto`) | 0.073 | 0.313 | 0.150 | 0.315 | 0.020 | **0.174** | **0.174** |
| **Δ (Pretrained vs Exclusive)** | +0.394 | +0.136 | +0.136 | +0.370 | **+0.470*** | **+0.301** | **+0.301** |

*\*Estatisticamente significante via Bootstrap (IC 95%), reproduzindo exatamente a Tabela 5 do artigo.*

> **Nota Metodológica Importante:** A Etapa 4 reproduz **100% exatamente** os valores da Tabela 2 porque executa **inferência determinística** (`model.eval()` + `torch.no_grad()` + `argmax`) sobre os **pesos oficiais** publicados pelos autores nas mesmas 43 redações de teste, usando `labels=range(0, 201, 20)` no `cohen_kappa_score`. Já a Etapa 5 (re-treinamento do zero) produzirá valores muito próximos (mantendo a mesma conclusão científica), porém sujeitos a pequenas variações estocásticas de inicialização e hardware.

---

## 5. Como Executar o Projeto

### Opção A — Localmente no Windows (PowerShell)

```powershell
# 1. Entrar na pasta do projeto
cd "reproducao-aes-enem-oficial"

# 2. Criar e ativar o ambiente virtual (se ainda não existir)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Instalar dependências (CPU-only para PyTorch, leve e rápido)
pip install -r requirements.txt
# Opcional se quiser PyTorch apenas CPU:
# pip install torch --index-url https://download.pytorch.org/whl/cpu

# 4. Executar as etapas em ordem:
python src/etapa1_dados.py
python src/etapa2_analise_textual.py
python src/etapa4_avaliacao_modelos.py --models bertugues
# Para avaliar os 3 modelos completos:
# python src/etapa4_avaliacao_modelos.py --models bertugues bertimbau mbert

# 5. (Opcional - recomendado em GPU) Reproduzir o fine-tuning do zero:
python src/etapa5_treino_finetuning.py --model bertugues --competencia C5 --modo pretrained_ft
```

### Opção B — No Google Colab (Recomendado para GPU Gratuita T4)
1. Suba este repositório para o seu GitHub.
2. Abra o arquivo `notebooks/Reproducao_Passo_a_Passo_ENEM_AES.ipynb` no [Google Colab](https://colab.research.google.com) (em **Ambiente de execução > Alterar tipo de ambiente de execução > GPU T4**).
3. Execute as células em ordem — a primeira célula clona o repositório e instala as dependências automaticamente.

---

## 6. Organização de Branches Git (`main` e `develop`)

Este repositório segue o fluxo de branches:
* **`main`**: versão estável e validada pronta para entrega/apresentação ao professor.
* **`develop`**: branch de desenvolvimento contínuo para adicionar os modelos restantes (`bertimbau`, `mbert`), testes de fine-tuning na Etapa 5 e novas análises críticas.
