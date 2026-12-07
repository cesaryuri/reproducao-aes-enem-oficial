# Replicação e Melhorias — *Evaluating Automated Scoring Models on Official ENEM Essays* (PROPOR 2026)

> **Universidade Federal Rural de Pernambuco (UFRPE) — Unidade Acadêmica de Belo Jardim (UABJ)**  
> **Disciplina:** Mineração de Texto (2026.2) | **Professor:** Dr. Anderson Cavalcanti  
> **Autores da Replicação e Extensão:** Ítalo Ryan Pimentel · Cesar Yuri e Silva Santos  
> **Artigo base:** Laís Nuto Rossman, Igor Cataneo Silveira e Denis Deratani Mauá (IME-USP), *Proceedings of the 17th International Conference on Computational Processing of Portuguese (PROPOR 2026)*, ACL Anthology, págs. 161–171.

---

## Entregáveis Principais

* **Artigo Completo (PDF):** [`artigo/Replicacao_e_Melhorias_AES_ENEM_Oficial.pdf`](artigo/Replicacao_e_Melhorias_AES_ENEM_Oficial.pdf)
* **Apresentação (Slides):** [`slides/apresentacao_aes_enem.pptx`](slides/apresentacao_aes_enem.pptx)
* **Vídeo da Apresentação:** [Assistir no Google Drive](https://drive.google.com/file/d/1VDvr0h35qrEaG7_ZQQ-4D6Jq0im8M_48/view?usp=sharing)
* **Notebook Passo a Passo:** [`notebooks/Reproducao_Passo_a_Passo_ENEM_AES.ipynb`](notebooks/Reproducao_Passo_a_Passo_ENEM_AES.ipynb)

---

## 1. O Que Foi Feito neste Projeto

1. **Replicação Integral (Etapas 1 a 5):**
   - Download e divisão temporal anti-leakage do dataset oficial (`157` redações oficiais do ENEM 2016–2024: `114` treino / `43` teste).
   - Reprodução da **Tabela 1** (características linguísticas) e regressão linear com z-score (**RQ1**).
   - Avaliação dos **45 checkpoints oficiais** (`BERTuguês`, `BERTimbau` e `mBERT` × *Zero-shot*, *Pretrained FT* e *Exclusive FT* × `C1–C5`), com suporte a GPU NVIDIA (CUDA), **GPU AMD no Windows (ONNX Runtime DirectML)** e CPU.
   - Reprodução **100% exata até a 3ª casa decimal** das **Tabelas 2, 3, 4, 5 (30/30 células Bootstrap) e 6 (Apêndice A)**, além das matrizes de confusão — identificando ainda três detalhes não documentados no artigo (rótulos explícitos no QWK, tokenizador base faltante no BERTimbau zero-shot e um erro de sinal na Tabela 4).
2. **Duas Melhorias Simples e Eficazes (Etapas 6 e 7):**
   - **Melhoria 1 — Valor Esperado na Escala de 20 Pontos (`EV-20`):** em vez de `argmax × 40` (que impede o modelo de prever notas intermediárias como `100`, `140` e `180`), usa a média ponderada das probabilidades `softmax` arredondada de 20 em 20 pontos, sem nenhum retreinamento. Eleva o `BERTimbau Pretrained FT` de **0,449 → 0,485 QWK** (`+0,036`), com destaque em `C1` (`0,393 → 0,561`).
   - **Melhoria 2 — Modelo Clássico (`TF-IDF + Métricas Linguísticas + Aderência ao Tema + Regressão Ridge`) na Escala de 20 Pontos + Média Simples 50/50 com o `BERTuguês`:** treinado direto na escala de 20 pontos com 4-Fold CV por ano em segundos na CPU. Sozinho atinge **QWK = 0,447** (muito acima do `Exclusive FT`, `0,174`, *p* < 0,001); combinado por média simples 50/50 com o `BERTuguês Pretrained FT`, atinge **QWK = 0,501**, **Weighted F1 = 0,446**, **MAE = 17,21 pontos**, **MAE na nota final = 53,49 pontos** e **Spearman = 0,755**.

---

## 2. Links Oficiais e Mapeamento dos 45 Checkpoints

* **Artigo Original (PROPOR 2026):** [aclanthology.org/2026.propor-1.16](https://aclanthology.org/2026.propor-1.16/)
* **Dataset Oficial (157 redações):** [laisnuto/self-collected-ENEM-dataset-with-prompts-and-text-support](https://huggingface.co/datasets/laisnuto/self-collected-ENEM-dataset-with-prompts-and-text-support)
* **Código base do laboratório (IME-USP):** [github.com/kamel-usp/aes_enem](https://github.com/kamel-usp/aes_enem)

| Arquitetura Base (~110M) | Zero-shot (`kamel-usp`) | Pretrained FT (`laisnuto`) | Exclusive FT (`laisnuto`) |
| :--- | :--- | :--- | :--- |
| **BERTuguês** (`ricardoz/BERTugues-base-portuguese-cased`) | `kamel-usp/jbcs2025_BERTugues-base-portuguese-cased-encoder_classification-{C1..C5}-essay_only` | `laisnuto/finetuning-with-official-enem-essays-jbsc-bertugues-{C1..C5}` | `laisnuto/finetuning-with-official-enem-essays-bertugues-{C1..C5}` |
| **BERTimbau** (`neuralmind/bert-base-portuguese-cased`) | `kamel-usp/jbcs2025_bertimbau_base-{C1..C5}` *(carregar tokenizador base)* | `laisnuto/finetuning-with-official-enem-essays-jbsc-bertimbau-{C1..C5}` | `laisnuto/finetuning-with-official-enem-essays-bertimbau-{C1..C5}` |
| **mBERT** (`google-bert/bert-base-multilingual-cased`) | `kamel-usp/jbcs2025_bert-base-multilingual-cased-encoder_classification-{C1..C5}-essay_only` | `laisnuto/finetuning-with-official-enem-essays-jbsc-mbert-{C1..C5}` | `laisnuto/finetuning-with-official-enem-essays-mbert-{C1..C5}` |

---

## 3. Resumo dos Resultados (Conjunto de Teste Oficial, `n = 43`)

| Método | QWK Médio | Weighted F1 | MAE Comp. | Acc ±20 | MAE Nota Final | Spearman Final |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Artigo — BERTuguês Exclusive FT | 0,174 | 0,302 | 22,70 | 67,9% | 77,21 | 0,791 |
| Artigo — BERTuguês Zero-shot | 0,387 | 0,344 | 25,67 | 62,8% | 92,09 | 0,652 |
| **Melhoria 2a — TF-IDF + Linguísticas + Ridge (20 pts)** | **0,447** | 0,358 | 18,88 | **81,9%** | 58,14 | 0,729 |
| Artigo — BERTimbau Pretrained FT | 0,449 | 0,378 | 20,28 | 73,0% | 72,56 | 0,715 |
| Artigo — BERTuguês Pretrained FT (Melhor Original) | 0,475 | 0,388 | 18,98 | 75,3% | 63,26 | 0,714 |
| **Melhoria 1 — BERTimbau Pretrained FT (EV-20)** | **0,485** | 0,281 | 21,40 | 79,1% | 71,63 | **0,757** |
| **Melhoria 2b — Média 50/50 (BERTuguês + TF-IDF Ridge)** | **0,501** | **0,446** | **17,21** | 78,6% | **53,49** | 0,755 |

---

## 4. Estrutura do Repositório

```text
reproducao-aes-enem-oficial/
├── README.md                                        # Documentação completa do projeto
├── requirements.txt                                 # Dependências Python
├── .gitignore                                       # Arquivos ignorados pelo Git
├── artigo/
│   └── Replicacao_e_Melhorias_AES_ENEM_Oficial.pdf  # Artigo completo do trabalho (PDF)
├── slides/
│   └── apresentacao_aes_enem.pptx                   # Slides oficiais da apresentação
├── data/
│   ├── raw/official_enem_essays.csv                 # 157 redações oficiais (Hugging Face)
│   └── processed/                                   # train.csv (114) e test.csv (43) por ano
├── src/
│   ├── config.py                                    # Constantes, split temporal e IDs dos 45 modelos
│   ├── etapa1_dados.py                              # Download, limpeza, floor rounding e distribuição
│   ├── etapa2_analise_textual.py                    # Tabela 1 e Regressão Linear com z-score (RQ1)
│   ├── etapa3_metricas.py                           # QWK, Weighted F1, Apêndice A e Bootstrap (IC 95%)
│   ├── etapa4_avaliacao_modelos.py                  # Avaliação dos 45 checkpoints (Tabelas 2 a 6)
│   ├── etapa5_treino_finetuning.py                  # Protocolo completo de fine-tuning (4-Fold CV + Grid Search)
│   ├── etapa6_extensoes_melhorias.py                # Propostas EV-20, TF-IDF + Ridge e Média 50/50 + Bootstrap
│   ├── etapa7_figuras_analise_erros.py              # Figuras comparativas e análise de erros por escala e ano
│   └── gerar_notebook.py                            # Gerador do notebook passo a passo
├── notebooks/
│   └── Reproducao_Passo_a_Passo_ENEM_AES.ipynb      # Notebook interativo completo
└── results/                                         # Tabelas CSV, logits, predições, relatório e figuras PNG
```

---

## 5. Como Executar

```powershell
# 1. Criar e ativar o ambiente virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependências
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Executar a replicação (Etapas 1 a 4)
python src/etapa1_dados.py
python src/etapa2_analise_textual.py
python src/etapa4_avaliacao_modelos.py --models bertugues bertimbau mbert --batch_size 16 --save-logits --clean-cache

# 4. Executar as extensões e figuras (Etapas 6 e 7)
python src/etapa6_extensoes_melhorias.py
python src/etapa7_figuras_analise_erros.py
```

**Ambiente validado:** Windows 10 (64 bits), Intel Xeon E5-2640 v3 (8C/16T), GPU AMD Radeon RX 7600 (ONNX Runtime DirectML 1.24.4), Python 3.14.7, PyTorch 2.15.0+cpu, Transformers 5.26.0, Scikit-learn 1.9.1, SciPy 1.18.1, NumPy 2.5.5, Pandas 3.1.2, Matplotlib 3.11.2. Semente fixa: `42`.
