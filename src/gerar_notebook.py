"""
Gera um Jupyter Notebook didático e autoexplicativo (notebooks/Reproducao_Passo_a_Passo_ENEM_AES.ipynb)
para apresentar e explicar passo a passo ao professor cada etapa do artigo PROPOR 2026.
"""
from pathlib import Path
import nbformat as nbf

ROOT_DIR = Path(__file__).resolve().parent.parent
NB_PATH = ROOT_DIR / "notebooks" / "Reproducao_Passo_a_Passo_ENEM_AES.ipynb"


def criar_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# Reprodução Passo a Passo — *Evaluating Automated Scoring Models on Official ENEM Essays* (PROPOR 2026)\n\n"
        "**Disciplina:** Mineração de Texto (UFRPE / UABJ) — **Professor:** Dr. Anderson Cavalcanti  \n"
        "**Autores do artigo:** Laís Nuto Rossman, Igor Cataneo Silveira e Denis Deratani Mauá (IME-USP)\n\n"
        "Este notebook reproduz de forma organizada, didática e verificável todo o método do artigo:\n"
        "1. **Carregamento do dataset oficial (157 redações)** direto do Hugging Face da autora (`laisnuto`).\n"
        "2. **Divisão temporal anti-leakage por ano** (114 treino / 43 teste) + **Figuras 1 e 2**.\n"
        "3. **Análise de complexidade textual (RQ1):** métricas da **Tabela 1** + **Regressão Linear com z-score**.\n"
        "4. **Avaliação dos modelos publicados no Hugging Face (`kamel-usp` e `laisnuto`):** reprodução das **Tabelas 2 (QWK), 3 (Weighted F1), 4 (ΔQWK), 5 (Bootstrap IC 95%) e 6 (Apêndice A)**.\n"
        "5. **Protocolo completo de Fine-Tuning** (4-Fold CV por ano + Grid Search + arredondamento *floor*)."
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Configuração Inicial (Local ou Google Colab)\n"
        "Se estiver executando no **Google Colab**, descomente as linhas abaixo para clonar o repositório e instalar as dependências."
    ))

    cells.append(nbf.v4.new_code_cell(
        "# === DESCOMENTE ESTAS LINHAS SE ESTIVER NO GOOGLE COLAB ===\n"
        "# !git clone https://github.com/SEU_USUARIO/reproducao-aes-enem-oficial.git\n"
        "# %cd reproducao-aes-enem-oficial\n"
        "# !pip install -q -r requirements.txt\n\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "import numpy as np\n\n"
        "os.environ['HF_HUB_DISABLE_XET'] = '1'\n"
        "os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'\n\n"
        "# Adiciona a pasta src/ ao path do Python\n"
        "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "sys.path.insert(0, str(ROOT / 'src'))\n"
        "print('Diretório raiz do projeto:', ROOT)"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## Etapa 1: Dataset Oficial, Divisão Anti-Leakage e Análise Exploratória\n\n"
        "### O que é feito nesta etapa?\n"
        "- Baixa o arquivo `self_collected_enem_with_support_and_prompt.csv` do Hugging Face (`laisnuto/self-collected-ENEM-dataset-with-prompts-and-text-support`).\n"
        "- Extrai as 5 notas oficiais (`C1` a `C5`) e calcula a nota final (0–1000).\n"
        "- **Divisão temporal anti-leakage (Seção 4, pág. 165):** separa treino (**2019, 2020, 2021, 2024** -> 114 redações) e teste (**2016, 2018, 2022, 2023** -> 43 redações). Isso impede *prompt leakage* (o modelo decorar o tema do ano).\n"
        "- **Regra de escala (20 vs 40 pontos):** no treino, notas intermediárias (ex: 60, 100, 140) são arredondadas para o múltiplo de 40 inferior (*floor*) para compatibilizar com as 6 classes (`0..5`) dos modelos BERT."
    ))

    cells.append(nbf.v4.new_code_cell(
        "from etapa1_dados import preparar_dados, gerar_figuras_exploratorias\n\n"
        "df_all, df_train, df_test = preparar_dados()\n"
        "gerar_figuras_exploratorias(df_all)\n"
        "df_all[['ano', 'C1', 'C2', 'C3', 'C4', 'C5', 'nota_final']].head()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## Etapa 2: Análise de Complexidade Textual — Tabela 1 e RQ1\n\n"
        "### O que é feito nesta etapa?\n"
        "- Extrai características linguísticas (caracteres, palavras, sentenças, TTR, Hapax, vírgulas/sentença, conectivos/100 palavras e tamanho médio da sentença) e compara com os valores de simulados da **Tabela 1** do artigo.\n"
        "- Padroniza as métricas com **z-score** (`StandardScaler`) e ajusta uma **Regressão Linear** por competência (`C1`–`C5`) para responder à **RQ1** (*Quão similares são as redações de simulados e oficiais?*)."
    ))

    cells.append(nbf.v4.new_code_cell(
        "from etapa2_analise_textual import reproduzir_tabela1_e_regressao\n\n"
        "reproduzir_tabela1_e_regressao(df_all)"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## Etapa 3: Métricas (QWK, Weighted F1), Protocolos de Arredondamento e Bootstrap\n\n"
        "### Como explicar ao professor:\n"
        "- **QWK (Quadratic Weighted Kappa):** penaliza quadraticamente erros distantes (errar por 80 pts pesa muito mais que errar por 40 pts) e desconta acertos ao acaso.\n"
        "- **Weighted F1:** útil em datasets desbalanceados com viés para notas altas.\n"
        "- **Apêndice A (4 protocolos):** `no_changes` (usado na Tabela 2), `duplicate`, `floor` e `ceiling`.\n"
        "- **Bootstrap (IC 95%):** 1.000 reamostragens no teste; diferença é significante quando os intervalos de confiança não se sobrepõem."
    ))

    cells.append(nbf.v4.new_code_cell(
        "from etapa3_metricas import (\n"
        "    calcular_qwk, calcular_weighted_f1,\n"
        "    aplicar_protocolo_arredondamento, teste_significancia_bootstrap\n"
        ")\n\n"
        "# Exemplo didático rápido: nota real na escala de 20 vs predição na escala de 40\n"
        "y_real = np.array([160, 180, 140, 200, 120])\n"
        "y_pred = np.array([160, 160, 160, 200, 120])\n"
        "print('QWK (no_changes):', round(calcular_qwk(y_real, y_pred), 3))\n"
        "yt_f, yp_f = aplicar_protocolo_arredondamento(y_real, y_pred, 'floor')\n"
        "print('QWK (floor):     ', round(calcular_qwk(yt_f, yp_f), 3))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## Etapa 4: Avaliação dos Modelos do Hugging Face (Tabelas 2, 3, 4, 5 e 6)\n\n"
        "Avalia os modelos reais publicados pelos autores nos 3 cenários experimentais:\n"
        "1. **Zero-shot** (`kamel-usp/jbcs2025_*`): pré-treinados apenas em simulados.\n"
        "2. **Pretrained FT** (`laisnuto/finetuning-with-official-enem-essays-jbsc-*`): pré-treinados em simulados + fine-tuning nas 114 redações oficiais.\n"
        "3. **Exclusive FT** (`laisnuto/finetuning-with-official-enem-essays-*`): treinados apenas nas 114 redações oficiais.\n\n"
        "> *Dica:* Se já rodou `python src/etapa4_avaliacao_modelos.py`, as predições ficam em cache em `results/predicoes_teste.json` e esta célula roda instantaneamente!"
    ))

    cells.append(nbf.v4.new_code_cell(
        "from etapa4_avaliacao_modelos import avaliar_modelos\n\n"
        "# Avalia todos os 3 modelos do artigo (45 checkpoints oficiais, usa cache se já rodado)\n"
        "avaliar_modelos(['bertugues', 'bertimbau', 'mbert'], batch_size=16, save_logits=True)"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## Etapa 5: Reprodução do Treinamento (Fine-Tuning com 4-Fold CV e Grid Search)\n\n"
        "Reproduz o treinamento exato descrito na Seção 4 (pág. 165):\n"
        "- **4-Fold Cross-Validation por ano** (2019, 2020, 2021, 2024).\n"
        "- **Grid Search:** `lr = 1e-5`, `batch_size ∈ {16, 32}`, `epochs ∈ {8, 12, 16}`.\n"
        "- **Otimização:** média do QWK nos 4 folds.\n\n"
        "> *Nota:* Em CPU o treinamento completo demora bastante; recomendamos rodar esta célula no **Google Colab com GPU T4** ou usar `quick_demo=True` para demonstração."
    ))

    cells.append(nbf.v4.new_code_cell(
        "from etapa5_treino_finetuning import executar_pipeline_finetuning\n\n"
        "# Descomente para executar (recomendado em GPU / Google Colab):\n"
        "# executar_pipeline_finetuning('bertugues', 'C5', modo='pretrained_ft', quick_demo=False)"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## Etapa 6: Duas Melhorias Simples e Eficazes (Sem Data Leakage)\n\n"
        "Implementa e avalia duas melhorias diretas e fáceis de explicar:\n"
        "1. **Melhoria 1 — Valor Esperado na Escala de 20 Pontos (`EV-20`):** usa a média ponderada das probabilidades `softmax` arredondada de 20 em 20 pontos (sem retreinamento).\n"
        "2. **Melhoria 2 — Modelo Clássico (`TF-IDF + Métricas Linguísticas + Regressão Ridge` na escala de 20 pontos)** com 4-Fold CV por ano e **Combinação Simples 50/50** com o `BERTuguês Pretrained FT`.\n"
        "3. **Análise de Erros e Bootstrap Pareado:** compara múltiplos de 40 vs. notas intermediárias, desempenho por edição do ENEM e significância estatística."
    ))

    cells.append(nbf.v4.new_code_cell(
        "from etapa6_extensoes_melhorias import executar_melhorias\n"
        "executar_melhorias()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## Etapa 7: Geração das Figuras Científicas em Alta Resolução (300 DPI)\n\n"
        "Gera as 5 figuras publicadas no artigo SBC em `results/fig_artigo_*.png`."
    ))

    cells.append(nbf.v4.new_code_cell(
        "from etapa7_figuras_analise_erros import gerar_todas_figuras\n"
        "gerar_todas_figuras()"
    ))

    nb["cells"] = cells
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook didático salvo em: {NB_PATH}")


if __name__ == "__main__":
    criar_notebook()
