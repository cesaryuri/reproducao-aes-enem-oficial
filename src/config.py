"""
Configurações centrais da reprodução do artigo:
"Evaluating Automated Scoring Models on Official ENEM Essays" (PROPOR 2026)
Autores: Laís Nuto Rossman, Igor Cataneo Silveira e Denis Deratani Mauá (IME-USP)
"""
from pathlib import Path

# Diretórios do projeto
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"

RAW_CSV_PATH = DATA_RAW_DIR / "official_enem_essays.csv"
TRAIN_CSV_PATH = DATA_PROCESSED_DIR / "train.csv"
TEST_CSV_PATH = DATA_PROCESSED_DIR / "test.csv"

# Dataset oficial no Hugging Face (Nota de rodapé 1, pág. 162)
HF_OFFICIAL_DATASET_ID = "laisnuto/self-collected-ENEM-dataset-with-prompts-and-text-support"
HF_OFFICIAL_CSV_URL = (
    "https://huggingface.co/datasets/"
    "laisnuto/self-collected-ENEM-dataset-with-prompts-and-text-support/"
    "resolve/main/self_collected_enem_with_support_and_prompt.csv"
)

# Divisão temporal Anti-Leakage por ano (Seção 4, pág. 165)
# Evita prompt leakage (redações do mesmo tema nunca aparecem em treino e teste)
TRAIN_YEARS = [2019, 2020, 2021, 2024]  # 114 redações
TEST_YEARS = [2016, 2018, 2022, 2023]   # 43 redações

COMPETENCIES = ["C1", "C2", "C3", "C4", "C5"]

# Escala do ENEM: cada corretor pontua em múltiplos de 40 (6 classes: 0..5)
SCORE_CLASSES = [0, 40, 80, 120, 160, 200]

# Hiperparâmetros do Grid Search (Seção 4, pág. 165)
GRID_SEARCH_PARAMS = {
    "learning_rate": [1e-5],
    "batch_size": [16, 32],
    "epochs": [8, 12, 16],
    "n_folds": 4,  # 4-fold CV onde cada fold corresponde a 1 ano do treino
}

# Mapeamento exato dos modelos publicados no Hugging Face pelos autores:
# - Zero-shot: modelos pré-treinados apenas em simulados (Barbosa et al., 2025 / JBCS 2025)
# - Pretrained FT: pré-treinados em simulados + fine-tuning nas 114 redações oficiais
# - Exclusive FT: treinados do zero apenas nas 114 redações oficiais
HF_MODELS = {
    "bertugues": {
        "base": "ricardoz/BERTugues-base-portuguese-cased",
        "zero_shot": {
            c: f"kamel-usp/jbcs2025_BERTugues-base-portuguese-cased-encoder_classification-{c}-essay_only"
            for c in COMPETENCIES
        },
        "pretrained_ft": {
            c: f"laisnuto/finetuning-with-official-enem-essays-jbsc-bertugues-{c}"
            for c in COMPETENCIES
        },
        "exclusive_ft": {
            c: f"laisnuto/finetuning-with-official-enem-essays-bertugues-{c}"
            for c in COMPETENCIES
        },
    },
    "bertimbau": {
        "base": "neuralmind/bert-base-portuguese-cased",
        "zero_shot": {
            c: f"kamel-usp/jbcs2025_bertimbau_base-{c}"
            for c in COMPETENCIES
        },
        "pretrained_ft": {
            c: f"laisnuto/finetuning-with-official-enem-essays-jbsc-bertimbau-{c}"
            for c in COMPETENCIES
        },
        "exclusive_ft": {
            c: f"laisnuto/finetuning-with-official-enem-essays-bertimbau-{c}"
            for c in COMPETENCIES
        },
    },
    "mbert": {
        "base": "google-bert/bert-base-multilingual-cased",
        "zero_shot": {
            c: f"kamel-usp/jbcs2025_bert-base-multilingual-cased-encoder_classification-{c}-essay_only"
            for c in COMPETENCIES
        },
        "pretrained_ft": {
            c: f"laisnuto/finetuning-with-official-enem-essays-jbsc-mbert-{c}"
            for c in COMPETENCIES
        },
        "exclusive_ft": {
            c: f"laisnuto/finetuning-with-official-enem-essays-mbert-{c}"
            for c in COMPETENCIES
        },
    },
}

# Valores de referência reportados na Tabela 1 do artigo para Simulados (Mock Exams)
PAPER_TABLE1_MOCK = {
    "Characters per essay": 1653.1,
    "Words per essay": 263.8,
    "Sentences per essay": 9.7,
    "Average word length": 5.13,
    "Type-token ratio": 0.619,
    "Hapax ratio": 0.472,
    "Commas per sentence": 2.14,
    "Connectives per 100 words": 8.29,
    "Sentence length (words)": 29.4,
}

# Valores de referência reportados na Tabela 2 do artigo (QWK)
PAPER_TABLE2_QWK = {
    "mbert": {
        "zero_shot": {"C1": 0.501, "C2": 0.349, "C3": 0.447, "C4": 0.626, "C5": 0.030, "avg": 0.391},
        "pretrained_ft": {"C1": 0.456, "C2": 0.464, "C3": 0.519, "C4": 0.727, "C5": 0.000, "avg": 0.433},
        "exclusive_ft": {"C1": 0.000, "C2": 0.348, "C3": 0.000, "C4": 0.272, "C5": 0.359, "avg": 0.196},
    },
    "bertugues": {
        "zero_shot": {"C1": 0.382, "C2": 0.375, "C3": 0.290, "C4": 0.619, "C5": 0.271, "avg": 0.387},
        "pretrained_ft": {"C1": 0.467, "C2": 0.449, "C3": 0.286, "C4": 0.685, "C5": 0.489, "avg": 0.475},
        "exclusive_ft": {"C1": 0.073, "C2": 0.313, "C3": 0.150, "C4": 0.315, "C5": 0.020, "avg": 0.174},
    },
    "bertimbau": {
        "zero_shot": {"C1": 0.378, "C2": 0.253, "C3": 0.387, "C4": 0.628, "C5": 0.069, "avg": 0.343},
        "pretrained_ft": {"C1": 0.393, "C2": 0.355, "C3": 0.453, "C4": 0.658, "C5": 0.385, "avg": 0.449},
        "exclusive_ft": {"C1": 0.000, "C2": -0.023, "C3": 0.000, "C4": 0.452, "C5": 0.346, "avg": 0.155},
    },
}
