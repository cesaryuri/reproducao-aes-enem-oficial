"""
Etapa 1: Carregamento, Limpeza, Divisão Anti-Leakage e Análise Exploratória (Figuras 1 e 2)
Reproduz a Seção 3 (Official ENEM Essays Dataset) e a divisão da Seção 4 (pág. 163-165).
"""
import ast
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import (
    RAW_CSV_PATH,
    TRAIN_CSV_PATH,
    TEST_CSV_PATH,
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    RESULTS_DIR,
    HF_OFFICIAL_CSV_URL,
    TRAIN_YEARS,
    TEST_YEARS,
    COMPETENCIES,
)


def baixar_dataset_se_necessario():
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_CSV_PATH.exists():
        print(f"Baixando dataset oficial de {HF_OFFICIAL_CSV_URL} ...")
        urllib.request.urlretrieve(HF_OFFICIAL_CSV_URL, RAW_CSV_PATH)
        print(f"Salvo em: {RAW_CSV_PATH}")
    else:
        print(f"Dataset oficial já encontrado em: {RAW_CSV_PATH}")


def arredondar_piso_40(nota: float) -> int:
    """
    Regra de arredondamento para o treino (Seção 4, pág. 165):
    Converte notas na escala de 20 pontos (ex: 60, 100, 140) para o múltiplo
    inferior mais próximo de 40 (ex: 40, 80, 120), compatível com o espaço de
    saída dos modelos pré-treinados (classes 0..5).
    """
    return int((int(nota) // 40) * 40)


def preparar_dados() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    baixar_dataset_se_necessario()
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_CSV_PATH)
    df["ano"] = df["ano"].astype(float).astype(int)

    # Faz o parsing da coluna 'notas' (ex: "[120, 120, 160, 160, 160]") para C1..C5
    parsed_scores = df["notas"].apply(ast.literal_eval)
    for idx, comp in enumerate(COMPETENCIES):
        df[comp] = parsed_scores.apply(lambda s: int(s[idx]))
        # Coluna auxiliar com arredondamento floor (usada APENAS no treinamento)
        df[f"{comp}_floor"] = df[comp].apply(arredondar_piso_40)
        df[f"{comp}_class"] = df[f"{comp}_floor"] // 40

    df["nota_final"] = df[COMPETENCIES].sum(axis=1)

    # Divisão temporal anti-leakage por ano (Seção 4, pág. 165)
    df_train = df[df["ano"].isin(TRAIN_YEARS)].reset_index(drop=True)
    df_test = df[df["ano"].isin(TEST_YEARS)].reset_index(drop=True)

    df_train.to_csv(TRAIN_CSV_PATH, index=False)
    df_test.to_csv(TEST_CSV_PATH, index=False)

    print("\n=== RESUMO DO DATASET OFICIAL DO ENEM ===")
    print(f"Total de redações: {len(df)} (esperado no artigo: 157)")
    print(f"Treino ({TRAIN_YEARS}): {len(df_train)} redações (esperado: 114)")
    print(f"Teste  ({TEST_YEARS}): {len(df_test)} redações (esperado: 43)")
    print("\nDistribuição por ano:")
    print(df["ano"].value_counts().sort_index().to_string())
    print("\nEstatísticas das notas finais (0-1000):")
    print(df["nota_final"].describe().round(2).to_string())

    return df, df_train, df_test


def gerar_figuras_exploratorias(df: pd.DataFrame):
    """Reproduz a Figura 1 (Distribuição das notas finais) e a Figura 2 (Boxplot por competência)."""
    # Figura 1: Distribuição das Notas Finais
    plt.figure(figsize=(8, 4.8))
    plt.hist(df["nota_final"], bins=20, color="#2E7D32", alpha=0.75, edgecolor="white")
    plt.title("Figura 1 (Reprodução): Distribuição das Notas Finais no ENEM Oficial (n=157)")
    plt.xlabel("Nota Final (0 a 1000)")
    plt.ylabel("Frequência")
    plt.xlim(0, 1020)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig1_path = RESULTS_DIR / "fig1_distribuicao_notas.png"
    plt.savefig(fig1_path, dpi=150)
    plt.close()

    # Figura 2: Boxplot por Competência (C1-C5)
    plt.figure(figsize=(8, 4.8))
    data_comps = [df[c].values for c in COMPETENCIES]
    bp = plt.boxplot(data_comps, tick_labels=COMPETENCIES, patch_artist=True)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    plt.title("Figura 2 (Reprodução): Distribuição das Notas por Competência (C1–C5)")
    plt.xlabel("Competência")
    plt.ylabel("Nota (0 a 200)")
    plt.yticks(range(40, 220, 20))
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig2_path = RESULTS_DIR / "fig2_notas_por_competencia.png"
    plt.savefig(fig2_path, dpi=150)
    plt.close()

    print(f"\nFiguras salvas em:\n - {fig1_path}\n - {fig2_path}")


if __name__ == "__main__":
    df_all, _, _ = preparar_dados()
    gerar_figuras_exploratorias(df_all)
