"""
Etapa 7: Geração de Figuras Científicas em Alta Resolução (Padrão SBC, 300 DPI)
Gera todas as figuras de replicação, matrizes de confusão e comparativos das extensões.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from config import RAW_CSV_PATH, TEST_CSV_PATH, RESULTS_DIR, COMPETENCIES
from etapa3_metricas import LABELS_20, calcular_qwk

# Estilo acadêmico limpo para publicação SBC
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig1_distribuicao_dataset(df_all: pd.DataFrame):
    """Figura 1: Distribuição das notas finais (0-1000) e boxplot por competência (C1-C5)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))

    # Painel A: Histograma + média/mediana
    ax = axes[0]
    scores = df_all["nota_final"].values
    ax.hist(scores, bins=18, color="#2E6B9E", alpha=0.82, edgecolor="white", linewidth=0.7)
    ax.axvline(np.mean(scores), color="#C0392B", linestyle="--", linewidth=1.6, label=f"Média: {np.mean(scores):.1f}")
    ax.axvline(np.median(scores), color="#1E8449", linestyle="-.", linewidth=1.6, label=f"Mediana: {np.median(scores):.0f}")
    ax.set_title("(a) Distribuição das Notas Finais (n = 157)")
    ax.set_xlabel("Nota Final (0 a 1000)")
    ax.set_ylabel("Frequência (nº de redações)")
    ax.set_xlim(300, 1020)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc")

    # Painel B: Boxplot por competência
    ax = axes[1]
    data_comps = [df_all[c].values for c in COMPETENCIES]
    bp = ax.boxplot(
        data_comps,
        tick_labels=COMPETENCIES,
        patch_artist=True,
        medianprops={"color": "#111111", "linewidth": 1.6},
        flierprops={"marker": "o", "markersize": 4, "alpha": 0.65},
    )
    palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.78)
    ax.set_title("(b) Distribuição das Notas por Competência")
    ax.set_xlabel("Competência do ENEM")
    ax.set_ylabel("Nota (0 a 200)")
    ax.set_yticks(range(40, 220, 20))
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out = RESULTS_DIR / "fig_artigo_1_distribuicao_dataset.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Salvo: {out}")


def fig2_reproducao_qwk_cenarios(df_t2: pd.DataFrame):
    """Figura 2: Reprodução do QWK médio nos 3 cenários para os 3 encoders (vs artigo original)."""
    models_order = ["mbert", "bertugues", "bertimbau"]
    model_labels = ["mBERT", "BERTuguês", "BERTimbau"]
    cenarios = ["exclusive_ft", "zero_shot", "pretrained_ft"]
    cen_labels = ["Exclusive FT", "Zero-shot", "Pretrained FT"]
    colors = ["#C44E52", "#4C72B0", "#2E7D32"]

    x = np.arange(len(models_order))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 3.3))
    for i, (cen, clab, col) in enumerate(zip(cenarios, cen_labels, colors)):
        vals_rep = []
        vals_art = []
        for m in models_order:
            row = df_t2[(df_t2["Modelo"] == m) & (df_t2["Cenario"] == cen)].iloc[0]
            vals_rep.append(row["Media_Reproduzida"])
            vals_art.append(row["Media_Artigo"])
        bars = ax.bar(x + (i - 1) * width, vals_rep, width=width, label=clab, color=col, alpha=0.88, edgecolor="white")
        # Marcadores do artigo original
        ax.scatter(
            x + (i - 1) * width,
            vals_art,
            color="#111111",
            marker="D",
            s=28,
            zorder=5,
            label="Artigo original (Rossman et al., 2026)" if i == 0 else None,
        )
        for bar, v in zip(bars, vals_rep):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.015,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("QWK Médio (C1–C5)")
    ax.set_title("Reprodução Completa do QWK Médio por Arquitetura e Cenário (n = 43)")
    ax.set_ylim(0, 0.58)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc")

    plt.tight_layout()
    out = RESULTS_DIR / "fig_artigo_2_reproducao_qwk.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Salvo: {out}")


def fig3_matrizes_confusao(df_test: pd.DataFrame, preds: dict):
    """Figura 3: Reprodução das matrizes de confusão (Figuras 3 e 4 do artigo original) em faixa 1x4 compacta."""
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.1))
    configs = [
        (axes[0], "mbert", "pretrained_ft", "C1", "mBERT C1\nPretrained FT"),
        (axes[1], "mbert", "exclusive_ft", "C1", "mBERT C1\nExclusive FT"),
        (axes[2], "bertimbau", "pretrained_ft", "C2", "BERTimbau C2\nPretrained FT"),
        (axes[3], "bertimbau", "exclusive_ft", "C2", "BERTimbau C2\nExclusive FT"),
    ]
    pred_labels = [40, 80, 120, 160, 200]
    y_labels_show = [40, 80, 100, 120, 140, 160, 180, 200]
    row_idx = [LABELS_20.index(v) for v in y_labels_show]
    col_idx = [LABELS_20.index(v) for v in pred_labels]

    for idx_ax, (ax, model_key, cen, comp, title) in enumerate(configs):
        yt = df_test[comp].values
        yp = np.array(preds[model_key][cen][comp], dtype=int)
        qwk = calcular_qwk(yt, yp, labels=LABELS_20)
        cm = confusion_matrix(yt, yp, labels=LABELS_20)
        cm_sub = cm[np.ix_(row_idx, col_idx)]
        sns.heatmap(
            cm_sub,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=pred_labels,
            yticklabels=y_labels_show if idx_ax == 0 else False,
            linewidths=0.4,
            linecolor="#dcdcdc",
            annot_kws={"size": 8.5},
            ax=ax,
        )
        ax.set_title(f"{title} (QWK={qwk:.3f})", fontsize=9.2, fontweight="bold")
        ax.set_xlabel("Predita (40 pts)", fontsize=8.5)
        ax.set_ylabel("Real (20 pts)" if idx_ax == 0 else "", fontsize=8.5)
        ax.tick_params(axis="both", labelsize=8)

    plt.tight_layout(w_pad=0.8)
    out = RESULTS_DIR / "fig_artigo_3_matrizes_confusao.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Salvo: {out}")


def fig4_comparacao_melhorias(df_summary: pd.DataFrame):
    """Figura 4: QWK por competência comparando o artigo base vs as duas melhorias propostas."""
    selecionados = [
        ("Orig_bertugues_exclusive_ft", "Artigo: BERTuguês Exclusive FT", "#95A5A6"),
        ("Orig_bertugues_zero_shot", "Artigo: BERTuguês Zero-shot", "#7F8C8D"),
        ("M2a_TFIDF_Ling_Ridge20", "Melhoria 2a: TF-IDF + Ling. + Ridge (20 pts)", "#E67E22"),
        ("Orig_bertugues_pretrained_ft", "Artigo: BERTuguês Pretrained FT (40 pts)", "#4C72B0"),
        ("M1_EV20_bertimbau_pretrained_ft", "Melhoria 1: BERTimbau PT-FT (EV-20)", "#16A085"),
        ("M2b_Media50_BERTugues_plus_TFIDFRidge", "Melhoria 2b: Média 50/50 (BERTuguês + Ridge)", "#C0392B"),
    ]
    selecionados = [s for s in selecionados if s[0] in set(df_summary["Metodo"])]
    cols = ["C1_QWK", "C2_QWK", "C3_QWK", "C4_QWK", "C5_QWK", "Media_QWK"]
    col_labels = ["C1", "C2", "C3", "C4", "C5", "Média"]

    x = np.arange(len(cols))
    n_m = len(selecionados)
    width = 0.82 / n_m

    fig, ax = plt.subplots(figsize=(10.8, 3.6))
    for i, (mkey, mlabel, color) in enumerate(selecionados):
        row = df_summary[df_summary["Metodo"] == mkey].iloc[0]
        vals = [row[c] for c in cols]
        offset = (i - (n_m - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=mlabel, color=color, alpha=0.88, edgecolor="white", linewidth=0.5)
        ax.text(
            x[-1] + offset,
            vals[-1] + 0.012,
            f"{vals[-1]:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            rotation=90,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Quadratic Weighted Kappa (QWK)")
    ax.set_title("Desempenho por Competência: Artigo Base vs. Melhorias Propostas (n = 43)")
    ax.set_ylim(0, 0.86)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8)

    plt.tight_layout()
    out = RESULTS_DIR / "fig_artigo_4_comparacao_melhorias.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Salvo: {out}")


def fig5_analise_erros_escala(df_err: pd.DataFrame, df_summary: pd.DataFrame):
    """Figura 5: Impacto da incompatibilidade de escalas (MAE múltiplos de 40 vs intermediárias + Acc ±20/±40)."""
    selecionados = [
        ("Orig_bertugues_pretrained_ft", "BERTuguês\nPT-FT (40)"),
        ("Orig_bertimbau_pretrained_ft", "BERTimbau\nPT-FT (40)"),
        ("M1_EV20_bertugues_pretrained_ft", "BERTuguês\nEV-20"),
        ("M1_EV20_bertimbau_pretrained_ft", "BERTimbau\nEV-20"),
        ("M2a_TFIDF_Ling_Ridge20", "TF-IDF+Ling\nRidge (20)"),
        ("M2b_Media50_BERTugues_plus_TFIDFRidge", "Média 50/50\n(BERT+Ridge)"),
    ]
    selecionados = [s for s in selecionados if s[0] in set(df_err["Metodo"])]

    labels = [s[1] for s in selecionados]
    mae_40 = [df_err[df_err["Metodo"] == s[0]].iloc[0]["MAE_Mult40"] for s in selecionados]
    mae_in = [df_err[df_err["Metodo"] == s[0]].iloc[0]["MAE_Intermediarias"] for s in selecionados]
    acc20 = [df_summary[df_summary["Metodo"] == s[0]].iloc[0]["Acc_20pts"] * 100 for s in selecionados]
    acc40 = [df_summary[df_summary["Metodo"] == s[0]].iloc[0]["Acc_40pts"] * 100 for s in selecionados]

    x = np.arange(len(labels))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.4))

    # Painel A: MAE por tipo de nota
    ax = axes[0]
    b1 = ax.bar(x - w / 2, mae_40, w, label="Notas múltiplas de 40 (ex.: 120, 160, 200)", color="#4C72B0", alpha=0.88)
    b2 = ax.bar(x + w / 2, mae_in, w, label="Notas intermediárias (ex.: 100, 140, 180)", color="#DD8452", alpha=0.88)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Erro Médio Absoluto — MAE (pontos)")
    ax.set_title("(a) MAE em Notas Múltiplas de 40 vs. Intermediárias")
    ax.set_ylim(0, max(mae_40 + mae_in) + 6)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")

    # Painel B: Concordância prática ±20 pts e ±40 pts
    ax = axes[1]
    b3 = ax.bar(x - w / 2, acc20, w, label="Concordância ±20 pontos (%)", color="#2E7D32", alpha=0.88)
    b4 = ax.bar(x + w / 2, acc40, w, label="Concordância ±40 pontos (%)", color="#1B4F72", alpha=0.85)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Taxa de Concordância (%)")
    ax.set_title("(b) Concordância Prática dentro de ±20 e ±40 Pontos")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")

    plt.tight_layout()
    out = RESULTS_DIR / "fig_artigo_5_analise_erros_escala.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Salvo: {out}")


def gerar_todas_figuras():
    df_all = pd.concat(
        [pd.read_csv(RESULTS_DIR.parent / "data" / "processed" / "train.csv"),
         pd.read_csv(TEST_CSV_PATH)],
        ignore_index=True,
    )
    df_test = pd.read_csv(TEST_CSV_PATH)
    df_t2 = pd.read_csv(RESULTS_DIR / "tabela2_qwk.csv")
    df_summary = pd.read_csv(RESULTS_DIR / "ext_resumo_geral_todos_metodos.csv")
    df_err = pd.read_csv(RESULTS_DIR / "ext_analise_erros_escala20_vs_40.csv")
    preds = json.loads((RESULTS_DIR / "predicoes_teste.json").read_text(encoding="utf-8"))

    fig1_distribuicao_dataset(df_all)
    fig2_reproducao_qwk_cenarios(df_t2)
    fig3_matrizes_confusao(df_test, preds)
    fig4_comparacao_melhorias(df_summary)
    fig5_analise_erros_escala(df_err, df_summary)
    print("\nTodas as figuras científicas foram geradas com sucesso!")


if __name__ == "__main__":
    gerar_todas_figuras()
