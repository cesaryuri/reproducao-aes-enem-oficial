"""
Etapa 6: Duas Melhorias Simples e Eficazes sobre o Artigo Base (Sem Data Leakage)
=================================================================================
Reprodução + Extensão para a disciplina de Mineração de Texto (UFRPE / UABJ)
Artigo base: "Evaluating Automated Scoring Models on Official ENEM Essays" (Rossman et al., PROPOR 2026)

Melhorias implementadas (nível graduação, diretas de explicar e executar):
  1. Decodificação por Valor Esperado na Escala de 20 Pontos (EV-20):
     Em vez de pegar apenas argmax(logits) * 40 (que impede o modelo de prever notas
     intermediárias como 100, 140 e 180), calculamos a média ponderada das probabilidades
     softmax: y_hat = sum(p_k * 40k) e arredondamos para o múltiplo de 20 mais próximo.
     Não exige nenhum retreinamento (zero parâmetros ajustados).

  2. Modelo Clássico de Mineração de Texto (TF-IDF + Métricas Linguísticas + Regressão Ridge)
     na Escala de 20 Pontos e Combinação Simples (Média 50/50) com o BERTuguês:
     Usa TF-IDF (unigramas e bigramas) + métricas linguísticas da Etapa 2 + similaridade
     simples com o tema, treinando Regressão Ridge diretamente nas notas reais de 20 em 20
     pontos com validação cruzada 4-fold por ano (mesma regra anti-leakage do artigo).
     Por fim, avaliamos a média simples 50/50 entre o BERTuguês Pretrained FT e o modelo
     TF-IDF + Ridge.

Também executa análise de erros (múltiplos de 40 vs. notas intermediárias, análise por ano)
e teste de significância via Bootstrap pareado (1.000 reamostragens, IC 95%).
"""
import json
import platform
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from config import (
    TRAIN_CSV_PATH,
    TEST_CSV_PATH,
    RESULTS_DIR,
    TRAIN_YEARS,
    COMPETENCIES,
)
from etapa1_dados import preparar_dados
from etapa2_analise_textual import extrair_metricas_linguisticas, STOPWORDS_PT
from etapa3_metricas import LABELS_20, calcular_qwk, calcular_weighted_f1

MODELS = ["bertugues", "bertimbau", "mbert"]
CLASS_VALUES = np.array([0.0, 40.0, 80.0, 120.0, 160.0, 200.0])
SEED = 42


def arredondar_escala_20(y_cont: np.ndarray) -> np.ndarray:
    """Arredonda predições contínuas para a escala oficial do ENEM (0, 20, 40, ..., 200)."""
    y_round = np.round(np.asarray(y_cont, dtype=float) / 20.0) * 20.0
    return np.clip(y_round, 0, 200).astype(int)


def calcular_qwk_fast(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Cálculo exato em NumPy do QWK na escala de 20 pts (0..200) para acelerar o Bootstrap."""
    a = np.asarray(y_true, dtype=np.int64) // 20
    b = np.asarray(y_pred, dtype=np.int64) // 20
    n = len(a)
    if n == 0:
        return 0.0
    O = np.bincount(a * 11 + b, minlength=121).reshape(11, 11).astype(np.float64)
    E = np.outer(O.sum(axis=1), O.sum(axis=0)) / float(n)
    idx = np.arange(11, dtype=np.float64)
    W = ((idx[:, None] - idx[None, :]) ** 2) / 100.0
    denom = float(np.sum(W * E))
    return 0.0 if denom == 0.0 else float(1.0 - np.sum(W * O) / denom)


def calcular_metricas(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcula QWK, Weighted F1, MAE, RMSE, acurácias de tolerância e Spearman."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    abs_err = np.abs(y_true - y_pred)
    rho = float(spearmanr(y_true, y_pred)[0]) if (len(np.unique(y_pred)) > 1 and len(np.unique(y_true)) > 1) else 0.0
    if np.isnan(rho):
        rho = 0.0
    return {
        "QWK": round(calcular_qwk(y_true, y_pred, labels=LABELS_20), 4),
        "Weighted_F1": round(calcular_weighted_f1(y_true, y_pred), 4),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "Acc_Exata": round(float(np.mean(abs_err == 0)), 4),
        "Acc_20pts": round(float(np.mean(abs_err <= 20)), 4),
        "Acc_40pts": round(float(np.mean(abs_err <= 40)), 4),
        "Acc_80pts": round(float(np.mean(abs_err <= 80)), 4),
        "Spearman": round(rho, 4),
    }


def extrair_atributos_texto_e_tema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reutiliza as 13 métricas linguísticas da Etapa 2 e adiciona indicadores simples de
    aderência ao tema (prompt) e aos textos motivadores (text_support).
    """
    rows = []
    for _, row in df.iterrows():
        texto = str(row["texto"])
        prompt = str(row.get("prompt", ""))
        support = str(row.get("text_support", ""))

        feats = extrair_metricas_linguisticas(texto)

        tok_essay = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", texto)]
        tok_prompt = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", prompt)]
        tok_support = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", support)]

        cw_essay = {w for w in tok_essay if w not in STOPWORDS_PT and len(w) > 3}
        cw_prompt = {w for w in tok_prompt if w not in STOPWORDS_PT and len(w) > 3}
        cw_support = {w for w in tok_support if w not in STOPWORDS_PT and len(w) > 3}

        feats["Prompt keyword coverage"] = len(cw_essay & cw_prompt) / max(len(cw_prompt), 1)
        feats["Support lexical overlap"] = len(cw_essay & cw_support) / max(len(cw_essay), 1)

        tri_essay = set(zip(tok_essay, tok_essay[1:], tok_essay[2:]))
        tri_support = set(zip(tok_support, tok_support[1:], tok_support[2:]))
        feats["Support trigram copy rate"] = len(tri_essay & tri_support) / max(len(tri_essay), 1)

        for col_name, ref_text in [("TFIDF sim prompt", prompt), ("TFIDF sim support", support)]:
            try:
                m = TfidfVectorizer(lowercase=True, ngram_range=(1, 2)).fit_transform([texto, ref_text])
                feats[col_name] = float((m[0] @ m[1].T).toarray()[0, 0])
            except ValueError:
                feats[col_name] = 0.0

        termos_c5 = {
            "ministério", "governo", "estado", "escola", "escolas", "mídia",
            "campanhas", "políticas", "públicas", "investimento", "fiscalização",
            "conscientização", "leis", "verba", "parceria", "por meio", "a fim de",
        }
        t_low = texto.lower()
        feats["Intervention markers C5"] = float(sum(1 for t in termos_c5 if t in t_low))
        rows.append(feats)

    return pd.DataFrame(rows)


def bootstrap_pareado_media_qwk(df_test: pd.DataFrame, preds_base: dict, preds_novo: dict, n_resamples: int = 1000, seed: int = SEED) -> dict:
    """Bootstrap pareado (1.000 reamostragens) para diferença no QWK médio das 5 competências."""
    rng = np.random.default_rng(seed)
    n = len(df_test)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        qb = np.mean([calcular_qwk_fast(df_test[c].values[idx], preds_base[c][idx]) for c in COMPETENCIES])
        qn = np.mean([calcular_qwk_fast(df_test[c].values[idx], preds_novo[c][idx]) for c in COMPETENCIES])
        diffs[i] = qn - qb
    obs_b = np.mean([calcular_qwk_fast(df_test[c].values, preds_base[c]) for c in COMPETENCIES])
    obs_n = np.mean([calcular_qwk_fast(df_test[c].values, preds_novo[c]) for c in COMPETENCIES])
    ci_l, ci_h = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p_val = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))
    return {
        "delta_obs": round(float(obs_n - obs_b), 4),
        "ci_diff_low": round(ci_l, 4),
        "ci_diff_high": round(ci_h, 4),
        "p_value": round(p_val, 4),
        "sig_pareado_95": (ci_l > 0.0) or (ci_h < 0.0),
    }


def executar_melhorias():
    t0 = time.time()
    if not TRAIN_CSV_PATH.exists() or not TEST_CSV_PATH.exists():
        preparar_dados()

    df_train = pd.read_csv(TRAIN_CSV_PATH)
    df_test = pd.read_csv(TEST_CSV_PATH)
    logits_test = json.loads((RESULTS_DIR / "logits_teste.json").read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # 0. Estatísticas de distribuição das classes e proporção de intermediárias
    # -------------------------------------------------------------------------
    dist_rows = []
    df_all = pd.concat([df_train, df_test], ignore_index=True)
    for split_name, df_s in [("Treino (n=114)", df_train), ("Teste (n=43)", df_test), ("Total (n=157)", df_all)]:
        for comp in COMPETENCIES:
            vals = df_s[comp].values
            n_inter = int(np.sum(vals % 40 != 0))
            maj_score, maj_cnt = Counter(vals).most_common(1)[0]
            dist_rows.append({
                "Split": split_name,
                "Competencia": comp,
                "Media": round(float(np.mean(vals)), 2),
                "DP": round(float(np.std(vals, ddof=1)), 2),
                "Mediana": float(np.median(vals)),
                "Min": int(np.min(vals)),
                "Max": int(np.max(vals)),
                "Classe_Majoritaria": int(maj_score),
                "Pct_Majoritaria": round(100.0 * maj_cnt / len(vals), 1),
                "N_Intermediarias": n_inter,
                "Pct_Intermediarias": round(100.0 * n_inter / len(vals), 1),
            })
    pd.DataFrame(dist_rows).to_csv(RESULTS_DIR / "ext0_distribuicao_classes_escala.csv", index=False)

    # Predições de todos os modelos para comparação consolidada
    all_preds: dict[str, dict[str, np.ndarray]] = {}

    # Baselines reproduzidos do artigo (argmax * 40)
    for model_key in MODELS:
        for cen in ["zero_shot", "pretrained_ft", "exclusive_ft"]:
            key = f"Orig_{model_key}_{cen}"
            all_preds[key] = {}
            for comp in COMPETENCIES:
                lg = np.array(logits_test[model_key][cen][comp], dtype=float)
                all_preds[key][comp] = (np.argmax(lg, axis=-1) * 40).astype(int)

    # -------------------------------------------------------------------------
    # MELHORIA 1: DECODIFICAÇÃO POR VALOR ESPERADO NA ESCALA DE 20 PONTOS (EV-20)
    # -------------------------------------------------------------------------
    m1_rows = []
    for model_key in MODELS:
        for cen in ["zero_shot", "pretrained_ft"]:
            key_ev = f"M1_EV20_{model_key}_{cen}"
            all_preds[key_ev] = {}
            for comp in COMPETENCIES:
                yt = df_test[comp].values
                lg = np.array(logits_test[model_key][cen][comp], dtype=float)
                p_arg = (np.argmax(lg, axis=-1) * 40).astype(int)
                probs = softmax(lg, axis=-1)
                p_ev20 = arredondar_escala_20(probs @ CLASS_VALUES)
                all_preds[key_ev][comp] = p_ev20

                ma = calcular_metricas(yt, p_arg)
                me = calcular_metricas(yt, p_ev20)
                m1_rows.append({
                    "Modelo": model_key,
                    "Cenario": cen,
                    "Competencia": comp,
                    "QWK_Argmax40": ma["QWK"],
                    "QWK_EV20": me["QWK"],
                    "Delta_QWK": round(me["QWK"] - ma["QWK"], 4),
                    "MAE_Argmax40": ma["MAE"],
                    "MAE_EV20": me["MAE"],
                    "Acc20_Argmax40": ma["Acc_20pts"],
                    "Acc20_EV20": me["Acc_20pts"],
                })
    pd.DataFrame(m1_rows).to_csv(RESULTS_DIR / "melhoria1_valor_esperado_20pts.csv", index=False)

    # -------------------------------------------------------------------------
    # MELHORIA 2: TF-IDF + MÉTRICAS LINGUÍSTICAS + REGRESSÃO RIDGE (20 PTS)
    #             E COMBINAÇÃO SIMPLES 50/50 COM BERTUGUÊS PRETRAINED FT
    # -------------------------------------------------------------------------
    X_ling_tr = extrair_atributos_texto_e_tema(df_train).values.astype(float)
    X_ling_te = extrair_atributos_texto_e_tema(df_test).values.astype(float)
    years_train = df_train["ano"].values
    alphas_grid = [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0]

    all_preds["M2a_TFIDF_Ling_Ridge20"] = {}
    all_preds["M2b_Media50_BERTugues_plus_TFIDFRidge"] = {}
    m2_rows = []

    for comp in COMPETENCIES:
        y_tr = df_train[comp].values
        y_te = df_test[comp].values

        # Seleção do hiperparâmetro alpha via 4-Fold CV por ano (sem leakage)
        best_alpha = 10.0
        best_cv = -999.0
        for alpha in alphas_grid:
            fold_qwks = []
            for vy in TRAIN_YEARS:
                tr_mask = years_train != vy
                va_mask = years_train == vy
                vec = TfidfVectorizer(max_features=1500, ngram_range=(1, 2), sublinear_tf=True)
                T_tr = vec.fit_transform(df_train.loc[tr_mask, "texto"]).toarray()
                T_va = vec.transform(df_train.loc[va_mask, "texto"]).toarray()
                sc = StandardScaler()
                L_tr = sc.fit_transform(X_ling_tr[tr_mask])
                L_va = sc.transform(X_ling_tr[va_mask])
                reg = Ridge(alpha=alpha)
                reg.fit(np.hstack([T_tr, L_tr]), y_tr[tr_mask])
                p_va = arredondar_escala_20(reg.predict(np.hstack([T_va, L_va])))
                fold_qwks.append(calcular_qwk_fast(y_tr[va_mask], p_va))
            mean_cv = float(np.mean(fold_qwks))
            if mean_cv > best_cv:
                best_cv = mean_cv
                best_alpha = alpha

        # Treino final nas 114 redações oficiais e inferência nas 43 de teste
        vec = TfidfVectorizer(max_features=1500, ngram_range=(1, 2), sublinear_tf=True)
        T_tr = vec.fit_transform(df_train["texto"]).toarray()
        T_te = vec.transform(df_test["texto"]).toarray()
        sc = StandardScaler()
        L_tr = sc.fit_transform(X_ling_tr)
        L_te = sc.transform(X_ling_te)
        reg = Ridge(alpha=best_alpha)
        reg.fit(np.hstack([T_tr, L_tr]), y_tr)
        p_ridge = arredondar_escala_20(reg.predict(np.hstack([T_te, L_te])))
        all_preds["M2a_TFIDF_Ling_Ridge20"][comp] = p_ridge

        # Combinação simples 50/50 entre o melhor modelo do artigo (BERTuguês PT-FT) e TF-IDF+Ridge
        p_bert = all_preds["Orig_bertugues_pretrained_ft"][comp].astype(float)
        p_media = arredondar_escala_20(0.5 * p_bert + 0.5 * p_ridge.astype(float))
        all_preds["M2b_Media50_BERTugues_plus_TFIDFRidge"][comp] = p_media

        m_r = calcular_metricas(y_te, p_ridge)
        m_c = calcular_metricas(y_te, p_media)
        m2_rows.append({
            "Competencia": comp,
            "Best_Alpha_CV": best_alpha,
            "CV_4Fold_QWK": round(best_cv, 4),
            "QWK_TFIDF_Ridge": m_r["QWK"],
            "MAE_TFIDF_Ridge": m_r["MAE"],
            "QWK_Media50": m_c["QWK"],
            "MAE_Media50": m_c["MAE"],
            "Acc20_Media50": m_c["Acc_20pts"],
        })

    pd.DataFrame(m2_rows).to_csv(RESULTS_DIR / "melhoria2_tfidf_ridge_e_combinacao.csv", index=False)

    # -------------------------------------------------------------------------
    # RESUMO CONSOLIDADO DE TODOS OS MÉTODOS
    # -------------------------------------------------------------------------
    summary_rows = []
    y_total_true = df_test[COMPETENCIES].sum(axis=1).values
    for name, cdict in all_preds.items():
        qwk_c, wf1_c, mae_c, rmse_c, acc20_c, acc40_c, acc80_c, rho_c = {}, [], [], [], [], [], [], []
        y_total_pred = np.zeros(len(df_test), dtype=int)
        for comp in COMPETENCIES:
            yt = df_test[comp].values
            yp = cdict[comp]
            y_total_pred += yp
            m = calcular_metricas(yt, yp)
            qwk_c[comp] = m["QWK"]
            wf1_c.append(m["Weighted_F1"])
            mae_c.append(m["MAE"])
            rmse_c.append(m["RMSE"])
            acc20_c.append(m["Acc_20pts"])
            acc40_c.append(m["Acc_40pts"])
            acc80_c.append(m["Acc_80pts"])
            rho_c.append(m["Spearman"])

        summary_rows.append({
            "Metodo": name,
            "C1_QWK": round(qwk_c["C1"], 3),
            "C2_QWK": round(qwk_c["C2"], 3),
            "C3_QWK": round(qwk_c["C3"], 3),
            "C4_QWK": round(qwk_c["C4"], 3),
            "C5_QWK": round(qwk_c["C5"], 3),
            "Media_QWK": round(float(np.mean(list(qwk_c.values()))), 3),
            "Media_WF1": round(float(np.mean(wf1_c)), 3),
            "Media_MAE_Comp": round(float(np.mean(mae_c)), 2),
            "Media_RMSE_Comp": round(float(np.mean(rmse_c)), 2),
            "Acc_20pts": round(float(np.mean(acc20_c)), 3),
            "Acc_40pts": round(float(np.mean(acc40_c)), 3),
            "Acc_80pts": round(float(np.mean(acc80_c)), 3),
            "Media_Spearman": round(float(np.mean(rho_c)), 3),
            "NotaFinal_MAE": round(float(mean_absolute_error(y_total_true, y_total_pred)), 2),
            "NotaFinal_RMSE": round(float(root_mean_squared_error(y_total_true, y_total_pred)), 2),
            "NotaFinal_Spearman": round(float(spearmanr(y_total_true, y_total_pred)[0]), 3),
        })
    df_summary = pd.DataFrame(summary_rows).sort_values("Media_QWK", ascending=False)
    df_summary.to_csv(RESULTS_DIR / "ext_resumo_geral_todos_metodos.csv", index=False)

    # -------------------------------------------------------------------------
    # ANÁLISE DE ERRO: MÚLTIPLOS DE 40 VS. NOTAS INTERMEDIÁRIAS
    # -------------------------------------------------------------------------
    metodos_err = [
        "Orig_bertugues_pretrained_ft",
        "Orig_bertimbau_pretrained_ft",
        "Orig_mbert_pretrained_ft",
        "M1_EV20_bertugues_pretrained_ft",
        "M1_EV20_bertimbau_pretrained_ft",
        "M2a_TFIDF_Ling_Ridge20",
        "M2b_Media50_BERTugues_plus_TFIDFRidge",
    ]
    err_rows = []
    for mname in metodos_err:
        e40, ein, h40, hin, ex40, exin = [], [], [], [], [], []
        for comp in COMPETENCIES:
            yt = df_test[comp].values
            yp = all_preds[mname][comp]
            ae = np.abs(yt - yp)
            m40 = (yt % 40 == 0)
            min_ = ~m40
            e40.extend(ae[m40].tolist())
            ein.extend(ae[min_].tolist())
            h40.extend((ae[m40] <= 20).tolist())
            hin.extend((ae[min_] <= 20).tolist())
            ex40.extend((ae[m40] == 0).tolist())
            exin.extend((ae[min_] == 0).tolist())
        err_rows.append({
            "Metodo": mname,
            "N_Mult40": len(e40),
            "MAE_Mult40": round(float(np.mean(e40)), 2),
            "Exact_Mult40": round(float(np.mean(ex40)), 3),
            "Acc20_Mult40": round(float(np.mean(h40)), 3),
            "N_Intermediarias": len(ein),
            "MAE_Intermediarias": round(float(np.mean(ein)), 2),
            "Exact_Intermediarias": round(float(np.mean(exin)), 3),
            "Acc20_Intermediarias": round(float(np.mean(hin)), 3),
            "MAE_Geral": round(float(np.mean(e40 + ein)), 2),
        })
    df_err = pd.DataFrame(err_rows)
    df_err.to_csv(RESULTS_DIR / "ext_analise_erros_escala20_vs_40.csv", index=False)

    # -------------------------------------------------------------------------
    # ANÁLISE POR ANO / EDIÇÃO DO ENEM NO TESTE
    # -------------------------------------------------------------------------
    year_rows = []
    for ano in sorted(df_test["ano"].unique()):
        mask = df_test["ano"].values == ano
        n_ano = int(np.sum(mask))
        for mname in [
            "Orig_bertugues_pretrained_ft",
            "M1_EV20_bertimbau_pretrained_ft",
            "M2a_TFIDF_Ling_Ridge20",
            "M2b_Media50_BERTugues_plus_TFIDFRidge",
        ]:
            maes = [mean_absolute_error(df_test.loc[mask, c].values, all_preds[mname][c][mask]) for c in COMPETENCIES]
            qwks = [calcular_qwk_fast(df_test.loc[mask, c].values, all_preds[mname][c][mask]) for c in COMPETENCIES]
            year_rows.append({
                "Ano": int(ano),
                "N_Redacoes": n_ano,
                "Media_Nota_Real": round(float(df_test.loc[mask, "nota_final"].mean()), 1),
                "Metodo": mname,
                "MAE_Medio_Comp": round(float(np.mean(maes)), 2),
                "QWK_Medio_Comp": round(float(np.mean(qwks)), 3) if n_ano > 1 else np.nan,
            })
    pd.DataFrame(year_rows).to_csv(RESULTS_DIR / "ext_analise_por_ano_teste.csv", index=False)

    # -------------------------------------------------------------------------
    # BOOTSTRAP PAREADO (1.000 REAMOSTRAGENS, IC 95%)
    # -------------------------------------------------------------------------
    pairs = [
        ("Orig_bertugues_exclusive_ft", "M2a_TFIDF_Ling_Ridge20"),
        ("Orig_bertugues_zero_shot", "M2b_Media50_BERTugues_plus_TFIDFRidge"),
        ("Orig_bertimbau_pretrained_ft", "M1_EV20_bertimbau_pretrained_ft"),
        ("Orig_bertugues_pretrained_ft", "M2b_Media50_BERTugues_plus_TFIDFRidge"),
        ("Orig_bertugues_pretrained_ft", "M1_EV20_bertugues_pretrained_ft"),
    ]
    boot_rows = []
    for base_m, new_m in pairs:
        res_b = bootstrap_pareado_media_qwk(df_test, all_preds[base_m], all_preds[new_m])
        boot_rows.append({"Base": base_m, "Novo": new_m, **res_b})
    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(RESULTS_DIR / "ext_bootstrap_pareado.csv", index=False)

    # Exporta predições e metadados de ambiente
    (RESULTS_DIR / "ext_predicoes_todos_metodos.json").write_text(
        json.dumps({m: {c: v.tolist() for c, v in cd.items()} for m, cd in all_preds.items()}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    import sklearn, scipy, matplotlib, torch, transformers
    env_info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "seed": SEED,
        "elapsed_seconds_ext6": round(time.time() - t0, 2),
    }
    (RESULTS_DIR / "ambiente_execucao.json").write_text(json.dumps(env_info, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== MELHORIAS CONCLUÍDAS EM {time.time() - t0:.2f}s ===")
    print("\n--- RESUMO GERAL ---")
    print(df_summary.to_string(index=False))
    print("\n--- ANÁLISE DE ERRO (MÚLTIPLOS DE 40 VS. INTERMEDIÁRIAS) ---")
    print(df_err.to_string(index=False))
    print("\n--- BOOTSTRAP PAREADO (MÉDIA DAS 5 COMPETÊNCIAS) ---")
    print(df_boot.to_string(index=False))
    print("\n--- ANÁLISE POR ANO ---")
    print(pd.DataFrame(year_rows).to_string(index=False))


if __name__ == "__main__":
    executar_melhorias()
