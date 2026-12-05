"""
Etapa 4: Avaliação dos Modelos Publicados no Hugging Face (Zero-shot, Pretrained FT e Exclusive FT)
Reproduz as Tabelas 2 (QWK), 3 (Weighted F1), 4 (Variações ΔQWK), 5 (Bootstrap) e 6 (Apêndice A).

Uso:
  python src/etapa4_avaliacao_modelos.py --models bertugues
  python src/etapa4_avaliacao_modelos.py --models bertugues bertimbau mbert
"""
import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import (
    TEST_CSV_PATH,
    RESULTS_DIR,
    COMPETENCIES,
    HF_MODELS,
    PAPER_TABLE2_QWK,
)
from etapa1_dados import preparar_dados
from etapa3_metricas import (
    LABELS_20,
    LABELS_40,
    calcular_qwk,
    calcular_weighted_f1,
    aplicar_protocolo_arredondamento,
    teste_significancia_bootstrap,
)


def predizer_notas_modelo(
    model_id: str,
    textos: list[str],
    batch_size: int = 8,
    max_length: int = 512,
    device: str = "cpu",
) -> np.ndarray:
    """
    Carrega um encoder BERT do Hugging Face (6 classes: 0..5 -> notas 0, 40, 80, 120, 160, 200)
    e retorna as notas preditas na escala de 40 pontos.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.to(device)
    model.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, len(textos), batch_size):
            batch_texts = textos[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            outputs = model(**enc)
            pred_classes = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            preds.extend((pred_classes * 40).tolist())

    del model, tokenizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return np.array(preds, dtype=int)


def avaliar_modelos(modelos_selecionados: list[str], batch_size: int = 8):
    if not TEST_CSV_PATH.exists():
        preparar_dados()

    df_test = pd.read_csv(TEST_CSV_PATH)
    textos_teste = df_test["texto"].tolist()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Executando inferência em {len(textos_teste)} redações de teste no dispositivo: {device.upper()}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preds_cache_path = RESULTS_DIR / "predicoes_teste.json"
    predicoes_salvas = {}
    if preds_cache_path.exists():
        predicoes_salvas = json.loads(preds_cache_path.read_text(encoding="utf-8"))

    cenarios = ["zero_shot", "pretrained_ft", "exclusive_ft"]
    qwk_rows = []
    f1_rows = []
    delta_rows = []
    boot_rows = []
    round_rows = []

    for model_key in modelos_selecionados:
        print(f"\n================ MODELO: {model_key.upper()} ================")
        predicoes_salvas.setdefault(model_key, {})

        for cenario in cenarios:
            predicoes_salvas[model_key].setdefault(cenario, {})
            qwk_scores = {}
            f1_scores = {}

            for comp in COMPETENCIES:
                y_true = df_test[comp].values
                model_id = HF_MODELS[model_key][cenario][comp]

                if comp in predicoes_salvas[model_key][cenario]:
                    y_pred = np.array(predicoes_salvas[model_key][cenario][comp], dtype=int)
                    print(f"  [cache] {model_key} | {cenario:13s} | {comp}")
                else:
                    print(f"  [HF]    Baixando e avaliando {model_id} ...")
                    y_pred = predizer_notas_modelo(model_id, textos_teste, batch_size=batch_size, device=device)
                    predicoes_salvas[model_key][cenario][comp] = y_pred.tolist()
                    preds_cache_path.write_text(
                        json.dumps(predicoes_salvas, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )

                qwk_val = calcular_qwk(y_true, y_pred)
                f1_val = calcular_weighted_f1(y_true, y_pred)
                qwk_scores[comp] = round(qwk_val, 3)
                f1_scores[comp] = round(f1_val, 3)

                # Se for Pretrained FT, calcula também os 4 protocolos de arredondamento (Apêndice A / Tabela 6)
                if cenario == "pretrained_ft":
                    vals_prot = {}
                    for prot in ["no_changes", "duplicate", "floor", "ceiling"]:
                        yt_p, yp_p = aplicar_protocolo_arredondamento(y_true, y_pred, prot)
                        prot_labels = LABELS_20 if prot == "no_changes" else LABELS_40
                        vals_prot[prot] = round(calcular_qwk(yt_p, yp_p, labels=prot_labels), 3)
                    amp = round(max(vals_prot.values()) - min(vals_prot.values()), 3)
                    round_rows.append({
                        "Modelo": model_key,
                        "Competencia": comp,
                        **vals_prot,
                        "amplitude": amp,
                    })

            avg_qwk = round(float(np.mean(list(qwk_scores.values()))), 3)
            avg_f1 = round(float(np.mean(list(f1_scores.values()))), 3)
            ref_avg = PAPER_TABLE2_QWK[model_key][cenario]["avg"]

            qwk_rows.append({
                "Modelo": model_key,
                "Cenario": cenario,
                **qwk_scores,
                "Media_Reproduzida": avg_qwk,
                "Media_Artigo": ref_avg,
            })
            f1_rows.append({
                "Modelo": model_key,
                "Cenario": cenario,
                **f1_scores,
                "Media_Weighted_F1": avg_f1,
            })

        # Tabela 4 (Variações ΔQWK) e Tabela 5 (Bootstrap IC 95%)
        deltas_ft_zs = []
        deltas_pt_ex = []
        for comp in COMPETENCIES:
            y_true = df_test[comp].values
            p_zs = np.array(predicoes_salvas[model_key]["zero_shot"][comp], dtype=int)
            p_pt = np.array(predicoes_salvas[model_key]["pretrained_ft"][comp], dtype=int)
            p_ex = np.array(predicoes_salvas[model_key]["exclusive_ft"][comp], dtype=int)

            q_zs = calcular_qwk(y_true, p_zs)
            q_pt = calcular_qwk(y_true, p_pt)
            q_ex = calcular_qwk(y_true, p_ex)

            d_ft_zs = round(q_pt - q_zs, 3)
            d_pt_ex = round(q_pt - q_ex, 3)
            deltas_ft_zs.append(d_ft_zs)
            deltas_pt_ex.append(d_pt_ex)

            delta_rows.append({
                "Modelo": model_key,
                "Competencia": comp,
                "Delta_PretrainedFT_vs_ZeroShot": d_ft_zs,
                "Delta_PretrainedFT_vs_ExclusiveFT": d_pt_ex,
            })

            b1 = teste_significancia_bootstrap(y_true, p_zs, p_pt)
            b2 = teste_significancia_bootstrap(y_true, p_ex, p_pt)
            boot_rows.append({
                "Modelo": model_key,
                "Competencia": comp,
                "ZeroShot_vs_PretrainedFT_Sig": "Sim" if b1["significativo"] else "Não",
                "ExclusiveFT_vs_PretrainedFT_Sig": "Sim" if b2["significativo"] else "Não",
            })

        delta_rows.append({
            "Modelo": model_key,
            "Competencia": "MEDIA",
            "Delta_PretrainedFT_vs_ZeroShot": round(float(np.mean(deltas_ft_zs)), 3),
            "Delta_PretrainedFT_vs_ExclusiveFT": round(float(np.mean(deltas_pt_ex)), 3),
        })

    # Salva todas as tabelas reproduzidas
    df_t2 = pd.DataFrame(qwk_rows)
    df_t3 = pd.DataFrame(f1_rows)
    df_t4 = pd.DataFrame(delta_rows)
    df_t5 = pd.DataFrame(boot_rows)
    df_t6 = pd.DataFrame(round_rows)

    df_t2.to_csv(RESULTS_DIR / "tabela2_qwk.csv", index=False)
    df_t3.to_csv(RESULTS_DIR / "tabela3_weighted_f1.csv", index=False)
    df_t4.to_csv(RESULTS_DIR / "tabela4_variacoes_qwk.csv", index=False)
    df_t5.to_csv(RESULTS_DIR / "tabela5_bootstrap_significancia.csv", index=False)
    df_t6.to_csv(RESULTS_DIR / "tabela6_arredondamento_qwk.csv", index=False)

    print("\n=== TABELA 2 (REPRODUÇÃO): QWK POR COMPETÊNCIA E CENÁRIO ===")
    print(df_t2.to_string(index=False))
    print("\n=== TABELA 3 (REPRODUÇÃO): WEIGHTED F1 ===")
    print(df_t3.to_string(index=False))
    print("\n=== TABELA 4 (REPRODUÇÃO): VARIAÇÕES ΔQWK ===")
    print(df_t4.to_string(index=False))
    print("\n=== TABELA 5 (REPRODUÇÃO): SIGNIFICÂNCIA BOOTSTRAP (IC 95%) ===")
    print(df_t5.to_string(index=False))
    print("\n=== TABELA 6 (REPRODUÇÃO - APÊNDICE A): PROTOCOLOS DE ARREDONDAMENTO ===")
    print(df_t6.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avalia os modelos do artigo no conjunto de teste oficial (43 redações).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["bertugues"],
        choices=["bertugues", "bertimbau", "mbert"],
        help="Modelos a avaliar (ex: --models bertugues bertimbau mbert)",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()
    avaliar_modelos(args.models, batch_size=args.batch_size)
