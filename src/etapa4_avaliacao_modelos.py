"""
Etapa 4: Avaliação dos Modelos Publicados no Hugging Face (Zero-shot, Pretrained FT e Exclusive FT)
Reproduz as Tabelas 2 (QWK), 3 (Weighted F1), 4 (Variações ΔQWK), 5 (Bootstrap) e 6 (Apêndice A)
para os 3 modelos do artigo (BERTuguês, BERTimbau e mBERT — 45 checkpoints oficiais).

Também extrai e armazena logits (teste para todos os 45 checkpoints; treino + embeddings [CLS]
para os 15 checkpoints Zero-shot) para suportar as extensões da Etapa 6 sem data leakage.

Uso:
  python src/etapa4_avaliacao_modelos.py --models bertugues bertimbau mbert --save-logits --clean-cache
"""
import argparse
import gc
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd
import torch
from huggingface_hub import scan_cache_dir
from transformers import AutoTokenizer, AutoModelForSequenceClassification

try:
    import onnxruntime as ort
    HAS_DIRECTML = "DmlExecutionProvider" in ort.get_available_providers()
except Exception:
    ort = None
    HAS_DIRECTML = False

from config import (
    TRAIN_CSV_PATH,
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


def limpar_cache_modelo_hf(model_id: str):
    """Remove os pesos em cache de um checkpoint específico do Hugging Face para economizar disco."""
    try:
        cache_info = scan_cache_dir()
        for repo in cache_info.repos:
            if repo.repo_id == model_id:
                shutil.rmtree(repo.repo_path, ignore_errors=True)
    except Exception:
        pass


def inferir_modelo(
    model_id: str,
    textos_teste: list[str],
    textos_treino: list[str] | None = None,
    extract_cls_embeddings: bool = False,
    batch_size: int = 8,
    max_length: int = 512,
    device: str = "cpu",
    use_directml: bool = False,
    fallback_tokenizer_id: str | None = None,
) -> dict:
    """
    Carrega um encoder BERT do Hugging Face (6 classes: 0..5 -> notas 0, 40, 80, 120, 160, 200)
    e retorna predições (escala de 40 pts), logits (N x 6) e, opcionalmente, embeddings [CLS] (N x 768).
    Quando `use_directml=True`, executa inferência acelerada na GPU AMD (RX 7600) via ONNX Runtime DirectML.
    Se o repositório do checkpoint não contiver `tokenizer_config.json`, usa `fallback_tokenizer_id`.
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        # Checkpoints antigos do kamel-usp (ex: jbcs2025_bertimbau_base-*) não possuem vocab/tokenizer_config;
        # nesses casos devemos carregar explicitamente o tokenizador da arquitetura base.
        if fallback_tokenizer_id and not getattr(tokenizer, "vocab_size", 0):
            tokenizer = AutoTokenizer.from_pretrained(fallback_tokenizer_id)
        elif fallback_tokenizer_id and "jbcs2025_bertimbau_base" in model_id:
            tokenizer = AutoTokenizer.from_pretrained(fallback_tokenizer_id)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(fallback_tokenizer_id or model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    if use_directml and HAS_DIRECTML:
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                onnx_path = str(Path(tmpdir) / "model.onnx")
                sample = tokenizer(
                    textos_teste[:1],
                    padding="max_length",
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                input_names = ["input_ids", "attention_mask"]
                dummy_inputs = (sample["input_ids"], sample["attention_mask"])

                if extract_cls_embeddings:
                    output_names = ["logits", "cls_emb"]
                    dynamic_axes = {
                        "input_ids": {0: "batch", 1: "seq"},
                        "attention_mask": {0: "batch", 1: "seq"},
                        "logits": {0: "batch"},
                        "cls_emb": {0: "batch"},
                    }

                    class _OnnxWrapper(torch.nn.Module):
                        def __init__(self, m):
                            super().__init__()
                            self.m = m

                        def forward(self, input_ids, attention_mask):
                            out = self.m(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                output_hidden_states=True,
                            )
                            return out.logits, out.hidden_states[-1][:, 0, :]
                else:
                    output_names = ["logits"]
                    dynamic_axes = {
                        "input_ids": {0: "batch", 1: "seq"},
                        "attention_mask": {0: "batch", 1: "seq"},
                        "logits": {0: "batch"},
                    }

                    class _OnnxWrapper(torch.nn.Module):
                        def __init__(self, m):
                            super().__init__()
                            self.m = m

                        def forward(self, input_ids, attention_mask):
                            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

                torch.onnx.export(
                    _OnnxWrapper(model),
                    dummy_inputs,
                    onnx_path,
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                    opset_version=14,
                    dynamo=False,
                )
                del model
                gc.collect()

                sess_opts = ort.SessionOptions()
                sess_opts.enable_mem_pattern = False
                sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                session = ort.InferenceSession(
                    onnx_path,
                    sess_options=sess_opts,
                    providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                )

                def _run_dml(textos: list[str]):
                    all_logits = []
                    all_embs = []
                    for i in range(0, len(textos), batch_size):
                        batch_texts = textos[i : i + batch_size]
                        enc = tokenizer(
                            batch_texts,
                            padding=True,
                            truncation=True,
                            max_length=max_length,
                            return_tensors="np",
                        )
                        outs = session.run(
                            output_names,
                            {
                                "input_ids": enc["input_ids"].astype(np.int64),
                                "attention_mask": enc["attention_mask"].astype(np.int64),
                            },
                        )
                        all_logits.append(outs[0])
                        if extract_cls_embeddings:
                            all_embs.append(outs[1])
                    logits_arr = np.vstack(all_logits).astype(np.float32)
                    preds_40 = (np.argmax(logits_arr, axis=-1) * 40).astype(int)
                    emb_arr = np.vstack(all_embs).astype(np.float32) if extract_cls_embeddings else None
                    return preds_40, logits_arr, emb_arr

                preds_test, logits_test, emb_test = _run_dml(textos_teste)
                res = {"preds_test": preds_test, "logits_test": logits_test, "emb_test": emb_test}
                if textos_treino is not None:
                    preds_train, logits_train, emb_train = _run_dml(textos_treino)
                    res["preds_train"] = preds_train
                    res["logits_train"] = logits_train
                    res["emb_train"] = emb_train
                del session, tokenizer
                gc.collect()
                return res
        except Exception as e:
            print(f"  [DirectML fallback->CPU] Motivo: {e}", flush=True)
            model = AutoModelForSequenceClassification.from_pretrained(model_id)
            model.eval()

    model.to(device)

    def _run(textos: list[str], want_emb: bool):
        all_logits = []
        all_embs = []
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
                outputs = model(**enc, output_hidden_states=want_emb)
                logits = outputs.logits.cpu().numpy()
                all_logits.append(logits)
                if want_emb:
                    # Representação [CLS] da última camada oculta
                    cls_emb = outputs.hidden_states[-1][:, 0, :].cpu().numpy()
                    all_embs.append(cls_emb)
        logits_arr = np.vstack(all_logits).astype(np.float32)
        preds_40 = (np.argmax(logits_arr, axis=-1) * 40).astype(int)
        emb_arr = np.vstack(all_embs).astype(np.float32) if want_emb else None
        return preds_40, logits_arr, emb_arr

    preds_test, logits_test, emb_test = _run(textos_teste, extract_cls_embeddings)
    res = {
        "preds_test": preds_test,
        "logits_test": logits_test,
        "emb_test": emb_test,
    }
    if textos_treino is not None:
        preds_train, logits_train, emb_train = _run(textos_treino, extract_cls_embeddings)
        res["preds_train"] = preds_train
        res["logits_train"] = logits_train
        res["emb_train"] = emb_train

    del model, tokenizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return res


def avaliar_modelos(
    modelos_selecionados: list[str],
    batch_size: int = 8,
    save_logits: bool = True,
    clean_cache: bool = False,
):
    if not TEST_CSV_PATH.exists() or not TRAIN_CSV_PATH.exists():
        preparar_dados()

    df_train = pd.read_csv(TRAIN_CSV_PATH)
    df_test = pd.read_csv(TEST_CSV_PATH)
    textos_treino = df_train["texto"].tolist()
    textos_teste = df_test["texto"].tolist()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_dml = (device == "cpu") and HAS_DIRECTML
    backend_label = "CUDA" if device == "cuda" else ("AMD GPU (DirectML / ONNX Runtime)" if use_dml else "CPU")
    print(f"Executando inferência em {len(textos_teste)} redações de teste no dispositivo: {backend_label}")
    t0 = time.time()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preds_cache_path = RESULTS_DIR / "predicoes_teste.json"
    logits_cache_path = RESULTS_DIR / "logits_teste.json"
    zs_train_logits_path = RESULTS_DIR / "zero_shot_logits_treino.json"
    zs_emb_path = RESULTS_DIR / "zero_shot_embeddings.npz"

    predicoes_salvas = (
        json.loads(preds_cache_path.read_text(encoding="utf-8"))
        if preds_cache_path.exists()
        else {}
    )
    logits_salvos = (
        json.loads(logits_cache_path.read_text(encoding="utf-8"))
        if logits_cache_path.exists()
        else {}
    )
    zs_train_logits = (
        json.loads(zs_train_logits_path.read_text(encoding="utf-8"))
        if zs_train_logits_path.exists()
        else {}
    )
    zs_embeddings = dict(np.load(zs_emb_path)) if zs_emb_path.exists() else {}

    cenarios = ["zero_shot", "pretrained_ft", "exclusive_ft"]
    qwk_rows = []
    f1_rows = []
    delta_rows = []
    boot_rows = []
    round_rows = []

    for model_key in modelos_selecionados:
        print(f"\n================ MODELO: {model_key.upper()} ================")
        predicoes_salvas.setdefault(model_key, {})
        logits_salvos.setdefault(model_key, {})
        zs_train_logits.setdefault(model_key, {})

        for cenario in cenarios:
            predicoes_salvas[model_key].setdefault(cenario, {})
            logits_salvos[model_key].setdefault(cenario, {})
            qwk_scores = {}
            f1_scores = {}

            for comp in COMPETENCIES:
                y_true = df_test[comp].values
                model_id = HF_MODELS[model_key][cenario][comp]

                has_pred = comp in predicoes_salvas[model_key][cenario]
                has_logits = comp in logits_salvos[model_key][cenario]
                need_zs_extra = (
                    save_logits
                    and cenario == "zero_shot"
                    and (
                        comp not in zs_train_logits[model_key]
                        or f"{model_key}_{comp}_train" not in zs_embeddings
                    )
                )

                if has_pred and (not save_logits or has_logits) and not need_zs_extra:
                    y_pred = np.array(predicoes_salvas[model_key][cenario][comp], dtype=int)
                    print(f"  [cache] {model_key} | {cenario:13s} | {comp}")
                else:
                    print(f"  [HF]    Avaliando {model_id} ...", flush=True)
                    out = inferir_modelo(
                        model_id,
                        textos_teste=textos_teste,
                        textos_treino=textos_treino if (save_logits and cenario == "zero_shot") else None,
                        extract_cls_embeddings=(save_logits and cenario == "zero_shot"),
                        batch_size=batch_size,
                        device=device,
                        use_directml=use_dml,
                        fallback_tokenizer_id=HF_MODELS[model_key]["base"],
                    )
                    y_pred = out["preds_test"]
                    predicoes_salvas[model_key][cenario][comp] = y_pred.tolist()
                    preds_cache_path.write_text(
                        json.dumps(predicoes_salvas, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    if save_logits:
                        logits_salvos[model_key][cenario][comp] = np.round(out["logits_test"], 6).tolist()
                        logits_cache_path.write_text(
                            json.dumps(logits_salvos, ensure_ascii=False),
                            encoding="utf-8",
                        )
                        if cenario == "zero_shot":
                            zs_train_logits[model_key][comp] = np.round(out["logits_train"], 6).tolist()
                            zs_train_logits_path.write_text(
                                json.dumps(zs_train_logits, ensure_ascii=False),
                                encoding="utf-8",
                            )
                            zs_embeddings[f"{model_key}_{comp}_train"] = out["emb_train"]
                            zs_embeddings[f"{model_key}_{comp}_test"] = out["emb_test"]
                            np.savez_compressed(zs_emb_path, **zs_embeddings)

                    if clean_cache:
                        limpar_cache_modelo_hf(model_id)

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
                "CI_ZeroShot": f"[{b1['ci_a'][0]:.3f}, {b1['ci_a'][1]:.3f}]",
                "CI_PretrainedFT": f"[{b1['ci_b'][0]:.3f}, {b1['ci_b'][1]:.3f}]",
                "CI_ExclusiveFT": f"[{b2['ci_a'][0]:.3f}, {b2['ci_a'][1]:.3f}]",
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

    elapsed = time.time() - t0
    print(f"\nTempo total de avaliação: {elapsed:.1f}s")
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
        default=["bertugues", "bertimbau", "mbert"],
        choices=["bertugues", "bertimbau", "mbert"],
        help="Modelos a avaliar (ex: --models bertugues bertimbau mbert)",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--save-logits", action="store_true", default=True, help="Salva logits e embeddings zero-shot.")
    parser.add_argument("--clean-cache", action="store_true", help="Remove cache HF após avaliar cada checkpoint.")
    args = parser.parse_args()
    avaliar_modelos(args.models, batch_size=args.batch_size, save_logits=args.save_logits, clean_cache=args.clean_cache)
