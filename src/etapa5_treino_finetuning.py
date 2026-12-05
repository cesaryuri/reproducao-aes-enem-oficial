"""
Etapa 5: Reprodução Completa do Procedimento de Fine-Tuning (Seção 4, pág. 165)
Implementa fielmente o protocolo de treinamento descrito pelos autores:
  - 4-Fold Cross-Validation estratificado por ANO (2019, 2020, 2021, 2024)
  - Grid Search: lr=1e-5, batch_size in {16, 32}, epochs in {8, 12, 16}
  - Otimização pela média do QWK nos 4 folds
  - Rótulos de treino arredondados para o piso múltiplo de 40 (classes 0..5)
  - Avaliação final no conjunto de teste oficial (43 redações) SEM arredondamento

Nota: Recomendado executar em GPU (ex: Google Colab T4 leva ~2-3 min por competência).
Exemplo de uso:
  python src/etapa5_treino_finetuning.py --model bertugues --competencia C5 --modo pretrained_ft
"""
import argparse
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from config import (
    TRAIN_CSV_PATH,
    TEST_CSV_PATH,
    TRAIN_YEARS,
    HF_MODELS,
    GRID_SEARCH_PARAMS,
)
from etapa1_dados import preparar_dados
from etapa3_metricas import calcular_qwk, calcular_weighted_f1


class EnemEssayDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(self.labels[idx]), dtype=torch.long),
        }


def treinar_uma_execucao(
    model_id: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    competencia: str,
    lr: float,
    batch_size: int,
    epochs: int,
    device: str,
) -> tuple[float, np.ndarray]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=6, ignore_mismatched_sizes=True
    ).to(device)

    # No treino, usa classes [0..5] obtidas após arredondamento floor para múltiplo de 40
    train_ds = EnemEssayDataset(train_df["texto"], train_df[f"{competencia}_class"], tokenizer)
    val_ds = EnemEssayDataset(val_df["texto"], val_df[f"{competencia}_class"], tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    model.train()
    for _ in range(epochs):
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

    # Avaliação na escala original de 20 pontos (sem arredondamento, conforme Seção 4)
    model.eval()
    preds_40 = []
    with torch.no_grad():
        for batch in val_loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            preds_40.extend((torch.argmax(logits, dim=-1).cpu().numpy() * 40).tolist())

    preds_40 = np.array(preds_40, dtype=int)
    qwk = calcular_qwk(val_df[competencia].values, preds_40)
    return qwk, preds_40


def executar_pipeline_finetuning(
    model_key: str,
    competencia: str,
    modo: str = "pretrained_ft",
    quick_demo: bool = False,
):
    if not TRAIN_CSV_PATH.exists() or not TEST_CSV_PATH.exists():
        preparar_dados()

    df_train = pd.read_csv(TRAIN_CSV_PATH)
    df_test = pd.read_csv(TEST_CSV_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if modo == "pretrained_ft":
        # Parte do modelo já pré-treinado em simulados (Barbosa et al., 2025)
        init_model_id = HF_MODELS[model_key]["zero_shot"][competencia]
    else:
        # Exclusive FT: parte do encoder base sem treino prévio em redações
        init_model_id = HF_MODELS[model_key]["base"]

    print(f"=== FINE-TUNING: {model_key.upper()} | {competencia} | MODO: {modo} ===")
    print(f"Checkpoint inicial: {init_model_id} | Dispositivo: {device.upper()}")

    lrs = [1e-5]
    batch_sizes = [16] if quick_demo else GRID_SEARCH_PARAMS["batch_size"]
    epochs_list = [2] if quick_demo else GRID_SEARCH_PARAMS["epochs"]

    melhor_cfg = None
    melhor_qwk_cv = -999.0

    # 4-Fold Cross-Validation por ANO (Seção 4, pág. 165)
    for lr in lrs:
        for bs in batch_sizes:
            for ep in epochs_list:
                fold_qwks = []
                for val_year in TRAIN_YEARS:
                    tr_fold = df_train[df_train["ano"] != val_year]
                    va_fold = df_train[df_train["ano"] == val_year]
                    qwk_fold, _ = treinar_uma_execucao(
                        init_model_id, tr_fold, va_fold, competencia, lr, bs, ep, device
                    )
                    fold_qwks.append(qwk_fold)
                media_cv = float(np.mean(fold_qwks))
                print(f"  Grid (lr={lr}, bs={bs}, ep={ep}) -> QWK médio 4-fold = {media_cv:.3f}")
                if media_cv > melhor_qwk_cv:
                    melhor_qwk_cv = media_cv
                    melhor_cfg = (lr, bs, ep)

    print(f"\nMelhor configuração no 4-fold CV: lr={melhor_cfg[0]}, bs={melhor_cfg[1]}, ep={melhor_cfg[2]} (QWK CV={melhor_qwk_cv:.3f})")
    print("Treinando modelo final nas 114 redações de treino e avaliando nas 43 de teste...")
    qwk_test, preds_test = treinar_uma_execucao(
        init_model_id, df_train, df_test, competencia, melhor_cfg[0], melhor_cfg[1], melhor_cfg[2], device
    )
    f1_test = calcular_weighted_f1(df_test[competencia].values, preds_test)
    print(f"Resultado Final no Teste (43 redações): QWK = {qwk_test:.3f} | Weighted F1 = {f1_test:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduz o fine-tuning com 4-fold CV por ano e Grid Search.")
    parser.add_argument("--model", default="bertugues", choices=["bertugues", "bertimbau", "mbert"])
    parser.add_argument("--competencia", default="C5", choices=["C1", "C2", "C3", "C4", "C5"])
    parser.add_argument("--modo", default="pretrained_ft", choices=["pretrained_ft", "exclusive_ft"])
    parser.add_argument("--quick_demo", action="store_true", help="Roda versão reduzida (2 épocas) para teste rápido.")
    args = parser.parse_args()
    executar_pipeline_finetuning(args.model, args.competencia, args.modo, args.quick_demo)
