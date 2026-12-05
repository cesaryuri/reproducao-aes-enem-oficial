"""
Etapa 3: Métricas de Avaliação (QWK, Weighted F1), Protocolos de Arredondamento
do Apêndice A e Teste de Significância Estatística via Bootstrap (Tabela 5).
"""
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score


LABELS_20 = list(range(0, 201, 20))
LABELS_40 = [0, 40, 80, 120, 160, 200]


def calcular_qwk(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[int] | None = None,
) -> float:
    """
    Quadratic Weighted Kappa (QWK) — métrica padrão de AES (Seção 4, pág. 164).
    Penaliza quadraticamente a distância entre as notas reais e preditas.
    IMPORTANTE: passar explicitamente `labels` (escala de 20 ou 40 pontos) garante
    que a matriz de pesos quadráticos preserve a distância numérica real mesmo
    quando alguma nota intermediária não aparece no conjunto de teste.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if labels is None:
        labels = LABELS_20
    if len(np.unique(y_pred)) == 1 and len(np.unique(y_true)) == 1:
        return 0.0
    score = cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")
    return 0.0 if np.isnan(score) else float(score)


def calcular_weighted_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted F1-score — métrica complementar (Tabela 3, pág. 166)."""
    return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))


def aplicar_protocolo_arredondamento(
    y_true_20: np.ndarray, y_pred_40: np.ndarray, protocolo: str
) -> tuple[np.ndarray, np.ndarray]:
    """
    Implementa exatamente os 4 protocolos de comparação de escalas (20 pts vs 40 pts)
    descritos no Apêndice A (pág. 170-171):
      - 'no_changes': mantém y_true na escala de 20 pontos (usado na Tabela 2 principal)
      - 'floor': arredonda y_true para o múltiplo de 40 inferior
      - 'ceiling': arredonda y_true para o múltiplo de 40 superior
      - 'duplicate': duplica cada amostra (uma para floor e outra para ceiling)
    """
    y_true_20 = np.asarray(y_true_20, dtype=int)
    y_pred_40 = np.asarray(y_pred_40, dtype=int)

    if protocolo == "no_changes":
        return y_true_20, y_pred_40
    elif protocolo == "floor":
        return (y_true_20 // 40) * 40, y_pred_40
    elif protocolo == "ceiling":
        return ((y_true_20 + 39) // 40) * 40, y_pred_40
    elif protocolo == "duplicate":
        y_floor = (y_true_20 // 40) * 40
        y_ceil = ((y_true_20 + 39) // 40) * 40
        return np.concatenate([y_floor, y_ceil]), np.concatenate([y_pred_40, y_pred_40])
    else:
        raise ValueError(f"Protocolo desconhecido: {protocolo}")


def bootstrap_ci_qwk(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """
    Calcula o intervalo de confiança de 95% via Bootstrap Resampling no conjunto de teste
    (Seção 4, pág. 165).
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        scores[i] = calcular_qwk(y_true[idx], y_pred[idx])
    low = float(np.percentile(scores, 100 * (alpha / 2)))
    high = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return low, high


def teste_significancia_bootstrap(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Verifica se há diferença estatisticamente significante entre dois modelos
    quando os intervalos de confiança de 95% do QWK NÃO se sobrepõem (pág. 165).
    """
    ci_a = bootstrap_ci_qwk(y_true, y_pred_a, n_resamples=n_resamples, seed=seed)
    ci_b = bootstrap_ci_qwk(y_true, y_pred_b, n_resamples=n_resamples, seed=seed)
    significativo = (ci_a[1] < ci_b[0]) or (ci_b[1] < ci_a[0])
    return {
        "ci_a": ci_a,
        "ci_b": ci_b,
        "significativo": significativo,
    }
