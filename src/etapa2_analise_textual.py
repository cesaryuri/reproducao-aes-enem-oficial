"""
Etapa 2: Análise de Complexidade Textual e Comparação Linguística (Tabela 1 e RQ1)
Reproduz a Tabela 1 (pág. 164) e a Análise de Regressão Linear com z-score (Seção 4 e 5).
"""
import re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from config import (
    RAW_CSV_PATH,
    RESULTS_DIR,
    COMPETENCIES,
    PAPER_TABLE1_MOCK,
)
from etapa1_dados import preparar_dados

# Lista de conectivos discursivos frequentes em português (estilo NILC-Metrix / redação ENEM)
CONECTIVOS_PT = {
    "portanto", "logo", "assim", "então", "contudo", "todavia", "entretanto",
    "porém", "mas", "embora", "conquanto", "ainda", "apesar", "conforme",
    "segundo", "consoante", "porque", "pois", "visto", "como", "já", "além",
    "ademais", "outrossim", "também", "inclusive", "nem", "ou", "ora", "quer",
    "seja", "caso", "se", "desde", "enquanto", "quando", "logo", "portanto",
    "dessa", "desse", "disso", "destarte", "dessarte", "enfim", "finalmente",
    "primeiramente", "inicialmente", "sobretudo", "principalmente", "outrora",
    "atualmente", "hoje", "então", "assim", "porquanto", "senão", "todavia",
    "logo", "consequentemente", "logo", "diante", "perante", "mediante", "para",
    "a fim", "com", "sem", "sob", "sobre", "entre", "contra", "até", "após",
}

STOPWORDS_PT = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "por", "pelo", "pela", "pelos", "pelas", "para",
    "com", "sem", "sob", "sobre", "que", "se", "e", "ou", "mas", "como", "mais",
    "muito", "já", "também", "só", "ao", "aos", "à", "às", "é", "são", "foi", "ser",
    "está", "estão", "tem", "têm", "ter", "seu", "sua", "seus", "suas", "esse", "essa",
    "este", "esta", "isso", "isto", "aquele", "aquela", "ele", "ela", "eles", "elas",
    "nosso", "nossa", "entre", "até", "após", "quando", "onde", "qual", "quais",
}


def extrair_metricas_linguisticas(texto: str) -> dict:
    texto_limpo = str(texto).strip()
    n_chars = len(texto_limpo)

    # Tokenização de palavras (letras portuguesas)
    palavras = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:-[A-Za-zÀ-ÖØ-öø-ÿ]+)?", texto_limpo)
    palavras_lower = [p.lower() for p in palavras]
    n_words = max(len(palavras_lower), 1)

    # Sentenças separadas por pontuação final (. ! ?)
    sentencas = [s.strip() for s in re.split(r"[.!?]+", texto_limpo) if len(s.strip()) > 3]
    n_sentences = max(len(sentencas), 1)

    # Comprimento médio das palavras
    avg_word_len = float(np.mean([len(p) for p in palavras_lower])) if palavras_lower else 0.0

    # Diversidade lexical: Type-Token Ratio (TTR) e Hapax Legomena Ratio
    contagem = Counter(palavras_lower)
    ttr = len(contagem) / n_words
    hapax_ratio = sum(1 for _, c in contagem.items() if c == 1) / n_words

    # Vírgulas por sentença
    n_commas = texto_limpo.count(",")
    commas_per_sentence = n_commas / n_sentences

    # Conectivos por 100 palavras
    n_connectives = sum(1 for p in palavras_lower if p in CONECTIVOS_PT)
    connectives_per_100 = (n_connectives / n_words) * 100.0

    # Comprimento médio de sentença (em palavras)
    sentence_len_words = n_words / n_sentences

    # Features adicionais inspiradas no NILC-Metrix para a Regressão Linear (RQ1)
    content_words = [p for p in palavras_lower if p not in STOPWORDS_PT and len(p) > 2]
    n_content_words = len(content_words)
    ratio_content_words = n_content_words / n_words
    n_paragraphs = len([p for p in texto_limpo.split("\n") if len(p.strip()) > 20])
    long_words_ratio = sum(1 for p in palavras_lower if len(p) >= 7) / n_words

    return {
        "Characters per essay": n_chars,
        "Words per essay": n_words,
        "Sentences per essay": n_sentences,
        "Average word length": avg_word_len,
        "Type-token ratio": ttr,
        "Hapax ratio": hapax_ratio,
        "Commas per sentence": commas_per_sentence,
        "Connectives per 100 words": connectives_per_100,
        "Sentence length (words)": sentence_len_words,
        "Content words count": n_content_words,
        "Content words ratio": ratio_content_words,
        "Paragraphs count": n_paragraphs,
        "Long words ratio (>=7 chars)": long_words_ratio,
    }


def reproduzir_tabela1_e_regressao(df: pd.DataFrame):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    features_df = pd.DataFrame([extrair_metricas_linguisticas(t) for t in df["texto"]])

    # 1. Reprodução da Tabela 1 (Comparação Oficial ENEM vs Mock Exams do artigo)
    rows_t1 = []
    for metric, mock_val in PAPER_TABLE1_MOCK.items():
        official_val = features_df[metric].mean()
        rows_t1.append({
            "Metrica": metric,
            "Official_ENEM_Reproduzido": round(official_val, 3),
            "Mock_Exams_Artigo": mock_val,
        })
    tabela1 = pd.DataFrame(rows_t1)
    t1_path = RESULTS_DIR / "tabela1_estatisticas_linguisticas.csv"
    tabela1.to_csv(t1_path, index=False)

    print("\n=== TABELA 1 (REPRODUÇÃO): CARACTERÍSTICAS LINGUÍSTICAS ===")
    print(tabela1.to_string(index=False))

    # 2. Regressão Linear Múltipla com normalização z-score (RQ1, Seção 4 e 5)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features_df.values)
    feature_names = list(features_df.columns)

    reg_rows = []
    print("\n=== REGRESSÃO LINEAR COM Z-SCORE (TOP 5 PREDITORES POR COMPETÊNCIA) ===")
    for comp in COMPETENCIES:
        y = df[comp].values
        model = LinearRegression()
        model.fit(X_scaled, y)
        r2 = model.score(X_scaled, y)
        coefs = pd.Series(model.coef_, index=feature_names)
        top5 = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(5)
        print(f"\n[{comp}] R² = {r2:.3f}")
        for feat, val in top5.items():
            print(f"   {feat:30s}: {val:+.2f} pts / 1 desvio-padrão")
            reg_rows.append({"Competencia": comp, "Feature": feat, "Coef_ZScore": round(val, 3), "R2": round(r2, 3)})

    reg_path = RESULTS_DIR / "rq1_regressao_linear_zscore.csv"
    pd.DataFrame(reg_rows).to_csv(reg_path, index=False)
    print(f"\nArquivos salvos em:\n - {t1_path}\n - {reg_path}")


if __name__ == "__main__":
    df_all, _, _ = preparar_dados()
    reproduzir_tabela1_e_regressao(df_all)
