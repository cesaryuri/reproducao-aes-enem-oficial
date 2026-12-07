# Relatório de Reprodução e Melhorias — ENEM AES (PROPOR 2026)

## 1. Replicação Completa (45/45 Checkpoints — 100% Exato)

Todos os 45 checkpoints oficiais (`mBERT`, `BERTuguês`, `BERTimbau` × *Zero-shot*, *Pretrained FT*, *Exclusive FT* × C1–C5) reproduziram exatamente até a 3ª casa decimal a Tabela 2 do artigo original, assim como todas as 30 células da Tabela 5 (Bootstrap IC 95%) e os 4 protocolos do Apêndice A (Tabela 6).

Achados de reprodutibilidade registrados:
1. `cohen_kappa_score` precisa de `labels=range(0, 201, 20)` no protocolo `no_changes`.
2. `kamel-usp/jbcs2025_bertimbau_base-C1..C5` foi publicado sem arquivos de tokenizador e exige carregar explicitamente `neuralmind/bert-base-portuguese-cased`.
3. Na Tabela 4 original, BERTimbau $\Delta C2$ (*Pretrained FT* vs. *Exclusive FT*) foi impresso como `0.332`, mas o cálculo exato é $0{,}355 - (-0{,}023) = +0{,}378$.

## 2. Duas Melhorias Implementadas (`src/etapa6_extensoes_melhorias.py`)

| Método | C1 | C2 | C3 | C4 | C5 | QWK | W-F1 | MAE Comp. | Acc ±20 | MAE Nota Final |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Artigo: BERTuguês Exclusive FT | 0,073 | 0,313 | 0,150 | 0,315 | 0,020 | 0,174 | 0,302 | 22,70 | 67,9% | 77,21 |
| Artigo: BERTuguês Zero-shot | 0,382 | 0,375 | 0,290 | 0,619 | 0,271 | 0,387 | 0,344 | 25,67 | 62,8% | 92,09 |
| Melhoria 2a: TF-IDF + Ling. + Ridge (20 pts) | 0,356 | 0,430 | 0,387 | 0,628 | 0,435 | 0,447 | 0,358 | 18,88 | **81,9%** | 58,14 |
| Artigo: BERTimbau Pretrained FT | 0,393 | 0,355 | 0,453 | 0,658 | 0,385 | 0,449 | 0,378 | 20,28 | 73,0% | 72,56 |
| Artigo: BERTuguês Pretrained FT | 0,467 | 0,449 | 0,286 | 0,685 | 0,489 | 0,475 | 0,388 | 18,98 | 75,3% | 63,26 |
| **Melhoria 1: BERTimbau PT-FT (EV-20)** | **0,561** | 0,365 | 0,420 | **0,700** | 0,380 | **0,485** | 0,281 | 21,40 | 79,1% | 71,63 |
| **Melhoria 2b: Média 50/50 (BERTuguês + Ridge)** | 0,451 | **0,519** | 0,337 | 0,698 | **0,498** | **0,501** | **0,446** | **17,21** | 78,6% | **53,49** |

## 3. Bootstrap Pareado (1.000 Reamostragens, IC 95%)

- `TF-IDF + Ling. + Ridge` vs. `BERTuguês Exclusive FT`: $\Delta = +0{,}273$, IC 95% $[+0{,}124;\,+0{,}430]$, $p < 0{,}001$ (**significante**).
- `Média 50/50 (BERTuguês + Ridge)` vs. `BERTuguês Zero-shot`: $\Delta = +0{,}113$, IC 95% $[+0{,}029;\,+0{,}210]$, $p = 0{,}010$ (**significante**).
- `Média 50/50` vs. `BERTuguês Pretrained FT`: $\Delta = +0{,}025$, IC 95% $[-0{,}011;\,+0{,}072]$, $p = 0{,}186$ (ganho consistente em QWK, W-F1 e MAE, limitado em poder estatístico por $n = 43$).
