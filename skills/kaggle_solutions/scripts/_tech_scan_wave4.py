# -*- coding: utf-8 -*-
"""第四波技术扫描: 前三波未覆盖的技术族(含 rank-4 新语料 1306 页)。
用法: python scripts/_tech_scan_wave4.py
"""
import re
from collections import Counter
from pathlib import Path

PAGES = Path(__file__).resolve().parent.parent / "data" / "pages"

TECHS = {
    "polynomial interactions": r"polynomial feature|interaction feature|feature interaction",
    "mutual info / chi2 filter": r"mutual information|mutual_info|chi.?square|chi2",
    "word2vec/doc2vec feats": r"word2vec|doc2vec|glove|fasttext",
    "llm/embedding feats": r"\bllm\b.{0,30}(feature|embedding|text)|gpt.{0,20}embedding|sentence.?transformer",
    "threshold optimization": r"threshold.{0,20}(optimi|search|tune)|optimi[sz]e.{0,15}threshold",
    "tscv time series cv": r"time series (cross|split)|timeseries split|tscv|expanding window.{0,15}(cv|validation)",
    "pseudo label refinements": r"pseudo.?label",
    "bayesian opt (hyperopt)": r"hyperopt|bayesian optimi|optuna",
    "spearman corr filter": r"spearman",
    "mean encoding double cv": r"mean encod|target statistic",
    "leave one out encoding": r"leave.?one.?out",
    "frequency encoding": r"frequency encod|count encod",
    "weighted / focal blending": r"weight.{0,15}(average|ensemble).{0,20}(optimi|grid)",
    "stacking meta features": r"stacked generalization|meta.?feature|stack.{0,15}(logistic|linear)",
    "feature importance stability": r"importance.{0,20}(stability|across fold)|stable feature",
    "adversarial / domain shift": r"adversarial|domain adaptation|distribution shift",
    "image feature extractions": r"image.{0,20}(feature|embedding|cnn feature)",
    "text preprocessing rules": r"lowercas.{0,20}(text|clean)|text cleaning|lemmatiz|stopword",
    "groupby expanding stats": r"expanding.{0,15}(mean|sum|window)|cumulative.{0,15}(sum|mean)",
    "clustering for cats": r"cluster.{0,25}(categor|label|feature)|kmeans.{0,20}(feature|cluster id)",
    "pca feature reduction": r"\bpca\b|principal component",
    "clip/rounding probabilities": r"clip.{0,15}probabilit|probabilit.{0,15}clip",
    "seed averaging": r"seed.{0,15}(averag|ensembl)|multiple seeds",
    "bagging / subsampling rows": r"\bbagging\b|bootstrap sample|row subsampl",
}


counts = Counter()
docs_with = Counter()
files = list(PAGES.rglob("*.txt"))
compiled = {k: re.compile(v, re.I) for k, v in TECHS.items()}
for f in files:
    try:
        text = f.read_text(encoding="utf-8", errors="ignore").lower()
    except Exception:
        continue
    for k, rx in compiled.items():
        n = len(rx.findall(text))
        if n:
            counts[k] += n
            docs_with[k] += 1

print("corpus: {} solution pages\n".format(len(files)))
print("{:<34}{:>9}{:>7}".format("technique(wave4)", "mentions", "docs"))
for k, v in counts.most_common():
    print("{:<34}{:>9}{:>7}".format(k, v, docs_with[k]))
for k in set(TECHS) - set(counts):
    print("{:<34}{:>9}{:>7}".format(k, 0, 0))
