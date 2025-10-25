from scipy.optimize import linear_sum_assignment
# ---------------------------
# Função para F1-Score com mapeamento ótimo
def cluster_f1_score(y_true, y_pred):
    """
    Calcula F1 macro e micro entre classes verdadeiras e clusters, usando mapeamento ótimo (Hungarian).
    """
    from sklearn.metrics import f1_score
    import numpy as np
    labels_true = np.array(y_true)
    labels_pred = np.array(y_pred)
    # construir matriz de contingência
    classes = np.unique(labels_true)
    clusters = np.unique(labels_pred)
    contingency = np.zeros((len(classes), len(clusters)), dtype=int)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    cluster_to_idx = {c: i for i, c in enumerate(clusters)}
    for yt, yp in zip(labels_true, labels_pred):
        i = class_to_idx[yt]
        j = cluster_to_idx[yp]
        contingency[i, j] += 1
    # Hungarian para maximizar acertos
    row_ind, col_ind = linear_sum_assignment(-contingency)
    # criar novo vetor de preditos remapeados
    cluster_map = {clusters[j]: classes[i] for i, j in zip(row_ind, col_ind)}
    y_pred_mapped = [cluster_map.get(yp, yp) for yp in labels_pred]
    # calcular F1 macro e micro
    f1_macro = f1_score(labels_true, y_pred_mapped, average="macro", zero_division=0)
    f1_micro = f1_score(labels_true, y_pred_mapped, average="micro", zero_division=0)
    return f1_macro, f1_micro
# astral_cluster_analysis.py
# Requer: python 3.9+, bibliotecas: numpy,pandas,biopython,scikit-learn,matplotlib,seaborn,joblib,scipy
# pip install numpy pandas scikit-learn biopython matplotlib seaborn joblib scipy

import os
import re
import itertools
import argparse
from collections import defaultdict
import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MaxAbsScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, MeanShift, SpectralClustering, Birch, OPTICS
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import ParameterGrid
from scipy.stats import spearmanr
from scipy import sparse
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json

# ---------------------------
# Configurações iniciais
# ---------------------------
INPUT_FASTA = "astral_2.08.fasta"   # coloque o seu arquivo aqui
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

# parâmetros para extração de features
AA = list("ACDEFGHIKLMNPQRSTVWY")  # 20 aminoácidos canônicos
pair_k = 2  # pares de aminoácidos
# skip X: distância entre os pares; aqui faremos sweep em [0,1,2] por exemplo
skip_vals = [0,1,2]

# PCA
PCA_COMPONENTS = 300

# Algoritmos & grid de parâmetros (inicial; aumente conforme necessário)
cluster_methods = {
    "KMeans": (KMeans, {"n_clusters": [20,50,100], "random_state":[42]}),
    "Agglomerative": (AgglomerativeClustering, {"n_clusters":[20,50,100], "linkage": ["ward","average","complete"]}),
    "DBSCAN": (DBSCAN, {"eps":[0.5,1.0,1.5], "min_samples":[5,10]}),
    "OPTICS": (OPTICS, {"min_samples":[5,10], "max_eps":[np.inf]}),
    "MeanShift": (MeanShift, {"bandwidth":[None]}),
    "Spectral": (SpectralClustering, {"n_clusters":[20,50], "random_state":[42], "n_init":[10]}),
    "Birch": (Birch, {"n_clusters":[20,50,100]}),
    "GMM": (GaussianMixture, {"n_components":[20,50,100], "random_state":[42]})
}

# Métricas internas
internal_metrics = {
    "silhouette": lambda X, labels: silhouette_score(X, labels) if len(np.unique(labels))>1 and len(labels)>len(np.unique(labels)) else np.nan,
    "calinski": lambda X, labels: calinski_harabasz_score(X, labels) if len(np.unique(labels))>1 else np.nan,
    "davies": lambda X, labels: davies_bouldin_score(X, labels) if len(np.unique(labels))>1 else np.nan
}

# ---------------------------
# Funções auxiliares
# ---------------------------
def parse_label_from_header(header):
    """
    Extrai a 'classe' do header conforme descrito:
    - Tenta primeiro separar por whitespace e pegar o primeiro token
    - Se houver '|' ou ':' tenta separar por esses
    Ajuste conforme o formato real do seu FASTA.
    """
    h = header.strip()
    # se tem pipe
    if "|" in h:
        return h.split("|")[0]
    if ":" in h:
        return h.split(":")[0]
    # padrão: primeiro token
    return h.split()[0]

def read_fasta_labels(fasta_file):
    seqs = []
    labels = []
    for rec in SeqIO.parse(fasta_file, "fasta"):
        seq = str(rec.seq).upper()
        if len(seq) < 1:
            continue
        seqs.append(seq)
        labels.append(parse_label_from_header(rec.description))
    return seqs, labels

def extract_sparse_binary_kmer_matrix(seqs, skip):
    """
    Extrai uma matriz esparsa (CSR) binária onde cada coluna é um kmer observado do tipo 'AB_{skip}_CD'.
    Faz duas passagens: 1) coleta o vocabulário observado; 2) monta arrays (data, rows, cols) e cria CSR.
    Retorna (X_csr, vocab_list).
    """
    observed = set()
    AA_set = set(AA)
    # 1) coletar todos os kmers observados
    for seq in seqs:
        L = len(seq)
        for i in range(max(0, L - (4 + skip) + 1)):
            a = seq[i:i+2]
            c = seq[i+2+skip : i+4+skip]
            if len(a) == 2 and len(c) == 2 and set(a + c).issubset(AA_set):
                observed.add(f"{a}_{skip}_{c}")

    vocab = sorted(observed)
    vocab_index = {k: i for i, k in enumerate(vocab)}
    n = len(seqs)
    m = len(vocab)

    data = []
    rows = []
    cols = []

    for ridx, seq in enumerate(seqs):
        L = len(seq)
        seen_in_seq = set()
        for i in range(max(0, L - (4 + skip) + 1)):
            a = seq[i:i+2]
            c = seq[i+2+skip : i+4+skip]
            if len(a) == 2 and len(c) == 2 and set(a + c).issubset(AA_set):
                key = f"{a}_{skip}_{c}"
                cid = vocab_index.get(key)
                if cid is not None and cid not in seen_in_seq:
                    # binary presence
                    data.append(1)
                    rows.append(ridx)
                    cols.append(cid)
                    seen_in_seq.add(cid)

    if len(data) == 0:
        X = sparse.csr_matrix((n, m), dtype=np.uint8)
    else:
        X = sparse.csr_matrix((data, (rows, cols)), shape=(n, m), dtype=np.uint8)
    return X, vocab

# ---------------------------
# Pipeline principal
# ---------------------------
def main():
    parser = argparse.ArgumentParser(description="Pipeline de extração, redução e clustering de kmers 2x2 com skip")
    parser.add_argument("--input", "-i", help="Caminho para arquivo FASTA (substitui INPUT_FASTA)")
    parser.add_argument("--test", action="store_true", help="Executa pipeline de teste com sequências sintéticas (rápido)")
    parser.add_argument("--max-samples", type=int, default=None, help="Limitar número de sequências (aplica-se quando input fornecido)")
    args = parser.parse_args()

    if args.input:
        fasta_path = args.input
    else:
        fasta_path = INPUT_FASTA

    if args.test:
        print("Gerando sequências sintéticas para teste...")
        rng = np.random.default_rng(42)
        n = 50
        L = 200
        seqs = []
        labels = []
        for i in range(n):
            seq = "".join(rng.choice(AA, size=L))
            seqs.append(seq)
            labels.append(f"C{int(i%5)}")
        labels = np.array(labels)
        print(f"Sequências sintéticas geradas: {len(seqs)}. Classes únicas: {len(np.unique(labels))}")
    else:
        print("Lendo sequências...")
        if not os.path.exists(fasta_path):
            print(f"Arquivo FASTA não encontrado: {fasta_path}\nPasse --input <arquivo.fasta> ou use --test para rodar com dados sintéticos.")
            return
        seqs, labels = read_fasta_labels(fasta_path)
        if args.max_samples:
            seqs = seqs[: args.max_samples]
            labels = np.array(labels[: args.max_samples])
        else:
            labels = np.array(labels)
        print(f"Sequências carregadas: {len(seqs)}. Classes únicas: {len(np.unique(labels))}")

    results = []
    for skip in skip_vals:
        print("Extraindo features (skip={})...".format(skip))
        X_bin, vocab = extract_sparse_binary_kmer_matrix(seqs, skip)
        print("Matriz binária criada:", X_bin.shape)

        # normalizar (opcional) e PCA
        print("Escalando (MaxAbs) e rodando TruncatedSVD (PCA esparso)...")
        scaler = MaxAbsScaler()  # funciona bem com matrizes esparsas binárias
        Xs = scaler.fit_transform(X_bin)
        # definir n_components de forma segura
        n_possible = max(1, min(PCA_COMPONENTS, Xs.shape[1], Xs.shape[0]))
        svd = TruncatedSVD(n_components=n_possible, random_state=42)
        X_pca = svd.fit_transform(Xs)
        print("SVD feito. Shape:", X_pca.shape)

        # salvar SVD reduzido
        svd_path = os.path.join(RESULT_DIR, f"svd_skip{skip}.joblib")
        joblib.dump((svd, scaler), svd_path)

        # iterar algoritmos e grids
        for name, (cls, param_grid) in cluster_methods.items():
            print("Rodando", name)
            for params in ParameterGrid(param_grid):
                # instanciar
                try:
                    if name == "GMM":
                        model = cls(**params)
                        labels_pred = model.fit_predict(X_pca)
                    elif name == "MeanShift":
                        model = cls(**params)
                        labels_pred = model.fit_predict(X_pca)
                    else:
                        model = cls(**params)
                        # alguns modelos usam .fit_predict, outros (GMM) usamos acima
                        if hasattr(model, "fit_predict"):
                            labels_pred = model.fit_predict(X_pca)
                        else:
                            model.fit(X_pca)
                            if hasattr(model, "labels_"):
                                labels_pred = model.labels_
                            elif hasattr(model, "predict"):
                                labels_pred = model.predict(X_pca)
                            else:
                                labels_pred = np.full(X_pca.shape[0], -1)
                except Exception as e:
                    print(f"Falha ao rodar {name} com {params}: {e}")
                    continue

                # métricas internas
                ints = {}
                for mname, func in internal_metrics.items():
                    try:
                        val = func(X_pca, labels_pred)
                    except Exception:
                        val = np.nan
                    ints[mname] = val

                # Métricas externas: ARI, NMI, F1 macro/micro (com mapeamento ótimo)
                try:
                    ari = adjusted_rand_score(labels, labels_pred)
                    nmi = normalized_mutual_info_score(labels, labels_pred, average_method='arithmetic')
                    f1_macro, f1_micro = cluster_f1_score(labels, labels_pred)
                except Exception:
                    ari = np.nan
                    nmi = np.nan
                    f1_macro = np.nan
                    f1_micro = np.nan

                # armazenar
                record = {
                    "skip": skip,
                    "method": name,
                    "params": json.dumps(params),
                    "n_clusters": int(len(np.unique(labels_pred))) if labels_pred is not None else np.nan,
                    "ari": ari,
                    "nmi": nmi,
                    "f1_macro": f1_macro,
                    "f1_micro": f1_micro,
                    **{f"int_{k}": v for k,v in ints.items()}
                }
                results.append(record)

        # salvar resultados parciais
        df_res = pd.DataFrame(results)
        df_res.to_csv(os.path.join(RESULT_DIR, f"results_partial_skip{skip}.csv"), index=False)

    # final results
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(RESULT_DIR, "results_all.csv"), index=False)
    print("Resultados salvos em", RESULT_DIR)

    # correlações: para cada métrica interna vs F1 macro
    corr = {}
    for m in ["int_silhouette", "int_calinski", "int_davies"]:
        # davies: menor é melhor, ajustar sinal para correlação com F1 (maior melhor)
        if m == "int_davies":
            series = -df[m]
        else:
            series = df[m]
        valid = ~series.isna() & ~df["f1_macro"].isna()
        if valid.sum() > 5:
            r, p = spearmanr(series[valid], df.loc[valid, "f1_macro"])
            corr[m] = {"spearman_r": r, "p": p}
        else:
            corr[m] = {"spearman_r": np.nan, "p": np.nan}

    # salvar correlações
    pd.DataFrame.from_dict(corr, orient="index").to_csv(os.path.join(RESULT_DIR, "metric_correlations.csv"))

    # escolha objetiva:
    # 1) pegar a métrica interna com maior |spearman_r|
    best_metric = max(corr.items(), key=lambda x: abs(x[1]["spearman_r"]) if not np.isnan(x[1]["spearman_r"]) else -1)[0]
    print("Métrica interna mais correlacionada com F1_macro:", best_metric)

    # 2) selecionar configuração com melhor valor nessa métrica (note: se davies, usamos negativo)
    metric_col = best_metric
    if metric_col == "int_davies":
        sel = df.loc[df[metric_col].idxmin()]  # menor davies
    else:
        sel = df.loc[df[metric_col].idxmax()]
    sel.to_json(os.path.join(RESULT_DIR, "best_config_by_correlation.json"))
    print("Melhor configuração sugerida (salva em best_config_by_correlation.json):")
    print(sel.to_dict())

if __name__ == "__main__":
    main()
