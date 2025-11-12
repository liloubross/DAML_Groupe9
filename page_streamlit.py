import streamlit as st
import pandas as pd
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_curve, auc)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils import shuffle
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, f1_score
from collections import Counter
from imblearn.under_sampling import RandomUnderSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# -----------------------
# 1. Chargement des données
# -----------------------
@st.cache_data  # cache pour éviter de recharger à chaque exécution
def load_data(path="drug_consumption.data"):
    """Charge le dataset et sépare les variables explicatives (X) et cibles (y_all)."""
    df = pd.read_csv(path, header=None)
    X = df.iloc[:, 1:13]
    y_all = df.iloc[:, 13:]
    drogues = [
        ("alcohol", 13), ("amphet", 14), ("amyl", 15), ("benzos", 16),
        ("caff", 17), ("cannabis", 18), ("choc", 19), ("coke", 20),
        ("crack", 21), ("ecstasy", 22), ("heroin", 23), ("ketamine", 24),
        ("legalh", 25), ("lsd", 26), ("meth", 27), ("mushrooms", 28),
        ("nicotine", 29), ("semer", 30), ("vsa", 31)
    ]
    return X, y_all, drogues


# -----------------------
# 2. Fonctions utilitaires
# -----------------------

def binarize_labels(y, include_CL2_as_user=True, to0and1=False):
    #Regroupe les classes CL0–CL6 en user/non-user selon le seuil choisi
    y_bin = y.copy()
    if include_CL2_as_user:  # seuil : consommation dans les 10 dernières années
        non_user = ["CL0", "CL1"]
        user = ["CL2", "CL3", "CL4", "CL5", "CL6"]
    else:  # seuil : consommation dans l’année
        non_user = ["CL0", "CL1", "CL2"]
        user = ["CL3", "CL4", "CL5", "CL6"]
    if to0and1:  
        return y_bin.replace(non_user, -1).replace(user, 1)
    return y_bin.replace(non_user, "non-user").replace(user, "user")


def get_model(technique):
    #Retourne un modèle sklearn selon la méthode choisie.
    if technique == "Régression logistique multinomiale":
        return LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=1000)
    elif technique == "Regression binaire":
        return LogisticRegression(solver="lbfgs", max_iter=1000)
    elif technique == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=4)
    elif technique == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    else:
        raise ValueError(f"Technique inconnue : {technique}")


def load_or_init_scores(path):
    #Charge les scores précédemment sauvegardés 
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def save_scores(scores, path):
    #Sauvegarde les scores (fichier JSON)
    with open(path, "w") as f:
        json.dump(scores, f, indent=4)


# -----------------------
# 3. Évaluation générique
# -----------------------
def eval_drogue(X_train, X_test, y_train_all, y_test_all, drogues, technique, drogue_name, include_CL2_as_user=True, binary=False, harmonisation=False, Leave_One_Out=False, save=True):
    #Évalue un modèle sur une drogue spécifique 

    model = get_model(technique)
    col_index = dict(drogues)[drogue_name]

    # Extraction des cibles pour la drogue
    y_train = y_train_all.iloc[:, col_index - 13]
    y_test = y_test_all.iloc[:, col_index - 13]

    if technique == "Regression binaire" or binary:
        y_train = binarize_labels(y_train, include_CL2_as_user)
        y_test = binarize_labels(y_test, include_CL2_as_user)

    # Fichier de sauvegarde selon le modèle
    save_file = {
        "Régression logistique multinomiale": "results_multinom.json",
        "Regression binaire": "results_bin.json",
        "Random Forest": "results_rf.json",
        "KNN": "results_KNN.json"
    }[technique]

    scores = load_or_init_scores(save_file)
    key = f"{drogue_name}_{'CL2user' if include_CL2_as_user else 'CL2nonuser'}" if technique == "Regression binaire" else drogue_name

    # Entraînement du modèle
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    if save:
        scores[key] = acc
        save_scores(scores, save_file)

    return acc, model, y_test, y_pred


def compute_mean_accuracy(X_train, X_test, y_train_all, y_test_all, drogues,technique, include_CL2_as_user=True):
    #Calcule la moyenne des précisions pour toutes les drogues

    accs = []
    for nom, _ in drogues:
        acc, _, _, _ = eval_drogue(
            X_train, X_test, y_train_all, y_test_all, drogues,
            technique, nom, include_CL2_as_user, save=False
        )
        accs.append(acc)
    return sum(accs) / len(accs)


# -----------------------
# 4. Métriques d’évaluation
# -----------------------

def evaluate_model(model, X_test, y_test, y_pred, average="binary"):
    #Retourne les principales métriques de performance 
    kwargs = {"zero_division": 0}
    if average == "binary":
        kwargs["pos_label"] = "user"

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average=average, **kwargs),
        "recall": recall_score(y_test, y_pred, average=average, **kwargs),
        "f1": f1_score(y_test, y_pred, average=average, **kwargs),
        "auc": None
    }

    # Calcul de l’AUC uniquement si le modèle fournit des probabilités
    if average == "binary" and hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test.map({"non-user": 0, "user": 1}), y_score)
        metrics["auc"] = auc(fpr, tpr)

    return metrics


def plot_confusion_matrix(y_test, y_pred, labels):
    #Affiche la matrice de confusion 
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(cmap=plt.cm.Blues, ax=ax, xticks_rotation=45)
    st.pyplot(fig)


def plot_roc_curve(model, X_test, y_test):
    #Affiche la courbe ROC si possible (modèles probabilistes)
    if not hasattr(model, "predict_proba"):
        st.warning("Ce modèle ne permet pas de calculer la courbe ROC.")
        return None

    y_score = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test.map({"non-user": 0, "user": 1}), y_score)
    auc_score = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {auc_score:.2f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("Faux positifs")
    ax.set_ylabel("Vrais positifs")
    ax.legend()
    st.pyplot(fig)
    return auc_score


# -----------------------
# 5. Test et validation
# -----------------------

def model_validation_tests(X, y, technique="Regression binaire", drogue_name="cannabis", include_CL2_as_user=True, n_features_to_test=[6, 8, 10, 12]):
    #Compare plusieurs valeurs de C et tailles de RFE pour la régression logistique
    y_bin = binarize_labels(y, include_CL2_as_user)
    X = X.copy()
    results = []

    # Liste de C à tester
    C_values = [0.01, 0.1, 1, 10, 100]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for C in C_values:
        base_model = LogisticRegression(solver="lbfgs", max_iter=1000, C=C, class_weight="balanced")
        f1_user = make_scorer(f1_score, pos_label="user", zero_division=0)
        scores = cross_val_score(base_model, X, y_bin, cv=cv, scoring=f1_user)
        results.append({"C": C, "n_features": X.shape[1], "feature_selection": "none", "mean_f1": np.mean(scores)})

        # Sélection récursive de variables
        for n_feat in n_features_to_test:
            selector = RFE(base_model, n_features_to_select=n_feat)
            selector.fit(X, y_bin)
            selected_features = list(X.columns[selector.support_])
            scores = cross_val_score(base_model, X, y_bin, cv=cv, scoring=f1_user)
            results.append({
                "C": C, "n_features": n_feat, "feature_selection": "RFE",
                "mean_f1": np.mean(scores), "selected_features": selected_features
            })

    df_results = pd.DataFrame(results).sort_values(by="mean_f1", ascending=False).reset_index(drop=True)
    st.markdown(f"### Tests et validation pour {drogue_name}")
    st.dataframe(df_results[["C", "n_features", "feature_selection", "mean_f1"]])

    best = df_results.iloc[0]
    st.success(f"Meilleur modèle : C={best.C}, {best.n_features} variables, F1={best.mean_f1:.3f}")
    if "selected_features" in best and isinstance(best.selected_features, list):
        st.write("Variables retenues :", best.selected_features)
    return df_results



def plot_f1_vs_C_with_without_RFE(X, y, include_CL2_as_user=True, C_values=(0.01, 0.1, 1, 10, 100),n_features_to_test=(6, 8, 10, 12),title="Évolution du F1 moyen vs C"):
    #Trace la variation du F1 moyen en fonction de C, avec et sans RFE
    y_bin = binarize_labels(y, include_CL2_as_user)

    f1_user = make_scorer(f1_score, pos_label="user", zero_division=0)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    f1_no_rfe, f1_with_rfe = [], []

    for C in C_values:
        # Sans RFE
        pipe_no = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(solver="lbfgs", max_iter=1000,
                                       C=C, class_weight="balanced"))
        ])
        scores_no = cross_val_score(pipe_no, X, y_bin, cv=cv, scoring=f1_user)
        f1_no_rfe.append(scores_no.mean())

        # Avec RFE
        best_f1_for_C = -np.inf
        for n_feat in n_features_to_test:
            pipe_rfe = Pipeline([
                ("scaler", StandardScaler()),
                ("rfe", RFE(LogisticRegression(solver="lbfgs", max_iter=1000,
                                               C=C, class_weight="balanced"),
                            n_features_to_select=n_feat)),
                ("clf", LogisticRegression(solver="lbfgs", max_iter=1000,
                                           C=C, class_weight="balanced"))
            ])
            scores_rfe = cross_val_score(pipe_rfe, X, y_bin, cv=cv, scoring=f1_user)
            best_f1_for_C = max(best_f1_for_C, scores_rfe.mean())

        f1_with_rfe.append(best_f1_for_C)

    # Plot Streamlit 
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot(C_values, f1_no_rfe, marker="o", label="Sans RFE")
    ax.plot(C_values, f1_with_rfe, marker="o", label="Avec RFE")
    ax.set_xscale("log")
    ax.set_xlabel("C")
    ax.set_ylabel("F1 moyen")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    st.pyplot(fig)


# -----------------------
# 6. Impact du nombre d’arbres dans la Random Forest
# -----------------------

def nb_estimators(X_train, X_test, y_train_all, y_test_all, drogues, drogue, binary, include_CL2_as_user, average, n_min=5, n_max=200, step=50):
    #Étudie l’évolution du score F1 selon le nombre d’arbres dans la Random Forest

    col_index = dict(drogues)[drogue]
    y_train = y_train_all.iloc[:, col_index - 13].copy()
    y_test = y_test_all.iloc[:, col_index - 13].copy()

    # Binarisation si cas binaire sélectionné
    if binary:
        y_train = binarize_labels(y_train, include_CL2_as_user)
        y_test = binarize_labels(y_test, include_CL2_as_user)

    nb_estimators_list, f1_scores = [], []

    # On fait varier le nombre d’arbres
    for n in range(n_min, n_max, step):
        model = RandomForestClassifier(n_estimators=n, random_state=4)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        nb_estimators_list.append(n)
        results = evaluate_model(model, X_test, y_test, y_pred, average)
        f1_scores.append(results["f1"])

    # Affichage dans Streamlit
    st.markdown("### F1 en fonction du nombre d'arbres")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(nb_estimators_list, f1_scores, linestyle='-', color='b')
    ax.set_xlabel("Nombre d'estimateurs")
    ax.set_ylabel("F1 score")
    ax.set_title(f"Random Forest par nombre d'estimateurs pour {drogue}")
    ax.legend()
    st.pyplot(fig)

    # Sélection du meilleur modèle
    max_f1 = max(f1_scores)
    best_n = nb_estimators_list[f1_scores.index(max_f1)]
    best_model = RandomForestClassifier(n_estimators=best_n, random_state=4)
    best_model.fit(X_train, y_train)
    y_pred_best = best_model.predict(X_test)
    metrics = evaluate_model(best_model, X_test, y_test, y_pred_best, average)

    # Résumé numérique
    st.markdown("### Résultats numériques")
    st.write(f"**Meilleur F1 score** : {metrics['f1']:.3f}")
    st.write(f"**Nombre d'arbres optimal** : {best_n}")


# -----------------------
# 7. Influence de la profondeur maximale
# -----------------------

def max_depth(X_train, X_test, y_train_all, y_test_all, drogues, drogue, binary,include_CL2_as_user, average):
    #Évalue l’impact de la profondeur maximale des arbres sur le score F1

    col_index = dict(drogues)[drogue]
    y_train = y_train_all.iloc[:, col_index - 13].copy()
    y_test = y_test_all.iloc[:, col_index - 13].copy()

    if binary:
        y_train = binarize_labels(y_train, include_CL2_as_user)
        y_test = binarize_labels(y_test, include_CL2_as_user)

    max_depths, f1 = [i for i in range(1, 51)], []

    for n in max_depths:
        model = RandomForestClassifier(max_depth=n, random_state=4)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        f1.append(evaluate_model(model, X_test, y_test, y_pred, average)["f1"])

    # Affichage de la courbe F1 = f(max_depth)
    st.markdown("### f1 en fonction de la profondeur maximale des arbres")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(max_depths, f1, linestyle='-', color='b')
    ax.set_xlabel("Profondeur maximale")
    ax.set_ylabel("f1 score")
    ax.set_title("Random Forest avec profondeur maximale pour " + str(drogue))
    ax.legend()
    st.pyplot(fig)

    # Extraction de la meilleure profondeur
    maximum = max(f1)
    indice = f1.index(maximum)
    st.write(f"**Maximum ** : {maximum:.3f}")
    st.write(f"**Profondeur maximale optimale ** : {max_depths[indice]}")

    # Entraînement final avec cette profondeur optimale
    best_depth = max_depths[indice]
    model_best = RandomForestClassifier(max_depth=best_depth, random_state=4)
    model_best.fit(X_train, y_train)
    y_pred_best = model_best.predict(X_test)
    metrics = evaluate_model(model_best, X_test, y_test, y_pred_best, average)


# -----------------------
# 8. Grid Search
# -----------------------

def grid_search(X_train, X_test, y_train_all, y_test_all, drogues, drogue, binary, include_CL2_as_user, average):
    #Recherche des meilleurs hyperparamètres (n_estimators, max_depth) via GridSearch

    col_index = dict(drogues)[drogue]
    y_train = y_train_all.iloc[:, col_index - 13].copy()
    y_test = y_test_all.iloc[:, col_index - 13].copy()

    if binary:
        y_train = binarize_labels(y_train, include_CL2_as_user)
        y_test = binarize_labels(y_test, include_CL2_as_user)

    # Définition du F1 scorer selon le mode choisi
    if average == "binary":
        scorer = make_scorer(f1_score, pos_label="user", zero_division=0)
    else:
        scorer = make_scorer(f1_score, average="macro", zero_division=0)

    # Grille des hyperparamètres à tester
    param_grid = {
        "n_estimators": range(10, 110, 10),
        "max_depth": range(1, 21),
    }

    # Cross-validation stratifiée
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    gs = GridSearchCV(
        RandomForestClassifier(random_state=4, class_weight="balanced"),
        param_grid=param_grid,
        scoring=scorer,
        cv=cv,
        n_jobs=-1,
        refit=True,
        error_score=np.nan,
    )
    gs.fit(X_train, y_train)

    st.markdown("### Résultats de la Cross-Validation (train)")
    st.write(f"Meilleurs paramètres : {gs.best_params_}")
    st.write(f"Meilleur F1 (moyenne CV) : {gs.best_score_:.3f}")

    # Heatmap des résultats de la CV
    cvres = pd.DataFrame(gs.cv_results_)
    pivot = cvres.pivot_table(index="param_max_depth",
                              columns="param_n_estimators",
                              values="mean_test_score",
                              aggfunc="mean")

    if pivot.size == 0 or pivot.isna().all().all():
        st.warning("Impossible d’afficher la heatmap : scores vides/NaN.")
    else:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", ax=ax)
        ax.set_title("Heatmap du F1 (CV sur train)")
        st.pyplot(fig)

    # Évaluation finale sur le jeu de test
    best_model = gs.best_estimator_
    y_pred_best = best_model.predict(X_test)
    metrics = evaluate_model(best_model, X_test, y_test, y_pred_best, average)

    st.markdown("### Résultats finaux sur test")
    for k, v in metrics.items():
        if v is not None:
            st.write(f"{k.capitalize()} : {v:.2f}")
    plot_confusion_matrix(y_test, y_pred_best, best_model.classes_)


# -----------------------
# 9. Influence du nombre de voisins (KNN)
# -----------------------

def k_NN(X_train, X_test, y_train_all, y_test_all, drogues, drogue, binary, include_CL2_as_user, average):
    #Étudie l’évolution du F1 selon le nombre de voisins dans un KNN

    col_index = dict(drogues)[drogue]
    y_train = y_train_all.iloc[:, col_index - 13].copy()
    y_test = y_test_all.iloc[:, col_index - 13].copy()

    if binary:
        y_train = binarize_labels(y_train, include_CL2_as_user)
        y_test = binarize_labels(y_test, include_CL2_as_user)

    neighbors, f1 = [i for i in range(1, 151)], []

    # Boucle sur différents k
    for k in neighbors:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        f1.append(evaluate_model(model, X_test, y_test, y_pred, average)["f1"])

    # Affichage dans Streamlit
    st.markdown("### f1 score en fonction du nombre de voisins")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(neighbors, f1, linestyle='-', color='b')
    ax.set_xlabel("Nombre de voisins")
    ax.set_ylabel("f1")
    ax.set_title("Modèle des plus proches voisins pour " + drogue)
    ax.legend()
    st.pyplot(fig)

    # Extraction du meilleur k
    maximum = max(f1)
    indice = f1.index(maximum)
    st.write(f"**Maximum ** : {maximum:.3f}")
    st.write(f"**Nombre de voisins optimal ** : {neighbors[indice]}")

    # Réévaluation avec le meilleur modèle
    best_k = neighbors[indice]
    model_best = KNeighborsClassifier(n_neighbors=best_k)
    model_best.fit(X_train, y_train)
    y_pred_best = model_best.predict(X_test)
    metrics = evaluate_model(model_best, X_test, y_test, y_pred_best, average)

# -----------------------
# 10. Analyse de la prédiction d'addiction à l'alcool
# -----------------------

def analyse_alcool(X_train, X_test, y_train_all, y_test_all, drogues, binary, include_CL2_as_user, average, X, y_all):
    # Préparer les cibles alcool
    col_alc = dict(drogues)['alcohol']
    y_train = y_train_all.iloc[:, col_alc - 13].copy()
    y_test  = y_test_all.iloc[:,  col_alc - 13].copy()
    y_alc   = y_all.iloc[:,       col_alc - 13].copy()

    col_can = dict(drogues)['cannabis']
    y_can   = y_all.iloc[:, col_can - 13].copy()

    # Binariser en {-1, +1}
    to_pm1 = True
    if binary:
        y_train = binarize_labels(y_train, include_CL2_as_user, to0and1=to_pm1)
        y_test  = binarize_labels(y_test,  include_CL2_as_user, to0and1=to_pm1)
    y_alc = binarize_labels(y_alc, include_CL2_as_user, to0and1=to_pm1)
    y_can = binarize_labels(y_can, include_CL2_as_user, to0and1=to_pm1)

    # SMOTE 
    def smote_resample_safe(Xtr, ytr, sampling_strategy=1.0, k_pref=5):
        counts = Counter(ytr)
        minority = min(counts, key=counts.get)
        min_count = counts[minority]
        k_safe = max(1, min(k_pref, min_count - 1))
        if k_safe < 1:
            rus = RandomUnderSampler(random_state=42)
            return rus.fit_resample(Xtr, ytr), "RUS"
        try:
            sm = SMOTE(random_state=42, k_neighbors=k_safe, sampling_strategy=sampling_strategy)
            return sm.fit_resample(Xtr, ytr), "SMOTE"
        except ValueError:
            rus = RandomUnderSampler(random_state=42)
            return rus.fit_resample(Xtr, ytr), "RUS"

    # harmonisation vs pas d’harmonisation
    classes = [-1, 1]
    n_estimators_list = list(range(5, 150, 30))
    F1_pos, F1_pos_res = [], []
    F1_neg, F1_neg_res = [], []

    # Jeu resamplé (balanced 1.0) avec SMOTE
    (X_res, y_res), resampler_used = smote_resample_safe(X_train, y_train, sampling_strategy=1.0, k_pref=5)

    for n in n_estimators_list:
        rf = RandomForestClassifier(n_estimators=n, random_state=42)
        rf_res = RandomForestClassifier(n_estimators=n, random_state=42)

        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_test)

        rf_res.fit(X_res, y_res)
        y_pred_res = rf_res.predict(X_test)

        F1_pos.append(f1_score(y_test, y_pred, pos_label=1))
        F1_neg.append(f1_score(y_test, y_pred, pos_label=-1))
        F1_pos_res.append(f1_score(y_test, y_pred_res, pos_label=1))
        F1_neg_res.append(f1_score(y_test, y_pred_res, pos_label=-1))

    st.title("Analyse performances modèle avec et sans harmonisation des données")

    # Graphique F1 classe négative
    fig1, ax1 = plt.subplots()
    ax1.plot(n_estimators_list, F1_neg,     linestyle='-', marker='o', label="Sans harmonisation")
    ax1.plot(n_estimators_list, F1_neg_res, linestyle='-', marker='o', label="Avec harmonisation")
    ax1.set_xlabel("Nombre d'arbres")
    ax1.set_ylabel("F1-score")
    ax1.set_title("Négative : F1 vs n_estimators")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    st.pyplot(fig1)

    # Graphique F1 classe positive
    fig2, ax2 = plt.subplots()
    ax2.plot(n_estimators_list, F1_pos,     linestyle='-', marker='o', label="Sans harmonisation")
    ax2.plot(n_estimators_list, F1_pos_res, linestyle='-', marker='o', label="Avec harmonisation")
    ax2.set_xlabel("Nombre d'arbres")
    ax2.set_ylabel("F1-score")
    ax2.set_title("Positive : F1 vs n_estimators")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    st.pyplot(fig2)

    # Maxima lisibles
    max_pos,  idx_pos  = max(F1_pos),     int(np.argmax(F1_pos))
    max_posr, idx_posr = max(F1_pos_res), int(np.argmax(F1_pos_res))
    max_neg,  idx_neg  = max(F1_neg),     int(np.argmax(F1_neg))
    max_negr, idx_negr = max(F1_neg_res), int(np.argmax(F1_neg_res))

    st.write(f"Max F1 sans harmonisation : {max_pos:.3f} à n={n_estimators_list[idx_pos]}")
    st.write(f"Max F1 avec harmonisation  : {max_posr:.3f} à n={n_estimators_list[idx_posr]}")
    st.write(f"Max F1 sans harmonisation : {max_neg:.3f} à n={n_estimators_list[idx_neg]}")
    st.write(f"Max F1 avec harmonisation  : {max_negr:.3f} à n={n_estimators_list[idx_negr]}")

    #On observe généralement que l’harmonisation aide la classe minoritaire, parfois au détriment de la classe majoritaire. Le gain global n’est pas garanti.

    # Étude du paramètre k_neighbors de SMOTE 
    st.title("Influence des paramètres de SMOTE")

    k_list = list(range(1, 15))
    F1_pos_k, F1_neg_k = [], []

    for k in k_list:
        counts = Counter(y_train)
        min_count = min(counts.values())
        if min_count <= 1:
            # Impossible de faire SMOTE
            F1_pos_k.append(np.nan)
            F1_neg_k.append(np.nan)
            continue

        k_safe = max(1, min(k, min_count - 1))
        try:
            sm = SMOTE(random_state=42, k_neighbors=k_safe, sampling_strategy=1.0)
            Xr, yr = sm.fit_resample(X_train, y_train)
            rf = RandomForestClassifier(n_estimators=50, random_state=42)
            rf.fit(Xr, yr)
            ypr = rf.predict(X_test)
            F1_pos_k.append(f1_score(y_test, ypr, pos_label=1))
            F1_neg_k.append(f1_score(y_test, ypr, pos_label=-1))
        except ValueError:
            F1_pos_k.append(np.nan)
            F1_neg_k.append(np.nan)

    fig3, ax3 = plt.subplots()
    ax3.plot(k_list, F1_pos_k, linestyle='-', marker='o', label='F1 classe positive')
    ax3.plot(k_list, F1_neg_k, linestyle='-', marker='o', label='F1 classe négative')
    ax3.set_xlabel("k_neighbors")
    ax3.set_ylabel("F1-score")
    ax3.set_title("Impact du k_neighbors de SMOTE")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    st.pyplot(fig3)

    # Étude de sampling_strategy 
    st.write("ratio cible (minorité/majorité) après re-échantillonnage.")
    ratio_list = np.round(np.arange(0.1, 1.01, 0.1), 2).tolist()
    F1_pos_r, F1_neg_r = [], []

    for a in ratio_list:
        try:
            (Xr, yr), _ = smote_resample_safe(X_train, y_train, sampling_strategy=a, k_pref=5)
            rf = RandomForestClassifier(n_estimators=50, random_state=42)
            rf.fit(Xr, yr)
            ypr = rf.predict(X_test)
            F1_neg_r.append(f1_score(y_test, ypr, pos_label=-1))
            F1_pos_r.append(f1_score(y_test, ypr, pos_label=1))
        except ValueError:
            F1_neg_r.append(np.nan)
            F1_pos_r.append(np.nan)

    fig4, ax4 = plt.subplots()
    ax4.plot(ratio_list, F1_neg_r, linestyle='-', marker='o', label='F1 classe positive')
    ax4.plot(ratio_list, F1_pos_r, linestyle='-', marker='o', label='F1 classe négative')
    ax4.set_xlabel("sampling_strategy (minorité/majorité)")
    ax4.set_ylabel("F1-score")
    ax4.set_title("Impact du sampling_strategy de SMOTE")
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    st.pyplot(fig4)

    # Corrélations simples (repérage d’attributs informatifs)
    st.title("Influence des attributs des données")
    st.write("Les corrélations suivantes sont un repère simple (linéaire) pour jauger l’information portée par chaque attribut.")

    corr_alc = {}
    for col in X.columns:
        corr_alc[col] = np.corrcoef(X[col], y_alc)[0, 1]
    corr_df_alc = (pd.DataFrame.from_dict(corr_alc, orient='index', columns=['corr_with_y'])
                   .assign(abs_corr=lambda d: d['corr_with_y'].abs())
                   .sort_values('abs_corr', ascending=False))
    st.write("Classement des variables les plus corrélées à l’*addiction à l’alcool* :")
    st.write(corr_df_alc.head(15))

    corr_can = {}
    for col in X.columns:
        corr_can[col] = np.corrcoef(X[col], y_can)[0, 1]
    corr_df_can = (pd.DataFrame.from_dict(corr_can, orient='index', columns=['corr_with_y'])
                   .assign(abs_corr=lambda d: d['corr_with_y'].abs())
                   .sort_values('abs_corr', ascending=False))
    st.write("Classement des variables les plus corrélées à l’*usage de cannabis* :")
    st.write(corr_df_can.head(15))

    # Test : ne garder que 'age'
    cols_to_drop = ['ethnicity','gender','country','nscore','cscore','ascore','oscore','impuslive','escore','education','ss']
    X_drop       = X.drop(columns=[c for c in cols_to_drop if c in X.columns])
    X_train_drop = X_train.drop(columns=[c for c in cols_to_drop if c in X_train.columns])
    X_test_drop  = X_test.drop(columns=[c for c in cols_to_drop if c in X_test.columns])

    clf = RandomForestClassifier(random_state=4)
    clf.fit(X_train_drop, y_train)
    y_pred_drop = clf.predict(X_test_drop)

    st.write("En ne gardant que 'age', les performances restent proches → les attributs actuels semblent *peu informatifs* pour l’addiction à l’alcool.")
    st.write("Accuracy :", accuracy_score(y_test, y_pred_drop))
    st.write("F1-score (classe +1) :", f1_score(y_test, y_pred_drop, pos_label=1))

    #Conclusion : le problème vient moins du déséquilibre des classes que du *faible pouvoir prédictif* des attributs fournis pour l’addiction à l’alcool.

# -----------------------
# 11. Interface Streamlit
# -----------------------

def main():
    #Interface utilisateur Streamlit 
    st.title("Évaluation des drogues")

    # Table d’aide sur les classes CL0–CL6
    st.markdown("### Catégories d’usage")
    st.markdown(
        """
        | Code | Description              |
        |------|--------------------------|
        | CL0  | Never used               |
        | CL1  | Used over a Decade Ago   |
        | CL2  | Used in Last Decade      |
        | CL3  | Used in Last Year        |
        | CL4  | Used in Last Month       |
        | CL5  | Used in Last Week        |
        | CL6  | Used in Last Day         |
        """
    )

    # Chargement et découpage des données
    X, y_all, drogues = load_data()
    X_shuffled, y_shuffled = shuffle(X, y_all, random_state=42)
    X_train, X_test, y_train_all, y_test_all = train_test_split(
        X_shuffled, y_shuffled, test_size=0.2, random_state=42, shuffle=True
    )

    # Sélection du modèle et de la drogue
    technique = st.selectbox(
        "Choisir un type de technique",
        ["Régression logistique multinomiale", "Regression binaire", "Random Forest", "KNN"]
    )
    drogue = st.selectbox("Choisir une drogue", [d[0] for d in drogues])

    # Analyse SMOTE activable seulement pour alcool + RF
    analyse = 'Non'
    if (technique == "Random Forest") and (drogue == "alcohol"):
        analyse = st.selectbox(
            "Effectuer l'analyse du résultat de prédiction sur l'addiction à l'alcool",
            ["Non", "Oui"]
        )

    # Option binaire / multi-classe
    binary = st.selectbox("Traiter le cas binaire", ["Yes", "No"])
    binary = (binary == "Yes")

    include_CL2_as_user = True
    if technique == "Regression binaire":
        mode_CL2 = st.radio("Comment traiter CL2 ?", ["User", "Non-user"])
        include_CL2_as_user = (mode_CL2 == "User")

    # Évaluation du modèle principal
    acc, model, y_test, y_pred = eval_drogue(
        X_train, X_test, y_train_all, y_test_all, drogues,
        technique, drogue, include_CL2_as_user, binary
    )

    average = "binary" if technique == "Regression binaire" or binary else "macro"
    metrics = evaluate_model(model, X_test, y_test, y_pred, average)

    # Résultats numériques
    st.markdown("### Résultats numériques")
    for k, v in metrics.items():
        if v is not None:
            st.write(f"{k.capitalize()} : {v:.2f}")

    # Matrice de confusion et courbe ROC si applicable
    plot_confusion_matrix(y_test, y_pred, model.classes_)
    if technique == "Regression binaire":
        plot_roc_curve(model, X_test, y_test)

    # Options selon la technique
    if technique == 'KNN':
        k_NN(X_train, X_test, y_train_all, y_test_all, drogues, drogue, binary, include_CL2_as_user, average)

    if technique == 'Random Forest':
        nb_estimators(X_train, X_test, y_train_all, y_test_all, drogues, drogue, binary, include_CL2_as_user, average)
        if st.checkbox("Influence de la profondeur de l'arbre"):
            max_depth(X_train, X_test, y_train_all, y_test_all, drogues, drogue, binary, include_CL2_as_user, average)
        if st.checkbox("Grid search"):
            grid_search(X_train, X_test, y_train_all, y_test_all, drogues, drogue, binary, include_CL2_as_user, average)

    if analyse == "Oui":
        analyse_alcool(X_train, X_test, y_train_all, y_test_all, drogues, binary, include_CL2_as_user, average, X, y_all)

    # Option de validation croisée + RFE
    if st.checkbox("Lancer des tests et validation"):
        y_drogue = y_all.iloc[:, dict(drogues)[drogue] - 13]
        results_df = model_validation_tests(X, y_drogue, technique="Regression binaire",
                                            drogue_name=drogue, include_CL2_as_user=include_CL2_as_user)

    if st.checkbox("Tracer F1 moyen vs C (avec / sans RFE)"):
        y_drogue = y_all.iloc[:, dict(drogues)[drogue] - 13]
        plot_f1_vs_C_with_without_RFE(X, y_drogue, include_CL2_as_user=True,
                                      C_values=(0.01, 0.1, 1, 10, 100),
                                      n_features_to_test=(6, 8, 10, 12),
                                      title=f"Évolution du F1 vs C — {drogue}")


# Lancement de l’app
if __name__ == "__main__":
    main()
