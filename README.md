Quantum HR — Prédiction de l'Attrition par Machine Learning Quantique

Projet explorant l'utilisation d'algorithmes de Machine Learning Quantique (QML), basés sur Qiskit, pour prédire l'attrition (le départ) des employés à partir du jeu de données IBM HR Analytics Attrition Dataset.

📋 Description

Ce notebook compare plusieurs approches de classification quantique (QSVM avec kernel fixe, QSVM avec kernel entraînable, QSVM optimisé, VQC) pour prédire si un employé va quitter l'entreprise, en s'appuyant sur des variables RH classiques (satisfaction, salaire, ancienneté, heures supplémentaires, etc.).

⚛️ Pipeline du projet
Installation des dépendances — Qiskit, Qiskit Machine Learning, Qiskit Algorithms, Qiskit IBM Runtime, imbalanced-learn.
Chargement des données — dataset IBM HR Analytics (ou génération d'un jeu de données synthétique de repli si la source est indisponible).
Analyse exploratoire (EDA) — distribution de la classe cible et corrélations avec l'attrition.
Feature engineering — création de variables dérivées (YearsElsewhere, IncomePerLevel), encodage, sélection de features.
Prétraitement — séparation train/test stratifiée, rééquilibrage des classes avec SMOTETomek, standardisation.
Réduction de dimension — PCA vers N_QUBITS = 4 composantes, puis normalisation angulaire vers [0, π].
Encodage quantique — construction d'un ZZFeatureMap (feature map quantique) pour projeter les données dans un espace de Hilbert.
Modèles quantiques entraînés et comparés :
QSVM v4 — kernel quantique entraînable (TrainableFidelityQuantumKernel) avec alignement du kernel via SPSA.
QSVM (kernel fixe) — FidelityQuantumKernel sans phase d'entraînement du kernel.
QSVM Ultra Optimisé — feature map plus expressive (reps=6, entanglement full) et C=100.
VQC (Variational Quantum Classifier) — classifieur variationnel avec RealAmplitudes.
Évaluation — accuracy, precision, recall, F1-score, ROC-AUC, matrice de confusion et rapport de classification pour chaque modèle.
🗂️ Jeu de données
Source : IBM HR Analytics Employee Attrition & Performance (Kaggle).
Repli automatique : si le dataset n'est pas accessible, un jeu de données synthétique de 1470 lignes est généré avec une logique d'attrition cohérente (heures sup, satisfaction, ancienneté).
Variable cible : Attrition (Yes/No → 1/0).
Variables utilisées : Age, MonthlyIncome, JobSatisfaction, WorkLifeBalance, YearsAtCompany, DistanceFromHome, JobLevel, EnvironmentSatisfaction, NumCompaniesWorked, TotalWorkingYears, YearsInCurrentRole, MonthlyRate, OverTime, ainsi que des features dérivées.
🚀 Installation
bash
pip install qiskit==1.2.4 \
            qiskit-machine-learning==0.7.2 \
            qiskit-algorithms==0.3.1 \
            qiskit-ibm-runtime==0.28.0 \
            imbalanced-learn \
            numpy pandas matplotlib seaborn scikit-learn

Le notebook est conçu pour tourner sur Google Colab (détection automatique de l'environnement) ou en local.

⚙️ Modes d'exécution

Le notebook propose trois modes, configurables via la variable EXECUTION_MODE :

Mode	Description	Taille train / test
local	Simulation quantique locale (StatevectorSampler), hors ligne, la plus rapide	300 / 80
simulator	Simulateur cloud IBM Quantum (sans bruit)	200 / 60
qpu	Exécution sur un vrai processeur quantique IBM (avec bruit, file d'attente)	50 / 20

Pour les modes simulator et qpu, un token IBM Quantum est requis (via Colab Secrets ou variable d'environnement IBM_QUANTUM_TOKEN).

📊 Métriques d'évaluation

Chaque modèle est évalué avec :

Accuracy, Precision, Recall, F1-score
ROC-AUC (si probabilités disponibles)
Matrice de confusion
Rapport de classification complet
🧩 Structure des cellules
Cellules	Contenu
1–6	Installation, imports, configuration (Colab, token IBM, mode d'exécution, connexion backend)
7–9	Chargement des données, EDA, feature engineering, split, rééquilibrage
10–11	Réduction dimensionnelle (PCA), normalisation angulaire, configuration du Sampler
12–15	QSVM v4 (kernel entraînable + alignement) et évaluation
16–17	QSVM à kernel fixe et évaluation
18–19	QSVM ultra optimisé (feature map étendue) et évaluation
20	Variante VQC (classifieur variationnel)
🛠️ Technologies utilisées
Qiskit — framework de calcul quantique (feature maps, kernels, primitives)
Qiskit Machine Learning — QSVC, VQC, kernels quantiques entraînables
Qiskit IBM Runtime — exécution sur simulateurs/QPU IBM Cloud
scikit-learn — prétraitement, PCA, métriques
imbalanced-learn — SMOTETomek pour le rééquilibrage des classes
pandas / numpy / matplotlib / seaborn — manipulation et visualisation des données
⚠️ Notes
Le mode qpu peut impliquer un temps d'attente en file et introduit du bruit matériel, réduisant potentiellement les performances par rapport à la simulation.
Certaines cellules du notebook reflètent des itérations successives (v4, kernel fixe, ultra optimisé) explorées à des fins de comparaison — elles ne sont pas toutes destinées à être exécutées séquentiellement sans adaptation des imports.
La cellule VQC utilise des imports issus d'anciennes versions de Qiskit (qiskit.algorithms, qiskit.utils.QuantumInstance, Aer) qui peuvent nécessiter une adaptation selon la version installée.
