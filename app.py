import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Configuration de base
st.set_page_config(page_title="Prédiction Churn", page_icon="📱")
st.title("📱 Prédiction de Churn Expresso")
st.write("Cette application prédit si un client va quitter Expresso")


# Création de données d'exemple (car vous n'avez pas le vrai fichier)
@st.cache_data
def creer_donnees_exemple():
    np.random.seed(42)
    n_clients = 500

    donnees = {
        'region': np.random.choice(['DAKAR', 'THIES', 'SAINT-LOUIS'], n_clients),
        'anciennete': np.random.choice(['>24 mois', '12-24 mois', '<12 mois'], n_clients),
        'montant_depense': np.random.normal(1000, 300, n_clients),
        'frequence_recharge': np.random.poisson(5, n_clients),
        'revenu': np.random.normal(2000, 500, n_clients),
        'volume_data': np.random.normal(500, 200, n_clients),
        'appels_total': np.random.poisson(20, n_clients)
    }

    df = pd.DataFrame(donnees)

    # Création de la variable cible (churn)
    conditions_churn = (
            (df['montant_depense'] < 700) |
            (df['frequence_recharge'] < 3) |
            (df['volume_data'] < 300)
    )
    df['churn'] = conditions_churn.astype(int)

    return df


# Chargement des données
df = creer_donnees_exemple()

# Affichage des données
st.subheader("📊 Aperçu des données")
if st.checkbox("Voir les premières lignes"):
    st.dataframe(df.head())


# Préparation des données
def preparer_donnees(df):
    df_prepare = df.copy()

    # Conversion des textes en nombres
    df_prepare['region'] = df_prepare['region'].map({'DAKAR': 0, 'THIES': 1, 'SAINT-LOUIS': 2})
    df_prepare['anciennete'] = df_prepare['anciennete'].map({'>24 mois': 2, '12-24 mois': 1, '<12 mois': 0})

    return df_prepare


# Entraînement du modèle
st.subheader("🤖 Entraînement du modèle")

if st.button("Entraîner le modèle"):
    with st.spinner("Entraînement en cours..."):
        # Préparation
        df_entrainement = preparer_donnees(df)

        # Séparation features/cible
        X = df_entrainement.drop('churn', axis=1)
        y = df_entrainement['churn']

        # Entraînement
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        modele = RandomForestClassifier(n_estimators=50, random_state=42)
        modele.fit(X_train, y_train)

        # Sauvegarde
        joblib.dump(modele, 'modele_churn.pkl')

        # Évaluation
        precision = modele.score(X_test, y_test)
        st.success(f"✅ Modèle entraîné avec succès! Précision: {precision:.1%}")

# SECTION PRÉDICTION
st.subheader("🎯 Faire une prédiction")

st.write("Remplissez les informations du client:")

col1, col2 = st.columns(2)

with col1:
    region = st.selectbox("Région", options=['DAKAR', 'THIES', 'SAINT-LOUIS'])
    anciennete = st.selectbox("Ancienneté", options=['>24 mois', '12-24 mois', '<12 mois'])
    montant = st.number_input("Montant dépensé (FCFA)", min_value=0, value=1000, step=100)
    frequence_recharge = st.number_input("Fréquence de recharge/mois", min_value=0, value=5)

with col2:
    revenu = st.number_input("Revenu mensuel (FCFA)", min_value=0, value=2000, step=100)
    volume_data = st.number_input("Volume données (Mo)", min_value=0, value=500, step=50)
    appels_total = st.number_input("Nombre d'appels/mois", min_value=0, value=20)

# Bouton de prédiction
if st.button("Prédire le risque de churn"):
    try:
        # Chargement du modèle
        modele = joblib.load('modele_churn.pkl')

        # Préparation des données d'entrée
        region_num = {'DAKAR': 0, 'THIES': 1, 'SAINT-LOUIS': 2}[region]
        anciennete_num = {'>24 mois': 2, '12-24 mois': 1, '<12 mois': 0}[anciennete]

        donnees_client = [[region_num, anciennete_num, montant, frequence_recharge, revenu, volume_data, appels_total]]

        # Prédiction
        prediction = modele.predict(donnees_client)[0]
        probabilite = modele.predict_proba(donnees_client)[0][1]

        # Affichage du résultat
        st.subheader("📊 Résultat")

        if prediction == 1:
            st.error(f"🚨 **CLIENT À RISQUE**")
            st.write(f"Probabilité de churn: {probabilite:.1%}")
            st.write("**Actions recommandées:** Offre spéciale, contact proactif")
        else:
            st.success(f"✅ **CLIENT FIDÈLE**")
            st.write(f"Probabilité de churn: {probabilite:.1%}")
            st.write("**Actions recommandées:** Programme de fidélisation")

        # Barre de progression
        st.progress(int(probabilite * 100))

    except:
        st.error("❌ Entraînez d'abord le modèle en cliquant sur le bouton 'Entraîner le modèle'")

# Instructions
st.sidebar.header("ℹ️ Instructions")
st.sidebar.markdown("""
1. **Voir les données** - Cochez la case
2. **Entraîner le modèle** - Cliquez le bouton
3. **Remplir le formulaire**
4. **Faire la prédiction**

**Variables:**
- **Région**: Localisation client
- **Ancienneté**: Temps comme client
- **Montant**: Argent dépensé
- **Recharge**: Fréquence de recharge
""")

st.info("💡 **Astuce:** Entraînez d'abord le modèle avant de faire des prédictions!")
