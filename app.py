import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from streamlit_option_menu import option_menu
import datetime
import os 

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="Weather AI Analytics",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS PERSONNALISÉ POUR LE STYLE ---
st.markdown("""
<style>
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #dcdcdc;
    }
    .stButton>button {
        width: 100%;
        border-radius: 20px;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
</style>
""", unsafe_allow_html=True)

# --- 1. FONCTIONS DE TRAITEMENT (BACKEND) ---

# Chemin codé en dur pour le dataset
DATA_PATH = "weather(2).csv" 

@st.cache_data
def load_and_clean_data(file_path):
    """
    Charge et nettoie les données avec gestion d'erreurs.
    Cette fonction est mise en cache pour ne s'exécuter qu'une seule fois.
    """
    if not os.path.exists(file_path):
        st.error(f"❌ Fichier de données '{file_path}' introuvable dans le dossier de l'application.")
        st.stop()
        
    try:
        df = pd.read_csv(file_path, low_memory=False)
        
        # Sélection des colonnes pertinentes uniquement
        keep_cols = ['Date', 'MinTemp', 'MaxTemp', 'Precip', 'Snowfall', 'MeanTemp']
        available_cols = [c for c in keep_cols if c in df.columns]
        df = df[available_cols]

        # Nettoyage Precip & Snowfall
        if 'Precip' in df.columns:
            df['Precip'] = df['Precip'].replace("T", 0).astype(float)
            df['Precip'] = df['Precip'].fillna(0)
            
        if 'Snowfall' in df.columns:
            df['Snowfall'] = pd.to_numeric(df['Snowfall'], errors='coerce').fillna(0)

        # Gestion des dates
        df['Date'] = pd.to_datetime(df['Date'])
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Day'] = df['Date'].dt.day
        
        # Suppression des NaN restants sur la target
        df = df.dropna(subset=['MaxTemp', 'MinTemp'])
        
        return df
    except Exception as e:
        st.error(f"❌ Erreur lors du traitement des données : {e}")
        st.stop()
        
def train_model(df, model_type="Random Forest"):
    """Entraîne le modèle choisi sur les données."""
    features = ['MinTemp', 'Precip', 'Snowfall', 'Month', 'Day']
    target = 'MaxTemp'
    
    X = df[features]
    y = df[target]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Choix du modèle
    if model_type == "Linear Regression":
        model = LinearRegression()
    else:
        # Utilisation de la Forêt Aléatoire
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        
    model.fit(X_train_scaled, y_train)
    
    # Évaluation
    y_pred = model.predict(X_test_scaled)
    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "R2": r2_score(y_test, y_pred)
    }
    
    return model, scaler, metrics, features

# --- 2. INTERFACE UTILISATEUR (FRONTEND) ---

# Chargement des données au démarrage de l'application
df = load_and_clean_data(DATA_PATH)

# Sidebar Navigation
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/1163/1163661.png", width=50)
    st.title("Weather AI")
    
    # Menu de navigation
    selected = option_menu(
        menu_title="Menu Principal",
        options=["Vue d'ensemble", "Exploration des Données", "Prédictions IA"],
        icons=["house", "bar-chart-fill", "cpu"],
        menu_icon="cast",
        default_index=0,
    )
    
    st.divider()
    st.info(f"Données sources : {DATA_PATH} (chargé localement)")
    
# --- PAGE 1: VUE D'ENSEMBLE ---
if selected == "Vue d'ensemble":
    st.title("🌍 Tableau de Bord Météorologique")
    st.markdown("Bienvenue sur l'outil d'analyse climatique basé sur le Machine Learning.")
    
    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Observations", f"{len(df):,}")
    col2.metric("Temp. Max Moyenne", f"{df['MaxTemp'].mean():.1f} °C")
    col3.metric("Temp. Min Moyenne", f"{df['MinTemp'].mean():.1f} °C")
    col4.metric("Précipitations Max", f"{df['Precip'].max():.1f} mm")

    st.subheader("Distribution Temporelle")
    
    # CORRECTION DE L'ERREUR min()
    sample_size = min(2000, len(df))
    if sample_size > 0:
        df_sample = df.sample(sample_size).sort_values("Date")
        fig = px.line(df_sample, x='Date', y=['MinTemp', 'MaxTemp'], 
                      title="Évolution des Températures (Échantillon)",
                      color_discrete_map={"MinTemp": "blue", "MaxTemp": "red"})
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Pas assez de données pour afficher le graphique d'évolution.")

# --- PAGE 2: EXPLORATION (DATA VIZ) ---
elif selected == "Exploration des Données":
    st.title("📊 Exploration Visuelle")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### Analyse de corrélation")
        st.write("""
        Ce graphique montre comment les variables sont liées. 
        - **1.0** : Corrélation parfaite (ex: MinTemp monte, MaxTemp monte).
        - **-1.0** : Corrélation inverse.
        """)
    
    with col2:
        # Heatmap de corrélation
        corr_cols = ['MaxTemp', 'MinTemp', 'Precip', 'Snowfall', 'Month']
        corr = df[corr_cols].corr()
        fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', title="Matrice de Corrélation")
        st.plotly_chart(fig_corr, use_container_width=True)

    st.divider()
    
    st.subheader("Relation Min vs Max Température")
    
    # CORRECTION DE L'ERREUR min()
    sample_size = min(1000, len(df))
    if sample_size > 0:
        df_scatter_sample = df.sample(sample_size)
        fig_scatter = px.scatter(
            df_scatter_sample, 
            x="MinTemp", 
            y="MaxTemp", 
            color="Precip",
            size_max=10,
            color_continuous_scale="Viridis",
            title="Impact de la température minimale sur la maximale (coloré par Précipitations)"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.warning("Pas assez de données pour afficher le graphique de dispersion.")


# --- PAGE 3: PRÉDICTIONS IA ---
elif selected == "Prédictions IA":
    st.title("🤖 Simulateur de Prédiction")
    
    col_settings, col_results = st.columns([1, 2])
    
    with col_settings:
        st.markdown("### 1. Configuration du Modèle")
        model_choice = st.selectbox("Choisir l'algorithme", ["Random Forest (Recommandé)", "Linear Regression"])
        
        st.markdown("### 2. Conditions Météo")
        input_min_temp = st.slider("Température Minimale (°C)", -10.0, 30.0, 15.0)
        input_precip = st.number_input("Précipitations (mm)", 0.0, 100.0, 0.0)
        input_snow = st.number_input("Neige (mm)", 0.0, 50.0, 0.0)
        
        st.markdown("### 3. Date")
        input_date = st.date_input("Date de prédiction", datetime.date(1945, 6, 15))
        
        btn_predict = st.button("Lancer la prédiction", type="primary")

    with col_results:
        # Entraînement en temps réel (ou affichage si déjà fait)
        with st.spinner(f"Entraînement de {model_choice} en cours..."):
            model, scaler, metrics, feature_names = train_model(df, model_choice)
            
        # Affichage des métriques du modèle
        st.markdown("### Performance du Modèle")
        m_col1, m_col2 = st.columns(2)
        m_col1.metric("Précision (R²)", f"{metrics['R2']:.2%}", delta="Plus c'est haut, mieux c'est")
        m_col2.metric("Erreur Moyenne (MAE)", f"{metrics['MAE']:.2f} °C", delta="Plus c'est bas, mieux c'est", delta_color="inverse")
        
        st.divider()
        
        if btn_predict:
            # Préparation des données d'entrée
            input_data = np.array([[input_min_temp, input_precip, input_snow, input_date.month, input_date.day]])
            input_scaled = scaler.transform(input_data)
            
            # Prédiction
            prediction = model.predict(input_scaled)[0]
            
            # Affichage Jauge (Gauge Chart)
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prediction,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Température Max Prédite (°C)"},
                gauge = {
                    'axis': {'range': [-10, 45]},
                    'bar': {'color': "#ff4b4b"},
                    'steps': [
                        {'range': [-10, 10], 'color': "lightblue"},
                        {'range': [10, 25], 'color': "lightgreen"},
                        {'range': [25, 45], 'color': "orange"}],
                }
            ))
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            # Feature Importance (Seulement pour Random Forest)
            if model_choice == "Random Forest (Recommandé)":
                st.subheader("Pourquoi cette prédiction ?")
                importance = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': model.feature_importances_
                }).sort_values(by='Importance', ascending=True)
                
                fig_imp = px.bar(importance, x='Importance', y='Feature', orientation='h', title="Importance des variables")
                st.plotly_chart(fig_imp, use_container_width=True)