
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from io import BytesIO

# --------------------------------------------------
# 1. CONFIGURATION DE L'APPLICATION
# --------------------------------------------------

st.set_page_config(
    page_title="Police Violence Analysis",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Police Violence Analysis")

st.markdown("""
Application d'analyse et de visualisation des données relatives
aux décès de citoyens et de policiers aux États-Unis.
""")

st.info(
    "Les résultats dépendent des fichiers utilisés. "
    "Les analyses descriptives ne permettent pas, à elles seules, "
    "d'établir des liens de causalité."
)

# --------------------------------------------------
# 2. URL DES FICHIERS GITHUB
# --------------------------------------------------

FATAL_URL = (
    "https://raw.githubusercontent.com/"
    "AlexAlkhatib/police-violence-analysis/main/"
    "dataset/FatalEncounters.csv"
)

POLICE_URL = (
    "https://raw.githubusercontent.com/"
    "AlexAlkhatib/police-violence-analysis/main/"
    "dataset/PoliceDeaths.csv"
)

TAX_URL = (
    "https://raw.githubusercontent.com/"
    "AlexAlkhatib/police-violence-analysis/main/"
    "dataset/TaxPolicyCenter.xls"
)

WP1_URL = (
    "https://raw.githubusercontent.com/"
    "AlexAlkhatib/police-violence-analysis/main/"
    "dataset/WashingtonPostDatabase1.csv"
)

WP2_URL = (
    "https://raw.githubusercontent.com/"
    "AlexAlkhatib/police-violence-analysis/main/"
    "dataset/WashingtonPostDatabase2.csv"
)

# --------------------------------------------------
# 3. FONCTIONS DE CHARGEMENT
# --------------------------------------------------

@st.cache_data
def read_csv_url(url):
    """Lit un CSV depuis GitHub avec plusieurs encodages possibles."""

    try:
        return pd.read_csv(url, low_memory=False, encoding="utf-8")

    except UnicodeDecodeError:
        return pd.read_csv(url, low_memory=False, encoding="latin-1")


@st.cache_data
def read_excel_url(url):
    """Lit un fichier Excel depuis GitHub."""

    return pd.read_excel(url, engine="xlrd")


# --------------------------------------------------
# 4. FONCTIONS DE NETTOYAGE
# --------------------------------------------------

def clean_fatal_encounters(df):

    df = df.copy()

    columns_to_drop = [
        "URL of image (PLS NO HOTLINKS)",
        "UID Temporary",
        "Name Temporary",
        "Description Temp",
        "URL Temp",
        "Unnamed: 32",
        "Unnamed: 33",
        "Unique ID formula"
    ]

    df.drop(
        columns=columns_to_drop,
        errors="ignore",
        inplace=True
    )

    # Nettoyage de l'âge
    if "Age" in df.columns:

        df["Age"] = pd.to_numeric(
            df["Age"],
            errors="coerce"
        )

        median_age = df["Age"].median()

        if pd.notna(median_age):
            df["Age"] = df["Age"].fillna(median_age)

    # Remplacement des valeurs manquantes catégorielles
    for column in ["Gender", "Race", "Race with imputations"]:

        if column in df.columns:

            mode_values = df[column].mode(dropna=True)

            if not mode_values.empty:
                df[column] = df[column].fillna(
                    mode_values.iloc[0]
                )

    # Supprimer les lignes sans identifiant unique
    if "Unique ID" in df.columns:
        df = df.dropna(subset=["Unique ID"])

    # Conversion de la date des incidents
    date_column = " Date of injury resulting in death (month/day/year)"

    if date_column in df.columns:

        df[date_column] = pd.to_datetime(
            df[date_column].astype(str).str.strip(),
            errors="coerce"
        )

        df["Year"] = df[date_column].dt.year

    # Remplacement des autres valeurs manquantes
    df = df.fillna("N/A")

    return df


def clean_police_deaths(df):

    df = df.copy()

    df.drop(
        columns=["dept_name", "eow"],
        errors="ignore",
        inplace=True
    )

    if "date" in df.columns:
        df["date"] = pd.to_datetime(
            df["date"],
            errors="coerce"
        )

    return df


def clean_tax_policy(df):

    df = df.copy()

    column_names = [
        "Region_or_State",
        "Total_Expenditures",
        "Intergovernmental_Expenditures",
        "Direct_Expenditures",
        "Elementary_and_Secondary_Education",
        "Higher_Education",
        "Public_Welfare",
        "Hospitals",
        "Highways",
        "Police",
        "Other_Expenditures",
        "Personal_Income_Millions"
    ]

    if len(df.columns) == len(column_names):
        df.columns = column_names

    if "Region_or_State" in df.columns:

        df = df.dropna(how="all")

        df = df[
            ~df["Region_or_State"].astype(str).str.contains(
                "Expenditures as a Perc",
                case=False,
                na=False
            )
        ]

    numeric_columns = [
        col for col in column_names
        if col in df.columns and col != "Region_or_State"
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        median_value = df[col].median()

        if pd.notna(median_value):
            df[col] = df[col].fillna(median_value)

    return df


def clean_washington_post_1(df):

    df = df.copy()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(
            df["date"],
            errors="coerce"
        )

    if "city" in df.columns:

        df["city"] = (
            df["city"]
            .astype("string")
            .str.strip()
        )

        df["city"] = df["city"].replace({
            "incorrect_name": "correct_name"
        })

    # Forward fill des coordonnées
    for col in ["latitude", "longitude"]:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

            df[col] = df[col].ffill()

    df = df.drop_duplicates()

    # Vérification des coordonnées
    if "longitude" in df.columns:

        df = df[
            df["longitude"].between(
                -180,
                180,
                inclusive="neither"
            )
        ]

    # Vérification de l'âge
    if "age" in df.columns:

        df["age"] = pd.to_numeric(
            df["age"],
            errors="coerce"
        )

        df = df[
            df["age"].between(
                0,
                100,
                inclusive="neither"
            )
        ]

    return df


def clean_washington_post_2(df):

    df = df.copy()

    if "name" in df.columns:

        df["name"] = (
            df["name"]
            .astype("string")
            .str.strip()
            .str.title()
        )

    if "type" in df.columns:

        df["type"] = (
            df["type"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    if "oricodes" in df.columns:

        df = df.drop_duplicates(
            subset=["oricodes"]
        )

        mode_values = df["oricodes"].mode(dropna=True)

        if not mode_values.empty:
            df["oricodes"] = df["oricodes"].fillna(
                mode_values.iloc[0]
            )

    return df


# --------------------------------------------------
# 5. CHARGEMENT AUTOMATIQUE DES CINQ FICHIERS
# --------------------------------------------------

st.sidebar.header("📂 Sources des données")

st.sidebar.success(
    "Les cinq fichiers sont chargés automatiquement depuis GitHub."
)

try:

    with st.spinner("Chargement des cinq fichiers depuis GitHub..."):

        fatal_raw = read_csv_url(FATAL_URL)
        police_raw = read_csv_url(POLICE_URL)

        tax_raw = read_excel_url(TAX_URL)

        wp1_raw = read_csv_url(WP1_URL)
        wp2_raw = read_csv_url(WP2_URL)

except Exception as error:

    st.error(
        "Une erreur est survenue pendant le chargement des fichiers."
    )

    st.exception(error)

    st.info("""
    Vérifiez les points suivants :

    - Le dépôt GitHub est public.
    - Les cinq fichiers existent dans le dossier dataset/.
    - Les noms des fichiers respectent exactement les majuscules
      et minuscules indiquées dans le code.
    - Les fichiers sont bien présents sur la branche main.
    - Le fichier TaxPolicyCenter.xls est un véritable fichier Excel XLS.
    """)

    st.stop()


# --------------------------------------------------
# 6. NETTOYAGE DES DONNÉES
# --------------------------------------------------

try:

    with st.spinner("Nettoyage et préparation des données..."):

        fatal_df = clean_fatal_encounters(fatal_raw)

        police_df = clean_police_deaths(police_raw)

        tax_df = clean_tax_policy(tax_raw)

        wp1_df = clean_washington_post_1(wp1_raw)

        wp2_df = clean_washington_post_2(wp2_raw)

        # Combiner les deux bases Washington Post
        wp_combined = pd.concat(
            [wp1_df, wp2_df],
            ignore_index=True
        )

except Exception as error:

    st.error(
        f"Une erreur est survenue pendant le nettoyage : {error}"
    )

    st.stop()


st.success(
    "Les cinq fichiers ont été chargés et traités avec succès !"
)


# --------------------------------------------------
# 7. TABLEAU DE BORD
# --------------------------------------------------

st.header("📊 Tableau de bord")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Décès citoyens",
    f"{len(fatal_df):,}"
)

col2.metric(
    "Décès policiers",
    f"{len(police_df):,}"
)

col3.metric(
    "Données fiscales",
    f"{len(tax_df):,}"
)

col4.metric(
    "Données Washington Post",
    f"{len(wp_combined):,}"
)


# --------------------------------------------------
# 8. ONGLETS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔎 Exploration",
    "📈 Décès des citoyens",
    "👮 Décès des policiers",
    "📊 Comparaisons",
    "🧪 Statistiques"
])


# --------------------------------------------------
# ONGLET 1 : EXPLORATION
# --------------------------------------------------

with tab1:

    st.subheader("Exploration des jeux de données")

    dataset_choice = st.selectbox(
        "Choisir un jeu de données",
        [
            "Fatal Encounters",
            "Police Deaths",
            "Tax Policy Center",
            "Washington Post 1",
            "Washington Post 2",
            "Washington Post combiné"
        ]
    )

    datasets = {
        "Fatal Encounters": fatal_df,
        "Police Deaths": police_df,
        "Tax Policy Center": tax_df,
        "Washington Post 1": wp1_df,
        "Washington Post 2": wp2_df,
        "Washington Post combiné": wp_combined
    }

    selected_df = datasets[dataset_choice]

    st.write("### Aperçu des données")

    st.dataframe(
        selected_df.head(20),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Nombre de lignes",
            len(selected_df)
        )

    with col2:
        st.metric(
            "Nombre de colonnes",
            len(selected_df.columns)
        )

    st.write("### Valeurs manquantes")

    missing_data = selected_df.isnull().sum()
    missing_data = missing_data[missing_data > 0]

    if missing_data.empty:

        st.success("Aucune valeur manquante détectée.")

    else:

        st.dataframe(
            missing_data.rename("Valeurs manquantes"),
            use_container_width=True
        )

    st.write("### Statistiques descriptives")

    st.dataframe(
        selected_df.describe(include="all").T,
        use_container_width=True
    )


# --------------------------------------------------
# ONGLET 2 : DÉCÈS DES CITOYENS
# --------------------------------------------------

with tab2:

    st.subheader("Analyse des décès de citoyens")

    # Distribution des âges
    if "Age" in fatal_df.columns:

        ages = pd.to_numeric(
            fatal_df["Age"],
            errors="coerce"
        ).dropna()

        if not ages.empty:

            st.write("### Distribution des âges")

            fig, ax = plt.subplots(figsize=(10, 5))

            sns.histplot(
                ages,
                bins=30,
                kde=True,
                ax=ax
            )

            ax.set_xlabel("Âge")
            ax.set_ylabel("Nombre de décès")
            ax.set_title(
                "Distribution des âges des citoyens décédés"
            )

            st.pyplot(fig)
            plt.close(fig)

    # Répartition par race
    if "Race" in fatal_df.columns:

        st.write("### Répartition par race")

        race_counts = (
            fatal_df["Race"]
            .astype(str)
            .value_counts()
            .head(15)
        )

        st.bar_chart(race_counts)

    # Répartition par genre
    if "Gender" in fatal_df.columns:

        st.write("### Répartition par genre")

        gender_counts = (
            fatal_df["Gender"]
            .astype(str)
            .value_counts()
        )

        st.bar_chart(gender_counts)

    # Répartition par niveau de force
    if "Highest level of force" in fatal_df.columns:

        st.write("### Niveau de force utilisé")

        force_counts = (
            fatal_df["Highest level of force"]
            .astype(str)
            .value_counts()
            .head(15)
        )

        st.bar_chart(force_counts)

    # Évolution annuelle
    if "Year" in fatal_df.columns:

        st.write("### Évolution annuelle des décès")

        yearly_deaths = (
            pd.to_numeric(
                fatal_df["Year"],
                errors="coerce"
            )
            .dropna()
            .value_counts()
            .sort_index()
        )

        if not yearly_deaths.empty:
            st.line_chart(yearly_deaths)


# --------------------------------------------------
# ONGLET 3 : DÉCÈS DES POLICIERS
# --------------------------------------------------

with tab3:

    st.subheader("Analyse des décès de policiers")

    # Causes de décès
    if "cause" in police_df.columns:

        st.write("### Causes de décès des policiers")

        cause_counts = (
            police_df["cause"]
            .astype(str)
            .value_counts()
            .head(15)
        )

        st.bar_chart(cause_counts)

    if "cause_short" in police_df.columns:

        st.write("### Causes de décès simplifiées")

        short_counts = (
            police_df["cause_short"]
            .astype(str)
            .value_counts()
            .head(10)
        )

        st.bar_chart(short_counts)

    # Évolution par année
    if "date" in police_df.columns:

        st.write("### Évolution annuelle")

        police_years = police_df["date"].dt.year.dropna()

        yearly_police = (
            police_years
            .value_counts()
            .sort_index()
        )

        if not yearly_police.empty:
            st.line_chart(yearly_police)


# --------------------------------------------------
# ONGLET 4 : COMPARAISONS
# --------------------------------------------------

with tab4:

    st.subheader("Comparaison des données")

    # Comparaison des âges et des années
    if "Age" in fatal_df.columns and "year" in police_df.columns:

        st.write(
            "### Âge des citoyens et année de décès des policiers"
        )

        st.caption(
            "Ces variables ne mesurent pas la même chose. "
            "Ce graphique est présenté uniquement comme une "
            "juxtaposition descriptive."
        )

        citizen_ages = pd.to_numeric(
            fatal_df["Age"],
            errors="coerce"
        ).dropna()

        police_years = pd.to_numeric(
            police_df["year"],
            errors="coerce"
        ).dropna()

        fig, ax = plt.subplots(figsize=(10, 5))

        if not citizen_ages.empty:

            sns.histplot(
                citizen_ages,
                bins=30,
                alpha=0.5,
                label="Âge des citoyens",
                ax=ax
            )

        if not police_years.empty:

            sns.histplot(
                police_years,
                bins=30,
                alpha=0.5,
                label="Année des décès policiers",
                ax=ax
            )

        ax.set_title(
            "Comparaison descriptive des distributions"
        )

        ax.legend()

        st.pyplot(fig)
        plt.close(fig)

    # Dépenses de police par région
    if (
        "Region_or_State" in tax_df.columns
        and "Police" in tax_df.columns
    ):

        st.write("### Dépenses de police par région ou État")

        police_spending = tax_df[
            ["Region_or_State", "Police"]
        ].copy()

        police_spending["Police"] = pd.to_numeric(
            police_spending["Police"],
            errors="coerce"
        )

        police_spending = police_spending.dropna(
            subset=["Police"]
        )

        st.bar_chart(
            police_spending.set_index(
                "Region_or_State"
            )["Police"]
        )

        st.dataframe(
            police_spending,
            use_container_width=True
        )


# --------------------------------------------------
# ONGLET 5 : STATISTIQUES
# --------------------------------------------------

with tab5:

    st.subheader("Tests statistiques")

    st.markdown("""
    Les tests ci-dessous reprennent les exemples du notebook.
    Les résultats dépendent des données disponibles et des hypothèses
    statistiques de chaque test.
    """)

    # Test t de Student
    st.write(
        "### 1. Test t de Student : Californie et Texas"
    )

    if "State" in fatal_df.columns and "Age" in fatal_df.columns:

        state_data = fatal_df.copy()

        state_data["Age"] = pd.to_numeric(
            state_data["Age"],
            errors="coerce"
        )

        ages_ca = state_data.loc[
            state_data["State"] == "CA",
            "Age"
        ].dropna()

        ages_tx = state_data.loc[
            state_data["State"] == "TX",
            "Age"
        ].dropna()

        if len(ages_ca) >= 2 and len(ages_tx) >= 2:

            t_stat, p_value = stats.ttest_ind(
                ages_ca,
                ages_tx,
                equal_var=False
            )

            st.write(
                f"Moyenne Californie : {ages_ca.mean():.2f}"
            )

            st.write(
                f"Moyenne Texas : {ages_tx.mean():.2f}"
            )

            st.write(
                f"Statistique t : {t_stat:.4f}"
            )

            st.write(
                f"P-value : {p_value:.4f}"
            )

        else:

            st.warning(
                "Pas assez de données pour effectuer ce test."
            )

    else:

        st.warning("Colonnes State ou Age absentes.")

    # Test du Chi-deux
    st.write(
        "### 2. Test du Chi-deux : genre et statut armé"
    )

    if (
        "Gender" in fatal_df.columns
        and "Armed/Unarmed" in fatal_df.columns
    ):

        contingency_table = pd.crosstab(
            fatal_df["Gender"],
            fatal_df["Armed/Unarmed"]
        )

        if (
            contingency_table.shape[0] >= 2
            and contingency_table.shape[1] >= 2
        ):

            chi2, p_value, dof, expected = (
                stats.chi2_contingency(contingency_table)
            )

            st.write("Tableau de contingence :")

            st.dataframe(contingency_table)

            st.write(f"Chi-deux : {chi2:.4f}")
            st.write(f"P-value : {p_value:.4f}")
            st.write(f"Degrés de liberté : {dof}")

        else:

            st.warning(
                "Pas assez de catégories pour effectuer ce test."
            )

    else:

        st.warning(
            "Colonnes Gender ou Armed/Unarmed absentes."
        )

    # ANOVA
    st.write("### 3. ANOVA : âge et niveau de force")

    if (
        "Highest level of force" in fatal_df.columns
        and "Age" in fatal_df.columns
    ):

        anova_df = fatal_df[
            ["Highest level of force", "Age"]
        ].copy()

        anova_df["Age"] = pd.to_numeric(
            anova_df["Age"],
            errors="coerce"
        )

        groups = [
            group["Age"].dropna().values
            for _, group in anova_df.groupby(
                "Highest level of force"
            )
        ]

        groups = [
            group for group in groups
            if len(group) >= 2
        ]

        if len(groups) >= 2:

            f_stat, p_value = stats.f_oneway(*groups)

            st.write(
                f"Statistique F : {f_stat:.4f}"
            )

            st.write(
                f"P-value : {p_value:.4f}"
            )

        else:

            st.warning(
                "Pas assez de groupes pour effectuer l'ANOVA."
            )

    else:

        st.warning(
            "Colonnes nécessaires à l'ANOVA absentes."
        )

    # Corrélation de Pearson et régression
    st.write(
        "### 4. Corrélation de Pearson et prévision pour 2050"
    )

    if "Year" in fatal_df.columns:

        yearly = (
            pd.to_numeric(
                fatal_df["Year"],
                errors="coerce"
            )
            .dropna()
            .value_counts()
            .sort_index()
        )

        if len(yearly) >= 2:

            x = yearly.index.to_numpy(dtype=float)
            y = yearly.values.astype(float)

            correlation, p_value = stats.pearsonr(x, y)

            slope, intercept, r_value, reg_p, std_err = (
                stats.linregress(x, y)
            )

            prediction_2050 = slope * 2050 + intercept

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Corrélation Pearson",
                f"{correlation:.3f}"
            )

            col2.metric(
                "P-value",
                f"{p_value:.4f}"
            )

            col3.metric(
                "Estimation 2050",
                f"{prediction_2050:.2f}"
            )

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.scatter(
                x,
                y,
                label="Données observées"
            )

            ax.plot(
                x,
                slope * x + intercept,
                label="Régression linéaire"
            )

            ax.set_xlabel("Année")
            ax.set_ylabel("Nombre de décès")
            ax.set_title(
                "Régression linéaire des décès"
            )

            ax.legend()

            st.pyplot(fig)
            plt.close(fig)

            st.warning(
                "L'estimation pour 2050 est une extrapolation linéaire "
                "simple, et non une prévision fiable. Elle ne tient pas "
                "compte des changements futurs ni des facteurs externes."
            )

        else:

            st.warning(
                "Pas assez d'années distinctes pour calculer Pearson."
            )

    else:

        st.warning("La colonne Year est absente.")


# --------------------------------------------------
# 9. TÉLÉCHARGEMENT DES DONNÉES NETTOYÉES
# --------------------------------------------------

st.sidebar.markdown("---")

st.sidebar.subheader("📥 Télécharger les données")


def create_excel_file():

    """Crée un fichier Excel contenant les données nettoyées."""

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        fatal_df.to_excel(
            writer,
            sheet_name="Fatal Encounters",
            index=False
        )

        police_df.to_excel(
            writer,
            sheet_name="Police Deaths",
            index=False
        )

        tax_df.to_excel(
            writer,
            sheet_name="Tax Policy",
            index=False
        )

        wp1_df.to_excel(
            writer,
            sheet_name="Washington Post 1",
            index=False
        )

        wp2_df.to_excel(
            writer,
            sheet_name="Washington Post 2",
            index=False
        )

        wp_combined.to_excel(
            writer,
            sheet_name="Washington Post Combined",
            index=False
        )

    output.seek(0)

    return output


excel_file = create_excel_file()

st.sidebar.download_button(
    label="Télécharger les données nettoyées",
    data=excel_file,
    file_name="Police_Violence_Cleaned_Data.xlsx",
    mime=(
        "application/vnd.openxmlformats-officedocument."
        "spreadsheetml.sheet"
    )
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Police Violence Analysis | Streamlit"
)