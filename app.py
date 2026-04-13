import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import geopandas as gpd
import statsmodels.api as sm

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Analiza Airbnb", layout="wide")

st.markdown("""
    <style>
    .main-title {
        color: #b22222;
        font-size: 42px;
        text-align: center;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #b0b0b0;
        font-size: 18px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #b22222;
        font-size: 28px;
        font-weight: 700;
        margin-top: 10px;
        margin-bottom: 10px;
    }

    .info-box {
        background-color: #f3f4f6;
        color: #1f1f1f;
        padding: 16px;
        border-radius: 12px;
        border-left: 6px solid #b22222;
        margin-bottom: 16px;
        line-height: 1.6;
        font-size: 16px;
    }

    .conclusion-box {
        background-color: #fff4db;
        color: #1f1f1f;
        padding: 16px;
        border-radius: 12px;
        border-left: 6px solid #f39c12;
        margin-top: 10px;
        margin-bottom: 16px;
        line-height: 1.6;
        font-size: 16px;
    }

    .metric-card {
        background-color: #f3f4f6;
        color: #1f1f1f;
        padding: 18px;
        border-radius: 14px;
        border: 1px solid #d9d9d9;
        text-align: center;
        box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    }

    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #8b0000;
    }

    .metric-label {
        font-size: 15px;
        color: #444444;
    }
    </style>
""", unsafe_allow_html=True)


# Functie pentru incarcare si curatare date
@st.cache_data
def load_data():
    df = pd.read_csv("airbnb.csv", low_memory=False)

    # Curatarea coloanelor monetare
    df['price'] = (
        df['price']
        .astype(str)
        .str.replace('$', '', regex=False)
        .str.replace(',', '', regex=False)
        .str.strip()
    )
    df['price'] = pd.to_numeric(df['price'], errors='coerce')

    df['service fee'] = (
        df['service fee']
        .astype(str)
        .str.replace('$', '', regex=False)
        .str.replace(',', '', regex=False)
        .str.strip()
    )
    df['service fee'] = pd.to_numeric(df['service fee'], errors='coerce')

    # Standardizarea variabilelor categorice
    df['neighbourhood group'] = df['neighbourhood group'].astype('string').str.lower().str.strip()
    df['room type'] = df['room type'].astype('string').str.lower().str.strip()
    df['instant_bookable'] = df['instant_bookable'].astype('string').str.lower().str.strip()
    df['cancellation_policy'] = df['cancellation_policy'].astype('string').str.lower().str.strip()

    # Corectarea typo-urilor
    df['neighbourhood group'] = df['neighbourhood group'].replace({
        'brookln': 'brooklyn',
        'brookyln': 'brooklyn',
        'manhatan': 'manhattan'
    })

    # Eliminarea valorilor invalide din coloanele categorice importante
    df = df.dropna(subset=['neighbourhood group', 'room type'])
    df = df[~df['neighbourhood group'].isin(['nan', 'none', ''])]
    df = df[~df['room type'].isin(['nan', 'none', ''])]

    # Eliminarea coloanelor inutile
    df = df.drop(columns=['id', 'NAME', 'host name', 'house_rules', 'license'], errors='ignore')

    # Eliminarea liniilor fara informatii esentiale
    df = df.dropna(subset=['price', 'lat', 'long'])

    # Tratarea valorilor lipsa
    df['reviews per month'] = df['reviews per month'].fillna(0)
    df['last review'] = df['last review'].fillna("Unknown")
    df['number of reviews'] = df['number of reviews'].fillna(0)
    df['availability 365'] = df['availability 365'].fillna(df['availability 365'].median())
    df['minimum nights'] = df['minimum nights'].fillna(df['minimum nights'].median())
    df['review rate number'] = df['review rate number'].fillna(df['review rate number'].median())
    df['calculated host listings count'] = df['calculated host listings count'].fillna(
        df['calculated host listings count'].median()
    )
    df['service fee'] = df['service fee'].fillna(df['service fee'].median())

    # Eliminarea valorilor extreme din price
    q1 = df['price'].quantile(0.25)
    q3 = df['price'].quantile(0.75)
    iqr = q3 - q1
    df = df[(df['price'] >= q1 - 1.5 * iqr) & (df['price'] <= q3 + 1.5 * iqr)]

    return df


# Functie pentru stilizarea tabelelor
def styled_table(dataframe):
    return dataframe.style.format(precision=2).background_gradient(cmap="Reds", axis=0)


df = load_data()

st.markdown('<div class="main-title">Analiza pieței Airbnb</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Aplicație interactivă pentru analiză descriptivă, modele predictive și identificarea zonelor cu potențial de extindere</div>',
    unsafe_allow_html=True
)

# Navigare in sidebar
st.sidebar.title("Navigare")
section = st.sidebar.radio(
    "Alege secțiunea",
    [
        "Introducere",
        "Date și curățare",
        "Analiză descriptivă",
        "Agregări și funcții de grup",
        "Modele predictive",
        "Analiză geografică",
        "Posibilități de extindere"
    ]
)

# Filtre in sidebar
st.sidebar.markdown("### Filtre")

cartiere_raw = sorted(df['neighbourhood group'].dropna().astype(str).unique().tolist())
tipuri_camera_raw = sorted(df['room type'].dropna().astype(str).unique().tolist())

cartiere_afisare = ["Toate"] + [x.title() for x in cartiere_raw]
tipuri_camera_afisare = ["Toate"] + [x.title() for x in tipuri_camera_raw]

cartier_selectat = st.sidebar.selectbox("Selectează cartierul", cartiere_afisare)
tip_camera_selectat = st.sidebar.selectbox("Selectează tipul de cameră", tipuri_camera_afisare)

pret_min = int(df['price'].min())
pret_max = int(df['price'].max())
interval_pret = st.sidebar.slider("Interval preț", pret_min, pret_max, (pret_min, pret_max))

df_filtered = df.copy()

if cartier_selectat != "Toate":
    df_filtered = df_filtered[df_filtered['neighbourhood group'] == cartier_selectat.lower()]

if tip_camera_selectat != "Toate":
    df_filtered = df_filtered[df_filtered['room type'] == tip_camera_selectat.lower()]

df_filtered = df_filtered[
    (df_filtered['price'] >= interval_pret[0]) &
    (df_filtered['price'] <= interval_pret[1])
]

if len(df_filtered) == 0:
    st.warning("Nu există date pentru filtrele selectate.")
    st.stop()


# Sectiunea de introducere
if section == "Introducere":
    st.markdown('<div class="section-title">Introducere</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    Această aplicație analizează piața Airbnb folosind indicatori precum prețul, numărul de review-uri,
    disponibilitatea și localizarea proprietăților. Scopul este identificarea unor diferențe între cartiere,
    tipuri de camere și segmente de piață, precum și evidențierea unor zone cu potențial de extindere.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(df_filtered)}</div>
            <div class="metric-label">Număr proprietăți</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{df_filtered['price'].mean():.2f}</div>
            <div class="metric-label">Preț mediu</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{df_filtered['number of reviews'].mean():.2f}</div>
            <div class="metric-label">Review-uri medii</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{df_filtered['availability 365'].mean():.2f}</div>
            <div class="metric-label">Disponibilitate medie</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Primele observații")
    st.dataframe(df_filtered.head(10), use_container_width=True)

    top_cartier = df_filtered.groupby('neighbourhood group')['price'].mean().sort_values(ascending=False).index[0].title()
    top_room = df_filtered.groupby('room type')['price'].mean().sort_values(ascending=False).index[0].title()

    st.markdown(f"""
    <div class="conclusion-box">
    <b>Rezumat automat:</b><br>
    Cartierul cu cel mai mare preț mediu în selecția curentă este <b>{top_cartier}</b>, iar tipul de cameră cu cel mai mare preț mediu este <b>{top_room}</b>.
    </div>
    """, unsafe_allow_html=True)


# Sectiunea despre date si curatare
elif section == "Date și curățare":
    st.markdown('<div class="section-title">Date și curățare</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Set de date", "Tipuri de date", "Valori lipsă"])

    with tab1:
        st.dataframe(df_filtered.head(20), use_container_width=True)

    with tab2:
        dtypes_df = pd.DataFrame({
            "Coloană": df_filtered.columns,
            "Tip de date": df_filtered.dtypes.astype(str).values
        })
        st.dataframe(dtypes_df, use_container_width=True)

    with tab3:
        missing_df = pd.DataFrame({
            "Coloană": df_filtered.columns,
            "Valori lipsă": df_filtered.isna().sum().values
        }).sort_values(by="Valori lipsă", ascending=False)
        st.dataframe(missing_df, use_container_width=True)

    st.markdown("""
    <div class="conclusion-box">
    În etapa de curățare au fost tratate valorile lipsă, au fost convertite variabilele monetare în format numeric,
    au fost eliminate valorile extreme din coloana preț și au fost standardizate categoriile text pentru a elimina scrierile inconsistente.
    </div>
    """, unsafe_allow_html=True)


# Sectiunea de analiza descriptiva
elif section == "Analiză descriptivă":
    st.markdown('<div class="section-title">Analiză descriptivă</div>', unsafe_allow_html=True)

    st.dataframe(df_filtered.describe().round(2), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig1, ax1 = plt.subplots(figsize=(7, 4))
        sns.histplot(df_filtered['price'], bins=40, ax=ax1)
        ax1.set_title("Distribuția prețurilor")
        ax1.set_xlabel("Preț")
        ax1.set_ylabel("Frecvență")
        st.pyplot(fig1)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        sns.boxplot(x=df_filtered['price'], ax=ax2)
        ax2.set_title("Valori extreme pentru preț")
        ax2.set_xlabel("Preț")
        st.pyplot(fig2)

    numeric_df = df_filtered.select_dtypes(include=[np.number])
    corr = numeric_df.corr().round(2)

    fig3, ax3 = plt.subplots(figsize=(10, 6))
    sns.heatmap(corr, cmap="Reds", annot=True, fmt=".2f", ax=ax3)
    ax3.set_title("Matrice de corelații")
    st.pyplot(fig3)

    st.subheader("Top 10 cartiere după prețul mediu")

    avg_price = (
        df_filtered.groupby("neighbourhood group")["price"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    fig4, ax4 = plt.subplots(figsize=(8, 5))
    avg_price.plot(kind="bar", ax=ax4)
    ax4.set_title("Top 10 cartiere după prețul mediu")
    ax4.set_xlabel("Cartier")
    ax4.set_ylabel("Preț mediu")
    plt.xticks(rotation=45)

    st.pyplot(fig4)

    st.markdown(f"""
    <div class="conclusion-box">
    Cel mai scump cartier din selecția curentă este <b>{avg_price.index[0].title()}</b>.
    </div>
    """, unsafe_allow_html=True)

# Sectiunea de agregari si functii de grup
elif section == "Agregări și funcții de grup":
    st.markdown('<div class="section-title">Agregări și funcții de grup</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Pe cartiere", "Pe tipuri de cameră", "Grafice"])

    with tab1:
        stats_cartiere = df_filtered.groupby('neighbourhood group').agg(
            price_mean=('price', 'mean'),
            price_median=('price', 'median'),
            price_std=('price', 'std'),
            reviews_sum=('number of reviews', 'sum'),
            availability_mean=('availability 365', 'mean')
        ).round(2).fillna(0).sort_values(by='price_mean', ascending=False)

        stats_cartiere.index = stats_cartiere.index.str.title()
        st.dataframe(styled_table(stats_cartiere), use_container_width=True)

    with tab2:
        stats_room_type = df_filtered.groupby('room type').agg(
            price_mean=('price', 'mean'),
            price_median=('price', 'median'),
            price_std=('price', 'std'),
            reviews_mean=('number of reviews', 'mean'),
            availability_mean=('availability 365', 'mean')
        ).round(2).fillna(0).sort_values(by='price_mean', ascending=False)

        stats_room_type.index = stats_room_type.index.str.title()
        st.dataframe(styled_table(stats_room_type), use_container_width=True)

    with tab3:
        col1, col2 = st.columns(2)

        with col1:
            avg_price_neigh = df_filtered.groupby('neighbourhood group')['price'].mean().sort_values()
            avg_price_neigh.index = avg_price_neigh.index.str.title()
            fig4, ax4 = plt.subplots(figsize=(8, 5))
            avg_price_neigh.plot(kind='bar', ax=ax4)
            ax4.set_title("Preț mediu pe cartiere")
            ax4.set_ylabel("Preț mediu")
            ax4.set_xlabel("Cartier")
            st.pyplot(fig4)

        with col2:
            avg_price_room = df_filtered.groupby('room type')['price'].mean().sort_values()
            avg_price_room.index = avg_price_room.index.str.title()
            fig5, ax5 = plt.subplots(figsize=(8, 5))
            avg_price_room.plot(kind='bar', ax=ax5)
            ax5.set_title("Preț mediu pe tip cameră")
            ax5.set_ylabel("Preț mediu")
            ax5.set_xlabel("Tip cameră")
            st.pyplot(fig5)


# Sectiunea de modele predictive
elif section == "Modele predictive":
    st.markdown('<div class="section-title">Modele predictive</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Scaling",
        "Regresie liniară",
        "Regresie logistică",
        "Clusterizare"
    ])

    with tab1:
        scaling_df = df_filtered[['price', 'number of reviews']].dropna().copy()
        scaler = StandardScaler()
        scaling_df[['price_scaled', 'reviews_scaled']] = scaler.fit_transform(
            scaling_df[['price', 'number of reviews']]
        )
        st.dataframe(scaling_df.head(20).round(2), use_container_width=True)

    with tab2:
        reg_df = df_filtered[
            [
                'price',
                'number of reviews',
                'availability 365',
                'reviews per month',
                'minimum nights',
                'review rate number',
                'calculated host listings count',
                'service fee'
            ]
        ].dropna().copy()

        X = reg_df[
            [
                'number of reviews',
                'availability 365',
                'reviews per month',
                'minimum nights',
                'review rate number',
                'calculated host listings count',
                'service fee'
            ]
        ]
        y = reg_df['price']

        linear_model = LinearRegression()
        linear_model.fit(X, y)

        coef_df = pd.DataFrame({
            "Variabilă": X.columns,
            "Coeficient": linear_model.coef_
        }).round(4)

        st.dataframe(coef_df, use_container_width=True)
        st.write("Intercept:", linear_model.intercept_)
        st.write("R2:", linear_model.score(X, y))

        X_stats = sm.add_constant(X)
        stats_model = sm.OLS(y, X_stats).fit()

        with st.expander("Rezumat statsmodels"):
            st.text(stats_model.summary().as_text())

    with tab3:
        temp_df = df_filtered.copy()
        temp_df['is_expensive'] = (temp_df['price'] > temp_df['price'].median()).astype(int)

        log_df = temp_df[
            [
                'number of reviews',
                'availability 365',
                'reviews per month',
                'minimum nights',
                'review rate number',
                'calculated host listings count',
                'service fee',
                'is_expensive'
            ]
        ].dropna().copy()

        X_log = log_df[
            [
                'number of reviews',
                'availability 365',
                'reviews per month',
                'minimum nights',
                'review rate number',
                'calculated host listings count',
                'service fee'
            ]
        ]
        y_log = log_df['is_expensive']

        log_model = LogisticRegression(max_iter=1000)
        log_model.fit(X_log, y_log)

        y_pred = log_model.predict(X_log)

        st.write("Acuratețe:", accuracy_score(y_log, y_pred))

        conf_df = pd.DataFrame(
            confusion_matrix(y_log, y_pred),
            index=["Real 0", "Real 1"],
            columns=["Pred 0", "Pred 1"]
        )
        st.dataframe(conf_df, use_container_width=True)

        with st.expander("Raport clasificare"):
            st.text(classification_report(y_log, y_pred))

    with tab4:
        cluster_df = df_filtered[['price', 'number of reviews']].dropna().copy()
        X_cluster = cluster_df[['price', 'number of reviews']]

        kmeans = KMeans(n_clusters=3, random_state=42)
        cluster_df['cluster'] = kmeans.fit_predict(X_cluster)

        fig6, ax6 = plt.subplots(figsize=(8, 5))
        sns.scatterplot(
            data=cluster_df,
            x='number of reviews',
            y='price',
            hue='cluster',
            palette='viridis',
            ax=ax6
        )
        ax6.set_title("Clusterizare proprietăți")
        st.pyplot(fig6)

        col1, col2 = st.columns(2)

        with col1:
            cluster_price = cluster_df.groupby('cluster').agg(
                price_mean=('price', 'mean')
            ).round(2).fillna(0)
            st.dataframe(cluster_price, use_container_width=True)

        with col2:
            cluster_count = cluster_df['cluster'].value_counts().sort_index().reset_index()
            cluster_count.columns = ['cluster', 'număr_proprietăți']
            st.dataframe(cluster_count, use_container_width=True)

# Sectiunea de analiza geografica
elif section == "Analiză geografică":
    st.markdown('<div class="section-title">Analiză geografică</div>', unsafe_allow_html=True)

    geo_df = df_filtered[['price', 'lat', 'long']].dropna().copy()

    gdf = gpd.GeoDataFrame(
        geo_df,
        geometry=gpd.points_from_xy(geo_df['long'], geo_df['lat']),
        crs="EPSG:4326"
    )

    gdf_sample = gdf.sample(min(1000, len(gdf)), random_state=42)

    st.subheader("Hartă interactivă")
    map_df = gdf_sample[['lat', 'long']].rename(columns={'long': 'lon'})
    st.map(map_df)

    st.subheader("Hartă statică cu geopandas")
    fig7, ax7 = plt.subplots(figsize=(10, 8))
    gdf_sample.plot(ax=ax7, column='price', legend=True, markersize=6)
    ax7.set_title("Distribuția geografică a proprietăților")
    st.pyplot(fig7)

    st.subheader("Eșantion de date geografice")
    gdf_display = gdf_sample[['price', 'lat', 'long']].head(20).copy()
    st.dataframe(gdf_display, use_container_width=True)

    st.markdown("""
    <div class="conclusion-box">
    Harta interactivă evidențiază distribuția spațială a proprietăților, iar reprezentarea statică ajută la observarea variațiilor de preț între zone.
    </div>
    """, unsafe_allow_html=True)

# Sectiunea despre posibilitati de extindere
elif section == "Posibilități de extindere":
    st.markdown('<div class="section-title">Posibilități de extindere</div>', unsafe_allow_html=True)

    extindere = df_filtered.groupby('neighbourhood group').agg(
        price_mean=('price', 'mean'),
        availability_mean=('availability 365', 'mean'),
        reviews_mean=('number of reviews', 'mean')
    ).round(2).fillna(0).sort_values(by='price_mean', ascending=False)

    extindere.index = extindere.index.str.title()
    st.dataframe(styled_table(extindere), use_container_width=True)

    fig8, ax8 = plt.subplots(figsize=(10, 6))
    extindere[['price_mean', 'availability_mean', 'reviews_mean']].plot(kind='bar', ax=ax8)
    ax8.set_title("Indicatori pentru analiza extinderii")
    ax8.set_ylabel("Valori medii")
    ax8.set_xlabel("Cartier")
    st.pyplot(fig8)

    best_area = extindere.index[0]

    st.markdown(f"""
    <div class="conclusion-box">
    <b>Interpretare:</b><br>
    Pe baza filtrelor curente, zona cu cel mai ridicat preț mediu este <b>{best_area}</b>.
    Dacă această zonă are și review-uri medii ridicate și disponibilitate relativ redusă, ea poate reprezenta o opțiune bună pentru extinderea portofoliului.
    </div>
    """, unsafe_allow_html=True)