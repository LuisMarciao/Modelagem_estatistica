import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import plotly.express as px
from scipy import stats

st.set_page_config(page_title="Dashboard Superstore", layout="wide")
st.title("📊 Dashboard Superstore — Vendas e Insights")


# 1) Leitura do CSV

@st.cache_data
def load_data():
    df = pd.read_csv("superstore.csv", parse_dates=['Order Date','Ship Date'], encoding="latin1")
    df.columns = [c.strip() for c in df.columns]
    return df

df = load_data()

# 2) Engenharia de variáveis

df['order_year'] = df['Order Date'].dt.year
df['order_month'] = df['Order Date'].dt.month
df['order_dow'] = df['Order Date'].dt.dayofweek
df['lead_time'] = (df['Ship Date'] - df['Order Date']).dt.days
df['is_weekend'] = df['order_dow'].isin([5,6]).astype(int)
df['profit_margin'] = np.where(df['Sales']!=0, df['Profit']/df['Sales'], 0)
df['log_sales'] = np.log1p(df['Sales'])
df['log_profit'] = np.log1p(df['Profit'] - df['Profit'].min() + 1)


# 3) Filtros interativos

st.sidebar.header("Filtros")
region_filter = st.sidebar.multiselect("Selecione Região", options=df['Region'].unique(), default=df['Region'].unique())
segment_filter = st.sidebar.multiselect("Selecione Segmento", options=df['Segment'].unique(), default=df['Segment'].unique())
category_filter = st.sidebar.multiselect("Selecione Categoria", options=df['Category'].unique(), default=df['Category'].unique())
year_filter = st.sidebar.slider("Ano do Pedido", int(df['order_year'].min()), int(df['order_year'].max()), (int(df['order_year'].min()), int(df['order_year'].max())))

df_filtered = df[
    (df['Region'].isin(region_filter)) &
    (df['Segment'].isin(segment_filter)) &
    (df['Category'].isin(category_filter)) &
    (df['order_year'] >= year_filter[0]) & (df['order_year'] <= year_filter[1])
]

# 4) KPIs

total_sales = df_filtered['Sales'].sum()
total_profit = df_filtered['Profit'].sum()
avg_discount = df_filtered['Discount'].mean()
total_orders = df_filtered.shape[0]
avg_margin = df_filtered['profit_margin'].mean()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Sales", f"${total_sales:,.0f}")
col2.metric("Total Profit", f"${total_profit:,.0f}")
col3.metric("Avg Discount", f"{avg_discount:.2%}")
col4.metric("Orders Count", total_orders)
col5.metric("Avg Profit Margin", f"{avg_margin:.2%}")


# 5) Série temporal de Sales e Profit

ts = df_filtered.resample('M', on='Order Date')[['Sales','Profit']].sum().reset_index()
fig_ts = px.line(ts, x='Order Date', y=['Sales','Profit'], title="Série Temporal: Sales & Profit")
st.plotly_chart(fig_ts, use_container_width=True)


# 6) Scatter Discount vs Sales

fig_scatter = px.scatter(df_filtered, x='Discount', y='Sales', color='Category', hover_data=['Sub-Category','Region'])
st.plotly_chart(fig_scatter, use_container_width=True)


# 7) Modelo de regressão Linear

cat_cols = ['Category','Sub-Category','Region','Segment']
num_cols = ['Quantity','Discount','lead_time','is_weekend']

X = pd.get_dummies(df_filtered[num_cols + cat_cols], drop_first=True).astype(float)
y = df_filtered['log_sales']

# treino/teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
st.subheader("Modelo de Regressão Linear")
st.write(f"RMSE: {rmse:.4f}")
st.write(f"R²: {r2:.4f}")

# statsmodels OLS (interpretação)
X_sm = sm.add_constant(X)
model = sm.OLS(y, X_sm).fit(cov_type='HC3')
st.write("### Sumário OLS (robust standard errors)")
st.text(model.summary())

# 8) Teste de hipótese: desconto médio > 0.15

df_filtered['discount_bin'] = pd.cut(df_filtered['Discount'], bins=[-0.01, 0.15, 1.0], labels=['low','high'])
group_low = df_filtered[df_filtered['discount_bin']=='low']['Sales']
group_high = df_filtered[df_filtered['discount_bin']=='high']['Sales']

stat, p = stats.ttest_ind(group_low, group_high, equal_var=False, nan_policy='omit')
st.subheader("Teste de Hipótese: Sales por Faixa de Desconto")
st.write(f"T-statistic: {stat:.4f}, p-value: {p:.4f}")
if p < 0.05:
    st.success("Diferença significativa entre os grupos de desconto")
else:
    st.info("Diferença não significativa entre os grupos de desconto")
