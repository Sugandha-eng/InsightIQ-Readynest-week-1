import plotly.express as px
import streamlit as st

from src.analysis import regional_sales_analysis
from src.dashboard_state import get_filtered_dataframe, get_source_name
from src.data_cleaning import convert_data_types


st.title("Regional Analytics")
dataframe = get_filtered_dataframe()
if dataframe is None:
    st.info("Select a dataset in the sidebar to analyze regional performance.")
    st.stop()
dataframe = convert_data_types(dataframe)
st.caption(f"{get_source_name()} · {len(dataframe):,} rows after global filters.")

if "region" not in dataframe.columns:
    st.info("This dataset does not contain a recognized Region field.")
    st.stop()

regional = regional_sales_analysis(dataframe)
if regional.empty:
    st.info("No regional revenue is available for the selected filters.")
    st.stop()

best_region = regional.iloc[0]
kpis = st.columns(3)
kpis[0].metric("Regions in selection", f"{regional['region'].nunique():,}")
kpis[1].metric("Highest revenue region", str(best_region["region"]))
kpis[2].metric("Revenue in top region", f"${best_region['sales']:,.2f}")

figure = px.bar(
    regional.sort_values("sales", ascending=True),
    x="sales",
    y="region",
    orientation="h",
    color="sales",
    color_continuous_scale=["#78c7c4", "#0f9d9a", "#102a43"],
    labels={"sales": "Revenue", "region": "Region"},
)
figure.update_layout(xaxis_tickprefix="$")
st.plotly_chart(figure, width="stretch")

if "state" in dataframe.columns:
    state_sales = (
        dataframe.groupby("state", as_index=False)
        .agg(sales=("sales", "sum"))
        .sort_values("sales", ascending=False, kind="stable")
    )
    columns = st.columns([1, 2])
    with columns[0]:
        st.markdown("**Top states by revenue**")
        st.dataframe(state_sales.head(10), width="stretch", hide_index=True)
    with columns[1]:
        figure = px.bar(
            state_sales.head(10).sort_values("sales"),
            x="sales",
            y="state",
            orientation="h",
            color_discrete_sequence=["#0f9d9a"],
            labels={"sales": "Revenue", "state": "State"},
        )
        figure.update_layout(xaxis_tickprefix="$")
        st.plotly_chart(figure, width="stretch")

st.subheader("Regional revenue and profit")
st.dataframe(regional, width="stretch", hide_index=True)
