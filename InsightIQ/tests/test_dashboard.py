from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.dashboard_state import cleaned_output_path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_cleaning_uploaded_csv_uses_a_source_specific_output_path():
    kaggle_output = cleaned_output_path("raw", "Sample - Superstore.csv")
    upload_output = cleaned_output_path("upload", "Sample - Superstore.csv")

    assert kaggle_output.name == "cleaned_superstore.csv"
    assert upload_output.name == "cleaned_sample_superstore.csv"
    assert upload_output != kaggle_output


def test_overview_starts_with_actual_superstore_kpis_and_charts():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()

    assert not app.exception
    metric_values = {metric.label: metric.value for metric in app.metric}
    assert metric_values["Total Revenue"] == "$2,297,200.86"
    assert metric_values["Total Profit"] == "$286,397.02"
    assert metric_values["Total Orders"] == "5,009"
    assert metric_values["Total Customers"] == "793"
    assert metric_values["Total Quantity Sold"] == "37,873"
    assert len(app.get("plotly_chart")) == 8
    assert app.radio[0].options == [
        "Cleaned Kaggle dataset",
        "Raw Kaggle dataset",
        "Upload a CSV",
    ]
    assert {
        widget.label for widget in app.multiselect
    } >= {"Region", "State", "Category", "Sub-Category", "Customer Segment"}


def test_core_sidebar_navigation_renders_existing_dashboard_modules():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()

    routes = (
        ("pages/9_Data_Quality.py", "Data Quality"),
        ("pages/7_Exploratory_Analysis.py", "Exploratory Data Analysis"),
        ("pages/8_Customer_Segmentation.py", "Customer Segmentation"),
        ("pages/2_Sales_Analytics.py", "Sales Analytics"),
        ("pages/4_Regional_Analytics.py", "Regional Analytics"),
        ("pages/6_Reports.py", "Reports"),
    )
    for route, expected_title in routes:
        app = app.switch_page(route).run()
        assert not app.exception
        assert expected_title in {title.value for title in app.title}
        if route == "pages/6_Reports.py":
            download_labels = {button.label for button in app.get("download_button")}
            assert {
                "Download cleaned CSV",
                "Download filtered sales CSV",
                "Download customer segmentation CSV",
                "Download summary report CSV",
                "Download PDF report",
            } <= download_labels


def test_customer_analytics_page_uses_selected_superstore_data():
    app = (
        AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        .run()
        .switch_page("pages/3_Customer_Analytics.py")
        .run()
    )

    assert not app.exception
    assert "Customer Analytics" in {title.value for title in app.title}
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Customers"] == "793"
    assert metrics["Customer revenue"] == "$2,297,200.86"
    assert len(app.get("plotly_chart")) == 2
    assert len(app.get("download_button")) == 1
