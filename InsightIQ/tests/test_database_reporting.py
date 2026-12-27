import pandas as pd

from src.database import (
    count_dataset_records,
    delete_analysis_summary,
    delete_dataset,
    get_analysis_summary,
    get_dataset,
    get_dataset_records,
    import_dataset,
    list_analysis_summaries,
    list_dataset_uploads,
    save_analysis_summary,
    update_dataset,
)
from src.reporting import build_pdf_report, build_report_context, build_summary_csv


def test_dataset_import_is_idempotent_and_records_each_upload(tmp_path):
    database_path = tmp_path / "insightiq-test.db"
    dataframe = pd.DataFrame(
        {
            "order_id": ["A-1", "A-2"],
            "sales": [12.5, 20.0],
            "order_date": pd.to_datetime(["2024-01-02", "2024-02-03"]),
        }
    )

    first = import_dataset(
        dataframe, "orders.csv", "upload", database_url=database_path
    )
    second = import_dataset(
        dataframe, "orders-again.csv", "upload", database_url=database_path
    )

    assert first.dataset_id == second.dataset_id
    assert first.inserted_records == 2
    assert second.inserted_records == 0
    assert second.is_duplicate_import
    assert count_dataset_records(first.dataset_id, database_url=database_path) == 2
    assert get_dataset_records(first.dataset_id, database_url=database_path)[0]["order_id"] == "A-1"
    assert len(list_dataset_uploads(first.dataset_id, database_url=database_path)) == 2


def test_dataset_and_summary_crud_and_cascade_delete(tmp_path):
    database_path = tmp_path / "insightiq-crud.db"
    imported = import_dataset(
        pd.DataFrame({"sales": [10.0]}),
        "single.csv",
        database_url=database_path,
    )

    summary_id = save_analysis_summary(
        imported.dataset_id,
        "sales",
        {"revenue": 10.0},
        filter_hash="selection-a",
        database_url=database_path,
    )
    updated_id = save_analysis_summary(
        imported.dataset_id,
        "sales",
        {"revenue": 11.0},
        filter_hash="selection-a",
        database_url=database_path,
    )

    assert summary_id == updated_id
    assert get_analysis_summary(
        imported.dataset_id,
        "sales",
        filter_hash="selection-a",
        database_url=database_path,
    )["summary"] == {"revenue": 11.0}
    assert len(list_analysis_summaries(imported.dataset_id, database_url=database_path)) == 1
    assert get_dataset(imported.dataset_id, database_url=database_path)["row_count"] == 1
    assert update_dataset(
        imported.dataset_id,
        name="renamed.csv",
        source_type="raw",
        database_url=database_path,
    )["name"] == "renamed.csv"
    assert delete_analysis_summary(summary_id, database_url=database_path)
    assert list_analysis_summaries(imported.dataset_id, database_url=database_path) == []

    assert delete_dataset(imported.dataset_id, database_url=database_path)
    assert get_dataset(imported.dataset_id, database_url=database_path) is None
    assert count_dataset_records(imported.dataset_id, database_url=database_path) == 0
    assert list_dataset_uploads(imported.dataset_id, database_url=database_path) == []
    assert list_analysis_summaries(imported.dataset_id, database_url=database_path) == []


def test_report_outputs_use_current_dataset_values_and_render_pdf():
    dataframe = pd.DataFrame(
        {
            "order_id": [f"O-{month}" for month in range(1, 9)],
            "customer_id": [f"C-{month}" for month in range(1, 9)],
            "order_date": pd.date_range("2023-01-01", periods=8, freq="MS"),
            "sales": [100.0 * month for month in range(1, 9)],
            "profit": [20.0 * month for month in range(1, 9)],
            "quantity": [month for month in range(1, 9)],
            "discount": [0.1] * 8,
            "category": ["Office Supplies"] * 4 + ["Technology"] * 4,
            "region": ["West"] * 4 + ["East"] * 4,
        }
    )
    selected = dataframe.loc[dataframe["region"].eq("West")]
    context = build_report_context(
        selected,
        source_name="selected.csv",
        source_type="upload",
        forecast_horizon=3,
    )
    summary_csv = build_summary_csv(context)
    pdf_report = build_pdf_report(context)

    assert context["metrics"]["filtered_rows"] == 4
    assert context["metrics"]["total_revenue"] == 1000.0
    assert context["regional_performance"].iloc[0]["region"] == "West"
    assert b"Total revenue" in summary_csv
    assert b"1000.0" in summary_csv or b"1000" in summary_csv
    assert pdf_report.startswith(b"%PDF")
    assert context["forecast"] is None
    assert "At least 6" in context["forecast_error"]

    full_context = build_report_context(
        dataframe,
        source_name="selected.csv",
        source_type="upload",
        forecast_horizon=3,
    )
    assert full_context["forecast"] is not None


def test_optional_uploaded_columns_are_reported_as_unavailable():
    context = build_report_context(
        pd.DataFrame(
            {
                "order_date": pd.to_datetime(["2024-01-01"]),
                "sales": [42.0],
            }
        ),
        source_name="minimal.csv",
        source_type="upload",
    )

    assert context["metrics"]["total_profit"] is None
    assert context["metrics"]["total_customers"] is None
    assert context["metrics"]["total_orders"] is None
    assert context["metrics"]["average_order_value"] is None
    assert context["metrics"]["total_quantity"] is None
    assert context["metrics"]["average_discount"] is None
    assert context["category_performance"].empty
    assert context["regional_performance"].empty
