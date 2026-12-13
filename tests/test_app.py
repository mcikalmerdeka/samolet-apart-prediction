from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "main.py"


def _app():
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    return at


def test_app_renders_all_tabs():
    at = _app()
    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["Predict", "Batch", "Insights", "About"]


def test_predict_form_returns_a_price():
    at = _app()
    submit = at.get_by_key("predict_submit")
    submit.click().run()
    assert not at.exception
    metrics = {metric.label: metric.value for metric in at.metric}
    assert "Estimated price" in metrics
    assert "₽" in metrics["Estimated price"]
    assert metrics["Estimated price"] != "₽ 0"
    assert "Price per m²" in metrics


def test_insights_and_about_render():
    at = _app()
    assert not at.exception
    assert any("Test R2" in metric.label for metric in at.metric)
    assert any("Model card" in markdown.value for markdown in at.markdown)
    assert any("IQR audit is diagnostic" in markdown.value for markdown in at.markdown)


def test_example_button_scores():
    at = _app()
    example = [button for button in at.button if "Comfort 2-room" in button.label][0]
    example.click().run()
    at.get_by_key("predict_submit").click().run()
    assert not at.exception
    assert any(metric.label == "Estimated price" for metric in at.metric)
