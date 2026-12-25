from pathlib import Path


APP_PATH = Path(__file__).parents[1] / "app.py"


def test_gradio_uses_filepath_ingestion_and_preserves_api_name():
    source = APP_PATH.read_text()
    assert "gr.Image" not in source
    assert 'gr.File(' in source
    assert 'type="filepath"' in source
    assert 'api_name="geochat"' in source


def test_app_compiles_without_loading_model_weights():
    compile(APP_PATH.read_text(), str(APP_PATH), "exec")
