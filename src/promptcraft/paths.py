from pathlib import Path
import os

CONFIG = Path(__file__).parent / "configs"
LOCAL = Path(os.environ.get("PROMPTCRAFT_LOCAL", "local")).resolve()


def offline():
    os.environ.update(
        HF_HOME=str(LOCAL / "hf"), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        GRADIO_ANALYTICS_ENABLED="False", GRADIO_TEMP_DIR=str(LOCAL / "tmp"),
        GRADIO_SERVER_NAME="127.0.0.1", GRADIO_SHARE="False",
    )
