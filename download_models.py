import os
import gdown

MODELS = {
    "artifacts_v2/qgen/model.safetensors": "1Ol1jS1K2je2YI7-MKpo1hB5JWVV0xPou",
    "artifacts_v2/grader/cross_encoder_0/model.safetensors": "1TkbrrBqmSvqofY0IccpGCseRYQtkF9KI",
    "artifacts_v2/grader/cross_encoder_1/model.safetensors": "1zOqvSVNWs3uu87s9X5n7nRFVcY6uLuxJ",
}

def download_all():
    for path, file_id in MODELS.items():
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            gdown.download(id=file_id, output=path, quiet=False)