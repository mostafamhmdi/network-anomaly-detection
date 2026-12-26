"""Batch inference (starter). Implement Parquet scoring and output persistence."""


def run_batch_inference(input_path: str, output_path: str, model_name: str = "network-anomaly-detector",
                        stage: str = "Production", tracking_uri: str = "http://localhost:5000",
                        threshold: float = 0.5):
    raise NotImplementedError("Implement batch inference")
