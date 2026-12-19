"""Download the exact serving checkpoint; no Hugging Face Python runtime needed."""
import argparse
import concurrent.futures
import logging
import pathlib
import urllib.request

REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"
BASE = f"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/resolve/{REVISION}/"
METADATA = ["config.json", "generation_config.json", "hf_quant_config.json", "model.safetensors.index.json",
            "processor_config.json", "qat_quantization_spec.json", "tokenizer.json", "tokenizer_config.json",
            "chat_template.jinja", "LICENSE"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=pathlib.Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    files = METADATA + ([] if args.metadata_only else [f"model-{i:05}-of-00005.safetensors" for i in range(1, 6)])

    def download(name):
        target = args.destination / name
        if target.exists():
            logging.info("Keeping %s", target)
            return
        temporary = target.with_name(target.name + ".partial")
        logging.info("Downloading %s", name)
        urllib.request.urlretrieve(BASE + name, temporary)
        temporary.replace(target)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, files))
    (args.destination / "revision.txt").write_text(REVISION + "\n")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
