"""Download the exact serving checkpoint; no Hugging Face Python runtime needed."""

import argparse
import concurrent.futures
import logging
import pathlib
import urllib.request

log = logging.getLogger(__name__)

REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"
ASSISTANT = "29586efd3008f8df8f0c6fd573ec283e3cd85e43"
METADATA = [
    "config.json",
    "generation_config.json",
    "hf_quant_config.json",
    "model.safetensors.index.json",
    "processor_config.json",
    "qat_quantization_spec.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "LICENSE",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=pathlib.Path)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument(
        "--assistant", action="store_true", help="Download the DFlash2 NVFP4 assistant instead"
    )
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    revision = ASSISTANT if args.assistant else REVISION
    suffix = "-assistant" if args.assistant else ""
    base = (
        f"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4{suffix}/resolve/{revision}/"
    )
    files = (
        ["config.json", "model.safetensors.index.json", "hf_quant_config.json", "LICENSE"]
        if args.assistant
        else METADATA.copy()
    )
    if not args.metadata_only:
        files += (
            ["model.safetensors"]
            if args.assistant
            else [f"model-{i:05}-of-00005.safetensors" for i in range(1, 6)]
        )

    def download(name: str) -> None:
        target = args.destination / name
        if target.exists():
            log.info("Keeping %s", target)
            return
        temporary = target.with_name(target.name + ".partial")
        log.info("Downloading %s", name)
        urllib.request.urlretrieve(base + name, temporary)  # noqa: S310 - base is https
        temporary.replace(target)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, files))
    (args.destination / "revision.txt").write_text(revision + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
