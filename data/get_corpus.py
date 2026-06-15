from pathlib import Path


data_dir = Path(__file__).resolve().parent
dataset_dir = data_dir / "Web-Crawled-Corpus-for-English-Chinese-NMT-main"

en_files = [
    dataset_dir / "train/train.en",
    dataset_dir / "dev/dev.en",
    dataset_dir / "test/test.en",
]

ch_files = [
    dataset_dir / "train/train.ch",
    dataset_dir / "dev/dev.ch",
    dataset_dir / "test/test.ch",
]

en_lines = []
ch_lines = []

for file in en_files:
    with open(file, "r", encoding="utf-8") as f:
        en_lines.extend(f.readlines())

for file in ch_files:
    with open(file, "r", encoding="utf-8") as f:
        ch_lines.extend(f.readlines())

with open(data_dir / "corpus.en", "w", encoding="utf-8") as f:
    f.writelines(en_lines)

with open(data_dir / "corpus.ch", "w", encoding="utf-8") as f:
    f.writelines(ch_lines)

print("Done")
print(f"English lines: {len(en_lines)}")
print(f"Chinese lines: {len(ch_lines)}")
