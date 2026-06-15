import torch


"""
Model hyperparameters
"""
d_model = 512
n_heads = 8
n_layers = 6
d_k = 64
d_v = 64
d_ff = 2048
dropout = 0.1


"""
Vocabulary and token ids
"""
src_vocab_size = 32000
tgt_vocab_size = 32000

padding_idx = 0
unk_idx = 1
bos_idx = 2
eos_idx = 3


"""
Training config
"""
batch_size = 64
epoch_num = 3
lr = 3e-4


"""
Decode config
"""
max_len = 60
beam_size = 3


"""
File paths
"""
data_dir = "./data"

train_en_path = "./data/Web-Crawled-Corpus-for-English-Chinese-NMT-main/train/train.en"
train_ch_path = "./data/Web-Crawled-Corpus-for-English-Chinese-NMT-main/train/train.ch"
dev_en_path = "./data/Web-Crawled-Corpus-for-English-Chinese-NMT-main/dev/dev.en"
dev_ch_path = "./data/Web-Crawled-Corpus-for-English-Chinese-NMT-main/dev/dev.ch"
test_en_path = "./data/Web-Crawled-Corpus-for-English-Chinese-NMT-main/test/test.en"
test_ch_path = "./data/Web-Crawled-Corpus-for-English-Chinese-NMT-main/test/test.ch"

src_corpus_path = "./data/corpus.en"
tgt_corpus_path = "./data/corpus.ch"

src_tokenizer_path = "./tokenizer/eng.model"
tgt_tokenizer_path = "./tokenizer/ch.model"

model_path = "./weights/transformer_model.pth"
test_model_path = "./weights/transformer_model.pth"


"""
Device config
"""
gpu_id = "0"
device_id = [0]

if gpu_id != "" and torch.cuda.is_available():
    device = torch.device(f"cuda:{gpu_id}")
else:
    device = torch.device("cpu")

DEVICE = device
