from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import sacrebleu
import sentencepiece as spm
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

import config


ROOT_DIR = Path(__file__).resolve().parent.parent


def resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT_DIR / path


def load_sp_model(path):
    path = resolve_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer model not found: {path}")

    sp = spm.SentencePieceProcessor()
    sp.load(str(path))
    return sp


def pad_batch(sequences, pad_idx):
    max_len = max(len(seq) for seq in sequences)
    batch = torch.full((len(sequences), max_len), pad_idx, dtype=torch.long)

    for i, seq in enumerate(sequences):
        batch[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)

    return batch


def subsequent_mask(size):
    attn_shape = (1, size, size)
    mask = torch.triu(torch.ones(attn_shape, device=config.device), diagonal=1).bool()
    return ~mask


def make_std_mask(tgt, pad_idx):
    tgt_mask = (tgt != pad_idx).unsqueeze(-2)
    tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1))
    return tgt_mask


class Batch:
    def __init__(self, src, trg, src_text, trg_text, pad_idx):
        self.src = src.to(config.device)
        self.src_mask = (self.src != pad_idx).unsqueeze(-2)

        trg = trg.to(config.device)
        self.trg = trg[:, :-1]
        self.trg_y = trg[:, 1:]
        self.trg_mask = make_std_mask(self.trg, pad_idx)
        self.ntokens = (self.trg_y != pad_idx).data.sum()

        self.src_text = src_text
        self.trg_text = trg_text


class MTDataset(Dataset):
    def __init__(self, src_path, tgt_path, src_sp, tgt_sp):
        self.src_sp = src_sp
        self.tgt_sp = tgt_sp
        self.data = []

        src_path = resolve_path(src_path)
        tgt_path = resolve_path(tgt_path)

        with src_path.open("r", encoding="utf-8") as src_file:
            with tgt_path.open("r", encoding="utf-8") as tgt_file:
                for src_line, tgt_line in zip(src_file, tgt_file):
                    src_line = src_line.strip()
                    tgt_line = tgt_line.strip()

                    if src_line and tgt_line:
                        self.data.append((src_line, tgt_line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

    def encode_src(self, text):
        ids = self.src_sp.EncodeAsIds(text)
        return [config.bos_idx] + ids + [config.eos_idx]

    def encode_tgt(self, text):
        ids = self.tgt_sp.EncodeAsIds(text)
        return [config.bos_idx] + ids + [config.eos_idx]

    def collate_fn(self, batch):
        src_text = [item[0] for item in batch]
        trg_text = [item[1] for item in batch]

        src_ids = [self.encode_src(text) for text in src_text]
        trg_ids = [self.encode_tgt(text) for text in trg_text]

        src = pad_batch(src_ids, config.padding_idx)
        trg = pad_batch(trg_ids, config.padding_idx)

        return Batch(src, trg, src_text, trg_text, config.padding_idx)


class NoamOpt:
    def __init__(self, model_size, factor, warmup, optimizer):
        self.optimizer = optimizer
        self._step = 0
        self.warmup = warmup
        self.factor = factor
        self.model_size = model_size
        self._rate = 0

    def step(self):
        self._step += 1
        rate = self.rate()

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = rate

        self._rate = rate
        self.optimizer.step()

    def zero_grad(self):
        self.optimizer.zero_grad()

    def rate(self, step=None):
        if step is None:
            step = self._step

        return self.factor * (
            self.model_size ** (-0.5)
            * min(step ** (-0.5), step * self.warmup ** (-1.5))
        )


def get_std_opt(model):
    return NoamOpt(
        config.d_model,
        1,
        4000,
        torch.optim.Adam(
            model.parameters(),
            lr=0,
            betas=(0.9, 0.98),
            eps=1e-9,
        ),
    )


class MultiGPULossCompute:
    def __init__(self, generator, criterion, devices, opt=None):
        self.generator = generator
        self.criterion = criterion
        self.devices = devices
        self.opt = opt

    def __call__(self, x, y, norm):
        x = self.generator(x)
        loss = self.criterion(
            x.contiguous().view(-1, x.size(-1)),
            y.contiguous().view(-1),
        )
        loss_node = loss / norm

        if self.opt is not None:
            loss_node.backward()
            self.opt.step()
            self.opt.zero_grad()

        return loss.item()


def run_epoch(data, model, loss_compute):
    total_tokens = 0
    total_loss = 0
    is_train = loss_compute.opt is not None
    context = nullcontext() if is_train else torch.no_grad()

    with context:
        for batch in tqdm(data):
            out = model(batch.src, batch.trg, batch.src_mask, batch.trg_mask)
            loss = loss_compute(out, batch.trg_y, batch.ntokens)
            total_loss += loss
            total_tokens += batch.ntokens.item()

    return total_loss / total_tokens


def create_exp_folder():
    exp_folder = ROOT_DIR / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    weights_folder = ROOT_DIR / "weights"

    exp_folder.mkdir(parents=True, exist_ok=True)
    weights_folder.mkdir(parents=True, exist_ok=True)

    return exp_folder, weights_folder


def clean_ids(ids):
    result = []

    for idx in ids:
        idx = int(idx)

        if idx in (config.padding_idx, config.bos_idx):
            continue

        if idx == config.eos_idx:
            break

        result.append(idx)

    return result


def decode_ids(sp, ids):
    if hasattr(sp, "decode_ids"):
        return sp.decode_ids(ids)
    return sp.DecodeIds(ids)


def greedy_decode(model, src, src_mask, max_len, start_symbol, end_symbol):
    memory = model.encode(src, src_mask)
    ys = torch.full(
        (src.size(0), 1),
        start_symbol,
        dtype=torch.long,
        device=config.device,
    )
    finished = torch.zeros(src.size(0), dtype=torch.bool, device=config.device)

    for _ in range(max_len - 1):
        tgt_mask = make_std_mask(ys, config.padding_idx)
        out = model.decode(memory, src_mask, ys, tgt_mask)
        prob = model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.masked_fill(finished, config.padding_idx)

        ys = torch.cat([ys, next_word.unsqueeze(1)], dim=1)
        finished = finished | next_word.eq(end_symbol)

        if finished.all():
            break

    return ys


def beam_search(
    model,
    src,
    src_mask,
    max_len,
    pad_idx,
    bos_idx,
    eos_idx,
    beam_size,
    device,
):
    decode_result = greedy_decode(model, src, src_mask, max_len, bos_idx, eos_idx)
    decode_result = [[clean_ids(seq)] for seq in decode_result.tolist()]
    return decode_result, None


def evaluate(data, model, mode="dev", sp_tgt=None):
    if sp_tgt is None:
        sp_tgt = load_sp_model(config.tgt_tokenizer_path)

    model.eval()
    res = []
    trg = []

    with torch.no_grad():
        for batch in tqdm(data, desc=f"evaluate {mode}"):
            decode_result, _ = beam_search(
                model,
                batch.src,
                batch.src_mask,
                config.max_len,
                config.padding_idx,
                config.bos_idx,
                config.eos_idx,
                config.beam_size,
                config.device,
            )

            decode_result = [item[0] for item in decode_result]
            translation = [decode_ids(sp_tgt, ids) for ids in decode_result]

            trg.extend(batch.trg_text)
            res.extend(translation)

    bleu = sacrebleu.corpus_bleu(res, [trg], tokenize="zh")
    return float(bleu.score)


def save_checkpoint(model, epoch, bleu_score, path):
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "bleu_score": bleu_score,
            "model_state_dict": model.state_dict(),
        },
        path,
    )


def load_checkpoint(model, path):
    path = resolve_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=config.device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    return model
