import torch

import config
from model.tf_model import make_model
from model.tf_utils import (
    clean_ids,
    decode_ids,
    load_checkpoint,
    load_sp_model,
    make_std_mask,
)


def one_sentence_translate(sent):
    sp_src = load_sp_model(config.src_tokenizer_path)
    sp_tgt = load_sp_model(config.tgt_tokenizer_path)

    model = make_model(
        config.src_vocab_size,
        config.tgt_vocab_size,
        config.n_layers,
        config.d_model,
        config.d_ff,
        config.n_heads,
        config.dropout,
    ).to(config.device)

    model = load_checkpoint(model, config.test_model_path)
    model.eval()

    src_ids = sp_src.EncodeAsIds(sent)
    src_ids = [config.bos_idx] + src_ids + [config.eos_idx]
    src = torch.tensor([src_ids], dtype=torch.long, device=config.device)
    src_mask = (src != config.padding_idx).unsqueeze(-2)

    with torch.no_grad():
        memory = model.encode(src, src_mask)
        ys = torch.tensor([[config.bos_idx]], dtype=torch.long, device=config.device)

        for _ in range(config.max_len - 1):
            tgt_mask = make_std_mask(ys, config.padding_idx)
            out = model.decode(memory, src_mask, ys, tgt_mask)
            prob = model.generator(out[:, -1])
            _, next_word = torch.max(prob, dim=1)

            ys = torch.cat([ys, next_word.unsqueeze(1)], dim=1)

            if next_word.item() == config.eos_idx:
                break

    result_ids = clean_ids(ys[0].tolist())
    return decode_ids(sp_tgt, result_ids)


def translate_example():
    sent = "The government has implemented various policies to improve the living standards of its citizens."
    translation = one_sentence_translate(sent)

    print("Example:")
    print("English:", sent)
    print("Chinese:", translation)

    while True:
        sent = input("Please enter an English sentence to translate: ").strip()

        if sent in ("q", "quit", "exit"):
            break

        if not sent:
            continue

        translation = one_sentence_translate(sent)
        print("Translation:", translation)


if __name__ == "__main__":
    translate_example()
