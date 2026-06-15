import logging

import torch
from torch.utils.data import DataLoader

import config
from model.tf_model import make_model
from model.tf_utils import (
    MTDataset,
    MultiGPULossCompute,
    create_exp_folder,
    evaluate,
    get_std_opt,
    load_checkpoint,
    load_sp_model,
    run_epoch,
    save_checkpoint,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def train(train_data, dev_data, model, model_par, criterion, optimizer, sp_tgt):
    best_bleu_score = -float("inf")
    create_exp_folder()

    for epoch in range(1, config.epoch_num + 1):
        logging.info(f"Epoch {epoch}: train")
        model.train()

        train_loss = run_epoch(
            train_data,
            model_par,
            MultiGPULossCompute(
                model.generator,
                criterion,
                config.device_id,
                optimizer,
            ),
        )

        logging.info(f"Epoch {epoch}: dev")
        model.eval()

        dev_loss = run_epoch(
            dev_data,
            model,
            MultiGPULossCompute(
                model.generator,
                criterion,
                config.device_id,
                opt=None,
            ),
        )

        bleu_score = evaluate(dev_data, model, "dev", sp_tgt)
        logging.info(
            f"Epoch: {epoch}, "
            f"train_loss: {train_loss:.3f}, "
            f"val_loss: {dev_loss:.3f}, "
            f"bleu_score: {bleu_score:.2f}"
        )

        if bleu_score > best_bleu_score:
            best_bleu_score = bleu_score
            save_checkpoint(model, epoch, bleu_score, config.model_path)
            logging.info(f"Saved best model to {config.model_path}")


def test(data, model, criterion, sp_tgt):
    model = load_checkpoint(model, config.test_model_path)
    model.eval()

    test_loss = run_epoch(
        data,
        model,
        MultiGPULossCompute(
            model.generator,
            criterion,
            config.device_id,
            opt=None,
        ),
    )
    bleu_score = evaluate(data, model, "test", sp_tgt)
    logging.info(f"Test loss: {test_loss:.3f}, BLEU score: {bleu_score:.2f}")


def run():
    sp_src = load_sp_model(config.src_tokenizer_path)
    sp_tgt = load_sp_model(config.tgt_tokenizer_path)

    train_dataset = MTDataset(
        config.train_en_path,
        config.train_ch_path,
        sp_src,
        sp_tgt,
    )
    dev_dataset = MTDataset(
        config.dev_en_path,
        config.dev_ch_path,
        sp_src,
        sp_tgt,
    )
    test_dataset = MTDataset(
        config.test_en_path,
        config.test_ch_path,
        sp_src,
        sp_tgt,
    )

    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=config.batch_size,
        collate_fn=train_dataset.collate_fn,
    )
    dev_dataloader = DataLoader(
        dev_dataset,
        shuffle=False,
        batch_size=config.batch_size,
        collate_fn=dev_dataset.collate_fn,
    )
    test_dataloader = DataLoader(
        test_dataset,
        shuffle=False,
        batch_size=config.batch_size,
        collate_fn=test_dataset.collate_fn,
    )

    model = make_model(
        config.src_vocab_size,
        config.tgt_vocab_size,
        config.n_layers,
        config.d_model,
        config.d_ff,
        config.n_heads,
        config.dropout,
    ).to(config.device)

    if torch.cuda.is_available() and len(config.device_id) > 1:
        model_par = torch.nn.DataParallel(model, device_ids=config.device_id)
    else:
        model_par = model

    criterion = torch.nn.NLLLoss(
        ignore_index=config.padding_idx,
        reduction="sum",
    )
    optimizer = get_std_opt(model)

    train(
        train_dataloader,
        dev_dataloader,
        model,
        model_par,
        criterion,
        optimizer,
        sp_tgt,
    )
    test(test_dataloader, model, criterion, sp_tgt)


if __name__ == "__main__":
    run()
