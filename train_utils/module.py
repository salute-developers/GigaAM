import math
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import editdistance
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from omegaconf import OmegaConf, open_dict
from torch import Tensor, nn
from torchaudio.functional import rnnt_loss as _ta_rnnt_loss
from torchaudio.transforms import FrequencyMasking, TimeMasking

from gigaam.decoder import CTCHead, RNNTHead
from gigaam.model import GigaAMASR, GigaAMDualASR

STREAMING_LEFT_CONTEXT = 32


def streaming_chunk_frames(encoder: nn.Module, future_ms: int) -> int:
    """Chunk size in encoder frames for a future context in ms.

    Any context the architecture can run is accepted, whether or not the
    checkpoint lists it in cfg.streaming (SSL backbones list none): the encoder
    must be dual-mode (chunked attention), and the chunk must be a positive whole
    number of frames at every downsampling stage (a multiple of the least common
    multiple of the downsampling factors).
    """
    frame_ms = getattr(encoder, "frame_shift_ms", None)
    if not getattr(encoder, "dual_mode", False) or not frame_ms:
        raise ValueError(
            "Streaming modes need a dual-mode (chunked) encoder, as in the v4_* and "
            "multilingual_v2_* models and their SSL backbones"
        )
    factors = tuple(getattr(encoder, "downsampling_factor", (1,)))
    stack = math.lcm(*factors)
    step = int(frame_ms * stack)
    if future_ms <= 0 or future_ms % step:
        raise ValueError(
            f"Unsupported future context {future_ms} ms: use a positive multiple of "
            f"{step} ms ({frame_ms:g} ms frames x {stack}, the least common multiple "
            f"of the downsampling factors {factors})"
        )
    return int(future_ms // frame_ms)


def _listed_contexts(cfg) -> Dict[int, Dict[str, Any]]:
    """cfg.streaming.contexts by future context in ms (none for SSL backbones)."""
    streaming = cfg.get("streaming")
    saved = OmegaConf.to_container(streaming, resolve=True) if streaming else {}
    return {int(c["future_context_ms"]): c for c in saved.get("contexts", [])}


def streaming_left_contexts(cfg, modes: List[int]) -> Dict[int, int]:
    """Left context per future context: the one in cfg.streaming, which inference
    uses, else STREAMING_LEFT_CONTEXT."""
    listed = _listed_contexts(cfg)
    return {
        ms: int(listed[ms]["left_context"]) if ms in listed else STREAMING_LEFT_CONTEXT
        for ms in modes
    }


def record_streaming_contexts(cfg, left_contexts: Dict[int, int]) -> None:
    """Add trained future contexts, with their left contexts, to cfg.streaming.

    Streaming inference and ONNX export look the contexts up there, so a model
    fine-tuned in a new mode (or from an SSL backbone) can run it afterwards.
    """
    contexts = _listed_contexts(cfg)
    for ms, left in left_contexts.items():
        contexts.setdefault(ms, {"future_context_ms": ms, "left_context": left})
    with open_dict(cfg):
        cfg.streaming = {"contexts": [contexts[ms] for ms in sorted(contexts)]}


class GigaAMFineTuner(pl.LightningModule):

    def __init__(
        self,
        model: Union[GigaAMASR, GigaAMDualASR],
        blank_id: int,
        lr: float = 1e-4,
        freeze_encoder_epochs: int = 0,
        rnnt_subbatch_size: int = 0,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.1,
        log_every_n_steps: int = 10,
        spec_augment: bool = False,
        freq_masks: int = 2,
        freq_width: int = 27,
        time_masks: int = 2,
        time_width: int = 20,
        cli_args: Optional[Dict[str, Any]] = None,
        language: Optional[str] = None,
        head_lr_multiplier: float = 1.0,
        streaming_modes: Optional[List[int]] = None,
        val_streaming_modes: Optional[List[int]] = None,
    ):
        super().__init__()
        # Future contexts in ms sampled per training batch (0 = full context) and
        # extra ones to validate in; the trained ones are saved in the model cfg.
        self._streaming_modes = [int(ms) for ms in streaming_modes or []]
        self._val_streaming_modes = sorted(
            {int(ms) for ms in val_streaming_modes or [] if ms}
        )
        self._chunk_frames = {
            ms: streaming_chunk_frames(model.encoder, ms)
            for ms in set(self._streaming_modes + self._val_streaming_modes)
            if ms
        }
        # Same left context as inference will use: from cfg.streaming, else default.
        self._left_context = streaming_left_contexts(
            model.cfg, list(self._chunk_frames)
        )
        trained = {ms: self._left_context[ms] for ms in self._streaming_modes if ms}
        if trained:
            record_streaming_contexts(model.cfg, trained)
        self.save_hyperparameters(ignore=["model", "cli_args"])
        if cli_args is not None:
            self.save_hyperparameters(cli_args)

        self.save_hyperparameters(
            {"model_cfg": OmegaConf.to_container(model.cfg, resolve=True)}
        )
        self.preprocessor = model.preprocessor
        self.encoder = model.encoder
        self._dual = isinstance(model, GigaAMDualASR)
        if isinstance(model, GigaAMDualASR):
            self.heads = model.heads
            self._decodings = model.decodings
        else:
            self.head = model.head
            name = (
                "raw"
                if model.cfg.get("raw_text", "e2e" not in model.cfg.model_name)
                else "e2e"
            )
            self._decodings = {name: model.decoding}
        self.language_embedding = getattr(model, "language_embedding", None)
        self.language_fusion = model.language_fusion
        self._language = (
            language
            if language is not None
            else getattr(model, "default_language", None)
        )
        self.hparams["language"] = self._language
        self._blank_id = blank_id
        self._val_mode_errors: Dict[int, List[float]] = {}
        self._rnnt_subbatch_size = rnnt_subbatch_size
        self._freeze_encoder_epochs = freeze_encoder_epochs

        self._spec_augment = spec_augment
        if spec_augment:
            self._freq_aug = nn.ModuleList(
                [FrequencyMasking(freq_width) for _ in range(freq_masks)]
            )
            self._time_aug = nn.ModuleList(
                [TimeMasking(time_width) for _ in range(time_masks)]
            )

        for head in self._heads().values():
            if not isinstance(head, (CTCHead, RNNTHead)):
                raise ValueError(f"Unsupported head: {type(head)}")

        if head_lr_multiplier <= 0:
            raise ValueError("head_lr_multiplier must be positive")
        self._head_lr_multiplier = head_lr_multiplier
        self._lr, self._wd = lr, weight_decay
        self._warmup_ratio = warmup_ratio
        self._log_every, self._last_log_step = log_every_n_steps, -1

        for p in self.preprocessor.parameters():
            p.requires_grad = False
        if self._freeze_encoder_epochs == -1:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self._val_errors = self._val_words = 0

    def _heads(self):
        return self.heads if self._dual else {next(iter(self._decodings)): self.head}

    def _encoder_frozen(self) -> bool:
        return self._freeze_encoder_epochs == -1 or (
            self._freeze_encoder_epochs > 0
            and self.current_epoch < self._freeze_encoder_epochs
        )

    def train(self, mode: bool = True) -> "GigaAMFineTuner":
        super().train(mode)
        # We keep it verbose for the freezed preprocessor
        self.preprocessor.eval()
        if self._encoder_frozen():
            self.encoder.eval()
        return self

    def on_train_epoch_start(self):
        if (
            self._freeze_encoder_epochs > 0
            and self.current_epoch == self._freeze_encoder_epochs
            and self.trainer.is_global_zero
        ):
            print(f"  encoder unfrozen at epoch {self.current_epoch}")
        self.train()

    def _ctc_loss(
        self,
        log_probs: Tensor,
        targets: Tensor,
        input_lens: Tensor,
        target_lens: Tensor,
        blank_id=None,
    ) -> Tensor:
        return torch.nn.functional.ctc_loss(
            log_probs.transpose(0, 1),
            targets.long(),
            input_lens.long(),
            target_lens.long(),
            blank=self._blank_id if blank_id is None else blank_id,
            reduction="none",
            zero_infinity=True,
        ).mean()

    def _rnnt_loss(
        self,
        logits: Tensor,
        targets: Tensor,
        logit_lens: Tensor,
        target_lens: Tensor,
        blank_id=None,
    ) -> Tensor:
        return _ta_rnnt_loss(
            logits=logits.float(),
            targets=targets.int(),
            logit_lengths=logit_lens.int(),
            target_lengths=target_lens.int(),
            blank=self._blank_id if blank_id is None else blank_id,
            reduction="mean",
            fused_log_softmax=True,
        )

    def _encode(
        self, wavs: Tensor, wav_lens: Tensor, future_ms: Optional[int] = None
    ) -> Tuple[Tensor, Tensor]:
        amp_dev = next(self.parameters()).device.type
        with torch.amp.autocast(amp_dev, enabled=False):
            features, feat_lens = self.preprocessor(wavs.float(), wav_lens)
        if self.training and self._spec_augment:
            for aug in self._freq_aug:
                features = aug(features)
            for aug in self._time_aug:
                features = aug(features)
        embedding = (
            self.language_embedding(self._language, wavs.shape[0])
            if self.language_embedding is not None
            else None
        )
        kwargs = {"lang_embedding": embedding} if embedding is not None else {}
        if future_ms is None and self.training and self._streaming_modes:
            future_ms = random.choice(self._streaming_modes)
        if future_ms:
            # Same chunk-masked pass the model uses for streaming inference.
            kwargs.update(
                chunk_size=self._chunk_frames[future_ms],
                left_context=self._left_context[future_ms],
            )
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and not self._encoder_frozen()
        ):
            encoded, lengths = self.encoder(features, feat_lens, **kwargs)
        if self.language_fusion is not None:
            encoded = self.language_fusion(encoded, embedding)
        return encoded, lengths

    def _rnnt_joint(self, encoded: Tensor, tokens: Tensor, head=None) -> Tensor:
        head = self.head if head is None else head
        enc_t = encoded.float().transpose(1, 2)
        dec, jnt = head.decoder, head.joint
        bos = enc_t.new_zeros(enc_t.size(0), 1, dec.pred_hidden)
        prediction, _ = dec.lstm(
            torch.cat([bos, dec.embed(tokens)], dim=1).transpose(0, 1)
        )
        prediction = prediction.transpose(0, 1)
        return jnt.joint_net(
            jnt.enc(enc_t).unsqueeze(2) + jnt.pred(prediction).unsqueeze(1)
        )

    def _rnnt_forward(
        self,
        encoded: Tensor,
        enc_lens: Tensor,
        tokens: Tensor,
        tok_lens: Tensor,
        head=None,
    ) -> Tensor:
        head = self.head if head is None else head
        B = encoded.size(0)
        subb = self._rnnt_subbatch_size or B

        # Ensure int32-safe indexing in _ta_rnnt_loss
        max_t = int(enc_lens.max().item())
        max_u1 = int(tok_lens.max().item()) + 1
        vocab_size = head.joint.joint_net[-1].out_features
        while subb > 1 and subb * max_t * max_u1 * vocab_size >= (1 << 31):
            subb = max(1, subb // 2)

        losses: List[torch.Tensor] = []
        weights: List[int] = []
        for i in range(0, B, subb):
            s = slice(i, min(i + subb, B))
            enc_i, enc_lens_i = encoded[s], enc_lens[s]
            tok_i, tok_lens_i = tokens[s], tok_lens[s]
            enc_i = enc_i[:, :, : int(enc_lens_i.max().item())].contiguous()
            tok_i = tok_i[:, : int(tok_lens_i.max().item())].contiguous()
            logits_i = self._rnnt_joint(enc_i, tok_i, head)  # [b, T, U+1, V]
            T, U1 = logits_i.shape[1:3]
            enc_lens_i = enc_lens_i.clamp(min=1, max=T)
            tok_lens_i = tok_lens_i.clamp(min=1, max=U1 - 1)
            loss_i = self._rnnt_loss(
                logits_i, tok_i, enc_lens_i, tok_lens_i, head.decoder.blank_id
            )
            losses.append(loss_i * (enc_i.size(0)))
            weights.append(enc_i.size(0))
            del logits_i

        return torch.stack(losses).sum() / sum(weights)

    def _batch_wer(
        self, hyps: List[str], tokens: Tensor, tok_lens: Tensor, tokenizer
    ) -> Tuple[int, int]:
        errors = words = 0
        for i, hyp in enumerate(hyps):
            ref = tokenizer.decode(tokens[i, : tok_lens[i]].tolist()).split()
            hyp_w = hyp.split()
            errors += editdistance.eval(ref, hyp_w)
            words += max(len(ref), 1)
        return errors, words

    def _losses(self, encoded, enc_lens, labels):
        losses = []
        distributed = dist.is_available() and dist.is_initialized()
        for name, head in self._heads().items():
            tokens, lengths = labels[name]
            eligible = lengths > 0
            count = eligible.sum().float()
            total = count.detach().clone()
            if distributed:
                dist.all_reduce(total)
            if not total.item():
                continue
            if count.item():
                features, feature_lengths = encoded[eligible], enc_lens[eligible]
                targets, target_lengths = tokens[eligible], lengths[eligible]
                if isinstance(head, CTCHead):
                    loss = self._ctc_loss(
                        head(features),
                        targets,
                        feature_lengths,
                        target_lengths,
                        self._decodings[name].blank_id,
                    )
                else:
                    loss = self._rnnt_forward(
                        features, feature_lengths, targets, target_lengths, head
                    )
                loss = loss * count / total
                if distributed:
                    loss = loss * dist.get_world_size()
            else:
                loss = encoded.sum() * 0
            losses.append(loss)
        return torch.stack(losses).mean()

    def _errors(self, encoded, enc_lens, labels):
        errors = words = 0
        for name, head in self._heads().items():
            tokens, lengths = labels[name]
            eligible = lengths > 0
            if not eligible.any():
                continue
            decoding = self._decodings[name]
            result = decoding.decode(
                head, encoded[eligible].float(), enc_lens[eligible]
            )
            errs, wds = self._batch_wer(
                [hyp[0] for hyp in result],
                tokens[eligible],
                lengths[eligible],
                decoding.tokenizer,
            )
            errors += errs
            words += wds
        return errors, words

    def _unpack_batch(self, batch):
        if len(batch) == 4:
            wavs, wav_lens, tokens, lengths = batch
            return wavs, wav_lens, {next(iter(self._decodings)): (tokens, lengths)}
        return batch

    def training_step(self, batch: Tuple[Tensor, ...], batch_idx: int) -> Tensor:
        wavs, wav_lens, labels = self._unpack_batch(batch)
        encoded, enc_lens = self._encode(wavs, wav_lens)
        loss = self._losses(encoded, enc_lens, labels)
        self.log("train/loss", loss, prog_bar=True, batch_size=wavs.size(0))
        if (
            self.global_step % self._log_every == 0
            and self.global_step != self._last_log_step
        ):
            self._last_log_step = self.global_step
            self.log("train/lr", self.trainer.optimizers[0].param_groups[0]["lr"])
            with torch.no_grad():
                errs, wds = self._errors(encoded.detach(), enc_lens, labels)
                self.log("train/wer", errs / max(wds, 1), batch_size=wavs.size(0))
        return loss

    def validation_step(self, batch: Tuple[Tensor, ...], batch_idx: int):
        wavs, wav_lens, labels = self._unpack_batch(batch)
        encoded, enc_lens = self._encode(wavs, wav_lens)
        loss = self._losses(encoded, enc_lens, labels)
        errs, wds = self._errors(encoded, enc_lens, labels)
        self._val_errors += errs
        self._val_words += wds
        for ms in self._val_streaming_modes:
            enc_s, len_s = self._encode(wavs, wav_lens, future_ms=ms)
            errs, wds = self._errors(enc_s, len_s, labels)
            total = self._val_mode_errors.setdefault(ms, [0, 0])
            total[0] += errs
            total[1] += wds
        self.log("val/loss", loss, sync_dist=True, batch_size=wavs.size(0))

    def on_validation_epoch_end(self):
        errs_t = torch.tensor(self._val_errors, device=self.device, dtype=torch.float64)
        wds_t = torch.tensor(self._val_words, device=self.device, dtype=torch.float64)
        if self.trainer.world_size > 1 and dist.is_initialized():
            dist.all_reduce(errs_t, op=dist.ReduceOp.SUM)
            dist.all_reduce(wds_t, op=dist.ReduceOp.SUM)
        self._val_errors = self._val_words = 0
        for ms in self._val_streaming_modes:
            e, w = self._val_mode_errors.pop(ms, [0, 0])
            mode_t = torch.tensor([e, w], device=self.device, dtype=torch.float64)
            if self.trainer.world_size > 1 and dist.is_initialized():
                dist.all_reduce(mode_t, op=dist.ReduceOp.SUM)
            if mode_t[1].item() > 0:
                mode_wer = (mode_t[0] / mode_t[1]).item()
                self.log(f"val/wer_s{ms}", mode_wer, sync_dist=False)
                if self.trainer.is_global_zero:
                    print(f"  [val] streaming {ms} ms: val/wer={mode_wer:.4f}")
        if wds_t.item() <= 0:
            return
        wer = (errs_t / wds_t).item()
        # All ranks must log val_wer so ModelCheckpoint sees monitor on every process.
        self.log("val/wer", wer, sync_dist=False)
        self.log("val_wer", wer, logger=False, sync_dist=False)
        if self.trainer.is_global_zero:
            print(
                f"  [val] step={self.global_step} epoch={self.current_epoch}  "
                f"val/loss={self.trainer.callback_metrics.get('val/loss', 0):.6f}  "
                f"val/wer={wer:.4f}"
            )

    def configure_optimizers(  # type: ignore[override]
        self,
    ) -> Tuple[List[torch.optim.Optimizer], List[Dict[str, Any]]]:
        # Include encoder params even if currently frozen for staged training, so
        # they are already in the optimizer when unfrozen mid-run
        params: List[Tensor] = []
        head_params: List[Tensor] = []
        all_params: List[Tensor] = []
        for name, p in self.named_parameters():
            if name.startswith("preprocessor."):
                continue
            if self._freeze_encoder_epochs == -1 and name.startswith("encoder."):
                continue
            all_params.append(p)
            (head_params if name.startswith(("head.", "heads.")) else params).append(p)
        groups: List[Dict[str, Any]] = [
            {"params": params, "lr": self._lr, "name": "backbone"},
            {
                "params": head_params,
                "lr": self._lr * self._head_lr_multiplier,
                "name": "head",
            },
        ]
        if self._head_lr_multiplier == 1.0:
            groups = [{"params": all_params, "lr": self._lr, "name": "all"}]
        for group in groups:
            count = sum(p.numel() for p in group["params"])
            print(
                f"Optimizer {group['name']}: {count} parameters, peak_lr={group['lr']}"
            )
        opt = torch.optim.AdamW(groups, lr=self._lr, weight_decay=self._wd)
        total = self.trainer.estimated_stepping_batches
        warmup = max(1, int(self._warmup_ratio * total))
        decay = max(1, total - warmup)
        print(f"  LR: {warmup} warmup + {decay} cosine = {total} steps")

        def lr_lambda(step):
            if step < warmup:
                return step / warmup
            return max(0.0, 0.5 * (1 + math.cos(math.pi * (step - warmup) / decay)))

        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return [opt], [{"scheduler": sch, "interval": "step"}]
