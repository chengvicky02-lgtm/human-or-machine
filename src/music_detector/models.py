"""MFCC controls, a compact CNN and AST linear/partial transfer."""
import os
from pathlib import Path
import random
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .metrics import aggregate, threshold_for

AST_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_REV = "f826b80d28226b62986cc218e5cec390b1096902"
META_NUM = ["original_sample_rate", "duration", "original_channels", "container_bitrate"]
META_CAT = ["audio_format"]


def device_for(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        # A build can see CUDA while lacking a kernel for this GPU.
        try:
            torch.ones(2, device="cuda").sum().item()
            return torch.device("cuda")
        except RuntimeError as exc:
            print(f"CUDA kernel failed, using CPU: {exc}", flush=True)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def initialize(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True, warn_only=True)


class MelCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for inside, outside in [(1, 16), (16, 32), (32, 64), (64, 96)]:
            layers.extend([nn.Conv2d(inside, outside, 3, padding=1, bias=False),
                           nn.BatchNorm2d(outside), nn.GELU(), nn.MaxPool2d(2)])
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(.25), nn.Linear(96, 1))

    def forward(self, mel):
        features = self.encoder((mel[:, None] + 40.) / 30.)
        return self.head(features).flatten()


def ast_source(path):
    return str(path) if path and Path(path, "model.safetensors").exists() else AST_ID


def ast_args(path):
    source = ast_source(path)
    return source, {} if source != AST_ID else {"revision": AST_REV}


def ast_extractor(path):
    from transformers import ASTFeatureExtractor
    source, options = ast_args(path)
    return ASTFeatureExtractor.from_pretrained(source, **options)


class ASTDetector(nn.Module):
    def __init__(self, path, unfreeze=0):
        super().__init__()
        from transformers import ASTModel
        source, options = ast_args(path)
        self.encoder = ASTModel.from_pretrained(
            source, attn_implementation="sdpa", use_safetensors=True, **options
        )
        self.encoder.requires_grad_(False)
        if unfreeze:
            for block in self.encoder.encoder.layer[-unfreeze:]:
                block.requires_grad_(True)
            self.encoder.layernorm.requires_grad_(True)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)

    def embed(self, inputs):
        return self.encoder(inputs).pooler_output

    def forward(self, inputs):
        return self.head(self.embed(inputs)).flatten()


def input_ast(cache, path, workers):
    from concurrent.futures import ThreadPoolExecutor
    from numpy.lib.format import open_memmap
    target = cache["folder"] / f"ast_inputs_{AST_REV[:8]}.npy"
    if target.exists():
        cache["ast_input"] = np.load(target, mmap_mode="r")
        return
    extractor = ast_extractor(path)
    audio = cache["ast_audio"]
    temp = target.with_suffix(".part")
    result = open_memmap(temp, mode="w+", dtype=np.float16,
                         shape=(len(audio), extractor.max_length, extractor.num_mel_bins))
    started = perf_counter()

    def transform(wave):
        return extractor(np.asarray(wave), sampling_rate=extractor.sampling_rate,
                         return_tensors="np")["input_values"][0]

    with ThreadPoolExecutor(workers) as pool:
        for index, values in enumerate(pool.map(transform, audio)):
            result[index] = values
    result.flush()
    del result
    temp.replace(target)
    cache["ast_input"] = np.load(target, mmap_mode="r")
    print(f"AST preprocessor: {len(audio)} clips in {perf_counter() - started:.1f}s", flush=True)


class ArrayDataset(Dataset):
    def __init__(self, array, indices, labels=None, weights=None):
        self.array, self.indices = array, np.asarray(indices)
        self.labels, self.weights = labels, weights

    def __getitem__(self, position):
        index = self.indices[position]
        sample = torch.from_numpy(np.array(self.array[index], dtype=np.float32, copy=True))
        if self.labels is None:
            return sample
        return sample, np.float32(self.labels[position]), np.float32(self.weights[position])

    def __len__(self):
        return len(self.indices)


def autocast(device):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def raw_predict(net, array, device, batch, embed=False):
    net.eval()
    loader = DataLoader(ArrayDataset(array, np.arange(len(array))), batch_size=batch,
                        pin_memory=device.type == "cuda")
    with torch.inference_mode(), autocast(device):
        output = []
        for x in loader:
            x = x.to(device, non_blocking=True)
            value = net.embed(x) if embed else torch.sigmoid(net(x))
            output.append(value.float().cpu().numpy())
    return np.concatenate(output)


def cached_embeddings(cache, path, device, cfg):
    target = cache["folder"] / f"embeddings_{AST_REV[:8]}_{device.type}.npy"
    if target.exists():
        cache["embedding"] = np.load(target, mmap_mode="r")
        return
    input_ast(cache, path, cfg["workers"])
    started = perf_counter()
    net = ASTDetector(path).to(device)
    embedding = raw_predict(net, cache["ast_input"], device, max(1, cfg["ast_batch"] * 2), embed=True)
    temp = target.with_suffix(".part")
    with temp.open("wb") as handle:
        np.save(handle, embedding)
    temp.replace(target)
    cache["embedding"] = embedding
    print(f"Frozen AST: {len(embedding)} embeddings in {perf_counter() - started:.1f}s", flush=True)


def join_labels(cache, frame):
    return cache["index"].merge(frame, on=["sample_id", "track_id"], how="left", validate="many_to_one")


def matrix(model, cache, rows):
    if model == "metadata":
        return rows[META_NUM + META_CAT]
    return cache[{"mfcc": "mfcc", "frozen_ast": "embedding", "cnn": "mel",
                  "tuned_ast": "ast_input"}[model]]


def training_weights(rows):
    per_track = rows.groupby("track_id")["label"].transform("size")
    label_counts = rows.drop_duplicates("track_id").label.value_counts()
    weight = 1. / (per_track * rows.label.map(label_counts))
    return (weight / weight.mean()).to_numpy()


def fit_classical(model, x, rows, train, valid, cfg):
    best = None
    train_rows = rows.iloc[train]
    weights = training_weights(train_rows)
    for c in [.01, .1, 1., 10.]:
        scale = StandardScaler()
        if model == "metadata":
            scale = ColumnTransformer([("num", scale, META_NUM),
                                       ("cat", OneHotEncoder(handle_unknown="ignore"), META_CAT)])
        pipe = make_pipeline(scale, LogisticRegression(C=c,
                                                      max_iter=1000, random_state=cfg["seed"]))
        x_train = x.iloc[train] if model == "metadata" else x[train]
        x_valid = x.iloc[valid] if model == "metadata" else x[valid]
        pipe.fit(x_train, train_rows.label, logisticregression__sample_weight=weights)
        score = pipe.predict_proba(x_valid)[:, 1]
        tracks = aggregate(rows.iloc[valid].assign(score=score))
        ap = average_precision_score(tracks.label, tracks.score)
        if best is None or ap > best[0]:
            best = ap, c, pipe, tracks
    ap, c, pipe, tracks = best
    return pipe, threshold_for(tracks), [], {"selected_c": c, "validation_ap": ap,
                                            "trainable_parameters": int(pipe[-1].coef_.size + 1)}


def best_state(net):
    include = {name for name, param in net.named_parameters() if param.requires_grad}
    if isinstance(net, MelCNN):
        return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if k in include}


def fit_net(model, x, rows, train, valid, cfg, device, ast_path, augmented=None):
    initialize(cfg["seed"])
    ast = model == "tuned_ast"
    net = (ASTDetector(ast_path, cfg["ast_unfreeze"]) if ast else MelCNN()).to(device)
    parameters = [p for p in net.parameters() if p.requires_grad]
    lr = 1e-5 if ast else 8e-4
    opt = torch.optim.AdamW(parameters, lr=lr, weight_decay=.01)
    epochs = cfg["ast_epochs"] if ast else cfg["epochs"]
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info()
        ast_batch = min(cfg["ast_batch"], 2 if free < 4 * 1024**3 else cfg["ast_batch"])
    else:
        ast_batch = 1
    batch = ast_batch if ast else (cfg["train_batch"] if device.type != "cpu" else min(16, cfg["train_batch"]))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr / 10)
    train_rows = rows.iloc[train]
    labels = train_rows.label.to_numpy()
    weight = training_weights(train_rows)
    generator = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(ArrayDataset(x if augmented is None else augmented, train, labels, weight),
                        batch_size=batch, shuffle=True, generator=generator, pin_memory=device.type == "cuda")
    target = rows.iloc[valid]
    objective = nn.BCEWithLogitsLoss(reduction="none")
    history, best, stale = [], None, 0
    started = perf_counter()
    for epoch in range(epochs):
        net.train()
        loss_sum, n = 0., 0
        for values, y, w in loader:
            values, y, w = (t.to(device, non_blocking=True) for t in (values, y, w))
            opt.zero_grad(set_to_none=True)
            with autocast(device):
                loss = (objective(net(values), y) * w).mean()
            if not loss.isfinite().item():
                raise RuntimeError(f"{model} produced a non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            opt.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        score = raw_predict(net, x[valid], device, batch=batch)
        tracks = aggregate(target.assign(score=score))
        ap = average_precision_score(tracks.label, tracks.score)
        y = target.label.to_numpy()
        p = np.clip(score.astype(np.float64), 1e-7, 1 - 1e-7)
        val_loss = float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))
        history.append(dict(epoch=epoch + 1, train_loss=loss_sum/n, validation_loss=val_loss,
                            validation_ap=ap, learning_rate=opt.param_groups[0]["lr"],
                            wall_seconds=perf_counter() - started))
        print(f"{model} epoch {epoch+1}/{epochs}: train={loss_sum/n:.4f} val AP={ap:.4f}", flush=True)
        schedule.step()
        if best is None or ap > best[0] or (ap == best[0] and val_loss < best[1]):
            best = ap, val_loss, best_state(net), tracks, epoch + 1
            stale = 0
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    ap, loss, state, tracks, epoch = best
    net.load_state_dict(state, strict=not ast)
    return net, threshold_for(tracks), history, {
        "validation_ap": ap, "validation_loss": loss, "selected_epoch": epoch,
        "trainable_parameters": sum(p.numel() for p in parameters), "batch_size": batch,
        "ast_unfreeze": cfg["ast_unfreeze"] if ast else 0,
        "trainable_parameter_names": [name for name, p in net.named_parameters() if p.requires_grad],
    }


def fit(model, cache, rows, train, valid, cfg, device, ast_path, augmented=None):
    if set(rows.iloc[train].label) != {0, 1} or set(rows.iloc[valid].label) != {0, 1}:
        raise ValueError("Train and validation must both cover both labels")
    overlap = set(rows.iloc[train].group_id) & set(rows.iloc[valid].group_id)
    if overlap:
        raise ValueError(f"{len(overlap)} source groups overlap train and validation")
    x = matrix(model, cache, rows)
    if model in {"cnn", "tuned_ast"}:
        return fit_net(model, x, rows, train, valid, cfg, device, ast_path, augmented)
    return fit_classical(model, x, rows, train, valid, cfg)


def predict(model, estimator, cache, rows, idx, device, cfg):
    x = matrix(model, cache, rows)
    if model in {"cnn", "tuned_ast"}:
        return raw_predict(estimator, x[idx], device, batch=cfg["ast_batch"] if model == "tuned_ast" else 64)
    x = x.iloc[idx] if model == "metadata" else x[idx]
    return estimator.predict_proba(x)[:, 1]


def save_model(model, estimator, checkpoint):
    checkpoint.mkdir(parents=True, exist_ok=True)
    if model in {"cnn", "tuned_ast"}:
        path = checkpoint / f"{model}.pt"
        torch.save(best_state(estimator), path)
    else:
        path = checkpoint / f"{model}.joblib"
        joblib.dump(estimator, path)
    return path.name


def load_model(model, checkpoint, device, ast_path):
    if model in {"cnn", "tuned_ast"}:
        net = MelCNN() if model == "cnn" else ASTDetector(ast_path)
        state = torch.load(checkpoint / f"{model}.pt", map_location="cpu", weights_only=True)
        if model == "tuned_ast":
            if not state or not any(key.startswith("encoder.encoder.layer.") for key in state):
                raise ValueError("Tuned AST checkpoint lacks trained encoder parameters")
        net.load_state_dict(state, strict=model == "cnn")
        return net.to(device).eval()
    return joblib.load(checkpoint / f"{model}.joblib")
