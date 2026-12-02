"""Game-grouped training and deterministic five-fold validation for GRC."""

import copy
import math
import os
import random
import statistics

import torch

from .residual_corrector import (GRCModel, _snapshot_assignment_tensor,
                    structured_loss)
from .correction_inputs import GRCSnapshot, ROLES


def _schema_from_games(*collections):
    schemas = {
        (tuple(snapshot.role_names), tuple(snapshot.relation_names))
        for games in collections for snapshots in games.values()
        for snapshot in snapshots
    }
    if len(schemas) != 1:
        raise ValueError("all GRC snapshots in a run must share one schema")
    return next(iter(schemas))


def _seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def _game_loss(model, snapshots, **forward_options):
    losses = []
    for snapshot in snapshots:
        output = model(snapshot, **forward_options)
        losses.append(structured_loss(output, snapshot))
    return torch.stack(losses).mean()


def _train_epoch(model, games, optimizer, forward_options, batch_size=16):
    if batch_size < 1:
        raise ValueError("GRC batch size must be positive")
    model.train()
    game_ids = sorted(games)
    for start in range(0, len(game_ids), batch_size):
        batch = game_ids[start:start + batch_size]
        optimizer.zero_grad()
        loss = torch.stack([
            _game_loss(model, games[game_id], **forward_options)
            for game_id in batch
        ]).mean()
        # A staged OSM batch may contain no semantic observations at all.
        # With the mechanical backbone frozen, such a batch has no trainable
        # path and should be skipped rather than treated as an error.
        if not loss.requires_grad:
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


def _validation_metrics(model, games, forward_options):
    losses, accuracies = [], []
    for game_id in sorted(games):
        snapshots = games[game_id]
        outputs = [model(snapshot, **forward_options)
                   for snapshot in snapshots]
        losses.append(torch.stack([
            structured_loss(output, snapshot)
            for output, snapshot in zip(outputs, snapshots)]).mean())
        final = snapshots[-1]
        if final.labels is None:
            raise ValueError("validation snapshot is missing labels")
        predicted = outputs[-1].map_assignment
        roles = final.role_names
        accuracies.append(sum(
            predicted[player] == roles[int(label)]
            for player, label in zip(final.player_ids, final.labels)
        ) / len(final.player_ids))
    return torch.stack(losses).mean().item(), sum(accuracies) / len(accuracies)


def train_grc(train_games, validation_games, *, seed=42, hidden_dim=32,
              n_layers=2, dropout=.1, smoothing=.05, epochs=100,
              patience=10, lr=1e-3, weight_decay=1e-4,
              checkpoint_path=None, forward_options=None,
              selection_metric="ria", batch_size=16):
    if not train_games or not validation_games:
        raise ValueError("GRC requires non-empty train and validation games")
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    if selection_metric not in ("loss", "ria"):
        raise ValueError("selection_metric must be 'loss' or 'ria'")
    _seed_everything(seed)
    role_names, relation_names = _schema_from_games(
        train_games, validation_games)
    model = GRCModel(hidden_dim, n_layers, dropout, smoothing,
                     role_names=role_names, relation_names=relation_names)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    best_state, best_loss, best_ria = None, float("inf"), -1.0
    best_epoch, stale = -1, 0
    forward_options = dict(forward_options or {})
    for epoch in range(epochs):
        _train_epoch(model, train_games, optimizer, forward_options,
                     batch_size=batch_size)
        model.eval()
        with torch.no_grad():
            validation, validation_ria = _validation_metrics(
                model, validation_games, forward_options)
        improved = (validation < best_loss - 1e-8
                    if selection_metric == "loss" else
                    (validation_ria > best_ria + 1e-8 or
                     (abs(validation_ria - best_ria) <= 1e-8
                      and validation < best_loss - 1e-8)))
        if improved:
            best_loss, best_ria = validation, validation_ria
            best_epoch, stale = epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    if checkpoint_path:
        directory = os.path.dirname(checkpoint_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save({"state_dict": best_state, "seed": seed,
                    "best_epoch": best_epoch, "validation_loss": best_loss,
                    "validation_ria": best_ria,
                    "selection_metric": selection_metric,
                    "config": {"hidden_dim": hidden_dim, "n_layers": n_layers,
                               "dropout": dropout, "smoothing": smoothing,
                               "role_names": role_names,
                               "relation_names": relation_names}},
                   checkpoint_path)
    return model, {"best_epoch": best_epoch, "validation_loss": best_loss,
                   "validation_ria": best_ria,
                   "selection_metric": selection_metric}


def train_staged_grc(train_games, validation_games, *, seed=42,
                     hidden_dim=32, n_layers=2, dropout=.1, smoothing=.05,
                     epochs=100, osm_epochs=None, patience=10, lr=1e-3,
                     weight_decay=1e-4, checkpoint_path=None,
                     forward_options=None, selection_metric="ria",
                     batch_size=16):
    """Fit mechanics first, then freeze them and learn only the OSM residual."""
    if forward_options:
        raise ValueError("staged OSM training manages its own forward options")
    model, mechanical = train_grc(
        train_games, validation_games, seed=seed, hidden_dim=hidden_dim,
        n_layers=n_layers, dropout=dropout, smoothing=smoothing,
        epochs=epochs, patience=patience, lr=lr,
        weight_decay=weight_decay, forward_options={"without_relations": True},
        selection_metric=selection_metric, batch_size=batch_size)

    osm_parameters = []
    for name, parameter in model.named_parameters():
        is_osm = name.startswith("osm_")
        parameter.requires_grad_(is_osm)
        if is_osm:
            osm_parameters.append(parameter)
    if not osm_parameters:
        raise RuntimeError("GRC model exposes no OSM residual parameters")
    optimizer = torch.optim.AdamW(osm_parameters, lr=lr,
                                  weight_decay=weight_decay)
    osm_epochs = epochs if osm_epochs is None else osm_epochs
    if osm_epochs < 1:
        raise ValueError("OSM residual epochs must be positive")

    model.eval()
    with torch.no_grad():
        initial_loss, initial_ria = _validation_metrics(model,
                                                        validation_games, {})
    best_state = copy.deepcopy(model.state_dict())
    best_loss, best_ria = initial_loss, initial_ria
    best_osm_epoch, stale = -1, 0
    for epoch in range(osm_epochs):
        _train_epoch(model, train_games, optimizer, {}, batch_size=batch_size)
        model.eval()
        with torch.no_grad():
            validation, validation_ria = _validation_metrics(
                model, validation_games, {})
        # Enabling a semantic residual is an optional intervention.  It must
        # strictly improve the selected validation objective over the frozen
        # no-OSM backbone; a tie plus a tiny loss change is not evidence that
        # the intervention helps and previously admitted negative transfer.
        clears_backbone = (
            validation < initial_loss - 1e-8
            if selection_metric == "loss"
            else validation_ria > initial_ria + 1e-8)
        improved = clears_backbone and (
            validation < best_loss - 1e-8
            if selection_metric == "loss" else
            (validation_ria > best_ria + 1e-8 or
             (abs(validation_ria - best_ria) <= 1e-8
              and validation < best_loss - 1e-8)))
        if improved:
            best_loss, best_ria = validation, validation_ria
            best_osm_epoch, stale = epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    for parameter in model.parameters():
        parameter.requires_grad_(True)

    diagnostics = {
        "best_epoch": max(0, best_osm_epoch),
        "validation_loss": best_loss,
        "validation_ria": best_ria,
        "selection_metric": selection_metric,
        "training": "mechanical_then_frozen_osm_residual",
        "mechanical_best_epoch": mechanical["best_epoch"],
        "mechanical_validation_loss": mechanical["validation_loss"],
        "mechanical_validation_ria": mechanical["validation_ria"],
        "osm_best_epoch": best_osm_epoch,
        "osm_initial_validation_loss": initial_loss,
        "osm_initial_validation_ria": initial_ria,
        "osm_update_accepted": best_osm_epoch >= 0,
    }
    if checkpoint_path:
        directory = os.path.dirname(checkpoint_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        role_names, relation_names = _schema_from_games(
            train_games, validation_games)
        torch.save({
            "state_dict": best_state, "seed": seed,
            "best_epoch": diagnostics["best_epoch"],
            "validation_loss": best_loss, "validation_ria": best_ria,
            "selection_metric": selection_metric,
            "training": diagnostics["training"],
            "config": {"hidden_dim": hidden_dim, "n_layers": n_layers,
                       "dropout": dropout, "smoothing": smoothing,
                       "role_names": role_names,
                       "relation_names": relation_names},
        }, checkpoint_path)
    return model, diagnostics


def fit_grc_fixed_epochs(games, *, epochs, seed=42, hidden_dim=32,
                         n_layers=2, dropout=.1, smoothing=.05, lr=1e-3,
                         weight_decay=1e-4, checkpoint_path=None,
                         forward_options=None, batch_size=16):
    """Refit a selected GRC configuration on every development game."""
    if not games:
        raise ValueError("GRC refit requires non-empty games")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    _seed_everything(seed)
    role_names, relation_names = _schema_from_games(games)
    model = GRCModel(hidden_dim, n_layers, dropout, smoothing,
                     role_names=role_names, relation_names=relation_names)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    forward_options = dict(forward_options or {})
    for _ in range(epochs):
        _train_epoch(model, games, optimizer, forward_options,
                     batch_size=batch_size)
    model.eval()
    if checkpoint_path:
        directory = os.path.dirname(checkpoint_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "seed": seed,
                    "best_epoch": epochs - 1, "validation_loss": None,
                    "validation_ria": None,
                    "selection_metric": "fixed_epochs",
                    "config": {"hidden_dim": hidden_dim,
                               "n_layers": n_layers,
                               "dropout": dropout,
                               "smoothing": smoothing,
                               "role_names": role_names,
                               "relation_names": relation_names}}, checkpoint_path)
    return model, {"epochs": epochs, "seed": seed,
                   "selection_metric": "fixed_epochs"}


def fit_staged_grc_fixed_epochs(
        games, *, mechanical_epochs, osm_epochs, seed=42, hidden_dim=32,
        n_layers=2, dropout=.1, smoothing=.05, lr=1e-3,
        weight_decay=1e-4, checkpoint_path=None, batch_size=16):
    """Refit the development-selected staged recipe on every game."""
    if not games:
        raise ValueError("staged GRC refit requires non-empty games")
    if mechanical_epochs < 1 or osm_epochs < 1:
        raise ValueError("staged refit epochs must be positive")
    _seed_everything(seed)
    role_names, relation_names = _schema_from_games(games)
    model = GRCModel(hidden_dim, n_layers, dropout, smoothing,
                     role_names=role_names, relation_names=relation_names)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    for _ in range(mechanical_epochs):
        _train_epoch(model, games, optimizer,
                     {"without_relations": True}, batch_size=batch_size)

    osm_parameters = []
    for name, parameter in model.named_parameters():
        is_osm = name.startswith("osm_")
        parameter.requires_grad_(is_osm)
        if is_osm:
            osm_parameters.append(parameter)
    if not osm_parameters:
        raise RuntimeError("GRC model exposes no OSM residual parameters")
    optimizer = torch.optim.AdamW(osm_parameters, lr=lr,
                                  weight_decay=weight_decay)
    for _ in range(osm_epochs):
        _train_epoch(model, games, optimizer, {}, batch_size=batch_size)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.eval()
    diagnostics = {
        "seed": seed,
        "training": "fixed_mechanics_then_frozen_osm_residual",
        "mechanical_epochs": mechanical_epochs,
        "osm_epochs": osm_epochs,
        "selection_metric": "development_selected_fixed_epochs",
    }
    if checkpoint_path:
        directory = os.path.dirname(checkpoint_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save({
            "state_dict": model.state_dict(), **diagnostics,
            "config": {"hidden_dim": hidden_dim, "n_layers": n_layers,
                       "dropout": dropout, "smoothing": smoothing,
                       "role_names": role_names,
                       "relation_names": relation_names},
        }, checkpoint_path)
    return model, diagnostics


def select_fixed_epoch(development_runs, *, strategy="median"):
    """Select the refit length using development-fold diagnostics only.

    ``best_epoch`` is zero-based in :func:`train_grc`, whereas this function
    returns the positive number of epochs expected by
    :func:`fit_grc_fixed_epochs`.  The median is deliberately used instead of
    the single best fold: it is robust to one unusually easy or difficult
    validation fold.  For an even number of runs, a fractional median is
    rounded up so the final refit is not shorter than the central diagnostic.

    No model output, ground-truth label, or diagnostic from the fixed test set
    is accepted by this selection step.
    """
    if strategy != "median":
        raise ValueError("fixed-epoch strategy must be 'median'")
    if not development_runs:
        raise ValueError("fixed-epoch selection requires development runs")
    observed = []
    for run in development_runs:
        best_epoch = run.get("best_epoch")
        if (isinstance(best_epoch, bool) or not isinstance(best_epoch, int)
                or best_epoch < 0):
            raise ValueError(
                "every development run must contain a non-negative best_epoch")
        observed.append(best_epoch + 1)
    selected = max(1, math.ceil(statistics.median(observed)))
    return selected, {
        "strategy": strategy,
        "selected_epochs": selected,
        "development_run_count": len(observed),
        "observed_best_epochs": observed,
        "observed_best_epoch_min": min(observed),
        "observed_best_epoch_max": max(observed),
    }


def select_staged_fixed_epochs(development_runs):
    """Select robust staged refit lengths from development diagnostics."""
    if not development_runs:
        raise ValueError("staged epoch selection requires development runs")
    mechanical, semantic = [], []
    for run in development_runs:
        m_epoch = run.get("mechanical_best_epoch")
        o_epoch = run.get("osm_best_epoch")
        if (isinstance(m_epoch, bool) or not isinstance(m_epoch, int)
                or m_epoch < 0 or isinstance(o_epoch, bool)
                or not isinstance(o_epoch, int)):
            raise ValueError("invalid staged development diagnostics")
        mechanical.append(m_epoch + 1)
        if o_epoch >= 0:
            semantic.append(o_epoch + 1)
    if not semantic:
        raise ValueError("no development fold accepted the OSM residual")
    selected = {
        "mechanical_epochs": max(1, math.ceil(statistics.median(mechanical))),
        "osm_epochs": max(1, math.ceil(statistics.median(semantic))),
    }
    return selected, {
        **selected,
        "strategy": "ceil_median_development_best_epochs",
        "mechanical_observed": mechanical,
        "osm_observed_accepted_only": semantic,
        "development_run_count": len(development_runs),
        "osm_accepted_run_count": len(semantic),
    }


def refit_grc_ensemble(games, *, epochs, seeds=(42, 43, 44),
                       checkpoint_dir=None, **fit_options):
    """Refit one GRC model per seed on *all* labelled development games.

    ``epochs`` must already have been selected from development-fold
    diagnostics (for example with :func:`select_fixed_epoch`).  This function
    has no validation or test-set argument, preventing fixed-test labels from
    influencing refitting or early stopping.
    """
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("refit seeds must be non-empty and unique")
    if "seed" in fit_options or "checkpoint_path" in fit_options:
        raise ValueError("seed and checkpoint_path are managed by the ensemble")
    runs = []
    training_ids = sorted(games)
    for seed in seeds:
        path = (os.path.join(checkpoint_dir, f"refit_seed_{seed}.pt")
                if checkpoint_dir else None)
        model, diagnostics = fit_grc_fixed_epochs(
            games, epochs=epochs, seed=seed, checkpoint_path=path,
            **fit_options)
        runs.append({"seed": seed, "model": model,
                     "train_games": training_ids, **diagnostics})
    return runs


def refit_staged_grc_ensemble(
        games, *, mechanical_epochs, osm_epochs, seeds=(42, 43, 44),
        checkpoint_dir=None, **fit_options):
    """Refit the staged OSM residual recipe once per frozen random seed."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("refit seeds must be non-empty and unique")
    if "seed" in fit_options or "checkpoint_path" in fit_options:
        raise ValueError("seed and checkpoint_path are managed by the ensemble")
    runs = []
    training_ids = sorted(games)
    for seed in seeds:
        path = (os.path.join(checkpoint_dir, f"refit_seed_{seed}.pt")
                if checkpoint_dir else None)
        model, diagnostics = fit_staged_grc_fixed_epochs(
            games, mechanical_epochs=mechanical_epochs,
            osm_epochs=osm_epochs, seed=seed, checkpoint_path=path,
            **fit_options)
        runs.append({"seed": seed, "model": model,
                     "train_games": training_ids, **diagnostics})
    return runs


def _decode_mean_probabilities(probabilities, snapshot):
    """Decode averaged marginals once under public quotas and constraints."""
    probabilities = torch.as_tensor(probabilities, dtype=torch.float32)
    roles = snapshot.role_names
    expected_shape = (len(snapshot.player_ids), len(roles))
    if probabilities.shape != expected_shape:
        raise ValueError(f"ensemble probabilities must have shape {expected_shape}")
    if (not torch.isfinite(probabilities).all()
            or (probabilities < 0).any()):
        raise ValueError("ensemble probabilities must be finite and non-negative")
    assignments = _snapshot_assignment_tensor(snapshot)
    allowed = torch.ones(len(assignments), dtype=torch.bool)
    player_index = {pid: index
                    for index, pid in enumerate(snapshot.player_ids)}
    for player, role in snapshot.confirmed_roles:
        if player not in player_index or role not in roles:
            raise ValueError("invalid public confirmed role")
        allowed &= assignments[:, player_index[player]] == roles.index(role)
    if not allowed.any():
        raise ValueError("public confirmed roles contradict role quotas")
    scores = probabilities.clamp_min(1e-15).log().unsqueeze(0).expand(
        len(assignments), -1, -1).gather(
            2, assignments.unsqueeze(-1)).squeeze(-1).sum(-1)
    scores = scores.masked_fill(~allowed, float("-inf"))
    best = assignments[scores.argmax()]
    return {pid: roles[int(role)]
            for pid, role in zip(snapshot.player_ids, best)}


def predict_grc_snapshot_ensemble(models, snapshot, *, forward_options=None):
    """Average model probabilities for one unlabelled fixed-test snapshot.

    Hard assignments from individual models are intentionally ignored.  The
    public-quota decoder runs exactly once after probability averaging.
    Requiring ``labels is None`` makes accidental test-label transfer across
    the model boundary fail loudly.
    """
    models = [row["model"] if isinstance(row, dict) else row for row in models]
    if not models:
        raise ValueError("ensemble inference requires at least one model")
    if snapshot.labels is not None:
        raise ValueError("fixed-test GRC snapshots must not contain labels")
    forward_options = dict(forward_options or {})
    outputs = []
    with torch.no_grad():
        for model in models:
            model.eval()
            output = model(snapshot, **forward_options)
            probabilities = output.role_probabilities.detach().cpu()
            expected_shape = (len(snapshot.player_ids), len(snapshot.role_names))
            if probabilities.shape != expected_shape:
                raise ValueError(
                    f"model probabilities must have shape {expected_shape}")
            if (not torch.isfinite(probabilities).all()
                    or (probabilities < 0).any()):
                raise ValueError(
                    "model probabilities must be finite and non-negative")
            outputs.append(probabilities)
    mean_probabilities = torch.stack(outputs).mean(0)
    return {
        "game_id": snapshot.game_id,
        "sequence_index": snapshot.sequence_index,
        "role_probabilities": mean_probabilities,
        "prediction": _decode_mean_probabilities(mean_probabilities, snapshot),
        "n_models": len(models),
        "aggregation": "mean_probabilities_then_quota_decode",
    }


def predict_grc_ensemble(models, test_games, *, forward_options=None):
    """Run a refitted ensemble over unlabelled snapshots grouped by game."""
    if not test_games:
        raise ValueError("fixed-test ensemble inference requires games")
    results = {}
    for game_id in sorted(test_games):
        snapshots = test_games[game_id]
        if not snapshots or any(snapshot.game_id != game_id
                                for snapshot in snapshots):
            raise ValueError(f"invalid fixed-test snapshots for {game_id}")
        results[game_id] = [predict_grc_snapshot_ensemble(
            models, snapshot, forward_options=forward_options)
            for snapshot in snapshots]
    return results


def load_grc_checkpoint(path):
    """Restore a trained GRC model and its training metadata."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload["config"]
    model = GRCModel(**config)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, {key: payload.get(key) for key in
                   ("seed", "best_epoch", "validation_loss",
                    "validation_ria", "selection_metric")}


def save_snapshot_cache(cache_dir, games):
    """Persist immutable per-game snapshots so GRC can train without DHI APIs."""
    os.makedirs(cache_dir, exist_ok=True)
    paths = {}
    for game_id, snapshots in games.items():
        if not snapshots or any(snapshot.game_id != game_id
                                for snapshot in snapshots):
            raise ValueError(f"invalid snapshot cache for {game_id}")
        path = os.path.join(cache_dir, f"{game_id}.pt")
        torch.save({"schema_version": 4,
                    "snapshots": [_snapshot_payload(s) for s in snapshots]}, path)
        paths[game_id] = path
    return paths


def load_snapshot_cache(cache_dir, game_ids=None):
    """Load a cache created by :func:`save_snapshot_cache`."""
    names = ([f"{game_id}.pt" for game_id in game_ids] if game_ids is not None
             else sorted(name for name in os.listdir(cache_dir)
                         if name.endswith(".pt")))
    games = {}
    for name in names:
        path = os.path.join(cache_dir, name)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("schema_version") not in (1, 2, 3, 4):
            raise ValueError(f"unsupported snapshot cache schema: {path}")
        snapshots = [_snapshot_from_payload(row)
                     for row in payload.get("snapshots", [])]
        game_id = name[:-3]
        if not snapshots or any(snapshot.game_id != game_id
                                for snapshot in snapshots):
            raise ValueError(f"invalid snapshot cache file: {path}")
        games[game_id] = snapshots
    return games


def _snapshot_payload(snapshot):
    return {field: getattr(snapshot, field) for field in (
        "game_id", "player_ids", "node_features", "edge_index", "edge_type",
        "edge_attr", "dhi_beliefs", "ess", "pool_size", "observation_count",
        "sequence_index", "role_counts", "labels", "round_number",
        "confirmed_roles", "role_names", "relation_names",
        "role_count_options")}


def _snapshot_from_payload(payload):
    required = set(GRCSnapshot.__dataclass_fields__)
    if "confirmed_roles" not in payload:
        payload = {**payload, "confirmed_roles": ()}
    if "role_names" not in payload:
        payload = {**payload, "role_names": ROLES}
    if "relation_names" not in payload:
        from .correction_inputs import BASE_RELATIONS
        payload = {**payload, "relation_names": BASE_RELATIONS}
    if "role_count_options" not in payload:
        payload = {**payload, "role_count_options": (payload["role_counts"],)}
    if set(payload) != required:
        raise ValueError("invalid GRC snapshot cache payload")
    return GRCSnapshot(**payload)


def cross_validate_grc(games, *, folds=5, seeds=(42, 43, 44),
                       checkpoint_dir=None, fold_game_ids=None,
                       staged_osm=False,
                       **train_options):
    if folds < 3 or len(games) < folds:
        raise ValueError("GRC cross-validation requires at least three folds")
    if fold_game_ids is None:
        buckets = _balanced_folds(games, folds)
    else:
        buckets = [list(bucket) for bucket in fold_game_ids]
        flattened = [gid for bucket in buckets for gid in bucket]
        if len(buckets) != folds or sorted(flattened) != sorted(games):
            raise ValueError("fold manifest must cover every game exactly once")
    runs = []
    trainer = train_staged_grc if staged_osm else train_grc
    for fold in range(folds):
        test_ids = buckets[fold]
        validation_ids = buckets[(fold + 1) % folds]
        train_ids = [gid for i, bucket in enumerate(buckets)
                     if i not in (fold, (fold + 1) % folds) for gid in bucket]
        for seed in seeds:
            path = (os.path.join(checkpoint_dir, f"fold_{fold}_seed_{seed}.pt")
                    if checkpoint_dir else None)
            model, diagnostics = trainer(
                {gid: games[gid] for gid in train_ids},
                {gid: games[gid] for gid in validation_ids}, seed=seed,
                checkpoint_path=path, **train_options)
            runs.append({"fold": fold, "seed": seed, "model": model,
                         "train_games": train_ids,
                         "validation_games": validation_ids,
                         "test_games": test_ids, **diagnostics})
    return runs


def cross_validate_fixed_staged_grc(games, *, fold_game_ids,
                                    mechanical_epochs, osm_epochs,
                                    seeds=(42, 43, 44), checkpoint_dir=None,
                                    **train_options):
    """Fit the development-frozen staged recipe out of fold.

    Unlike :func:`cross_validate_grc` this holds out no validation fold: the
    epoch counts are already fixed on the development game, so every non-test
    fold is training data and nothing about the test fold can influence the
    recipe.  ``best_epoch`` is reported zero-based for consumers that expect
    the early-stopping diagnostic.
    """
    buckets = [list(bucket) for bucket in fold_game_ids]
    flattened = [game_id for bucket in buckets for game_id in bucket]
    if len(buckets) < 2 or sorted(flattened) != sorted(games):
        raise ValueError("fold manifest must cover every game exactly once")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("staged cross-validation requires distinct seeds")
    runs = []
    for fold, test_ids in enumerate(buckets):
        train_ids = [game_id for index, bucket in enumerate(buckets)
                     if index != fold for game_id in bucket]
        for seed in seeds:
            path = (os.path.join(checkpoint_dir, f"fold_{fold}_seed_{seed}.pt")
                    if checkpoint_dir else None)
            model, diagnostics = fit_staged_grc_fixed_epochs(
                {game_id: games[game_id] for game_id in train_ids},
                mechanical_epochs=mechanical_epochs, osm_epochs=osm_epochs,
                seed=seed, checkpoint_path=path, **train_options)
            runs.append({"fold": fold, "model": model,
                         "train_games": train_ids, "test_games": test_ids,
                         "best_epoch": mechanical_epochs + osm_epochs - 1,
                         **diagnostics})
    return runs


def train_development_ensemble(games, validation_folds, *,
                               seeds=(42, 43, 44), checkpoint_dir=None,
                               **train_options):
    """Train one model family per validation fold, using every other game."""
    flattened = [game_id for fold in validation_folds for game_id in fold]
    if len(validation_folds) < 2 or sorted(flattened) != sorted(games):
        raise ValueError("validation folds must cover every game exactly once")
    runs = []
    for fold, validation_ids in enumerate(validation_folds):
        train_ids = [game_id for index, rows in enumerate(validation_folds)
                     if index != fold for game_id in rows]
        for seed in seeds:
            path = (os.path.join(
                checkpoint_dir, f"validation_fold_{fold}_seed_{seed}.pt")
                    if checkpoint_dir else None)
            model, diagnostics = train_grc(
                {game_id: games[game_id] for game_id in train_ids},
                {game_id: games[game_id] for game_id in validation_ids},
                seed=seed, checkpoint_path=path, **train_options)
            runs.append({"validation_fold": fold, "seed": seed,
                         "model": model, "train_games": train_ids,
                         "validation_games": list(validation_ids),
                         **diagnostics})
    return runs


def _balanced_folds(games, folds):
    """Deterministically balance folds by snapshot count and round depth."""
    buckets = [[] for _ in range(folds)]
    loads = [0] * folds
    ordered = sorted(
        games,
        key=lambda gid: (-len(games[gid]),
                         -max(s.round_number for s in games[gid]), gid))
    for game_id in ordered:
        index = min(range(folds), key=lambda i: (loads[i], len(buckets[i]), i))
        buckets[index].append(game_id)
        loads[index] += len(games[game_id])
    return [sorted(bucket) for bucket in buckets]
