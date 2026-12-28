"""Detect and repair cells with a masked column reconstruction model."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

NAME = "Picket"
D_MODEL = 48
N_LAYERS = 2
EPOCHS = 30
LEARNING_RATE = 5e-3
MAX_CARDINALITY = 200      # Maximum categorical vocabulary size.
DETECTION_TAU = 8.0        # flag a cell when its loss exceeds tau times the median positive loss of the column
NUMERIC_SHARE = 0.9


def _is_numeric(series: pd.Series) -> bool:
    """A column is numeric when at least ``NUMERIC_SHARE`` of its non-empty cells parse."""
    text = series.astype(str)
    nonempty = text[text.str.strip() != ""]
    if len(nonempty) == 0:
        return False
    return bool(pd.to_numeric(nonempty, errors="coerce").notna().mean() >= NUMERIC_SHARE)


class ColumnEncoder(nn.Module):
    """Embed one column's value: a small MLP for numeric, a table for categorical."""

    def __init__(self, numeric: bool, vocabulary: int, d_model: int) -> None:
        super().__init__()
        self.numeric = numeric
        if numeric:
            self.projection = nn.Sequential(nn.Linear(2, d_model), nn.ReLU(),
                                            nn.Linear(d_model, d_model))
        else:
            self.embedding = nn.Embedding(vocabulary + 1, d_model)   # index 0 is the unknown bucket

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """Embed a column: (n, 2) standardized value and missing flag, or (n,) codes."""
        return self.projection(codes) if self.numeric else self.embedding(codes)


class PicketScorer(nn.Module):
    """Masked-reconstruction model over all columns of one table."""

    def __init__(self, column_meta: list[dict], d_model: int = D_MODEL,
                 n_layers: int = N_LAYERS) -> None:
        super().__init__()
        self.column_meta = column_meta
        self.d_model = d_model
        self.encoders = nn.ModuleList(
            [ColumnEncoder(m["numeric"], m["vocabulary"], d_model) for m in column_meta])
        trunk: list[nn.Module] = []
        for _ in range(n_layers):
            trunk += [nn.Linear(d_model, d_model), nn.ReLU()]
        self.trunk = nn.Sequential(*trunk)
        self.heads = nn.ModuleList([nn.Linear(d_model, 1 if m["numeric"] else m["vocabulary"] + 1)
                                    for m in column_meta])

    def forward(self, column: int, codes: list[torch.Tensor]) -> torch.Tensor:
        """Reconstruct one column from the summed embeddings of all the others."""
        device = self.heads[column].weight.device
        context = torch.zeros((codes[column].shape[0], self.d_model), device=device)
        for other in range(len(self.column_meta)):
            if other != column:
                context = context + self.encoders[other](codes[other])
        return self.heads[column](self.trunk(context))


def prepare_table(df: pd.DataFrame) -> tuple[list[dict], list[torch.Tensor], list, list]:
    """Encode every column into model inputs plus the statistics needed to decode."""
    column_meta: list[dict] = []
    codes: list[torch.Tensor] = []
    numeric_stats: list = []
    vocabularies: list = []
    for col in df.columns:
        text = df[col].astype(str)
        if _is_numeric(text):
            values = pd.to_numeric(text, errors="coerce").to_numpy(dtype=float)
            missing = np.isnan(values)
            mean = float(np.nanmean(values)) if (~missing).any() else 0.0
            deviation = float(np.nanstd(values)) if (~missing).any() else 1.0
            deviation = deviation if deviation > 1e-6 else 1.0
            standardized = np.where(missing, 0.0, (values - mean) / deviation)
            column_meta.append({"numeric": True, "vocabulary": 0})
            codes.append(torch.tensor(np.stack([standardized, missing.astype(float)], axis=1),
                                      dtype=torch.float32))
            numeric_stats.append({"mean": mean, "deviation": deviation})
            vocabularies.append(None)
        else:
            unique = pd.Index(text.unique())
            keep = (text.value_counts().index[:MAX_CARDINALITY]
                    if len(unique) > MAX_CARDINALITY else unique)
            mapping = {value: i + 1 for i, value in enumerate(keep)}
            column_meta.append({"numeric": False, "vocabulary": len(mapping)})
            codes.append(torch.tensor(text.map(lambda v: mapping.get(v, 0)).to_numpy(dtype=np.int64),
                                      dtype=torch.long))
            numeric_stats.append(None)
            vocabularies.append({i: value for value, i in mapping.items()})
    return column_meta, codes, numeric_stats, vocabularies


def _format_number(value: float) -> str:
    """Render a reconstructed numeric value the way the tables store numbers."""
    if value != value:
        return ""
    return str(int(round(value))) if abs(value - round(value)) < 1e-9 else f"{value:.4g}"


def train_and_score(df: pd.DataFrame, seed: int = 0,
                    epochs: int = EPOCHS) -> tuple[np.ndarray, pd.DataFrame]:
    """Train the masked-reconstruction model and return (per-cell score, reconstruction)."""
    torch.manual_seed(seed)
    column_meta, codes, numeric_stats, vocabularies = prepare_table(df)
    model = PicketScorer(column_meta)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    squared = nn.MSELoss(reduction="none")
    cross_entropy = nn.CrossEntropyLoss(reduction="none")

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        total = torch.zeros((), dtype=torch.float32)
        for column, meta in enumerate(column_meta):
            logits = model(column, codes)
            if meta["numeric"]:
                total = total + squared(logits, codes[column][:, 0:1]).mean()
            elif meta["vocabulary"] > 0:
                total = total + cross_entropy(logits, codes[column]).mean()
        total.backward()
        optimizer.step()

    model.eval()
    score = np.zeros(df.shape, dtype=float)
    reconstruction = df.to_numpy(dtype=object).copy()
    with torch.no_grad():
        for column, meta in enumerate(column_meta):
            logits = model(column, codes)
            if meta["numeric"]:
                per_cell = squared(logits, codes[column][:, 0:1]).squeeze(-1).numpy()
                stats = numeric_stats[column]
                predicted = logits.squeeze(-1).numpy() * stats["deviation"] + stats["mean"]
                reconstruction[:, column] = [_format_number(v) for v in predicted]
            elif meta["vocabulary"] > 0:
                per_cell = cross_entropy(logits, codes[column]).numpy()
                inverse = vocabularies[column]
                predicted_codes = logits.argmax(dim=-1).numpy()
                reconstruction[:, column] = [inverse.get(int(c), str(df.iat[i, column]))
                                             for i, c in enumerate(predicted_codes)]
            else:
                continue
            median = float(np.median(per_cell[per_cell > 0])) if (per_cell > 0).any() else 1.0
            score[:, column] = per_cell / max(median, 1e-9)
    return score, pd.DataFrame(reconstruction, columns=df.columns)


def picket(dirty: pd.DataFrame, seed: int = 0, tau: float = DETECTION_TAU
           ) -> tuple[pd.DataFrame, np.ndarray]:
    """Replace cells whose reconstruction scores exceed the threshold."""
    score, reconstruction = train_and_score(dirty, seed)
    flagged = score > tau
    values = dirty.to_numpy(dtype=object).copy()
    values[flagged] = reconstruction.to_numpy(dtype=object)[flagged]
    return pd.DataFrame(values, columns=dirty.columns), flagged
