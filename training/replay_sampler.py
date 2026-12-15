"""Ratio-preserving interleaved sampler and replay split diagnostics."""

import random
from torch.utils.data import Sampler


class InterleavedReplaySampler(Sampler):
    """Epoch-level deterministic sampler that interleaves Indic and English indices.

    Each epoch visits every example in the dataset once without duplication or
    omission, while keeping the cumulative English fraction tightly matched to
    the dataset's calibrated replay ratio across every training window.
    """

    def __init__(self, domains, seed=42):
        self.domains = list(domains)
        self.seed = int(seed)
        self._iteration = 0
        self.indic_indices = [i for i, d in enumerate(self.domains) if d != "english"]
        self.english_indices = [i for i, d in enumerate(self.domains) if d == "english"]

    def __len__(self):
        return len(self.domains)

    def __iter__(self):
        rng = random.Random(self.seed + self._iteration)
        self._iteration += 1

        indic = list(self.indic_indices)
        english = list(self.english_indices)
        rng.shuffle(indic)
        rng.shuffle(english)

        if not english or not indic:
            combined = indic + english
            rng.shuffle(combined)
            return iter(combined)

        # Bresenham error-accumulation interleaving distributes English samples evenly
        # across the entire epoch so partial epochs and step windows keep the target ratio.
        total = len(indic) + len(english)
        en_total = len(english)
        acc = 0
        en_pos = 0
        in_pos = 0
        ordered = []

        for _ in range(total):
            acc += en_total
            if acc >= total and en_pos < len(english):
                ordered.append(english[en_pos])
                en_pos += 1
                acc -= total
            elif in_pos < len(indic):
                ordered.append(indic[in_pos])
                in_pos += 1
            elif en_pos < len(english):
                ordered.append(english[en_pos])
                en_pos += 1

        return iter(ordered)


def summarize_replay_split(dataset):
    """Extract domain and supervised-token statistics if replay metadata exists."""
    cols = set(dataset.column_names)
    if "domain" not in cols:
        return None

    domains = list(dataset["domain"])
    en_count = sum(1 for d in domains if d == "english")
    indic_count = len(domains) - en_count
    sup_tokens = list(dataset["supervised_tokens"]) if "supervised_tokens" in cols else None

    summary = {
        "domains": domains,
        "indic_samples": indic_count,
        "english_samples": en_count,
        "total_samples": len(domains),
        "sample_ratio": en_count / len(domains) if domains else 0.0,
    }
    if sup_tokens is not None:
        en_sup = sum(t for d, t in zip(domains, sup_tokens) if d == "english")
        in_sup = sum(t for d, t in zip(domains, sup_tokens) if d != "english")
        tot_sup = en_sup + in_sup
        summary.update({
            "indic_supervised_tokens": int(in_sup),
            "english_supervised_tokens": int(en_sup),
            "total_supervised_tokens": int(tot_sup),
            "supervised_token_ratio": en_sup / tot_sup if tot_sup else 0.0,
        })
    return summary
