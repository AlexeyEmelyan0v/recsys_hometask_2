import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize


def _sample_pairs(mask, limit, rng):
    positions = np.flatnonzero(mask)
    if len(positions) > limit:
        positions = rng.choice(positions, size=limit, replace=False)
    return np.unravel_index(positions, mask.shape)


def _sparse_cosines(vectors, left, right, block_size=8192):
    result = np.empty(len(left), dtype=np.float32)
    for start in range(0, len(left), block_size):
        stop = min(start + block_size, len(left))
        product = vectors[left[start:stop]].multiply(vectors[right[start:stop]])
        result[start:stop] = np.asarray(product.sum(axis=1)).ravel()
    return result


def _label_similarities(body_vectors, body_embeddings, left, right):
    lexical = _sparse_cosines(body_vectors, left, right)
    semantic = np.einsum("ij,ij->i", body_embeddings[left], body_embeddings[right])
    return lexical, semantic


def _pair_features(title_vectors, popularity, graph_scores, left, right):
    title_similarity = _sparse_cosines(title_vectors, left, right)
    return np.column_stack((graph_scores, title_similarity, popularity[right]))


def fit_relevance_filter(
    titles,
    bodies,
    popularity,
    neighbors,
    graph_scores,
    *,
    seed,
    train_pair_limit=160_000,
    audit_pair_limit=40_000,
    keep_fraction=0.5,
    label_quantile=0.85,
):
    rng = np.random.default_rng(seed)
    title_vectors = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), max_features=60_000, dtype=np.float32
    ).fit_transform(titles)
    body_vectors = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=45_000, dtype=np.float32
    ).fit_transform(bodies)
    components = min(64, min(body_vectors.shape) - 1)
    if components <= 0:
        raise ValueError("Недостаточно текстов для расчёта эмбеддингов.")
    encoder = TruncatedSVD(n_components=components, n_iter=5, random_state=seed)
    body_embeddings = normalize(encoder.fit_transform(body_vectors))
    log_popularity = np.log1p(np.asarray(popularity, dtype=np.float32))

    audit_item = np.zeros(len(titles), dtype=bool)
    audit_item[rng.permutation(len(titles))[:len(titles) // 5]] = True
    has_text = body_vectors.getnnz(axis=1) > 0
    labelable = has_text[:, None] & has_text[neighbors]
    fit_left, fit_column = _sample_pairs(
        labelable & ~audit_item[:, None] & ~audit_item[neighbors], train_pair_limit, rng
    )
    audit_left, audit_column = _sample_pairs(
        labelable & audit_item[:, None] & audit_item[neighbors], audit_pair_limit, rng
    )
    if len(fit_left) == 0 or len(audit_left) == 0:
        raise ValueError("Недостаточно пар с текстом для обучения и проверки релевантности.")

    fit_right = neighbors[fit_left, fit_column]
    fit_lexical, fit_semantic = _label_similarities(body_vectors, body_embeddings, fit_left, fit_right)
    lexical_floor = max(0.05, np.quantile(fit_lexical, label_quantile))
    semantic_floor = max(0.15, np.quantile(fit_semantic, label_quantile))
    fit_labels = (fit_lexical >= lexical_floor) & (fit_semantic >= semantic_floor)
    if not fit_labels.any() or fit_labels.all():
        raise ValueError("Для обучения релевантности нужны пары обоих классов.")

    model = LogisticRegression(class_weight="balanced", max_iter=300, random_state=seed)
    fit_features = _pair_features(
        title_vectors, log_popularity, graph_scores[fit_left, fit_column], fit_left, fit_right
    )
    model.fit(fit_features, fit_labels)
    fit_scores = model.predict_proba(fit_features)[:, 1]
    threshold = float(np.quantile(fit_scores, 1 - keep_fraction))

    scores = np.empty(neighbors.shape, dtype=np.float32)
    for start in range(0, len(neighbors), 256):
        stop = min(start + 256, len(neighbors))
        left = np.repeat(np.arange(start, stop), neighbors.shape[1])
        right = neighbors[start:stop].ravel()
        features = _pair_features(title_vectors, log_popularity, graph_scores[start:stop].ravel(), left, right)
        scores[start:stop] = model.predict_proba(features)[:, 1].reshape(stop - start, neighbors.shape[1])

    keep = scores >= threshold
    audit_right = neighbors[audit_left, audit_column]
    audit_lexical, audit_semantic = _label_similarities(
        body_vectors, body_embeddings, audit_left, audit_right
    )
    audit_labels = (audit_lexical >= lexical_floor) & (audit_semantic >= semantic_floor)
    audit_keep = keep[audit_left, audit_column]

    audit = {
        "train_pairs": len(fit_labels),
        "audit_pairs": len(audit_labels),
        "audit_pairs_kept": int(audit_keep.sum()),
        "related_before": float(audit_labels.mean()),
        "related_after": float(audit_labels[audit_keep].mean()) if audit_keep.any() else None,
        "lexical_floor": float(lexical_floor),
        "semantic_floor": float(semantic_floor),
        "threshold": threshold,
    }
    return scores, keep, audit
