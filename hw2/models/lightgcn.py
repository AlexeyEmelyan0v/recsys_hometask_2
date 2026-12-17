import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.special import expit


def _propagate(adjacency, initial, layers):
    layer = initial
    total = initial.copy()
    for _ in range(layers):
        layer = adjacency @ layer
        total += layer
    return total / (layers + 1)


def fit_lightgcn(
    positives_by_user,
    item_count,
    *,
    seed,
    dimensions=32,
    layers=2,
    epochs=12,
    batch_size=8192,
    learning_rate=0.025,
    regularization=1e-5,
):
    rng = np.random.default_rng(seed)
    user_count = len(positives_by_user)
    node_count = user_count + item_count
    edges = [
        (user, item)
        for user, positives in enumerate(positives_by_user)
        for item in sorted(positives)
    ]
    if not edges:
        raise ValueError("В обучающем графе нет положительных взаимодействий.")

    users, items = np.asarray(edges, dtype=np.int32).T
    del edges
    item_nodes = items + user_count
    adjacency = csr_matrix(
        (
            np.ones(2 * len(users), dtype=np.float32),
            (np.concatenate((users, item_nodes)), np.concatenate((item_nodes, users))),
        ),
        shape=(node_count, node_count),
    )
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    scaling = diags(1.0 / np.sqrt(np.maximum(degrees, 1.0)), format="csr")
    adjacency = scaling @ adjacency @ scaling

    can_sample_negative = np.array([len(positives) < item_count for positives in positives_by_user])
    training_edges = np.flatnonzero(can_sample_negative[users])
    if training_edges.size == 0:
        raise ValueError("Для обучения нужны пользователи с объектами вне положительной истории.")

    initial = rng.normal(0, 0.12, size=(node_count, dimensions)).astype(np.float32)
    momentum = np.zeros_like(initial)
    square_momentum = np.zeros_like(initial)
    losses = []
    step = 0

    for _ in range(epochs):
        shuffled = rng.permutation(training_edges)
        total_loss = 0.0

        for start in range(0, len(shuffled), batch_size):
            batch = shuffled[start : start + batch_size]
            user = users[batch]
            positive = item_nodes[batch]
            negatives = rng.integers(item_count, size=len(batch), dtype=np.int32)
            for row, user_index in enumerate(user):
                seen_positives = positives_by_user[user_index]
                while negatives[row] in seen_positives:
                    negatives[row] = rng.integers(item_count)
            negative = negatives + user_count

            vectors = _propagate(adjacency, initial, layers)
            difference = vectors[positive] - vectors[negative]
            margins = np.einsum("ij,ij->i", vectors[user], difference)
            total_loss += np.logaddexp(0, -margins).sum()

            weights = (-expit(-margins) / len(batch))[:, None]
            gradient = np.zeros_like(initial)
            np.add.at(gradient, user, weights * difference)
            np.add.at(gradient, positive, weights * vectors[user])
            np.add.at(gradient, negative, -weights * vectors[user])
            gradient = _propagate(adjacency, gradient, layers) + regularization * initial

            step += 1
            momentum = 0.9 * momentum + 0.1 * gradient
            square_momentum = 0.999 * square_momentum + 0.001 * gradient**2
            corrected_momentum = momentum / (1 - 0.9**step)
            corrected_square = square_momentum / (1 - 0.999**step)
            initial -= learning_rate * corrected_momentum / (np.sqrt(corrected_square) + 1e-8)

        losses.append(float(total_loss / len(shuffled)))

    embeddings = _propagate(adjacency, initial, layers)[user_count:]
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, np.finfo(embeddings.dtype).tiny)
    return embeddings, losses


def build_i2i_lists(embeddings, size, *, block_size=256):
    item_count = len(embeddings)
    if item_count < 2 or size < 1:
        raise ValueError("Для i2i-списков нужны хотя бы два объекта и положительный размер списка.")

    size = min(size, item_count - 1)
    neighbors = np.empty((item_count, size), dtype=np.int32)
    similarities = np.empty((item_count, size), dtype=np.float32)
    for start in range(0, item_count, block_size):
        stop = min(start + block_size, item_count)
        rows = np.arange(stop - start)
        scores = embeddings[start:stop] @ embeddings.T
        scores[rows, start + rows] = -np.inf

        indices = np.argpartition(scores, item_count - size, axis=1)[:, -size:]
        top_scores = np.take_along_axis(scores, indices, axis=1)
        order = np.lexsort((indices, -top_scores), axis=1)
        neighbors[start:stop] = np.take_along_axis(indices, order, axis=1)
        similarities[start:stop] = np.take_along_axis(top_scores, order, axis=1)

    return neighbors, similarities


def rank_history_candidates(anchor_indices, seen_indices, neighbors, similarities, limit):
    if len(anchor_indices) == 0:
        return np.empty(0, dtype=neighbors.dtype)

    candidates = neighbors[anchor_indices].ravel()
    scores = similarities[anchor_indices].ravel()
    by_item = np.argsort(candidates)
    candidates = candidates[by_item]

    unique_items, first = np.unique(candidates, return_index=True)
    best_scores = np.maximum.reduceat(scores[by_item], first)
    unseen = ~np.isin(unique_items, seen_indices)
    eligible_items = unique_items[unseen]
    eligible_scores = best_scores[unseen]
    best = np.lexsort((eligible_items, -eligible_scores))
    return eligible_items[best[:limit]]
