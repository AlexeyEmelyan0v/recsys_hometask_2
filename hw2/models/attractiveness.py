from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass
class ObservedPairs:
    anchors: np.ndarray
    columns: np.ndarray
    labels: np.ndarray
    group_sizes: np.ndarray


def collect_observed_pairs(ratings_by_user, positive_indices_by_user, item_index, neighbors, keep):
    anchor_batches = []
    column_batches = []
    label_batches = []
    group_batches = []

    for user_id in sorted(ratings_by_user):
        anchors = np.asarray(sorted(positive_indices_by_user[user_id]), dtype=np.int32)
        rated = sorted(
            (item_index[item_id], rating)
            for item_id, rating in ratings_by_user[user_id].items()
            if item_id in item_index and rating in (0, 1)
        )
        if not len(anchors) or not rated:
            continue

        rated_items, labels = np.asarray(rated, dtype=np.int32).T
        anchor_rows, columns = np.nonzero(keep[anchors])
        candidates = neighbors[anchors[anchor_rows], columns]
        positions = np.searchsorted(rated_items, candidates)
        np.minimum(positions, len(rated_items) - 1, out=positions)
        matches = rated_items[positions] == candidates
        if not matches.any():
            continue

        matched_anchors = anchor_rows[matches]
        anchor_batches.append(anchors[matched_anchors])
        column_batches.append(columns[matches])
        label_batches.append(labels[positions[matches]])
        group_sizes = np.bincount(matched_anchors)
        group_batches.append(group_sizes[group_sizes > 0])

    if not anchor_batches:
        empty = np.empty(0, dtype=np.int32)
        return ObservedPairs(empty, empty, empty, empty)

    return ObservedPairs(
        np.concatenate(anchor_batches),
        np.concatenate(column_batches),
        np.concatenate(label_batches),
        np.concatenate(group_batches),
    )


def _history_matrices(history_by_user, item_index):
    items = []
    users = []
    positive_items = []
    positive_users = []

    for user, ratings in enumerate(history_by_user.values()):
        for item_id, rating in ratings.items():
            if item_id in item_index and rating in (0, 1):
                item = item_index[item_id]
                items.append(item)
                users.append(user)
                if rating == 1:
                    positive_items.append(item)
                    positive_users.append(user)

    shape = len(item_index), len(history_by_user)
    observed = csr_matrix((np.ones(len(items), dtype=np.float32), (items, users)), shape=shape)
    liked = csr_matrix(
        (np.ones(len(positive_items), dtype=np.float32), (positive_items, positive_users)),
        shape=shape,
    )
    return observed, liked


def build_attractiveness_features(
    history_by_user, item_index, neighbors, graph_scores, relevance_scores, keep
):
    observed, liked = _history_matrices(history_by_user, item_index)
    item_observations = np.asarray(observed.sum(axis=1)).ravel()
    item_likes = np.asarray(liked.sum(axis=1)).ravel()
    item_rates = (item_likes + 1) / (item_observations + 2)
    features = np.full((*neighbors.shape, 6), np.nan, dtype=np.float32)

    anchors, columns = np.nonzero(keep)
    for start in range(0, len(anchors), 8192):
        batch = slice(start, start + 8192)
        left = anchors[batch]
        column = columns[batch]
        right = neighbors[left, column]
        anchor_likers = liked[left]
        exposures = np.asarray(anchor_likers.multiply(observed[right]).sum(axis=1)).ravel()
        likes = np.asarray(anchor_likers.multiply(liked[right]).sum(axis=1)).ravel()
        pair_rates = (likes + 20 * item_rates[right]) / (exposures + 20)

        features[left, column] = np.column_stack((
            graph_scores[left, column],
            relevance_scores[left, column],
            np.log1p(item_observations[right]),
            item_rates[right],
            np.log1p(exposures),
            pair_rates,
        ))

    return features


def score_attractiveness(features, keep, training, *, seed):
    if len(np.unique(training.labels)) != 2:
        raise ValueError("Для обучения аттрактивности нужны пары с оценками 0 и 1.")

    model = HistGradientBoostingClassifier(
        learning_rate=0.07,
        max_iter=100,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(features[training.anchors, training.columns], training.labels)

    scores = np.full(keep.shape, np.nan, dtype=np.float32)
    for start in range(0, len(keep), 256):
        block = slice(start, start + 256)
        block_keep = keep[block]
        if block_keep.any():
            block_scores = scores[block]
            block_scores[block_keep] = model.predict_proba(features[block][block_keep])[:, 1]
    return scores


def compare_group_ndcg(examples, relevance_scores, attractiveness_scores, *, k=10):
    relevance = relevance_scores[examples.anchors, examples.columns]
    attractiveness = attractiveness_scores[examples.anchors, examples.columns]
    discounts = 1 / np.log2(np.arange(2, k + 2))
    total_relevance = 0.0
    total_attractiveness = 0.0
    scored_groups = 0
    mixed_groups = 0
    start = 0

    for length in examples.group_sizes:
        stop = start + length
        labels = examples.labels[start:stop]
        positives = int(labels.sum())
        if positives:
            ideal = discounts[:positives].sum()
            relevance_order = np.argsort(-relevance[start:stop], kind="stable")[:k]
            attractiveness_order = np.argsort(-attractiveness[start:stop], kind="stable")[:k]
            total_relevance += labels[relevance_order] @ discounts[:len(relevance_order)] / ideal
            total_attractiveness += labels[attractiveness_order] @ discounts[:len(attractiveness_order)] / ideal
            scored_groups += 1
            mixed_groups += positives < length
        start = stop

    if not scored_groups:
        raise ValueError("В валидации нет групп с положительными оценками.")
    return (
        total_relevance / scored_groups,
        total_attractiveness / scored_groups,
        scored_groups,
        mixed_groups,
    )
