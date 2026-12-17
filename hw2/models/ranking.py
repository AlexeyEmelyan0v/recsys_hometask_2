import numpy as np


def rerank_candidates(candidates, anchors, neighbors, keep, pair_scores, *, k):
    if not len(candidates) or not len(anchors):
        return tuple(np.empty(0, dtype=neighbors.dtype) for _ in pair_scores)

    sorted_candidates = np.sort(candidates)
    anchor_rows, columns = np.nonzero(keep[anchors])
    sources = np.asarray(anchors)[anchor_rows]
    pairs = neighbors[sources, columns]
    included = np.isin(pairs, sorted_candidates)
    slots = np.searchsorted(sorted_candidates, pairs[included])
    sources = sources[included]
    columns = columns[included]

    rankings = []
    for scores in pair_scores:
        best = np.full(len(sorted_candidates), -np.inf, dtype=np.float32)
        np.maximum.at(best, slots, scores[sources, columns])
        order = np.lexsort((sorted_candidates, -best))
        valid = order[np.isfinite(best[order])]
        rankings.append(sorted_candidates[valid[:k]])
    return tuple(rankings)


def evaluate_top_k(recommendations, targets_by_user, *, k):
    discounts = 1 / np.log2(np.arange(2, k + 2))
    total_ndcg = 0.0
    total_recall = 0.0

    for user_id, targets in targets_by_user.items():
        recommended = recommendations[user_id][:k]
        hits = np.fromiter(
            (item in targets for item in recommended), count=len(recommended), dtype=np.float64
        )
        ideal = discounts[:len(targets)].sum()
        total_ndcg += (hits @ discounts[:len(hits)]) / ideal
        total_recall += hits.sum() / len(targets)

    users = len(targets_by_user)
    return total_ndcg / users, total_recall / users
