def precision_at_k(predicted, relevant, k=10):
    predicted_k = predicted[:k]
    relevant_set = set(relevant)
    correct = sum(1 for p in predicted_k if p in relevant_set)
    return correct / k
