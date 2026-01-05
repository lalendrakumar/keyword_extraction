from src.evaluation import precision_at_k

predicted_keywords = [
    "digital marketing",
    "email marketing",
    "social media",
    "seo",
    "content strategy",
    "grow business",
    "online"
]

ground_truth = [
    "digital marketing",
    "seo",
    "social media",
    "email marketing",
    "content strategy",
    "business"
]

precision = precision_at_k(predicted_keywords, ground_truth, k=5)

print(f"Precision@5: {precision:.2f}")
