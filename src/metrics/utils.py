def refined_division(numerator, denominator):
    if denominator == 0:
        if numerator == 0:
            return 0.0
        return float("nan")
    return numerator / denominator
