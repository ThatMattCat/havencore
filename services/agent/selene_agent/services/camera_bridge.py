"""JSON helper shared by the paired camera readers."""


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate binding field")
    return result
