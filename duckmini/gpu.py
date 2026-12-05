try:
    import spaces
except ImportError:
    spaces = None


def _identity_decorator(duration=60):
    def wrapper(fn):
        return fn
    return wrapper


gpu = (
    spaces.GPU
    if spaces is not None and hasattr(spaces, "GPU")
    else _identity_decorator
)
