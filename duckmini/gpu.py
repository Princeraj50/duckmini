try:
    import spaces
except ImportError:
    spaces = None


def gpu_if_available(duration=60):
    def decorator(fn):
        if spaces is not None and hasattr(spaces, "GPU"):
            return spaces.GPU(duration=duration)(fn)
        return fn
    return decorator
