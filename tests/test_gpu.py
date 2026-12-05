import unittest
from unittest.mock import Mock

from duckmini.gpu import _identity_decorator


class GpuDecoratorTests(unittest.TestCase):
    def test_identity_decorator_returns_function_unchanged(self):
        function = Mock()

        decorated = _identity_decorator()(function)

        self.assertIs(decorated, function)


if __name__ == "__main__":
    unittest.main()
