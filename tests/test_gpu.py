import unittest
from unittest.mock import Mock, patch

from duckmini.gpu import gpu_if_available


class GpuDecoratorTests(unittest.TestCase):
    def test_returns_function_unchanged_without_spaces(self):
        function = Mock()

        with patch("duckmini.gpu.spaces", None):
            decorated = gpu_if_available()(function)

        self.assertIs(decorated, function)

    def test_uses_spaces_gpu_decorator_when_available(self):
        function = Mock()
        gpu_decorator = Mock(side_effect=lambda decorated: decorated)
        spaces_module = Mock()
        spaces_module.GPU.return_value = gpu_decorator

        with patch("duckmini.gpu.spaces", spaces_module):
            decorated = gpu_if_available(duration=12)(function)

        spaces_module.GPU.assert_called_once_with(duration=12)
        gpu_decorator.assert_called_once_with(function)
        self.assertIs(decorated, function)


if __name__ == "__main__":
    unittest.main()
