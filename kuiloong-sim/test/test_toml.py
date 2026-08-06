import unittest
import toml
from unittest.mock import patch, mock_open


from tools.toml_config import read_config

class TestTomlConfig(unittest.TestCase):
    def setUp(self):
        # 模拟的 TOML 文件内容
        self.mock_toml_content = """
        [general]
        verbose = true
        log_file = "log/main_running.log"

        [simulation]
        instruction_file = "./firmware/gcc_backend/instruction.hex"
        memory_file = "./firmware/gcc_backend/memory.hex"
        """
        self.mock_file_path = "config.toml"

    @patch("builtins.open", new_callable=mock_open, read_data="")  # 模拟文件打开
    def test_file_not_found(self, mock_file):
        # 测试文件不存在的情况
        mock_file.side_effect = FileNotFoundError
        config = read_config(self.mock_file_path)
        self.assertIsNone(config)

    @patch("builtins.open", new_callable=mock_open, read_data="invalid_toml")
    def test_invalid_toml(self, mock_file):
        # 测试 TOML 文件格式错误的情况
        with self.assertRaises(toml.TomlDecodeError):
            read_config(self.mock_file_path)

    @patch("builtins.open", new_callable=mock_open, read_data="")
    def test_empty_toml(self, mock_file):
        # 测试空 TOML 文件
        mock_file.return_value.read.return_value = ""
        config = read_config(self.mock_file_path)
        self.assertIsNone(config)

    @patch("builtins.open", new_callable=mock_open, read_data="")
    def test_valid_toml(self, mock_file):
        # 测试有效的 TOML 文件
        mock_file.return_value.read.return_value = self.mock_toml_content
        config = read_config(self.mock_file_path)
        self.assertIsNotNone(config)
        self.assertIn("general", config)
        self.assertIn("simulation", config)
        self.assertEqual(config["general"]["verbose"], True)
        self.assertEqual(config["general"]["log_file"], "log/main_running.log")
        self.assertEqual(config["simulation"]["instruction_file"], "./firmware/gcc_backend/instruction.hex")
        self.assertEqual(config["simulation"]["memory_file"], "./firmware/gcc_backend/memory.hex")

if __name__ == "__main__":
    unittest.main()