import toml
from types import SimpleNamespace

def dict_to_namespace(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    elif isinstance(d, list):
        return [dict_to_namespace(item) for item in d]
    else:
        return d

def read_config(file_path):
    try:
        # 读取 TOML 文件
        with open(file_path, 'r') as config_file:
            config_data = toml.load(config_file)
        return config
    except FileNotFoundError:
        print(f"Error: Config file {file_path} not found.")
        return None
    except toml.TomlDecodeError as e:
        print(f"Error: Failed to parse TOML file {file_path}. {e}")
        return None


if __name__ == "__main__":
    # 主函数测试
    # 示例：读取 config.toml 文件
    config_file_path = './config.toml'
    config = read_config(config_file_path)

    if config:
        # 示例：访问参数
        print("Config parameters:")
        for key, value in config.items():
            print(f"{key}: {value}")
