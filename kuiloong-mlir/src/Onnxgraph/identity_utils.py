def _sanitize_for_list_name(name: str) -> str:
    return "".join(c for c in name if c.isalnum() or c == "_")


def generate_list_name(node, param_name, counter):
    if node.name:
        base_name = node.name
    else:
        base_name = node.op_type

    base_name = _sanitize_for_list_name(base_name)
    param_name = _sanitize_for_list_name(param_name)
    return f"{base_name}_{param_name}_{counter}"


def get_node_identifier(node):
    if node.name:
        return node.name
    inputs_str = ",".join(sorted(node.input))
    outputs_str = ",".join(sorted(node.output))
    return f"{node.op_type}_{inputs_str}_{outputs_str}"
