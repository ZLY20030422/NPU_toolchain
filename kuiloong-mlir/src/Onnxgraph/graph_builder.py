def get_node_output_map(nodes):
    output_to_node = {}
    for node in nodes:
        for out in node.output:
            output_to_node[out] = node
    return output_to_node


def get_input_to_node_map(nodes):
    input_to_node = {}
    for node in nodes:
        for inp in node.input:
            input_to_node[inp] = node
    return input_to_node


def build_input_to_nodes_map(nodes):
    input_to_nodes = {}
    for node in nodes:
        for inp in node.input:
            if inp not in input_to_nodes:
                input_to_nodes[inp] = []
            input_to_nodes[inp].append(node)
    return input_to_nodes
