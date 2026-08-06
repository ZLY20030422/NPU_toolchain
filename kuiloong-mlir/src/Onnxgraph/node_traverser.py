from collections import defaultdict, deque


class TraversalContext:
    def __init__(self):
        self.visited = set()
        self.node_counters = defaultdict(int)
        self.node_outputs = {}
        self.all_constants = []
        self.node_to_counter = {}
        self.traversed_nodes = []
        self.group_node = {}
        self.unique_nodes = []
        self.shape = {}


def find_all_descendants(
    node,
    input_to_nodes,
    context,
    initializer_map,
    output,
    kui_div_inits,
    print_node_lists,
    get_node_identifier,
    logger,
    current_group_node,
):
    node_id = get_node_identifier(node)
    context.node_counters[node.op_type] += 1
    node_counter = context.node_counters[node.op_type]
    context.node_to_counter[node_id] = node_counter
    constants, _shape_map = print_node_lists(
        node,
        initializer_map,
        output,
        node_counter,
        context.shape,
        kui_div_inits,
    )
    context.all_constants.extend(constants)

    for i, output_name in enumerate(node.output):
        var_name = f"{node.op_type.lower()}_{node_counter}_out{i}"
        context.node_outputs[output_name] = var_name
        logger.debug("输出映射: %s -> %s", output_name, var_name)
        if output_name in input_to_nodes:
            for next_node in input_to_nodes[output_name]:
                next_node_id = get_node_identifier(next_node)
                if next_node_id not in context.visited:
                    context.traversed_nodes.append(next_node)
                    context.visited.add(next_node_id)
                    current_group_node.append(next_node)
                    find_all_descendants(
                        next_node,
                        input_to_nodes,
                        context,
                        initializer_map,
                        output,
                        kui_div_inits,
                        print_node_lists,
                        get_node_identifier,
                        logger,
                        current_group_node,
                    )


def traverse_with_dfs(
    starting_nodes,
    input_to_nodes,
    initializer_map,
    output,
    kui_div_inits,
    print_node_lists,
    get_node_identifier,
    logger,
):
    context = TraversalContext()

    stack = deque()
    for node in reversed(starting_nodes):
        stack.append(node)

    group_index = 0
    while stack:
        current_node = stack.pop()
        current_group_node = []
        node_id = get_node_identifier(current_node)

        if node_id in context.visited:
            continue

        context.visited.add(node_id)
        context.traversed_nodes.append(current_node)
        current_group_node.append(current_node)

        find_all_descendants(
            current_node,
            input_to_nodes,
            context,
            initializer_map,
            output,
            kui_div_inits,
            print_node_lists,
            get_node_identifier,
            logger,
            current_group_node,
        )
        context.group_node[group_index] = current_group_node
        group_index += 1

    seen = set()
    for node in context.traversed_nodes:
        node_id = get_node_identifier(node)
        if node_id not in seen:
            seen.add(node_id)
            context.unique_nodes.append(node)

    return context
