from collections import defaultdict


def refine_sort(nodes, input_to_nodes, model_inputs, initializer_map, nodes_length, get_node_identifier, logger):
    in_degree = defaultdict(int)

    # 初始化入度
    for node in nodes:
        node_id = get_node_identifier(node)
        in_degree[node_id] = 0

    processed_in = set()

    # 计算入度
    for node in nodes:
        node_id = get_node_identifier(node)
        if node_id in processed_in:
            continue
        for inp in node.input:
            if inp in input_to_nodes and inp not in node.attribute and inp not in initializer_map and inp not in model_inputs:
                in_degree[node_id] += 1
                logger.debug("%s 是其他节点输出, %s 入度+1 -> %d", inp, node_id, in_degree[node_id])
            else:
                logger.debug("%s 不是节点输出, 跳过", inp)
        processed_in.add(node_id)

    sorted_nodes = []
    processed = set()
    while len(processed) < nodes_length:
        progressed = False
        for node in nodes:
            node_id = get_node_identifier(node)
            if node_id in processed:
                continue
            if in_degree[node_id] == 0:
                sorted_nodes.append(node)
                processed.add(node_id)
                progressed = True

                # 减少依赖它的节点入度
                for out_name in node.output:
                    if out_name in input_to_nodes:
                        for dependent_node in input_to_nodes[out_name]:
                            dependent_id = get_node_identifier(dependent_node)
                            in_degree[dependent_id] -= 1
                            logger.debug("节点 %s 入度减1 -> %d", dependent_id, in_degree[dependent_id])

        if not progressed:
            remaining = [get_node_identifier(n) for n in nodes if get_node_identifier(n) not in processed]
            logger.warning(
                "拓扑排序无法继续: 可能存在环或不可达节点, 已处理 %d/%d, 剩余: %s",
                len(processed),
                nodes_length,
                remaining,
            )
            break

    logger.info("排序完成，共 %d 个节点", len(sorted_nodes))
    return sorted_nodes
