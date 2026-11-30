import random
import sys
from time import time

GRAPH = dict[str, list[str]]
sys.setrecursionlimit(10000)

def explore_trees(vertex: str, graph: GRAPH, visited: dict[str, bool], tree: dict[str, list[int]], clock = 1):
    # previsit(vertex)
    visited[vertex] = True
    tree[vertex] = [clock, 0]
    clock += 1
    for connected_vertex in graph[vertex]:
        if connected_vertex not in visited:
            clock = explore_trees(connected_vertex, graph, visited, tree, clock)
    # postvisit(vertex)
    tree[vertex][1] = clock
    clock += 1
    return clock

def prepost(graph: GRAPH) -> list[dict[str, list[int]]]:
    """
    Return a list of DFS trees.
    Each tree is a dict mapping each node label to a list of [pre, post] order numbers.
    The graph should be searched in order of the keys in the dictionary.
    """

    visited = {}
    trees = []
    clock_start = 1
    for key in graph:
        if key not in visited:
            tree = {}
            clock_start = explore_trees(key, graph, visited, tree, clock_start)
            trees.append(tree)
    return trees


def explore_post_vertices(vertex: str, graph: GRAPH, visited: dict[str, bool], vertex_list: list[str], clock = 1):
    # previsit(vertex)
    visited[vertex] = True
    clock += 1
    for connected_vertex in graph[vertex]:
        if connected_vertex not in visited:
            clock = explore_post_vertices(connected_vertex, graph, visited, vertex_list, clock)
    # postvisit(vertex)
    vertex_list.append(vertex)
    clock += 1
    return clock

def stack_vertices(graph: GRAPH) -> list[str]:
    visited = {}
    vertex_list = []
    clock_start = 1
    for key in graph:
        if key not in visited:
            vertices = []
            clock_start = explore_post_vertices(key, graph, visited, vertices, clock_start)
            vertex_list.extend(vertices)
    return vertex_list


def explore_forward(vertex: str, graph: GRAPH, visited: dict[str, bool], vertex_set: set[str], clock = 1):
    # previsit(vertex)
    visited[vertex] = True
    clock += 1
    for connected_vertex in graph[vertex]:
        if connected_vertex not in visited:
            clock = explore_forward(connected_vertex, graph, visited, vertex_set, clock)
    # postvisit(vertex)
    vertex_set.add(vertex)
    clock += 1
    return clock

def ordered_dfs(key_list: list, graph: GRAPH) -> list[str]:
    visited = {}
    vertex_list = []
    clock_start = 1
    while key_list:
        key = key_list.pop()
        if key not in visited:
            vertices = set()
            clock_start = explore_forward(key, graph, visited, vertices, clock_start)
            vertex_list.append(vertices)
    return vertex_list

def reverse_graph(graph: GRAPH) -> GRAPH:
    new_graph = {key: [] for key in graph}
    for key in graph:
        # print(f"key: {key}, edges to: {graph[key]}")
        for vertex in graph[key]:
            new_graph[vertex].append(key)
    return new_graph

def find_sccs(graph: GRAPH) -> list[set[str]]:
    """
    Return a list of the strongly connected components in the graph.
    The list should be returned in order of sink-to-source
    """
    reversed_graph = reverse_graph(graph)
    stack = stack_vertices(reversed_graph)
    sccs = ordered_dfs(stack, graph)
    
    return sccs


def classify_edges(graph: GRAPH, trees: list[dict[str, list[int]]]) -> dict[str, set[tuple[str, str]]]:
    """
    Return a dictionary containing sets of each class of edges
    """
    classification = {
        'tree/forward': set(),
        'back': set(),
        'cross': set()
    }

    for tree in trees:
        for u in tree:
            u_pre, u_post = tree[u]
            for v in graph[u]:
                print("current tree:", tree)
                if v in tree:
                    v_pre, v_post = tree[v]
                else: # if there is an edge from one tree to another, find the tree that the destination vertex is in
                    # it's definitely a cross edge, but we can also do this:
                    for new_tree in trees:
                        if v in new_tree:
                            v_pre, v_post = new_tree[v]

                if u_post < v_post:
                    classification['back'].add((u, v))
                elif u_pre < v_pre:
                    classification['tree/forward'].add((u, v))
                else:
                    classification['cross'].add((u, v))
    return classification

if __name__ == "__main__":
    graph1 = {
        'a': ['c'],
        'b': ['a'],
        'c': ['b'],
        'd': ['f'],
        'e': ['b', 'd'],
        'f': ['e']
    }
    graph2 = {
        'a': ['b', 'd', 'e'],
        'b': ['c', 'd'],
        'c': ['a'],
        'd': [],
        'e': ['b', 'f'],
        'f': ['b']
    }
    # print(graph1)
    # print(reverse_graph(graph1))
    prepost(graph1)
    find_sccs(reverse_graph(graph1))

    print(classify_edges(graph2, prepost(graph2)))