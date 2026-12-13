from collections import deque
import numpy as np

def bfs(maze, start, goal):
    """
    Поиск пути в лабиринте с помощью BFS (поиск в ширину).
    
    Args:
        maze: numpy array лабиринта (0 - свободная клетка, 1 - препятствие)
        start: кортеж (i, j) - начальная позиция
        goal: кортеж (i, j) - целевая позиция
    
    Returns:
        path: список кортежей - найденный путь
        steps: количество шагов алгоритма
    """
    rows, cols = maze.shape
    queue = deque([(start, [start])])  # (текущая_позиция, путь)
    visited = set([start])
    
    steps = 0
    
    while queue:
        current, path = queue.popleft()
        steps += 1
        
        # Проверка достижения цели
        if current == goal:
            return path, steps
        
        i, j = current
        
        # Проверяем все 4 направления
        for di, dj in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
            ni, nj = i + di, j + dj
            
            # Проверка границ и препятствий
            if 0 <= ni < rows and 0 <= nj < cols and maze[ni, nj] == 0:
                next_state = (ni, nj)
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, path + [next_state]))
    
    # Путь не найден
    return None, steps

def test_bfs(maze, seed):
    """
    Тестирует BFS на заданном лабиринте.
    """
    rows, cols = maze.shape
    start = (0, 0)
    goal = (rows - 1, cols - 1)
    
    path, steps = bfs(maze, start, goal)
    
    if path is None:
        return {
            'path_length': None,
            'algorithm_steps': steps,
            'success': False
        }
    
    return {
        'path_length': len(path) - 1,  # количество переходов
        'algorithm_steps': steps,
        'success': True,
        'path': path
    }