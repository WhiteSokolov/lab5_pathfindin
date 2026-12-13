import numpy as np

def value_iteration(maze, start, goal, gamma=0.99, theta=1e-6):
    """
    Алгоритм Value Iteration для нахождения оптимального пути.
    
    Args:
        maze: numpy array лабиринта
        start: кортеж (i, j) - начальная позиция
        goal: кортеж (i, j) - целевая позиция
        gamma: коэффициент дисконтирования
        theta: порог сходимости
    
    Returns:
        path: список кортежей - найденный путь
        policy: numpy array оптимальной политики
        iterations: количество итераций
    """
    rows, cols = maze.shape
    
    # Инициализация value function
    V = np.zeros((rows, cols))
    
    # Инициализация политики
    policy = np.zeros((rows, cols), dtype=int)
    
    iterations = 0
    
    while True:
        delta = 0
        iterations += 1
        
        for i in range(rows):
            for j in range(cols):
                if maze[i, j] == 1:  # препятствие
                    continue
                
                if (i, j) == goal:
                    V[i, j] = 0
                    continue
                
                # Вычисляем value для каждого действия
                action_values = []
                
                for action in range(4):  # 0=вверх, 1=вправо, 2=вниз, 3=влево
                    next_i, next_j = i, j
                    
                    if action == 0:  # вверх
                        next_i = max(0, i - 1)
                    elif action == 1:  # вправо
                        next_j = min(cols - 1, j + 1)
                    elif action == 2:  # вниз
                        next_i = min(rows - 1, i + 1)
                    elif action == 3:  # влево
                        next_j = max(0, j - 1)
                    
                    # Проверка препятствия
                    if maze[next_i, next_j] == 1:
                        next_i, next_j = i, j  # остаемся на месте
                    
                    # Награда: -1 за каждый шаг, +100 за достижение цели
                    if (next_i, next_j) == goal:
                        reward = 100
                    else:
                        reward = -1
                    
                    action_value = reward + gamma * V[next_i, next_j]
                    action_values.append(action_value)
                
                # Обновляем value function
                old_v = V[i, j]
                V[i, j] = max(action_values)
                delta = max(delta, abs(old_v - V[i, j]))
                
                # Обновляем политику
                policy[i, j] = np.argmax(action_values)
        
        # Проверка сходимости
        if delta < theta:
            break
    
    # Извлечение пути из политики
    path = []
    current = start
    max_steps = rows * cols * 2  # защита от бесконечного цикла
    
    for _ in range(max_steps):
        path.append(current)
        
        if current == goal:
            break
        
        i, j = current
        action = policy[i, j]
        
        if action == 0:  # вверх
            current = (max(0, i - 1), j)
        elif action == 1:  # вправо
            current = (i, min(cols - 1, j + 1))
        elif action == 2:  # вниз
            current = (min(rows - 1, i + 1), j)
        elif action == 3:  # влево
            current = (i, max(0, j - 1))
    
    if current != goal:
        return None, policy, iterations
    
    return path, policy, iterations

def test_value_iteration(maze, seed):
    """
    Тестирует Value Iteration на заданном лабиринте.
    """
    rows, cols = maze.shape
    start = (0, 0)
    goal = (rows - 1, cols - 1)
    
    path, policy, iterations = value_iteration(maze, start, goal)
    
    if path is None:
        return {
            'path_length': None,
            'algorithm_steps': iterations,
            'success': False
        }
    
    return {
        'path_length': len(path) - 1,
        'algorithm_steps': iterations,
        'success': True,
        'path': path,
        'policy': policy
    }