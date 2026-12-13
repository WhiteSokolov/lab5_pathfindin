import numpy as np
import random

def q_learning(maze, start, goal, episodes=1000, alpha=0.1, gamma=0.99, epsilon=0.1):
    """
    Алгоритм Q-learning для нахождения пути в лабиринте.
    
    Args:
        maze: numpy array лабиринта
        start: кортеж (i, j) - начальная позиция
        goal: кортеж (i, j) - целевая позиция
        episodes: количество эпизодов обучения
        alpha: скорость обучения
        gamma: коэффициент дисконтирования
        epsilon: вероятность случайного действия (exploration)
    
    Returns:
        Q: numpy array Q-таблицы
        path: список кортежей - найденный путь после обучения
        stats: статистика обучения
    """
    rows, cols = maze.shape
    
    # Инициализация Q-таблицы
    Q = np.zeros((rows, cols, 4))  # 4 действия
    
    # Статистика
    episode_lengths = []
    success_count = 0
    
    for episode in range(episodes):
        current = start
        steps = 0
        max_steps = rows * cols * 4
        
        while current != goal and steps < max_steps:
            i, j = current
            
            # Epsilon-greedy стратегия
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                action = np.argmax(Q[i, j])
            
            # Выполнение действия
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
                reward = -10  # штраф за столкновение
            elif (next_i, next_j) == goal:
                reward = 100  # награда за достижение цели
            else:
                reward = -1  # штраф за каждый шаг
            
            # Обновление Q-значения
            next_state = (next_i, next_j)
            best_next_action = np.argmax(Q[next_i, next_j])
            Q[i, j, action] = Q[i, j, action] + alpha * (
                reward + gamma * Q[next_i, next_j, best_next_action] - Q[i, j, action]
            )
            
            current = next_state
            steps += 1
        
        episode_lengths.append(steps)
        if current == goal:
            success_count += 1
    
    # Извлечение пути после обучения (без exploration)
    path = []
    current = start
    max_steps = rows * cols * 2
    
    for _ in range(max_steps):
        path.append(current)
        
        if current == goal:
            break
        
        i, j = current
        action = np.argmax(Q[i, j])
        
        if action == 0:  # вверх
            current = (max(0, i - 1), j)
        elif action == 1:  # вправо
            current = (i, min(cols - 1, j + 1))
        elif action == 2:  # вниз
            current = (min(rows - 1, i + 1), j)
        elif action == 3:  # влево
            current = (i, max(0, j - 1))
        
        # Проверка зацикливания
        if len(path) > 1 and path[-1] == path[-2]:
            break
    
    if current != goal:
        path = None
    
    stats = {
        'episode_lengths': episode_lengths,
        'success_count': success_count,
        'success_rate': success_count / episodes
    }
    
    return Q, path, stats

def test_q_learning(maze, seed, episodes=1000):
    """
    Тестирует Q-learning на заданном лабиринте.
    """
    np.random.seed(seed)
    random.seed(seed)
    
    rows, cols = maze.shape
    start = (0, 0)
    goal = (rows - 1, cols - 1)
    
    Q, path, stats = q_learning(maze, start, goal, episodes=episodes)
    
    if path is None:
        return {
            'path_length': None,
            'algorithm_steps': episodes,
            'success': False,
            'success_rate': stats['success_rate']
        }
    
    return {
        'path_length': len(path) - 1,
        'algorithm_steps': episodes,
        'success': True,
        'success_rate': stats['success_rate'],
        'path': path
    }