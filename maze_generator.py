import numpy as np

def generate_maze(rows, cols, seed, obstacle_ratio=0.2):
    """
    Генерирует лабиринт с заданными параметрами.
    
    Args:
        rows: количество строк
        cols: количество столбцов
        seed: seed для воспроизводимости
        obstacle_ratio: доля препятствий (0.0 - 1.0)
    
    Returns:
        maze: numpy array, где 0 - свободная клетка, 1 - препятствие
    """
    np.random.seed(seed)
    
    # Создаем пустой лабиринт
    maze = np.zeros((rows, cols), dtype=int)
    
    # Генерируем препятствия
    num_obstacles = int(rows * cols * obstacle_ratio)
    
    # Создаем список всех возможных позиций (кроме старта и финиша)
    positions = [(i, j) for i in range(rows) for j in range(cols) 
                 if (i, j) != (0, 0) and (i, j) != (rows-1, cols-1)]
    
    # Выбираем случайные позиции для препятствий
    obstacle_positions = np.random.choice(len(positions), num_obstacles, replace=False)
    
    for idx in obstacle_positions:
        i, j = positions[idx]
        maze[i, j] = 1
    
    return maze

def get_available_actions(maze, state):
    """
    Возвращает список доступных действий из текущего состояния.
    Действия: 0=вверх, 1=вправо, 2=вниз, 3=влево
    """
    rows, cols = maze.shape
    i, j = state
    
    actions = []
    # Вверх
    if i > 0 and maze[i-1, j] == 0:
        actions.append(0)
    # Вправо
    if j < cols-1 and maze[i, j+1] == 0:
        actions.append(1)
    # Вниз
    if i < rows-1 and maze[i+1, j] == 0:
        actions.append(2)
    # Влево
    if j > 0 and maze[i, j-1] == 0:
        actions.append(3)
    
    return actions

def get_next_state(state, action):
    """
    Возвращает следующее состояние на основе текущего состояния и действия.
    """
    i, j = state
    if action == 0:  # вверх
        return (i-1, j)
    elif action == 1:  # вправо
        return (i, j+1)
    elif action == 2:  # вниз
        return (i+1, j)
    elif action == 3:  # влево
        return (i, j-1)
    else:
        raise ValueError(f"Неизвестное действие: {action}")