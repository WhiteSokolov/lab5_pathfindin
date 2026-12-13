import numpy as np
import pandas as pd
from maze_generator import generate_maze
from bfs import test_bfs
from value_iteration import test_value_iteration
from q_learning import test_q_learning

def compare_algorithms(maze_size=10, num_tests=5, obstacle_ratio=0.2, q_episodes=1000):
    """
    Сравнивает три алгоритма на нескольких лабиринтах.
    
    Args:
        maze_size: размер лабиринта (maze_size x maze_size)
        num_tests: количество тестов с разными seed
        obstacle_ratio: доля препятствий
        q_episodes: количество эпизодов для Q-learning
    
    Returns:
        results: DataFrame с результатами сравнения
    """
    results = []
    
    print(f"Запуск сравнения алгоритмов...")
    print(f"Размер лабиринта: {maze_size}x{maze_size}")
    print(f"Количество тестов: {num_tests}")
    print(f"Доля препятствий: {obstacle_ratio}")
    print(f"Эпизоды Q-learning: {q_episodes}")
    print("=" * 60)
    
    for seed in range(num_tests):
        print(f"\nТест {seed + 1}/{num_tests} (seed={seed})")
        
        # Генерация лабиринта
        maze = generate_maze(maze_size, maze_size, seed, obstacle_ratio)
        
        # Тестирование BFS
        print("  Тестирование BFS...", end=" ")
        bfs_result = test_bfs(maze, seed)
        print(f"длина пути: {bfs_result['path_length']}, шаги: {bfs_result['algorithm_steps']}")
        
        # Тестирование Value Iteration
        print("  Тестирование Value Iteration...", end=" ")
        vi_result = test_value_iteration(maze, seed)
        print(f"длина пути: {vi_result['path_length']}, итерации: {vi_result['algorithm_steps']}")
        
        # Тестирование Q-learning
        print("  Тестирование Q-learning...", end=" ")
        ql_result = test_q_learning(maze, seed, episodes=q_episodes)
        print(f"длина пути: {ql_result['path_length']}, успех: {ql_result['success_rate']:.2%}")
        
        # Сохранение результатов
        results.append({
            'seed': seed,
            'algorithm': 'BFS',
            'path_length': bfs_result['path_length'],
            'algorithm_steps': bfs_result['algorithm_steps'],
            'success': bfs_result['success'],
            'success_rate': 1.0 if bfs_result['success'] else 0.0
        })
        
        results.append({
            'seed': seed,
            'algorithm': 'Value Iteration',
            'path_length': vi_result['path_length'],
            'algorithm_steps': vi_result['algorithm_steps'],
            'success': vi_result['success'],
            'success_rate': 1.0 if vi_result['success'] else 0.0
        })
        
        results.append({
            'seed': seed,
            'algorithm': 'Q-learning',
            'path_length': ql_result['path_length'],
            'algorithm_steps': ql_result['algorithm_steps'],
            'success': ql_result['success'],
            'success_rate': ql_result['success_rate']
        })
    
    # Создание DataFrame
    df = pd.DataFrame(results)
    
    # Вычисление средних значений
    print("\n" + "=" * 60)
    print("Сводная таблица результатов:")
    print("=" * 60)
    
    summary = df.groupby('algorithm').agg({
        'path_length': ['mean', 'std'],
        'algorithm_steps': ['mean', 'std'],
        'success_rate': ['mean', 'std']
    }).round(2)
    
    print(summary)
    
    return df, summary

if __name__ == "__main__":
    # Запуск сравнения
    results_df, summary_df = compare_algorithms(
        maze_size=10,
        num_tests=5,
        obstacle_ratio=0.2,
        q_episodes=1000
    )
    
    # Сохранение результатов в CSV
    results_df.to_csv('comparison_results.csv', index=False)
    print("\nРезультаты сохранены в файл 'comparison_results.csv'")