from __future__ import annotations

from limbo.task.synthetic_common import (
    BOTORCH_BENCHMARKS,
    SyntheticTaskConfig,
    build_botorch_benchmark_builder,
    build_schwefel_benchmark_builder,
    make_synthetic_task_config,
)

TASK_REGISTRY: dict[str, SyntheticTaskConfig] = {
    "ackley_dim6": make_synthetic_task_config(
        task_name="ackley_dim6",
        bounds=tuple([(-32.768, 32.768)] * 6),
        benchmark_builder=build_botorch_benchmark_builder(BOTORCH_BENCHMARKS["Ackley"], dim=6),
        reference_points=((0.0, 0.0, 0.0, 0.0, 0.0, 0.0),),
        reference_value=0.0,
    ),
    "hartmann_dim3": make_synthetic_task_config(
        task_name="hartmann_dim3",
        bounds=tuple([(0.0, 1.0)] * 3),
        benchmark_builder=build_botorch_benchmark_builder(BOTORCH_BENCHMARKS["Hartmann"], dim=3),
        reference_points=((0.114614, 0.555649, 0.852547),),
        reference_value=-3.86278,
    ),
    "schwefel_dim6": make_synthetic_task_config(
        task_name="schwefel_dim6",
        bounds=tuple([(-500.0, 500.0)] * 6),
        benchmark_builder=build_schwefel_benchmark_builder(6),
        reference_points=((420.968746, 420.968746, 420.968746, 420.968746, 420.968746, 420.968746),),
        reference_value=0.0,
    ),
    "rosenbrock_dim2": make_synthetic_task_config(
        task_name="rosenbrock_dim2",
        bounds=((-5.0, 10.0), (-5.0, 10.0)),
        benchmark_builder=build_botorch_benchmark_builder(BOTORCH_BENCHMARKS["Rosenbrock"], dim=2),
        reference_points=((1.0, 1.0),),
        reference_value=0.0,
    ),
    "levy_dim2": make_synthetic_task_config(
        task_name="levy_dim2",
        bounds=((-10.0, 10.0), (-10.0, 10.0)),
        benchmark_builder=build_botorch_benchmark_builder(BOTORCH_BENCHMARKS["Levy"], dim=2),
        reference_points=((1.0, 1.0),),
        reference_value=0.0,
    ),
    "griewank_dim2": make_synthetic_task_config(
        task_name="griewank_dim2",
        bounds=((-600.0, 600.0), (-600.0, 600.0)),
        benchmark_builder=build_botorch_benchmark_builder(BOTORCH_BENCHMARKS["Griewank"], dim=2),
        reference_points=((0.0, 0.0),),
        reference_value=0.0,
    ),
}
