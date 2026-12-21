import datetime
import time
from types import SimpleNamespace

from golem.core.optimisers.objective import Objective
from golem.core.optimisers.optimization_parameters import GraphRequirements
from golem.core.optimisers.optimizer import GraphGenerationParams
from golem.core.optimisers.populational_optimizer import PopulationalOptimizer
from golem.core.optimisers.timer import OptimisationTimer


def test_composition_timer():
    generation_num = 100
    reached = False
    start = datetime.datetime.now()
    with OptimisationTimer(timeout=datetime.timedelta(minutes=0.01)) as timer:
        for generation in range(generation_num):
            time.sleep(1)
            if timer.is_time_limit_reached(iteration_num=generation):
                reached = True
                break

    spent_time = (datetime.datetime.now() - start).seconds
    assert reached and spent_time == 1


def test_disabled_stagnation_timeout_keeps_overall_timeout():
    """Disabling early stopping must leave the overall timer active."""
    requirements = GraphRequirements(timeout=datetime.timedelta(minutes=5),
                                     early_stopping_iterations=None, early_stopping_timeout=None,
                                     keep_history=False)
    optimizer = PopulationalOptimizer(Objective({'size': len}), [], requirements, GraphGenerationParams())
    optimizer.generations = SimpleNamespace(generation_num=1, stagnation_iter_count=0,
                                           stagnation_time_duration=1.0)

    with optimizer.timer:
        assert not optimizer.stop_optimization()
        optimizer.timer.start -= datetime.timedelta(minutes=6)
        assert optimizer.stop_optimization()
