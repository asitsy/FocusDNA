import random

import numpy as np

from deap import base, creator, tools, algorithms

from src.focus_config import RANDOM_STATE

from src.optimization.fitness import (
    GENES,
    decode_individual,
    evaluate_individual,
    evaluate_profile
)


if not hasattr(creator, "FocusFitness"):
    creator.create(
        "FocusFitness",
        base.Fitness,
        weights=(1.0,)
    )

if not hasattr(creator, "FocusIndividual"):
    creator.create(
        "FocusIndividual",
        list,
        fitness=creator.FocusFitness
    )


def optimize_profile(
    user,
    model,
    population_size=80,
    generations=40
):
    random.seed(RANDOM_STATE)

    toolbox = base.Toolbox()

    lower = [bounds[0] for bounds in GENES.values()]
    upper = [bounds[1] for bounds in GENES.values()]

    def create_individual():
        return creator.FocusIndividual([
            random.uniform(a, b)
            for a, b in zip(lower, upper)
        ])

    toolbox.register(
        "individual", create_individual
    )

    toolbox.register(
        "population",
        tools.initRepeat,
        list,
        toolbox.individual
    )

    toolbox.register(
        "evaluate",
        evaluate_individual,
        original_user=user,
        model=model
    )

    toolbox.register(
        "mate",
        tools.cxSimulatedBinaryBounded,
        low=lower,
        up=upper,
        eta=15.0
    )

    toolbox.register(
        "mutate",
        tools.mutPolynomialBounded,
        low=lower,
        up=upper,
        eta=20.0,
        indpb=0.25
    )

    toolbox.register(
        "select",
        tools.selTournament,
        tournsize=3
    )

    population = toolbox.population(
        n=population_size
    )

    original = creator.FocusIndividual([
        getattr(user, name)
        for name in GENES
    ])

    population[0] = original

    hall_of_fame = tools.HallOfFame(1)

    statistics = tools.Statistics(
        lambda individual: individual.fitness.values[0]
    )

    statistics.register("avg", np.mean)
    statistics.register("max", np.max)
    statistics.register("min", np.min)

    population, logbook = algorithms.eaSimple(
        population,
        toolbox,
        cxpb=0.7,
        mutpb=0.2,
        ngen=generations,
        stats=statistics,
        halloffame=hall_of_fame,
        verbose=False
    )

    best_individual = hall_of_fame[0]

    optimized_user = decode_individual(
        best_individual, user
    )

    before = evaluate_profile(
        user, user, model
    )

    after = evaluate_profile(
        optimized_user, user, model
    )

    changes = []

    for name in GENES:
        old_value = getattr(user, name)
        new_value = getattr(optimized_user, name)

        changes.append({
            "feature": name,
            "before": old_value,
            "after": new_value,
            "difference": round(
                new_value - old_value, 2
            )
        })

    history = [
        {
            "generation": int(row["gen"]),
            "average": float(row["avg"]),
            "maximum": float(row["max"]),
            "minimum": float(row["min"])
        }
        for row in logbook
    ]

    return {
        "original_profile": user.to_dict(),
        "optimized_profile": optimized_user.to_dict(),
        "before": before,
        "after": after,
        "changes": changes,
        "history": history
    }
