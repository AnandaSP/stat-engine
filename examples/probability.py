"""Expectation, variance, covariance, and Bayes' theorem on small inputs."""

from stat_engine.probability import (
    BayesData,
    BayesTheorem,
    ConditionalProbability,
    ConditionalProbabilityData,
    Covariance,
    DiscreteDistribution,
    Expectation,
    Independence,
    IndependenceData,
    JointDistribution,
    Variance,
)

coin = DiscreteDistribution(outcomes=[0, 1], probabilities=[0.5, 0.5])
print("expectation", Expectation().run(coin).metadata["expectation"])
print("variance", Variance().run(coin).metadata["variance"])

joint = JointDistribution(
    x=[0, 0, 1, 1],
    y=[0, 1, 0, 1],
    probabilities=[0.25, 0.25, 0.25, 0.25],
)
print("covariance", Covariance().run(joint).metadata["covariance"])

rain_given_clouds = ConditionalProbability().run(
    ConditionalProbabilityData(joint=0.25, condition=0.5)
)
print("conditional", rain_given_clouds.metadata["conditional_probability"])

# P(H) = 1/4, P(E|H) = 1/2, P(E|not H) = 1/4, so P(H|E) = 2/5.
posterior = BayesTheorem().run(
    BayesData(prior=0.25, likelihood=0.5, likelihood_complement=0.25)
)
print("posterior", posterior.metadata["posterior"])

tosses = Independence().run(IndependenceData(first=0.5, second=0.5, joint=0.25))
print("independent", tosses.metadata["independent"])
