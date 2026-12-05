"""
A configurable one-dimensional Bayesian linear regressor using PyMC.

The default model is:
    y_i ~ Normal(mu_i, tau=tau)
    mu_i = b0 + b1 * x_i

The prior distributions for b0, b1, and (optionally) a likelihood-support
parameter are supplied as dictionaries. Each prior dictionary must contain
"type_str" and the keyword arguments accepted by the corresponding PyMC
distribution.

Notes
-----
- This implementation assumes the likelihood distribution accepts `mu=...`.
  Normal, Poisson, and NegativeBinomial are common examples.
- For likelihoods requiring an additional parameter, configure
  `model_support_params`, e.g. a Gamma prior for Normal's `tau` or
  NegativeBinomial's `alpha`.
- The default identity link is appropriate for Normal regression. For
  positive-mean likelihoods such as Poisson and NegativeBinomial, use
  `link="exp"` (or another suitable positive link).
"""

from copy import deepcopy
import os

# for polite usage of shared resources
os.environ["OMP_NUM_THREADS"] = "12"
os.environ["OPENBLAS_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from scipy.stats import kendalltau


def get_model_type(type_str):
    """
    helper function to get a model type given a type_str from PyMC's available statistical models
    """
    if type_str in dir(pm):
        model = pm.__dict__[type_str]
        return model
    else:
        raise ValueError(f"No PyMC model found with name {type_str}")

def build_model(type_str, name, **kwargs):
    """
    helper function used for making PyMC models from parameters and a type_str value
    """
    model = get_model_type(type_str)
    var = model(name, **kwargs)
    return var

class BaysianLinearRegressor:
    def __init__(self,
                model_type="Normal",
                samples=5000,
                target_accept=0.95,
                sampler="pymc",
                seed=6420,
                b0_params=None,
                b1_params=None,
                model_support_params=None,
                tune=2000,
                chains=4,
                link="identity"):
        """
        Class for wrapping a 1D Baysian Linear Regressor using pymc as the backend.
        The model can be initialized with a model type which defines the statistical model
        being used which can be any of PyMC's statistical models e.g.:
        Normal, Gamma, Exponential, Cauchy, Beta, Weibull, etc.

        By default the model is a normal distribution with mu=b0+b1*X, tau=Gamma(alpha=0.001, beta=0.001)
        """
        self.model_type = model_type
        self.samples = int(samples)
        self.tune = int(tune)
        self.chains = int(chains)
        self.target_accept = float(target_accept)
        self.sampler = sampler
        self.seed = seed
        self.link = link
        self.b0_params = b0_params
        self.b1_params = b1_params
        self.model_support_params = model_support_params
        # Avoid mutable default arguments shared across instances.
        self.b0_params = deepcopy(b0_params) if b0_params is not None else {
            "type_str": "Normal",
            "mu": 0,
            "tau": 0.001,
        }
        self.b1_params = deepcopy(b1_params) if b1_params is not None else {
            "type_str": "Normal",
            "mu": 0,
            "tau": 0.001,
        }
        self.model_support_params = deepcopy(model_support_params) if model_support_params is not None else {
            "name": "tau",
            "type_str": "Gamma",
            "alpha": 0.001,
            "beta": 0.001,
            }

        self.needs_support = self.does_need_support(self.model_type)

        if self.link not in {"identity", "exp"}:
            raise ValueError("link must be either 'identity' or 'exp'.")

        self.model = None
        self.trace = None
        self.idata = None
        self.X_train = None
        self.y_train = None
        self._fitted = False

    @staticmethod
    def does_need_support(type_str="Normal"):
        """
        Identifies if model type requires additional variables besides mean
        """
        if type_str in ["Exponential", "Poisson"]:
            return True
        else:
            return False

    def save_model_to_png(self, png_location="model"):
        """
        Saves a graph representation of the model to a png located at png_location
        uses pm.model_to_graphviz
        """
        g = pm.model_to_graphviz(self.model)
        g.render(png_location, format="png")

    def _apply_link(self, eta):
        if self.link == "exp":
            return pm.math.exp(eta)
        return eta

    def fit(self, X, y):
        """Fit the model and store the PyMC model and posterior InferenceData."""
        rng = np.random.default_rng(6420)
        with pm.Model() as model:
            # Mutable predictor container: its values can be replaced at prediction time.
            x_data = pm.Data("X_data", X)

            # TODO: fit the model and save relevant information
            b0 = build_model(name="b0", **self.b0_params)
            b1 = build_model(name="b1", shape=X.shape[0], **self.b1_params)
            eta = b0 + b1 * x_data
            mu = pm.Deterministic("mu", self._apply_link(eta))
            model = get_model_type(self.model_type)
            
            if self.needs_support:
                # create support variable for non-mean values like sigma/beta variables
                support_var = build_model(**self.model_support_params)
                support_kwargs = {self.model_support_params["name"]: support_var}
                # use support variable when making the model using the observed y values
                likelihood = model("likelihood", mu=mu, observed=y, **support_kwargs)
            else:
                # initialize the model using the observed y values
                likelihood = model("likelihood", mu=mu, observed=y)

            self.trace = pm.sample(
                draws=self.samples,
                tune=self.tune,
                chains=self.chains,
                target_accept=self.target_accept,
                nuts_sampler=self.sampler,
                random_seed=self.seed,
                return_inferencedata=True,
            )
            # Save pointwise log-likelihoods for later LOO/WAIC comparisons.
            self.trace = pm.compute_log_likelihood(
                self.trace,
                model=self.model,
                var_names=["likelihood"],
                extend_inferencedata=True,
            )

        self.model = model
        self.idata = self.trace
        self._fitted = True

        return self

    def predict(self, X, return_samples=False):
        """
        Predict the conditional mean at each X using posterior coefficient draws.

        By default, returns one posterior-mean prediction per input. If
        return_samples=True, returns an array with shape (posterior draws, n_X)
        containing draws of the conditional mean (not observation-noise draws).
        """
        if not self._fitted or self.trace is None:
            raise RuntimeError("The model must be fitted before calling predict().")

        posterior = self.trace.posterior
        # b0_draws = np.asarray(posterior["b0"]).reshape(-1)
        # b1_draws = np.asarray(posterior["b1"]).reshape(-1)
        b0_draws = np.asarray(posterior["b0"]).reshape(-1)
        b1_draws = np.asarray(posterior["b1"]).mean(axis=-1).reshape(-1)

        # apply b0 + b1 * X using numpy broadcast operations
        eta_draws = b0_draws[:, None] + b1_draws[:, None] * X[None, :]
        if self.link == "exp":
            # Clip only to avoid numerical overflow for extreme posterior draws.
            mu_draws = np.exp(np.clip(eta_draws, -700, 700))
        else:
            mu_draws = eta_draws

        if return_samples:
            return mu_draws
        return mu_draws.mean(axis=0)

    def predict_interval(self, X, credible_interval=0.95):
        """Return posterior-mean predictions and equal-tailed intervals."""
        if not 0 < credible_interval < 1:
            raise ValueError("credible_interval must be between 0 and 1.")

        draws = self.predict(X, return_samples=True)
        tail = (1.0 - credible_interval) / 2.0
        lower = np.quantile(draws, tail, axis=0)
        upper = np.quantile(draws, 1.0 - tail, axis=0)
        return {
            "mean": draws.mean(axis=0),
            "lower": lower,
            "upper": upper,
        }

    def test(self, X, y):
        """
        Evaluates the model on the test data given its correct y value output
        """
        y_pred = self.predict(X)
        residuals = y - y_pred

        mse = float(np.mean(residuals ** 2))
        mae = float(np.mean(np.abs(residuals)))
        rmse = float(np.sqrt(mse))

        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1.0 - np.sum(residuals ** 2) / ss_tot) if ss_tot > 0 else float("nan")

        tau_result = kendalltau(y, y_pred, nan_policy="omit")

        return {
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R^2": r2,
            "Kendall Tau": float(tau_result.statistic),
            "Kendall Tau p-value": float(tau_result.pvalue),
        }

def main(regressor, data_path, x_field="steel", y_field="rubber"):
    """
    main function for testing that BaysianLinearRegressor works using the data in data_path
    """
    data = pd.read_csv(data_path)
    X = data[x_field].to_numpy(copy=True)
    y = data[y_field].to_numpy(copy=True)

    # Split data
    X_train, y_train = X[:-10], y[:-10]
    X_test, y_test = X[-10:], y[-10:]

    # Initialize and fit
    regressor.fit(X_train, y_train)

    # Evaluate
    metrics = regressor.test(X_test, y_test)

    # Get credible intervals
    intervals = regressor.predict_interval(X_test)

    metrics = regressor.test(X_test, y_test)

    # show the metrics
    for k, v in metrics.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    # makes default regressor for testing
    regressor = BaysianLinearRegressor()
    data = "/home/aaron/GaTech/GradSchool/ISYE6420/HW/HW5/materials/paddy.csv"
    main(regressor, data)
