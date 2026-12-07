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
import arviz_plots as azp
import matplotlib.pyplot as plt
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
                local_inference=0,
                predict_samples=100,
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
        self.local_inference = local_inference
        self.predict_samples = predict_samples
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
        self.pm_model = None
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
            return False
        else:
            return True

    def save_model_to_png(self, png_location="model"):
        """
        Saves a graph representation of the model to a png located at png_location
        uses pm.model_to_graphviz
        """
        g = pm.model_to_graphviz(self.pm_model)
        g.render(png_location, format="png")

    def analyze_model(self, output_dir, xtest, ytest):
        """
        provides an analysis of the model assuming it has been trained.
        In case of multi-iteration evaluation a numerical prefix is added to the output directory
        ensurung that each step's results are saved to disk without overriding previous steps
        """
        if self._fitted == False:
            return  # can't analyze an unfitted model
        # get lowest free number for analysis dir
        for i in range(100):
            current_output_dir = f"{output_dir}_{i:03d}"
            if not os.path.exists(current_output_dir):
                break

        # show the model
        os.makedirs(current_output_dir)
        self.save_model_to_png(os.path.join(current_output_dir, "model"))


        # naslib and az version 1.1.0 where I can get this to work are incompatible because of conflicting numpy requirements
        # had to remove "stable" kwarg from /home/aaron/GaTech/GradSchool/ISYE6420/Project/llm-guided-evolution-infrastructure/.venv/lib/python3.12/site-packages/xarray_einstats/__init__.py:L49
        # ppc dist (this didn't work because of *** TypeError: sort() got an unexpected keyword argument 'stable')
        posterior_data = pm.sample_posterior_predictive(self.trace, self.pm_model)
        azp.plot_ppc_dist(posterior_data, kind="ecdf")
        plt.title("PPC Dist")
        plt.tight_layout()
        plt.savefig(os.path.join(current_output_dir, "ppc_dist.png"))
        plt.show()
        plt.close()

        # trace
        summary = az.summary(self.trace, hdi_prob=0.95)
        summary.to_csv(os.path.join(current_output_dir, "summary_trace.csv"))

        # TODO: compare predictions to truth in test set
        preds_test, mu, tau = self.predict(xtest, return_samples=True)
        pred_std = 1/(tau**0.5)
        preds_train = self.predict(self.X_train)

        input_argsort = np.argsort(xtest)

        fig, axes = plt.subplots(3, 1, figsize=(10, 10))
        axes[0].scatter(xtest, ytest, label="Truth")
        # axes[0].errorbar(xtest[input_argsort], preds_test[input_argsort], yerr=pred_std[input_argsort], c="r", label="Test Preds with STD")
        axes[0].scatter(xtest, preds_test, color="orange", label="BRAIN", alpha=0.5)
        axes[0].scatter(xtest, xtest, color="purple", label="Baseline", alpha=0.5)
        axes[0].set_xlabel("Input")
        axes[0].set_ylabel("Output")
        axes[0].legend()
        axes[0].grid(True)
        axes[0].set_title(f"Predictions and truths")

        axes[1].scatter(ytest, preds_test - ytest, label="prediction", alpha=0.5)
        axes[1].scatter(ytest, xtest - ytest, label="base")
        axes[1].set_xlabel("Truth Value")
        axes[1].set_ylabel("Error")
        axes[1].set_title(f"Error For Truth Values")
        axes[1].legend()
        axes[1].grid(True)

        input_error = np.abs(xtest - ytest)
        output_error =  np.abs(preds_test - ytest)
        improvement_in_error = input_error - output_error
        min_val = int(min(ytest)//5) * 5
        max_val = (int(max(ytest)//5) + 1) * 5
        x_bins = np.arange(min_val, max_val+1, 5)
        binned_data = []
        x_positions=x_bins[:-1]
        for i in range(len(x_bins)-1):
            is_in_bin = (ytest >= x_bins[i]) & (ytest < x_bins[i+1])
            bin_data = improvement_in_error[is_in_bin]
            # correct for small bins, need at least 2 data points
            if len(bin_data) == 1:
                bin_data = np.hstack([bin_data, bin_data])
            elif len(bin_data) == 0:
                bin_data = np.array([np.nan, np.nan])
            binned_data.append(bin_data)

        # axes[2].scatter(ytest, input_error - output_error, alpha=0.5)
        axes[2].violinplot(binned_data,
                  showmeans=True,
                  showmedians=True)
        axes[2].set_xticks([y + 1 for y in range(len(binned_data))],
                    labels=[str(item) for item in x_bins[:-1]])
        axes[2].set_xlabel("Truth Value")
        axes[2].set_ylabel("Improvement in Error From Model")
        axes[2].set_title(f"Improvement of Baysian Model")
        axes[2].grid(True)

        plt.suptitle(f"Summary of Model Impact For {self.model_type} Distribution (STD={pred_std:0.3f})")
        plt.tight_layout()
        plot_path = os.path.join(current_output_dir, "test_output_comparrison.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Surrogate impact plot saved to {plot_path}")


    def _apply_link(self, eta):
        if self.link == "exp":
            return pm.math.exp(eta)
        return eta

    def fit(self, X, y):
        """Fit the model and store the PyMC model and posterior InferenceData."""
        rng = np.random.default_rng(6420)
        with pm.Model() as pm_model:
            # Mutable predictor container: its values can be replaced at prediction time.
            # x_data = pm.Data("X_data", X)

            # TODO: fit the model and save relevant information
            b0 = build_model(name="b0", **self.b0_params)
            b1 = build_model(name="b1", shape=X.shape[0], **self.b1_params)
            eta = b0 + b1 * X
            mu = pm.Deterministic("mu", self._apply_link(eta))
            self.model = get_model_type(self.model_type)
            
            if self.needs_support:
                # create support variable for non-mean values like sigma/beta variables
                support_var = build_model(**self.model_support_params)
                support_kwargs = {self.model_support_params["name"]: support_var}
                # use support variable when making the model using the observed y values
                likelihood = self.model("likelihood", mu=mu, observed=y, **support_kwargs)
            else:
                # initialize the model using the observed y values
                likelihood = self.model("likelihood", mu=mu, observed=y)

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
                model=pm_model,
                var_names=["likelihood"],
                extend_inferencedata=True,
            )

        self.pm_model = pm_model
        self.idata = self.trace
        self._fitted = True
        self.X_train = X
        self.y_train = y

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

        if self.local_inference <= 0:
            # use all
            closest_idxs = np.array([[i for i in range(self.X_train.shape[0])] for i in range(len(X))])
        else:
            # use k closest samples for each point to inference
            num_to_pick = min(self.X_train.shape[0], self.local_inference)
            closest_idxs = []
            for x_val in X:
                abs_diffs = np.abs(self.X_train - x_val)
                diff_argsort = np.argsort(abs_diffs)
                current_idxs = diff_argsort[:num_to_pick]
                closest_idxs.append(current_idxs)

        b1_arr = np.asarray(posterior["b1"])
        # select reference points for each point to inference over
        b1_expanded_arr = np.array([b1_arr[...,idxs] for idxs in closest_idxs])  # shape (n_inference, n_chains, n_samples, n_reference_points)
        # average over reference points
        b1_expanded_arr = b1_expanded_arr.mean(axis=-1)  # shape (n_inference, n_chains, n_samples, n_reference_points)
        b1_draws = b1_expanded_arr.T.reshape(-1, len(X))  # shape (n_chains*n_samples, n_inference)

        # # randomly select draws for inference, affects variability
        # n_samples = min(len(b1_draws), self.predict_samples) if self.predict_samples > 0 else len(b1_draws)
        # idxs = np.arange(len(b1_draws))
        # random_idxs_b1_mask = np.zeros(b1_draws.shape)
        # for i in range(len(X)):
        #     random_idx = np.random.choice(idxs, n_samples, replace=False)
        #     random_idxs_b1_mask[random_idx, i] = 1

        # random_idxs_b1_mask = random_idxs_b1_mask == 1
        # random_idxs_b0 = np.random.choice(idxs, n_samples, replace=False)  # shape is predict_samples
        # b1_draws = b1_draws[random_idxs_b1_mask].reshape(-1, len(X))  # ensure shape is unchanged since mask flattens array
        # b0_draws = b0_draws[random_idxs_b0]

        # apply b0 + b1 * X using numpy broadcast operations
        eta_draws = b0_draws[:, None] + b1_draws * X  # shape (n_chains*n_samples, n_inference)
        if self.link == "exp":
            # Clip only to avoid numerical overflow for extreme posterior draws.
            mu_draws = np.exp(np.clip(eta_draws, -700, 700))
        else:
            mu_draws = eta_draws

        mu = mu_draws.mean(axis=0)
        tau = np.asarray(posterior[self.model_support_params["name"]]).mean()
        std = 1/(tau**0.5)
        sample = np.random.normal(mu, std)
        if return_samples:
            return sample, mu, tau
        return sample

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
