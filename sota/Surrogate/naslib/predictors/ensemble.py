import numpy as np
import copy

from naslib.predictors.predictor import Predictor
from naslib.predictors.mlp import MLPPredictor
from naslib.predictors.trees import LGBoost, XGBoost, NGBoost, RandomForestPredictor
from naslib.predictors.gcn import GCNPredictor
from naslib.predictors.bonas import BonasPredictor
from naslib.predictors.bnn import DNGOPredictor, BOHAMIANN, BayesianLinearRegression
from naslib.predictors.seminas import SemiNASPredictor
from naslib.predictors.gp import (
    GPPredictor,
    SparseGPPredictor,
    VarSparseGPPredictor,
    GPWLPredictor,
)
from naslib.predictors.baysian_linear_regressor import BaysianLinearRegressor
from naslib.predictors.omni_ngb import OmniNGBPredictor
from naslib.predictors.omni_seminas import OmniSemiNASPredictor
from naslib.utils.encodings import EncodingType


class Ensemble(Predictor):
    def __init__(
        self,
        encoding_type=None,
        num_ensemble=3,
        predictor_type=None,
        ss_type=None,
        hpo_wrapper=True,
        config=None,
        zc=None,
        zc_only=None,
        use_baysian=False
    ):
        self.num_ensemble = num_ensemble
        self.predictor_type = predictor_type
        self.encoding_type = encoding_type
        self.ss_type = ss_type
        self.hpo_wrapper = hpo_wrapper
        self.config = config
        self.hyperparams = None
        self.ensemble = None
        self.use_baysian = use_baysian
        self.baysian_train_prop = 0.2
        self.baysian_regressors = None
        self.zc = zc
        self.zc_only = zc_only

    def get_ensemble(self):
        # TODO: if encoding_type is not None, set the encoding type
    
        trainable_predictors = {
            "bananas": MLPPredictor(ss_type=self.ss_type, encoding_type=EncodingType.PATH),
            "bayes_lin_reg": BayesianLinearRegression(
                ss_type=self.ss_type, encoding_type=EncodingType.ADJACENCY_ONE_HOT
            ),
            "bohamiann": BOHAMIANN(
                ss_type=self.ss_type, encoding_type=EncodingType.ADJACENCY_ONE_HOT
            ),
            "bonas": BonasPredictor(ss_type=self.ss_type, encoding_type=EncodingType.BONAS),
            "dngo": DNGOPredictor(
                ss_type=self.ss_type, encoding_type=EncodingType.ADJACENCY_ONE_HOT
            ),
            "lgb": LGBoost(
                ss_type=self.ss_type,
                zc=self.zc,
                encoding_type=EncodingType.ADJACENCY_ONE_HOT,
                zc_only=self.zc_only
            ),
            "gcn": GCNPredictor(ss_type=self.ss_type, encoding_type=EncodingType.GCN),
            "gp": GPPredictor(ss_type=self.ss_type, encoding_type=EncodingType.ADJACENCY_ONE_HOT),
            "gpwl": GPWLPredictor(
                ss_type=self.ss_type,
                kernel_type="wloa",
                optimize_gp_hyper=True,
                h="auto",
            ),
            "mlp": MLPPredictor(
                ss_type=self.ss_type, encoding_type=EncodingType.ADJACENCY_ONE_HOT
            ),
            "nao": SemiNASPredictor(
                ss_type=self.ss_type, semi=False, encoding_type=EncodingType.SEMINAS
            ),
            "ngb": NGBoost(
                ss_type=self.ss_type,
                zc=self.zc,
                encoding_type=EncodingType.ADJACENCY_ONE_HOT,
                zc_only=self.zc_only    
            ),
            "rf": RandomForestPredictor(
                ss_type=self.ss_type,
                zc=self.zc,
                encoding_type=EncodingType.ADJACENCY_ONE_HOT,
                zc_only=self.zc_only
            ),
            "seminas": SemiNASPredictor(
                ss_type=self.ss_type, semi=True, encoding_type=EncodingType.SEMINAS
            ),
            "sparse_gp": SparseGPPredictor(
                ss_type=self.ss_type,
                encoding_type=EncodingType.ADJACENCY_ONE_HOT,
                optimize_gp_hyper=True,
            ),
            "var_sparse_gp": VarSparseGPPredictor(
                ss_type=self.ss_type,
                encoding_type=EncodingType.ADJACENCY_ONE_HOT,
                optimize_gp_hyper=True,
                zc=False,
            ),
            "xgb": XGBoost(
                ss_type=self.ss_type, 
                zc=self.zc, 
                encoding_type=EncodingType.ADJACENCY_ONE_HOT,
                zc_only=self.zc_only
            ),
            "omni_ngb": OmniNGBPredictor(
                zero_cost=["jacov"],
                lce=[],
                encoding_type=EncodingType.ADJACENCY_ONE_HOT,
                ss_type=self.ss_type,
                run_pre_compute=False,
                n_hypers=25,
                min_train_size=0,
                max_zerocost=100,
            ),
            "omni_seminas": OmniSemiNASPredictor(
                zero_cost=["jacov"],
                lce=[],
                encoding_type=EncodingType.SEMINAS,
                ss_type=self.ss_type,
                run_pre_compute=False,
                semi=True,
                max_zerocost=1000,
                config=self.config,
            ),
        }

        baysian_regressors = [BaysianLinearRegressor() for k in range(self.num_ensemble)]

        ensemble = [copy.deepcopy(trainable_predictors[self.predictor_type]) for _ in range(self.num_ensemble)]
        return ensemble, baysian_regressors

    def fit(self, xtrain, ytrain, train_info=None):
        if self.ensemble is None:
            self.ensemble, self.baysian_regressors = self.get_ensemble()

        if self.hyperparams is None and hasattr(
            self.ensemble[0], "default_hyperparams"
        ):
            # todo: ideally should implement get_default_hyperparams() for all predictors
            self.hyperparams = self.ensemble[0].default_hyperparams.copy()

        self.set_hyperparams(self.hyperparams)

        train_errors = []
        for i in range(self.num_ensemble):
            if self.use_baysian:
                # split training into baysian and base regressor sets
                num_baysian_train = int(len(xtrain) * self.baysian_train_prop)
                print(f"Ensemble training baysian regressor with {num_baysian_train} data points")
                xtrain_base, ytrain_base = xtrain[:-num_baysian_train], ytrain[:-num_baysian_train]
                xtrain_bays, ytrain_bays = xtrain[-num_baysian_train:], ytrain[-num_baysian_train:]
                train_error = self.ensemble[i].fit(xtrain_base, ytrain_base, train_info)
    
                # Fit the baysian regressor
                x_pred = self.ensemble[i].query(xtrain_bays, train_info)
                self.baysian_regressors[i].fit(x_pred, ytrain_bays)
                train_pred = self.baysian_regressors[i].predict(x_pred)
                # uses MAE just like the naslib.predictors.trees.BaseTree
                train_error = np.mean(abs(train_pred-ytrain_bays))
            else:
                train_error = self.ensemble[i].fit(xtrain, ytrain, train_info)

            train_errors.append(train_error)

        return train_errors

    def query(self, xtest, info=None):
        predictions = []
        for i in range(self.num_ensemble):
            base_prediction = self.ensemble[i].query(xtest, info)
            if self.use_baysian:
                # add in the baysian linear regressor inference
                prediction = self.baysian_regressors[i].predict(base_prediction)
            else:
                prediction = base_prediction
            predictions.append(prediction)

        return np.array(predictions)

    def analyze(self, output_dir, xtest, ytest, info=None):
        if self.use_baysian:
            for i in range(self.num_ensemble):
                base_prediction = self.ensemble[i].query(xtest, info)
                self.baysian_regressors[i].analyze_model(output_dir, base_prediction, ytest)


    def set_hyperparams(self, params):
        if self.ensemble is None:
            self.ensemble, self.baysian_regressors = self.get_ensemble()

        for model in self.ensemble:
            model.set_hyperparams(params)

        self.hyperparams = params

    def set_random_hyperparams(self):
        if self.ensemble is None:
            self.ensemble, self.baysian_regressors = self.get_ensemble()

        if self.hyperparams is None and hasattr(
            self.ensemble[0], "default_hyperparams"
        ):
            # todo: ideally should implement get_default_hyperparams() for all predictors
            params = self.ensemble[0].default_hyperparams.copy()

        elif self.hyperparams is None:
            params = None
        else:
            params = self.ensemble[0].set_random_hyperparams()

        self.set_hyperparams(params)
        return params

    def set_pre_computations(
        self,
        unlabeled=None,
        xtrain_zc_info=None,
        xtest_zc_info=None,
        unlabeled_zc_info=None,
    ):
        """
        Some predictors have pre_computation steps that are performed outside the
        predictor. E.g., omni needs zerocost metrics computed, and unlabeled data
        generated. In the case of an ensemble, this method relays that info to
        the predictor.
        """
        if self.ensemble is None:
            self.ensemble, self.baysian_regressors = self.get_ensemble()

        for model in self.ensemble:
            assert hasattr(
                model, "set_pre_computations"
            ), "set_pre_computations() not implemented"
            model.set_pre_computations(
                unlabeled=unlabeled,
                xtrain_zc_info=xtrain_zc_info,
                xtest_zc_info=xtest_zc_info,
                unlabeled_zc_info=unlabeled_zc_info,
            )
